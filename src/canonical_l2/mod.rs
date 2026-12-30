//! Venue-agnostic canonical L2 replay adapter for JSONL, Parquet, and Arrow IPC.
//!
//! Decouples Binance JSONL ingestion from replay and metrics computation so
//! identical snapshots, depth updates, trades, and derived OFI/VPIN/Kyle
//! lambda series replay from JSONL, Parquet, or Arrow IPC with exact schema
//! validation and zero silent coercion.

pub mod columnar;
pub mod jsonl;
pub mod schema;

use std::fmt;

use crate::booksync::{BookSync, DepthEvent, DepthOutcome, MergeOutcome, SnapshotData};
use crate::metrics::{Quote, Trade};
use crate::streaming::{FinalizedBar, StreamEvent, StreamOutput, StreamingConfig, StreamingEngine};

pub use columnar::{
    read_arrow_ipc, read_parquet, record_batch_to_records, records_to_record_batch,
    write_arrow_ipc, write_parquet,
};
pub use jsonl::{from_depth_stream, parse_binance_jsonl, to_binance_jsonl};
pub use schema::{
    canonical_arrow_schema, validate_arrow_schema, validate_record, CanonicalL2Record,
    CanonicalL2Stream, CanonicalRecordKind, CanonicalSide, CANONICAL_L2_SCHEMA_VERSION,
    DEFAULT_TICK_SCALE,
};

/// Typed error for canonical L2 ingestion, schema validation, and replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanonicalL2Error {
    Io(String),
    Arrow(String),
    Parquet(String),
    SchemaMismatch(String),
    JsonlParse {
        line: usize,
        detail: String,
    },
    NullValue {
        column: &'static str,
        row: usize,
    },
    InvalidField {
        column: &'static str,
        row: usize,
        detail: String,
    },
    MissingSnapshot,
    Streaming(String),
}

impl fmt::Display for CanonicalL2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanonicalL2Error::Io(m) => write!(f, "canonical L2 I/O error: {m}"),
            CanonicalL2Error::Arrow(m) => write!(f, "canonical L2 Arrow error: {m}"),
            CanonicalL2Error::Parquet(m) => write!(f, "canonical L2 Parquet error: {m}"),
            CanonicalL2Error::SchemaMismatch(m) => {
                write!(f, "canonical L2 schema mismatch: {m}")
            }
            CanonicalL2Error::JsonlParse { line, detail } => {
                write!(f, "canonical L2 JSONL line {line}: {detail}")
            }
            CanonicalL2Error::NullValue { column, row } => {
                write!(f, "canonical L2 null value in '{column}' at row {row}")
            }
            CanonicalL2Error::InvalidField {
                column,
                row,
                detail,
            } => {
                write!(
                    f,
                    "canonical L2 invalid field '{column}' at row {row}: {detail}"
                )
            }
            CanonicalL2Error::MissingSnapshot => {
                write!(f, "canonical L2 stream contains no opening snapshot")
            }
            CanonicalL2Error::Streaming(m) => write!(f, "canonical L2 streaming error: {m}"),
        }
    }
}

impl std::error::Error for CanonicalL2Error {}

/// Reconstructed snapshot and depth-diff events ready for `BookSync` replay.
#[derive(Debug, Clone, PartialEq)]
pub struct ReconstructedDepthStream {
    pub snapshot: SnapshotData,
    pub events: Vec<DepthEvent>,
}

/// Reconstruct the opening [`SnapshotData`] and ordered [`DepthEvent`] list
/// from a canonical L2 stream (ignoring trade rows).
pub fn to_depth_stream(
    stream: &CanonicalL2Stream,
) -> Result<ReconstructedDepthStream, CanonicalL2Error> {
    let mut snapshot: Option<SnapshotData> = None;
    let mut events: Vec<DepthEvent> = Vec::new();
    let mut i = 0;
    while i < stream.records.len() {
        let rec = &stream.records[i];
        match rec.kind {
            CanonicalRecordKind::Snapshot => {
                let mut snap = SnapshotData {
                    last_update_id: rec.seq_last,
                    bids: Vec::new(),
                    asks: Vec::new(),
                };
                let key = (rec.event_ms, rec.seq_first, rec.seq_last, rec.segment);
                let mut seen_levels = std::collections::HashSet::new();
                let mut j = i;
                while j < stream.records.len() {
                    let r = &stream.records[j];
                    if r.kind != CanonicalRecordKind::Snapshot
                        || (r.event_ms, r.seq_first, r.seq_last, r.segment) != key
                    {
                        break;
                    }
                    if let (Some(s), Some(t)) = (r.side, r.price_ticks) {
                        if !seen_levels.insert((s, t)) {
                            break;
                        }
                    }
                    let ticks = r.price_ticks.ok_or(CanonicalL2Error::NullValue {
                        column: "price_ticks",
                        row: j,
                    })?;
                    match r.side {
                        Some(CanonicalSide::Bid) => snap.bids.push((ticks, r.qty)),
                        Some(CanonicalSide::Ask) => snap.asks.push((ticks, r.qty)),
                        None => {}
                    }
                    j += 1;
                }
                if snapshot.is_none() {
                    snapshot = Some(snap);
                }
                i = j;
            }
            CanonicalRecordKind::DepthDiff => {
                let mut ev = DepthEvent {
                    event_ms: rec.event_ms,
                    u_first: rec.seq_first,
                    u_last: rec.seq_last,
                    bids: Vec::new(),
                    asks: Vec::new(),
                };
                let key = (rec.event_ms, rec.seq_first, rec.seq_last, rec.segment);
                let mut seen_levels = std::collections::HashSet::new();
                let mut j = i;
                while j < stream.records.len() {
                    let r = &stream.records[j];
                    if r.kind != CanonicalRecordKind::DepthDiff
                        || (r.event_ms, r.seq_first, r.seq_last, r.segment) != key
                    {
                        break;
                    }
                    if let (Some(s), Some(t)) = (r.side, r.price_ticks) {
                        if !seen_levels.insert((s, t)) {
                            break;
                        }
                    }
                    let ticks = r.price_ticks.ok_or(CanonicalL2Error::NullValue {
                        column: "price_ticks",
                        row: j,
                    })?;
                    match r.side {
                        Some(CanonicalSide::Bid) => ev.bids.push((ticks, r.qty)),
                        Some(CanonicalSide::Ask) => ev.asks.push((ticks, r.qty)),
                        None => {}
                    }
                    j += 1;
                }
                events.push(ev);
                i = j;
            }
            CanonicalRecordKind::Trade => {
                i += 1;
            }
        }
    }
    let snapshot = snapshot.ok_or(CanonicalL2Error::MissingSnapshot)?;
    Ok(ReconstructedDepthStream { snapshot, events })
}

/// Extract ordered [`Quote`] and [`Trade`] streams from a canonical L2 stream
/// by stepping the production [`BookSync`] state machine across snapshots and
/// depth updates, then forwarding trades directly.
pub fn to_quotes_and_trades(
    stream: &CanonicalL2Stream,
) -> Result<(Vec<Quote>, Vec<Trade>), CanonicalL2Error> {
    let mut sync = BookSync::new();
    let mut quotes = Vec::new();
    let mut trades = Vec::new();
    let mut i = 0;

    while i < stream.records.len() {
        let rec = &stream.records[i];
        match rec.kind {
            CanonicalRecordKind::Snapshot => {
                let seg = rec.segment;
                let mut snap = SnapshotData {
                    last_update_id: rec.seq_last,
                    bids: Vec::new(),
                    asks: Vec::new(),
                };
                let key = (rec.event_ms, rec.seq_first, rec.seq_last, rec.segment);
                let mut seen_levels = std::collections::HashSet::new();
                let mut j = i;
                while j < stream.records.len() {
                    let r = &stream.records[j];
                    if r.kind != CanonicalRecordKind::Snapshot
                        || (r.event_ms, r.seq_first, r.seq_last, r.segment) != key
                    {
                        break;
                    }
                    if let (Some(s), Some(t)) = (r.side, r.price_ticks) {
                        if !seen_levels.insert((s, t)) {
                            break;
                        }
                    }
                    let ticks = r.price_ticks.ok_or(CanonicalL2Error::NullValue {
                        column: "price_ticks",
                        row: j,
                    })?;
                    match r.side {
                        Some(CanonicalSide::Bid) => snap.bids.push((ticks, r.qty)),
                        Some(CanonicalSide::Ask) => snap.asks.push((ticks, r.qty)),
                        None => {}
                    }
                    j += 1;
                }
                let mut dummy = Vec::new();
                if matches!(
                    sync.merge_snapshot(&snap, &mut dummy),
                    MergeOutcome::Synced { .. }
                ) {
                    if let Some((bp, bq, ap, aq)) = sync.book().touch() {
                        quotes.push(Quote {
                            time_ms: rec.event_ms,
                            bid_px: bp,
                            bid_sz: bq,
                            ask_px: ap,
                            ask_sz: aq,
                            segment: seg,
                        });
                    }
                }
                i = j;
            }
            CanonicalRecordKind::DepthDiff => {
                let seg = rec.segment;
                let mut ev = DepthEvent {
                    event_ms: rec.event_ms,
                    u_first: rec.seq_first,
                    u_last: rec.seq_last,
                    bids: Vec::new(),
                    asks: Vec::new(),
                };
                let key = (rec.event_ms, rec.seq_first, rec.seq_last, rec.segment);
                let mut seen_levels = std::collections::HashSet::new();
                let mut j = i;
                while j < stream.records.len() {
                    let r = &stream.records[j];
                    if r.kind != CanonicalRecordKind::DepthDiff
                        || (r.event_ms, r.seq_first, r.seq_last, r.segment) != key
                    {
                        break;
                    }
                    if let (Some(s), Some(t)) = (r.side, r.price_ticks) {
                        if !seen_levels.insert((s, t)) {
                            break;
                        }
                    }
                    let ticks = r.price_ticks.ok_or(CanonicalL2Error::NullValue {
                        column: "price_ticks",
                        row: j,
                    })?;
                    match r.side {
                        Some(CanonicalSide::Bid) => ev.bids.push((ticks, r.qty)),
                        Some(CanonicalSide::Ask) => ev.asks.push((ticks, r.qty)),
                        None => {}
                    }
                    j += 1;
                }
                if matches!(sync.on_depth(ev.clone()), DepthOutcome::Applied)
                    && !sync.book().is_crossed()
                {
                    if let Some((bp, bq, ap, aq)) = sync.book().touch() {
                        quotes.push(Quote {
                            time_ms: ev.event_ms,
                            bid_px: bp,
                            bid_sz: bq,
                            ask_px: ap,
                            ask_sz: aq,
                            segment: seg,
                        });
                    }
                }
                i = j;
            }
            CanonicalRecordKind::Trade => {
                let is_buyer_maker = rec.is_buyer_maker.ok_or(CanonicalL2Error::NullValue {
                    column: "is_buyer_maker",
                    row: i,
                })?;
                trades.push(Trade {
                    time_ms: rec.event_ms,
                    price: rec.price,
                    qty: rec.qty,
                    is_buyer_maker,
                });
                i += 1;
            }
        }
    }
    Ok((quotes, trades))
}

/// Replay a canonical L2 stream through [`StreamingEngine`] and return
/// finalized bars containing OFI, VPIN, and Kyle lambda outputs.
pub fn replay_metrics(
    stream: &CanonicalL2Stream,
    config: StreamingConfig,
) -> Result<Vec<FinalizedBar>, CanonicalL2Error> {
    let (quotes, trades) = to_quotes_and_trades(stream)?;
    let mut events = Vec::with_capacity(quotes.len() + trades.len());
    for q in quotes {
        events.push(StreamEvent::Quote(q));
    }
    for t in trades {
        events.push(StreamEvent::Trade(t));
    }
    events.sort_by_key(StreamEvent::time_ms);
    let mut engine =
        StreamingEngine::new(config).map_err(|e| CanonicalL2Error::Streaming(format!("{e:?}")))?;
    let mut bars = Vec::new();
    let outputs = engine
        .push_batch(&events)
        .map_err(|e| CanonicalL2Error::Streaming(format!("{e:?}")))?;
    for out in outputs {
        if let StreamOutput::Bar(b) = out {
            bars.push(b);
        }
    }
    for out in engine
        .finish()
        .map_err(|e| CanonicalL2Error::Streaming(format!("{e:?}")))?
    {
        if let StreamOutput::Bar(b) = out {
            bars.push(b);
        }
    }
    Ok(bars)
}

/// Maximum absolute differences between two replayed [`FinalizedBar`] series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayParityReport {
    pub bars: usize,
    pub max_ofi_diff: f64,
    pub max_vpin_diff: f64,
    pub max_lambda_diff: f64,
    pub max_lambda_r2_diff: f64,
    pub max_mid_diff: f64,
}

impl ReplayParityReport {
    pub fn within(&self, tol: f64) -> bool {
        self.max_ofi_diff <= tol
            && self.max_vpin_diff <= tol
            && self.max_lambda_diff <= tol
            && self.max_lambda_r2_diff <= tol
            && self.max_mid_diff <= tol
    }
}

/// Compare two replayed bar series across OFI, VPIN, Kyle lambda, R^2, and midprice.
pub fn compare_replayed_bars(
    a: &[FinalizedBar],
    b: &[FinalizedBar],
) -> Result<ReplayParityReport, CanonicalL2Error> {
    if a.len() != b.len() {
        return Err(CanonicalL2Error::Streaming(format!(
            "bar count mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let mut report = ReplayParityReport {
        bars: a.len(),
        max_ofi_diff: 0.0,
        max_vpin_diff: 0.0,
        max_lambda_diff: 0.0,
        max_lambda_r2_diff: 0.0,
        max_mid_diff: 0.0,
    };
    for (idx, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x.bar_index != y.bar_index || x.time_ms != y.time_ms || x.gap_before != y.gap_before {
            return Err(CanonicalL2Error::Streaming(format!(
                "bar alignment mismatch at index {idx}"
            )));
        }
        report.max_ofi_diff = report.max_ofi_diff.max((x.ofi - y.ofi).abs());
        report.max_mid_diff = report.max_mid_diff.max((x.mid - y.mid).abs());
        match (x.vpin, y.vpin) {
            (Some(vx), Some(vy)) => {
                report.max_vpin_diff = report.max_vpin_diff.max((vx - vy).abs());
            }
            (None, None) => {}
            _ => {
                return Err(CanonicalL2Error::Streaming(format!(
                    "VPIN presence mismatch at bar {idx}"
                )));
            }
        }
        match (x.lambda, y.lambda) {
            (Some((lx, rx)), Some((ly, ry))) => {
                report.max_lambda_diff = report.max_lambda_diff.max((lx - ly).abs());
                report.max_lambda_r2_diff = report.max_lambda_r2_diff.max((rx - ry).abs());
            }
            (None, None) => {}
            _ => {
                return Err(CanonicalL2Error::Streaming(format!(
                    "lambda presence mismatch at bar {idx}"
                )));
            }
        }
    }
    Ok(report)
}
