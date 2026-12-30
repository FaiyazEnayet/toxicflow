//! Binance JSONL ingestion and serialization for the canonical L2 schema.

use serde_json::{json, Value};

use crate::booksync::{parse_level_pair_ticks, DepthEvent, SnapshotData};

use super::schema::{
    validate_record, CanonicalL2Record, CanonicalL2Stream, CanonicalRecordKind, CanonicalSide,
    DEFAULT_TICK_SCALE,
};
use super::CanonicalL2Error;

fn format_ticks_decimal(ticks: i64) -> String {
    let neg = ticks < 0;
    let abs = ticks.unsigned_abs();
    let scale = DEFAULT_TICK_SCALE as u64;
    let whole = abs / scale;
    let frac = abs % scale;
    let mut s = if neg {
        format!("-{whole}.{frac:08}")
    } else {
        format!("{whole}.{frac:08}")
    };
    while s.ends_with('0') && s.contains('.') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

struct LevelBatchMeta<'a> {
    venue: &'a str,
    symbol: &'a str,
    kind: CanonicalRecordKind,
    event_ms: i64,
    recv_ms: i64,
    seq_first: i64,
    seq_last: i64,
    segment: u32,
    line_no: usize,
}

fn push_level_rows(
    out: &mut Vec<CanonicalL2Record>,
    meta: &LevelBatchMeta<'_>,
    levels: &Value,
    side: CanonicalSide,
) -> Result<(), CanonicalL2Error> {
    let arr = levels
        .as_array()
        .ok_or_else(|| CanonicalL2Error::JsonlParse {
            line: meta.line_no,
            detail: format!("{} levels must be a JSON array", side.as_str()),
        })?;
    for pair in arr {
        let pair_arr = pair.as_array().filter(|a| a.len() >= 2).ok_or_else(|| {
            CanonicalL2Error::JsonlParse {
                line: meta.line_no,
                detail: "level pair must be a 2-element [price, qty] array".to_string(),
            }
        })?;
        let px_str = pair_arr[0]
            .as_str()
            .ok_or_else(|| CanonicalL2Error::JsonlParse {
                line: meta.line_no,
                detail: "level price must be a decimal string".to_string(),
            })?;
        let qty_str = pair_arr[1]
            .as_str()
            .ok_or_else(|| CanonicalL2Error::JsonlParse {
                line: meta.line_no,
                detail: "level quantity must be a decimal string".to_string(),
            })?;
        let (ticks, qty) = parse_level_pair_ticks(px_str, qty_str, None).map_err(|detail| {
            CanonicalL2Error::JsonlParse {
                line: meta.line_no,
                detail,
            }
        })?;
        let rec = CanonicalL2Record {
            venue: meta.venue.to_string(),
            symbol: meta.symbol.to_string(),
            kind: meta.kind,
            event_ms: meta.event_ms,
            recv_ms: meta.recv_ms,
            seq_first: meta.seq_first,
            seq_last: meta.seq_last,
            side: Some(side),
            price_ticks: Some(ticks),
            price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
            qty,
            is_buyer_maker: None,
            segment: meta.segment,
        };
        validate_record(out.len(), &rec)?;
        out.push(rec);
    }
    Ok(())
}

/// Parse Binance JSONL lines (REST snapshots, `depthUpdate`, and `trade`)
/// into a venue-agnostic [`CanonicalL2Stream`].
///
/// Blank lines are skipped. Malformed JSON, missing required fields, or
/// invalid price/quantity strings return a typed [`CanonicalL2Error`].
pub fn parse_binance_jsonl(
    input: &str,
    venue: &str,
    symbol: &str,
) -> Result<CanonicalL2Stream, CanonicalL2Error> {
    let mut stream = CanonicalL2Stream::new(venue, symbol, DEFAULT_TICK_SCALE);
    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).map_err(|e| CanonicalL2Error::JsonlParse {
            line: line_no,
            detail: e.to_string(),
        })?;
        let segment = v
            .get("segment")
            .and_then(Value::as_u64)
            .and_then(|s| u32::try_from(s).ok())
            .unwrap_or(0);
        let recv_ms = v
            .get("recv_ms")
            .and_then(Value::as_i64)
            .or_else(|| v.get("E").and_then(Value::as_i64))
            .unwrap_or(0);

        if let Some(last_id) = v.get("lastUpdateId").and_then(Value::as_i64) {
            let event_ms = v.get("E").and_then(Value::as_i64).unwrap_or(recv_ms);
            let bids = v.get("bids").ok_or_else(|| CanonicalL2Error::JsonlParse {
                line: line_no,
                detail: "snapshot missing 'bids'".to_string(),
            })?;
            let asks = v.get("asks").ok_or_else(|| CanonicalL2Error::JsonlParse {
                line: line_no,
                detail: "snapshot missing 'asks'".to_string(),
            })?;
            let meta = LevelBatchMeta {
                venue,
                symbol,
                kind: CanonicalRecordKind::Snapshot,
                event_ms,
                recv_ms,
                seq_first: last_id,
                seq_last: last_id,
                segment,
                line_no,
            };
            push_level_rows(&mut stream.records, &meta, bids, CanonicalSide::Bid)?;
            push_level_rows(&mut stream.records, &meta, asks, CanonicalSide::Ask)?;
            continue;
        }

        match v.get("e").and_then(Value::as_str) {
            Some("depthUpdate") => {
                let event_ms = v.get("E").and_then(Value::as_i64).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "depthUpdate missing 'E'".to_string(),
                    }
                })?;
                let seq_first = v.get("U").and_then(Value::as_i64).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "depthUpdate missing 'U'".to_string(),
                    }
                })?;
                let seq_last = v.get("u").and_then(Value::as_i64).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "depthUpdate missing 'u'".to_string(),
                    }
                })?;
                if seq_last < seq_first {
                    return Err(CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: format!("depthUpdate u ({seq_last}) < U ({seq_first})"),
                    });
                }
                let bids = v.get("b").ok_or_else(|| CanonicalL2Error::JsonlParse {
                    line: line_no,
                    detail: "depthUpdate missing 'b'".to_string(),
                })?;
                let asks = v.get("a").ok_or_else(|| CanonicalL2Error::JsonlParse {
                    line: line_no,
                    detail: "depthUpdate missing 'a'".to_string(),
                })?;
                let meta = LevelBatchMeta {
                    venue,
                    symbol,
                    kind: CanonicalRecordKind::DepthDiff,
                    event_ms,
                    recv_ms,
                    seq_first,
                    seq_last,
                    segment,
                    line_no,
                };
                push_level_rows(&mut stream.records, &meta, bids, CanonicalSide::Bid)?;
                push_level_rows(&mut stream.records, &meta, asks, CanonicalSide::Ask)?;
            }
            Some("trade") => {
                let event_ms = v
                    .get("T")
                    .or_else(|| v.get("E"))
                    .and_then(Value::as_i64)
                    .ok_or_else(|| CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "trade missing 'T'/'E'".to_string(),
                    })?;
                let trade_id = v.get("t").and_then(Value::as_i64).unwrap_or(0);
                let px_str = v.get("p").and_then(Value::as_str).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "trade missing string 'p'".to_string(),
                    }
                })?;
                let qty_str = v.get("q").and_then(Value::as_str).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "trade missing string 'q'".to_string(),
                    }
                })?;
                let is_buyer_maker = v.get("m").and_then(Value::as_bool).ok_or_else(|| {
                    CanonicalL2Error::JsonlParse {
                        line: line_no,
                        detail: "trade missing boolean 'm'".to_string(),
                    }
                })?;
                let (ticks, qty) =
                    parse_level_pair_ticks(px_str, qty_str, None).map_err(|detail| {
                        CanonicalL2Error::JsonlParse {
                            line: line_no,
                            detail,
                        }
                    })?;
                let rec = CanonicalL2Record {
                    venue: venue.to_string(),
                    symbol: symbol.to_string(),
                    kind: CanonicalRecordKind::Trade,
                    event_ms,
                    recv_ms: if recv_ms == 0 { event_ms } else { recv_ms },
                    seq_first: trade_id,
                    seq_last: trade_id,
                    side: None,
                    price_ticks: Some(ticks),
                    price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
                    qty,
                    is_buyer_maker: Some(is_buyer_maker),
                    segment,
                };
                validate_record(stream.records.len(), &rec)?;
                stream.records.push(rec);
            }
            other => {
                return Err(CanonicalL2Error::JsonlParse {
                    line: line_no,
                    detail: format!("unsupported Binance event type {other:?}"),
                });
            }
        }
    }
    Ok(stream)
}

/// Convert a `fault_injection` snapshot and delivered depth-event stream
/// into a canonical L2 stream so it can be serialized to JSONL, Parquet, or
/// Arrow IPC and replayed identically through `BookSync`.
pub fn from_depth_stream(
    snapshot: &SnapshotData,
    events: &[DepthEvent],
    venue: &str,
    symbol: &str,
) -> CanonicalL2Stream {
    let mut stream = CanonicalL2Stream::new(venue, symbol, DEFAULT_TICK_SCALE);
    let snap_ms = events
        .first()
        .map(|e| e.event_ms.saturating_sub(1))
        .unwrap_or(0);
    for &(ticks, qty) in &snapshot.bids {
        stream.records.push(CanonicalL2Record {
            venue: venue.to_string(),
            symbol: symbol.to_string(),
            kind: CanonicalRecordKind::Snapshot,
            event_ms: snap_ms,
            recv_ms: snap_ms,
            seq_first: snapshot.last_update_id,
            seq_last: snapshot.last_update_id,
            side: Some(CanonicalSide::Bid),
            price_ticks: Some(ticks),
            price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
            qty,
            is_buyer_maker: None,
            segment: 0,
        });
    }
    for &(ticks, qty) in &snapshot.asks {
        stream.records.push(CanonicalL2Record {
            venue: venue.to_string(),
            symbol: symbol.to_string(),
            kind: CanonicalRecordKind::Snapshot,
            event_ms: snap_ms,
            recv_ms: snap_ms,
            seq_first: snapshot.last_update_id,
            seq_last: snapshot.last_update_id,
            side: Some(CanonicalSide::Ask),
            price_ticks: Some(ticks),
            price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
            qty,
            is_buyer_maker: None,
            segment: 0,
        });
    }
    for ev in events {
        for &(ticks, qty) in &ev.bids {
            stream.records.push(CanonicalL2Record {
                venue: venue.to_string(),
                symbol: symbol.to_string(),
                kind: CanonicalRecordKind::DepthDiff,
                event_ms: ev.event_ms,
                recv_ms: ev.event_ms,
                seq_first: ev.u_first,
                seq_last: ev.u_last,
                side: Some(CanonicalSide::Bid),
                price_ticks: Some(ticks),
                price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
                qty,
                is_buyer_maker: None,
                segment: 0,
            });
        }
        for &(ticks, qty) in &ev.asks {
            stream.records.push(CanonicalL2Record {
                venue: venue.to_string(),
                symbol: symbol.to_string(),
                kind: CanonicalRecordKind::DepthDiff,
                event_ms: ev.event_ms,
                recv_ms: ev.event_ms,
                seq_first: ev.u_first,
                seq_last: ev.u_last,
                side: Some(CanonicalSide::Ask),
                price_ticks: Some(ticks),
                price: ticks as f64 / DEFAULT_TICK_SCALE as f64,
                qty,
                is_buyer_maker: None,
                segment: 0,
            });
        }
    }
    stream
}

/// Serialize a canonical L2 stream back to Binance-compatible JSONL lines,
/// grouping consecutive snapshot and depth-diff rows with matching
/// `(kind, event_ms, seq_first, seq_last, segment)`.
pub fn to_binance_jsonl(stream: &CanonicalL2Stream) -> Result<String, CanonicalL2Error> {
    let mut lines = Vec::new();
    let mut i = 0;
    while i < stream.records.len() {
        let rec = &stream.records[i];
        validate_record(i, rec)?;
        match rec.kind {
            CanonicalRecordKind::Snapshot | CanonicalRecordKind::DepthDiff => {
                let mut bids = Vec::new();
                let mut asks = Vec::new();
                let key = (
                    rec.kind,
                    rec.event_ms,
                    rec.seq_first,
                    rec.seq_last,
                    rec.segment,
                );
                let mut seen_levels = std::collections::HashSet::new();
                let mut j = i;
                while j < stream.records.len() {
                    let r = &stream.records[j];
                    if (r.kind, r.event_ms, r.seq_first, r.seq_last, r.segment) != key {
                        break;
                    }
                    if let (Some(s), Some(t)) = (r.side, r.price_ticks) {
                        if !seen_levels.insert((s, t)) {
                            break;
                        }
                    }
                    let px = r
                        .price_ticks
                        .map(format_ticks_decimal)
                        .unwrap_or_else(|| format!("{:.8}", r.price));
                    let pair = json!([px, format!("{}", r.qty)]);
                    match r.side {
                        Some(CanonicalSide::Bid) => bids.push(pair),
                        Some(CanonicalSide::Ask) => asks.push(pair),
                        None => {}
                    }
                    j += 1;
                }
                let obj = match rec.kind {
                    CanonicalRecordKind::Snapshot => json!({
                        "lastUpdateId": rec.seq_last,
                        "E": rec.event_ms,
                        "recv_ms": rec.recv_ms,
                        "segment": rec.segment,
                        "bids": bids,
                        "asks": asks,
                    }),
                    CanonicalRecordKind::DepthDiff => json!({
                        "e": "depthUpdate",
                        "E": rec.event_ms,
                        "recv_ms": rec.recv_ms,
                        "U": rec.seq_first,
                        "u": rec.seq_last,
                        "segment": rec.segment,
                        "b": bids,
                        "a": asks,
                    }),
                    CanonicalRecordKind::Trade => unreachable!(),
                };
                lines.push(obj.to_string());
                i = j;
            }
            CanonicalRecordKind::Trade => {
                let px = rec
                    .price_ticks
                    .map(format_ticks_decimal)
                    .unwrap_or_else(|| format!("{:.8}", rec.price));
                let obj = json!({
                    "e": "trade",
                    "E": rec.event_ms,
                    "T": rec.event_ms,
                    "recv_ms": rec.recv_ms,
                    "t": rec.seq_last,
                    "p": px,
                    "q": format!("{}", rec.qty),
                    "m": rec.is_buyer_maker.unwrap_or(false),
                    "segment": rec.segment,
                });
                lines.push(obj.to_string());
                i += 1;
            }
        }
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}
