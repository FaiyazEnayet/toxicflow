//! Live recording from Binance market-data streams (no API key).
//!
//! # Feed specification
//!
//! - Stream: `wss://data-stream.binance.vision/stream?streams=<s>@aggTrade/<s>@depth@100ms`
//!   where `<s>` is the lowercase symbol (for example `btcusdt`). The
//!   depth leg is the diff-depth stream aggregated by the venue to
//!   100 ms updates: each `depthUpdate` message carries the aggregated
//!   level changes for its window, with first and last update ids
//!   (`U`, `u`) spanning every individual book update the window
//!   folded in.
//! - Snapshot: `GET https://data-api.binance.vision/api/v3/depth?symbol=<S>&limit=1000`,
//!   the top 1000 levels per side with a `lastUpdateId`. A merge only
//!   commits when the first buffered diff not covered by the snapshot
//!   straddles it (`U <= lastUpdateId + 1 <= u`); otherwise a fresher
//!   snapshot is fetched.
//! - Clocks: every recorded timestamp is exchange time, never local
//!   receipt time. A depth record's `time_ms` and the quote it
//!   produces carry the message event time (`E`); a trade record's
//!   `time_ms` carries the trade time (`T`). No local receive
//!   timestamp is recorded anywhere, so event-to-arrival latency
//!   cannot be recovered from a capture. Snapshot records carry no
//!   timestamp at all, only `lastUpdateId` and the levels.
//! - Validation: wire prices and quantities enter as decimal strings
//!   and must parse to finite numbers, prices strictly positive,
//!   quantities non-negative (zero removes a level); update ids must
//!   be in range and continuous. The book stores prices as integer
//!   ticks at a 1e-8 representation scale and rejects prices that are
//!   not representable at that scale. The recorder does not fetch or
//!   enforce the symbol's exchange tick-size or lot-step filters, so
//!   tick/step conformance rests on the venue sending only conforming
//!   levels; what is enforced locally is the finite, positive, and
//!   representable rule above.
//! - Observable semantics: the feed exposes aggregate quantity per
//!   price level. A level's quantity going to zero (an aggregate
//!   deletion) is observable, as is every aggregate quantity change.
//!   Individual order cancellations, order ids, and queue position
//!   are not observable, and a 100 ms window does not reveal the
//!   order of changes inside it. Captures from this recorder are
//!   therefore not equivalent to a message-by-message order-event
//!   feed such as LOBSTER, and no such equivalence is claimed.
//! - Journal: each successful snapshot merge journals the snapshot
//!   record followed by every buffered diff the merge applied, in
//!   buffer order, so the first depth record after a snapshot
//!   straddles its `lastUpdateId` and the book reconstructs from the
//!   journal alone from the first quote on. The same holds on resync
//!   after a gap. A failed merge journals nothing.
//!
//! Book synchronization lives in `booksync`: one shared state machine
//! with transactional snapshot merges. This module owns the network
//! loop and the recorded trades/quotes; it never applies a depth event
//! that failed validation, and a failed merge emits no quotes.

use std::error::Error;
use std::time::{Duration, Instant, SystemTime};

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tokio_tungstenite::tungstenite::Message;

use crate::booksync::{
    parse_level_pair, BookSync, DepthEvent, DepthOutcome, MergeOutcome, SnapshotData,
};
use crate::metrics::{Quote, Trade};
use crate::orderbook::OrderBook;
use crate::storage::{self, JournalBatch, JournalCore, JournalRecord, JournalSink, StorageError};

const WS_HOST: &str = "wss://data-stream.binance.vision";
const REST_HOST: &str = "https://data-api.binance.vision";

#[derive(Debug, Serialize, Deserialize)]
pub struct SessionMeta {
    pub symbol: String,
    pub n_trades: usize,
    pub n_quotes: usize,
    pub resyncs: u32,
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub saved_at: String,
}

#[derive(Debug, Deserialize)]
struct Snapshot {
    #[serde(rename = "lastUpdateId")]
    last_update_id: i64,
    bids: Vec<(String, String)>,
    asks: Vec<(String, String)>,
}

impl Snapshot {
    /// Convert the raw REST payload into a validated snapshot. A
    /// malformed level is an error here, not a zero.
    fn validated(&self) -> Result<SnapshotData, String> {
        if self.last_update_id < 0 {
            return Err(format!("lastUpdateId {} is negative", self.last_update_id));
        }
        SnapshotData::from_pairs(self.last_update_id, &self.bids, &self.asks)
    }
}

/// Strict pair parsing: any malformed or non-finite value is an
/// error. (The previous implementation silently substituted 0.0.)
fn parse_pair(v: &(String, String)) -> Result<(f64, f64), String> {
    parse_level_pair(&v.0, &v.1)
}

/// Journal records keep f64 prices for format compatibility; exact
/// tick levels convert back at the journal boundary. Normal prices
/// round-trip exactly; extreme magnitudes beyond f64 integer
/// precision can shift by a tick on replay, a documented journal
/// format limit.
fn levels_to_f64(levels: &[(i64, f64)]) -> Vec<(f64, f64)> {
    levels.iter().map(|(t, q)| (*t as f64 / 1e8, *q)).collect()
}

/// Strict level-array parsing: any malformed level fails the whole
/// array instead of being recorded as a zero level.
#[cfg(test)]
fn parse_levels(v: &serde_json::Value) -> Result<Vec<(f64, f64)>, String> {
    crate::booksync::parse_levels_json(v)
}

async fn fetch_snapshot(symbol: &str) -> Result<Snapshot, String> {
    let url = format!(
        "{REST_HOST}/api/v3/depth?symbol={}&limit=1000",
        symbol.to_uppercase()
    );
    let snap: Snapshot = reqwest::get(&url)
        .await
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    Ok(snap)
}

/// One recording session: the shared sync machine plus the recorded
/// trades and quotes. Quotes enter `quotes` only when the state
/// machine commits the event (or the snapshot merge) that produced
/// them, so a failed merge emits nothing.
/// Journal batching used by live recording sessions: batches of
/// 512 records, at most 16 completed batches waiting on the sink.
const JOURNAL_BATCH_SIZE: usize = 512;
const JOURNAL_MAX_PENDING: usize = 16;

pub struct Session {
    sync: BookSync,
    syncing: bool,
    pending: Option<oneshot::Receiver<Result<Snapshot, String>>>,
    trades: Vec<Trade>,
    quotes: Vec<Quote>,
    resyncs: u32,
    journal: JournalCore,
    /// Acquisition segment carried by emitted quotes: 0 for the
    /// first synced book, incremented on each later successful
    /// snapshot merge (each resync or recovery).
    segment: u32,
    ever_synced: bool,
    session_end_appended: bool,
    journal_finished: bool,
    /// Final partial journal batch, retained until the sink accepts
    /// it so a failed finalization can be retried without losing
    /// or duplicating any record.
    journal_tail: Option<JournalBatch>,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            sync: BookSync::new(),
            syncing: false,
            pending: None,
            trades: Vec::new(),
            quotes: Vec::new(),
            resyncs: 0,
            journal: JournalCore::new("unstarted", JOURNAL_BATCH_SIZE, JOURNAL_MAX_PENDING),
            segment: 0,
            ever_synced: false,
            session_end_appended: false,
            journal_finished: false,
            journal_tail: None,
        }
    }

    /// Start the session journal under a session id. Only events the
    /// sync machine commits are journaled: a snapshot record for each
    /// successful merge (the recovery boundary) followed by a depth
    /// record for every buffered update that merge applied, a depth
    /// record for each later applied update, and a trade record for
    /// each recorded trade. A failed merge journals nothing.
    pub fn begin_journal(&mut self, session_id: &str, symbol: &str) {
        self.segment = 0;
        self.ever_synced = false;
        self.session_end_appended = false;
        self.journal_finished = false;
        self.journal_tail = None;
        self.journal = JournalCore::new(session_id, JOURNAL_BATCH_SIZE, JOURNAL_MAX_PENDING);
        self.journal.append(JournalRecord::SessionStart {
            symbol: symbol.to_string(),
        });
    }

    /// Flush completed journal batches to the sink.
    pub fn pump_journal(&mut self, sink: &mut dyn JournalSink) -> Result<usize, StorageError> {
        storage::pump_journal(&mut self.journal, sink)
    }

    /// Write the session-end record and flush the journal tail.
    ///
    /// Failure cannot produce a successful recording and loses
    /// nothing: the session-end record is appended once, completed
    /// batches a failing sink refuses stay queued (see
    /// `storage::pump_journal`), and the final partial batch is
    /// retained in the session until the sink accepts it. Retrying
    /// after a failure therefore writes every record exactly once,
    /// in order. Only a fully written journal returns `Ok`.
    pub fn finish_journal(&mut self, sink: &mut dyn JournalSink) -> Result<(), StorageError> {
        if self.journal_finished {
            return Ok(());
        }
        if !self.session_end_appended {
            let records = self.journal.stored_records();
            self.journal.append(JournalRecord::SessionEnd { records });
            self.session_end_appended = true;
        }
        storage::pump_journal(&mut self.journal, sink)?;
        if self.journal_tail.is_none() {
            let core = std::mem::replace(
                &mut self.journal,
                JournalCore::new("unstarted", JOURNAL_BATCH_SIZE, JOURNAL_MAX_PENDING),
            );
            self.journal_tail = core.finish();
        }
        if let Some(batch) = &self.journal_tail {
            sink.write_batch(batch)?;
        }
        self.journal_tail = None;
        self.journal_finished = true;
        Ok(())
    }

    /// Current acquisition segment id carried by emitted quotes.
    pub fn segment(&self) -> u32 {
        self.segment
    }

    pub fn is_synced(&self) -> bool {
        self.sync.is_synced()
    }

    pub fn book(&self) -> &OrderBook {
        self.sync.book()
    }

    pub fn buffered_len(&self) -> usize {
        self.sync.buffered_len()
    }

    pub fn quotes(&self) -> &[Quote] {
        &self.quotes
    }

    fn record_touch(&mut self, event_ms: i64) {
        if let Some((bp, bq, ap, aq)) = self.sync.book().touch() {
            self.quotes.push(Quote {
                time_ms: event_ms,
                bid_px: bp,
                bid_sz: bq,
                ask_px: ap,
                ask_sz: aq,
                segment: self.segment,
            });
        }
    }

    /// A fresh connection always resyncs the book.
    fn reset_sync(&mut self) {
        self.sync = BookSync::new();
        self.syncing = false;
        self.pending = None;
    }

    /// Start a background snapshot fetch; the read loop keeps buffering.
    fn kick_sync(&mut self, symbol: &str) {
        if self.syncing {
            return;
        }
        self.syncing = true;
        let sym = symbol.to_string();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let res = fetch_snapshot(&sym).await.map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.pending = Some(rx);
    }

    /// Merge a fetched snapshot with the buffered diffs. Transactional:
    /// returns true only when the candidate book and its quotes were
    /// committed together; on failure the book, the quotes, and the
    /// buffered events are exactly as before the attempt.
    fn merge_snapshot(&mut self, snap: &Snapshot) -> bool {
        match snap.validated() {
            Ok(data) => self.merge_snapshot_data(&data),
            Err(e) => {
                eprintln!("record: rejecting invalid snapshot: {e}");
                false
            }
        }
    }

    /// Transactional merge of an already-validated snapshot. On
    /// success the journal receives the snapshot record and then a
    /// depth record for every buffered update the merge applied, in
    /// buffer order: those bridging updates are what carry the book
    /// from the snapshot to the live stream, and without them the
    /// journal's first depth record would start past the snapshot
    /// and reconstruction would be wrong until stale levels happened
    /// to be overwritten. The first journaled depth record therefore
    /// straddles `last_update_id`. A failed merge journals nothing.
    pub fn merge_snapshot_data(&mut self, snap: &SnapshotData) -> bool {
        let mut pending_quotes = Vec::new();
        let mut applied_events = Vec::new();
        match self
            .sync
            .merge_snapshot_applied(snap, &mut pending_quotes, &mut applied_events)
        {
            MergeOutcome::Synced { .. } => {
                // Each successful merge after the first is a resync
                // or recovery onto a fresh book: quotes it emits
                // open a new acquisition segment.
                if self.ever_synced {
                    self.segment = self.segment.saturating_add(1);
                } else {
                    self.ever_synced = true;
                }
                self.journal.append(JournalRecord::Snapshot {
                    last_update_id: snap.last_update_id,
                    bids: levels_to_f64(&snap.bids),
                    asks: levels_to_f64(&snap.asks),
                });
                for ev in applied_events {
                    self.journal.append(JournalRecord::Depth {
                        time_ms: ev.event_ms,
                        u_first: ev.u_first,
                        u_last: ev.u_last,
                        bids: levels_to_f64(&ev.bids),
                        asks: levels_to_f64(&ev.asks),
                    });
                }
                // The book is synced; an outstanding snapshot fetch is
                // moot and must not merge over the synced book later.
                self.syncing = false;
                self.pending = None;
                for (event_ms, (bp, bq, ap, aq)) in pending_quotes {
                    self.quotes.push(Quote {
                        time_ms: event_ms,
                        bid_px: bp,
                        bid_sz: bq,
                        ask_px: ap,
                        ask_sz: aq,
                        segment: self.segment,
                    });
                }
                true
            }
            MergeOutcome::Refetch => false,
        }
    }

    /// Poll for a finished snapshot fetch and merge it.
    fn poll_sync(&mut self) {
        if !self.syncing {
            return;
        }
        let done = match self.pending.as_mut() {
            Some(rx) => match rx.try_recv() {
                Ok(Ok(snap)) => Some(self.merge_snapshot(&snap)),
                Ok(Err(_)) | Err(oneshot::error::TryRecvError::Closed) => Some(false),
                Err(oneshot::error::TryRecvError::Empty) => None,
            },
            None => Some(false),
        };
        if let Some(ok) = done {
            self.pending = None;
            self.syncing = false;
            if ok {
                self.resyncs += 1;
            }
            // on failure the next loop iteration kicks a fresh fetch
        }
    }

    pub fn on_depth(&mut self, data: &serde_json::Value, symbol: &str) {
        self.poll_sync();
        let ev = match DepthEvent::from_json(data) {
            Ok(ev) => ev,
            Err(e) => {
                // fail closed: an invalid message is dropped with a
                // diagnostic, never applied as zeros
                eprintln!("record: dropping invalid depthUpdate: {e}");
                return;
            }
        };
        if !self.sync.is_synced() {
            self.sync.on_depth(ev);
            self.kick_sync(symbol);
            return;
        }
        let event_ms = ev.event_ms;
        let depth_record = JournalRecord::Depth {
            time_ms: ev.event_ms,
            u_first: ev.u_first,
            u_last: ev.u_last,
            bids: levels_to_f64(&ev.bids),
            asks: levels_to_f64(&ev.asks),
        };
        if let DepthOutcome::Applied = self.sync.on_depth(ev) {
            self.journal.append(depth_record);
            self.record_touch(event_ms);
        }
    }

    fn parse_trade(data: &serde_json::Value) -> Result<Trade, String> {
        parse_agg_trade(data)
    }

    fn on_trade(&mut self, data: &serde_json::Value) {
        match Self::parse_trade(data) {
            Ok(t) => {
                self.journal.append(JournalRecord::Trade {
                    time_ms: t.time_ms,
                    price: t.price,
                    qty: t.qty,
                    is_buyer_maker: t.is_buyer_maker,
                });
                self.trades.push(t);
            }
            Err(e) => {
                // Fail closed: an invalid trade is dropped with a
                // diagnostic, never recorded as a zero-price trade.
                eprintln!("record: dropping invalid aggTrade: {e}");
            }
        }
    }
}

/// Parse one aggTrade message strictly, shared by the recorder and
/// the live dashboard so both read the wire the same way. Every
/// field the trade carries is required: the price and quantity
/// arrive as decimal strings and must parse to finite numbers with
/// a positive price and a positive quantity, the trade time `T`
/// must be a non-negative integer, and the buyer-maker flag `m`
/// must be a boolean. Anything else is an error, never a default:
/// a missing `T` defaulted to the epoch and a missing `m` defaulted
/// to buyer-initiated, which stamps the trade at time zero and
/// flips its signed flow. (An earlier implementation also
/// substituted 0.0 for an unparsable price or quantity, so a
/// malformed trade was recorded as a zero-price trade.)
pub fn parse_agg_trade(data: &serde_json::Value) -> Result<Trade, String> {
    let time_ms = data["T"]
        .as_i64()
        .ok_or_else(|| "missing or non-integer trade time T".to_string())?;
    if time_ms < 0 {
        return Err(format!("trade time T = {time_ms} is negative"));
    }
    let is_buyer_maker = data["m"]
        .as_bool()
        .ok_or_else(|| "missing or non-boolean buyer-maker flag m".to_string())?;
    let price_s = data["p"]
        .as_str()
        .ok_or_else(|| "trade price is not a string".to_string())?;
    let qty_s = data["q"]
        .as_str()
        .ok_or_else(|| "trade quantity is not a string".to_string())?;
    let price: f64 = price_s
        .parse()
        .map_err(|_| format!("invalid trade price {price_s:?}"))?;
    let qty: f64 = qty_s
        .parse()
        .map_err(|_| format!("invalid trade quantity {qty_s:?}"))?;
    if !price.is_finite() || price <= 0.0 {
        return Err(format!(
            "trade price {price_s:?} is not finite and positive"
        ));
    }
    if !qty.is_finite() || qty <= 0.0 {
        return Err(format!(
            "trade quantity {qty_s:?} is not finite and positive"
        ));
    }
    Ok(Trade {
        time_ms,
        price,
        qty,
        is_buyer_maker,
    })
}

/// Publish a finished recording: finalize the journal first, and
/// only then write trades.parquet, quotes.parquet, and meta.json.
/// A journal finalization failure propagates as an error and no
/// session files or complete metadata are published, so a recording
/// whose journal tail never reached disk can never look successful.
/// Retrying with a working sink publishes the same session, journal
/// records included exactly once (see `Session::finish_journal`).
fn publish_recorded_session(
    session: &mut Session,
    journal_sink: &mut dyn JournalSink,
    symbol: &str,
    out_dir: &str,
) -> Result<SessionMeta, Box<dyn Error>> {
    session.finish_journal(journal_sink)?;
    storage::write_trades(&format!("{out_dir}/trades.parquet"), &session.trades)?;
    storage::write_quotes(&format!("{out_dir}/quotes.parquet"), &session.quotes)?;
    let meta = SessionMeta {
        symbol: symbol.to_uppercase(),
        n_trades: session.trades.len(),
        n_quotes: session.quotes.len(),
        resyncs: session.resyncs,
        t0_ms: session.trades.first().map(|t| t.time_ms).unwrap_or(0),
        t1_ms: session.trades.last().map(|t| t.time_ms).unwrap_or(0),
        saved_at: format!("{:?}", SystemTime::now()),
    };
    std::fs::write(
        format!("{out_dir}/meta.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(meta)
}

/// Record `minutes` minutes of market data into `out_dir`.
/// Writes trades.parquet, quotes.parquet, meta.json, and a journal/
/// directory holding the raw event journal in segment files.
/// `out_dir` must be fresh: a missing or empty directory is fine,
/// an occupied directory is refused before anything in it is
/// touched, so a second recording into the same directory can
/// never overwrite or append to the first session.
pub async fn record_session(
    symbol: &str,
    minutes: f64,
    out_dir: &str,
) -> Result<SessionMeta, Box<dyn Error>> {
    // Refuse an occupied output directory before modifying
    // anything, including before connection setup. This check
    // creates nothing.
    storage::check_fresh_output_dir(std::path::Path::new(out_dir))?;
    // Validate the connection policy before the retry loop: a bad proxy
    // URL will never succeed, so retrying it until the deadline would
    // just burn the whole session. Fail fast with an actionable error.
    let proxy = crate::net::ProxyConfig::from_env().map_err(|e| Box::new(e) as Box<dyn Error>)?;
    eprintln!("record: connecting via {}", proxy.describe());
    let sym = symbol.to_lowercase();
    let url = format!("{WS_HOST}/stream?streams={sym}@aggTrade/{sym}@depth@100ms");
    let deadline = Instant::now() + Duration::from_secs_f64(minutes * 60.0);
    let mut session = Session::new();
    let mut backoff = Duration::from_secs(1);

    // The journal lives next to the session files and is flushed in
    // batches while recording runs, so a crash keeps every completed
    // batch. A journal write failure mid-recording is reported and
    // the batch stays queued for the next pump; a failure to
    // finalize the journal at the end fails the recording instead
    // of publishing it as complete.
    storage::create_fresh_output_dir(std::path::Path::new(out_dir))?;
    let mut journal_sink =
        storage::JournalFileSink::create(std::path::Path::new(&format!("{out_dir}/journal")))?;
    let session_id = format!(
        "{}-{}",
        sym,
        SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    session.begin_journal(&session_id, symbol);

    'outer: while Instant::now() < deadline {
        let ws = async {
            let stream = crate::net::tls_stream("data-stream.binance.vision").await?;
            let (ws, _) = tokio_tungstenite::client_async(&url, stream)
                .await
                .map_err(|e| Box::new(e) as Box<dyn Error>)?;
            Ok::<_, Box<dyn Error>>(ws)
        }
        .await;
        let ws = match ws {
            Ok(x) => x,
            Err(_) => {
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_secs(30));
                continue;
            }
        };
        backoff = Duration::from_secs(1);
        let (mut write, mut read) = ws.split();
        // a fresh connection always resyncs the book
        session.reset_sync();

        loop {
            if Instant::now() >= deadline {
                break 'outer;
            }
            session.poll_sync();
            let msg = tokio::time::timeout(Duration::from_secs(60), read.next()).await;
            let msg = match msg {
                Ok(Some(Ok(m))) => m,
                _ => break, // timeout, error, or closed: reconnect
            };
            match msg {
                Message::Text(txt) => {
                    let v: serde_json::Value = match serde_json::from_str(&txt) {
                        Ok(v) => v,
                        Err(_) => continue,
                    };
                    let data = &v["data"];
                    match data["e"].as_str() {
                        Some("aggTrade") => session.on_trade(data),
                        Some("depthUpdate") => session.on_depth(data, symbol),
                        _ => {}
                    }
                }
                Message::Ping(p) => {
                    let _ = write.send(Message::Pong(p)).await;
                }
                Message::Close(_) => break,
                _ => {}
            }
            if let Err(e) = session.pump_journal(&mut journal_sink) {
                eprintln!("record: journal write failed: {e}");
            }
        }
        if let Err(e) = session.pump_journal(&mut journal_sink) {
            eprintln!("record: journal write failed: {e}");
        }
    }

    publish_recorded_session(&mut session, &mut journal_sink, symbol, out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A depthUpdate-shaped event, as received on the websocket stream.
    fn depth_event(
        u_first: i64,
        u_last: i64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> serde_json::Value {
        let pairs = |lv: &[(f64, f64)]| {
            lv.iter()
                .map(|(p, q)| vec![p.to_string(), q.to_string()])
                .collect::<Vec<_>>()
        };
        serde_json::json!({
            "e": "depthUpdate",
            "E": 1_700_000_000_000i64,
            "U": u_first,
            "u": u_last,
            "b": pairs(bids),
            "a": pairs(asks),
        })
    }

    fn snapshot(last_update_id: i64) -> Snapshot {
        Snapshot {
            last_update_id,
            bids: vec![
                ("100.0".to_string(), "5.0".to_string()),
                ("99.9".to_string(), "3.0".to_string()),
            ],
            asks: vec![
                ("100.1".to_string(), "4.0".to_string()),
                ("100.2".to_string(), "2.0".to_string()),
            ],
        }
    }

    /// Buffer an event without triggering a snapshot fetch (the unit
    /// tests drive merges explicitly).
    fn buffer(s: &mut Session, e: &serde_json::Value) {
        let ev = DepthEvent::from_json(e).expect("test event is valid");
        s.sync.on_depth(ev);
    }

    #[test]
    fn merge_applies_buffered_diffs_after_snapshot() {
        let mut s = Session::new();
        buffer(&mut s, &depth_event(101, 102, &[(100.0, 6.0)], &[]));
        buffer(
            &mut s,
            &depth_event(103, 103, &[(99.9, 0.0)], &[(100.2, 9.0)]),
        );
        assert!(s.merge_snapshot(&snapshot(100)));
        assert_eq!(s.buffered_len(), 0);
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        // 99.9 removed, only 100.0 remains on the bid side
        assert_eq!(s.book().bid_levels(), vec![(100.0, 6.0)]);
        assert_eq!(s.book().ask_levels(), vec![(100.1, 4.0), (100.2, 9.0)]);
        assert_eq!(s.book().last_id, 103);
        // each applied event recorded a quote
        assert_eq!(s.quotes.len(), 2);
    }

    #[test]
    fn merge_skips_buffered_events_older_than_snapshot() {
        let mut s = Session::new();
        // fully stale: u <= snapshot id
        buffer(&mut s, &depth_event(95, 98, &[(100.0, 99.0)], &[]));
        // overlapping the snapshot edge
        buffer(&mut s, &depth_event(99, 101, &[(100.0, 7.0)], &[]));
        assert!(s.merge_snapshot(&snapshot(100)));
        assert_eq!(s.book().best_bid(), Some((100.0, 7.0)));
        assert_eq!(s.book().last_id, 101);
    }

    #[test]
    fn merge_refetches_when_snapshot_predates_buffer() {
        let mut s = Session::new();
        buffer(&mut s, &depth_event(201, 202, &[(100.0, 6.0)], &[]));
        // snapshot is older than the first buffered event: cannot merge
        assert!(!s.merge_snapshot(&snapshot(100)));
        // book untouched, buffer retained for the next attempt
        assert_eq!(s.book().last_id, -1);
        assert_eq!(s.buffered_len(), 1);
    }

    #[test]
    fn merge_refetches_on_gap_inside_buffer() {
        let mut s = Session::new();
        buffer(&mut s, &depth_event(101, 102, &[(100.0, 6.0)], &[]));
        // update 103 never arrived
        buffer(&mut s, &depth_event(104, 104, &[(100.0, 8.0)], &[]));
        assert!(!s.merge_snapshot(&snapshot(100)));
        // transactional: the first event was NOT half-applied and no
        // quote was emitted for the failed attempt
        assert_eq!(s.book().last_id, -1);
        assert!(s.book().is_empty());
        assert!(s.quotes.is_empty());
        assert_eq!(s.buffered_len(), 2);
    }

    #[test]
    fn merge_with_empty_buffer_syncs_to_snapshot() {
        let mut s = Session::new();
        assert!(s.merge_snapshot(&snapshot(100)));
        assert_eq!(s.book().best_bid(), Some((100.0, 5.0)));
        assert_eq!(s.book().last_id, 100);
        assert!(s.quotes.is_empty());
    }

    #[test]
    fn on_depth_gap_keeps_triggering_event_for_resync() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut s = Session::new();
            buffer(&mut s, &depth_event(101, 101, &[], &[]));
            assert!(s.merge_snapshot(&snapshot(100)));

            // a gap: the triggering event must be retained as the new
            // buffer head (kick_sync spawns a fetch; it cannot complete
            // without network and is dropped with the session)
            let gap = depth_event(110, 111, &[(100.0, 6.0)], &[]);
            s.on_depth(&gap, "BTCUSDT");
            assert!(!s.is_synced());
            assert_eq!(s.buffered_len(), 1);

            // a snapshot that cannot continue the stream forces another
            // refetch: first live event has U=110, so lastUpdateId must
            // be >= 109
            let mut too_old = snapshot(100);
            too_old.last_update_id = 108;
            assert!(!s.merge_snapshot(&too_old));
            // lastUpdateId = 109 satisfies U <= lastUpdateId + 1: merges
            // cleanly
            let mut snap2 = snapshot(100);
            snap2.last_update_id = 109;
            assert!(s.merge_snapshot(&snap2));
            assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
            assert_eq!(s.book().last_id, 111);
        });
    }

    #[test]
    fn merge_accepts_snapshot_covering_part_of_buffer() {
        // The snapshot may be newer than some buffered events; those are
        // simply skipped as stale and the stream continues.
        let mut s = Session::new();
        buffer(&mut s, &depth_event(101, 102, &[(100.0, 6.0)], &[]));
        buffer(&mut s, &depth_event(103, 104, &[(100.0, 8.0)], &[]));
        let mut snap = snapshot(100);
        snap.last_update_id = 103;
        assert!(s.merge_snapshot(&snap));
        assert_eq!(s.book().best_bid(), Some((100.0, 8.0)));
        assert_eq!(s.book().last_id, 104);
    }

    #[test]
    fn on_depth_stale_event_leaves_book_alone() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let mut s = Session::new();
            buffer(&mut s, &depth_event(101, 101, &[], &[]));
            assert!(s.merge_snapshot(&snapshot(100)));
            let before = s.book().bid_levels();
            let n_quotes = s.quotes.len();
            s.on_depth(&depth_event(90, 95, &[(100.0, 1.0)], &[]), "BTCUSDT");
            assert!(s.is_synced());
            assert_eq!(s.book().bid_levels(), before);
            assert_eq!(s.quotes.len(), n_quotes); // stale event records nothing
        });
    }

    #[test]
    fn strict_parsing_rejects_malformed_values() {
        assert!(parse_pair(&("abc".to_string(), "1.0".to_string())).is_err());
        assert!(parse_pair(&("100.0".to_string(), "-1.0".to_string())).is_err());
        assert!(parse_pair(&("0".to_string(), "1.0".to_string())).is_err());
        assert_eq!(
            parse_pair(&("100.0".to_string(), "0".to_string())),
            Ok((100.0, 0.0))
        );
        let bad = serde_json::json!([["100.0", "1.0"], ["oops", "2.0"]]);
        assert!(parse_levels(&bad).is_err());
        let not_pairs = serde_json::json!([["100.0"]]);
        assert!(parse_levels(&not_pairs).is_err());
    }

    #[test]
    fn stage3_toxicflow_4_trade_parsing_never_substitutes_zero() {
        // A valid trade parses exactly.
        let good =
            serde_json::json!({"T": 1_700_000_000_000i64, "p": "100.5", "q": "0.25", "m": true});
        let t = Session::parse_trade(&good).expect("valid trade");
        assert_eq!(t.price, 100.5);
        assert_eq!(t.qty, 0.25);
        assert!(t.is_buyer_maker);
        // Unparsable, non-finite, non-positive prices and quantities
        // are errors, never a zero-price or zero-quantity trade.
        for (p, q) in [
            ("abc", "0.5"),
            ("NaN", "0.5"),
            ("inf", "0.5"),
            ("-100.0", "0.5"),
            ("0", "0.5"),
            ("100.0", "abc"),
            ("100.0", "NaN"),
            ("100.0", "-0.5"),
            ("100.0", "0"),
        ] {
            let data = serde_json::json!({"T": 1_700_000_000_000i64, "p": p, "q": q, "m": false});
            assert!(
                Session::parse_trade(&data).is_err(),
                "trade p={p} q={q} must be rejected"
            );
        }
        // Missing or non-string fields are errors too.
        let missing_p = serde_json::json!({"T": 1_700_000_000_000i64, "q": "0.5"});
        assert!(Session::parse_trade(&missing_p).is_err());
        let numeric_p = serde_json::json!({"T": 1_700_000_000_000i64, "p": 100.0, "q": "0.5"});
        assert!(Session::parse_trade(&numeric_p).is_err());
        // And a rejected trade is dropped by on_trade, not stored.
        let mut s = Session::new();
        s.on_trade(
            &serde_json::json!({"T": 1_700_000_000_000i64, "p": "abc", "q": "0.5", "m": false}),
        );
        assert!(s.trades.is_empty());
        s.on_trade(&good);
        assert_eq!(s.trades.len(), 1);
    }

    #[test]
    fn stage3_toxicflow_3_journal_records_committed_events_only() {
        // A failed merge journals nothing but the session start.
        let mut failed = Session::new();
        failed.begin_journal("sess-failed", "BTCUSDT");
        buffer(&mut failed, &depth_event(201, 202, &[(100.0, 6.0)], &[]));
        assert!(!failed.merge_snapshot(&snapshot(100)));
        let core = std::mem::replace(&mut failed.journal, JournalCore::new("x", 8, 2));
        let batch = core.finish().expect("session start is journaled");
        let kinds: Vec<&str> = batch.entries.iter().map(|e| e.record.kind_str()).collect();
        assert_eq!(kinds, vec!["session_start"]);

        // A committed session journals start, snapshot, the bridging
        // depth update the merge applied, the next live depth update,
        // and the trade, in order; a zero-quantity trade is not
        // recorded anywhere.
        let mut s = Session::new();
        s.begin_journal("sess-ok", "BTCUSDT");
        buffer(&mut s, &depth_event(101, 101, &[], &[]));
        assert!(s.merge_snapshot(&snapshot(100)));
        s.on_depth(&depth_event(102, 102, &[(100.0, 7.0)], &[]), "BTCUSDT");
        s.on_trade(
            &serde_json::json!({"T": 1_700_000_000_000i64, "p": "100.0", "q": "0.5", "m": false}),
        );
        s.on_trade(
            &serde_json::json!({"T": 1_700_000_000_001i64, "p": "100.0", "q": "0", "m": false}),
        );
        let core = std::mem::replace(&mut s.journal, JournalCore::new("x", 8, 2));
        let batch = core.finish().expect("journal has records");
        let kinds: Vec<&str> = batch.entries.iter().map(|e| e.record.kind_str()).collect();
        assert_eq!(
            kinds,
            vec!["session_start", "snapshot", "depth", "depth", "trade"]
        );
        let seqs: Vec<u64> = batch.entries.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![0, 1, 2, 3, 4]);
        // The first depth record is the bridging update the merge
        // applied (101), not the first live update after it (102).
        let depth_ids: Vec<(i64, i64)> = batch
            .entries
            .iter()
            .filter_map(|e| match &e.record {
                JournalRecord::Depth {
                    u_first, u_last, ..
                } => Some((*u_first, *u_last)),
                _ => None,
            })
            .collect();
        assert_eq!(depth_ids, vec![(101, 101), (102, 102)]);
    }

    /// Serializes tests that mutate the proxy env vars (process-global).
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    // The lock must be held across the await below: the proxy env vars are
    // process-global, so another test mutating them mid-session would make
    // this test flaky. The awaited call is a local session attempt, not a
    // shared resource, so holding the guard is intentional here.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn record_session_fails_fast_on_bad_proxy_config() {
        // An invalid proxy URL is a configuration error, not a transient
        // network failure: record_session must return it immediately
        // instead of retrying until the session deadline.
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_lower = std::env::var("https_proxy").ok();
        let prev_upper = std::env::var("HTTPS_PROXY").ok();
        std::env::set_var("https_proxy", "socks5://proxy:8080");
        std::env::remove_var("HTTPS_PROXY");
        let t0 = std::time::Instant::now();
        // 3-second deadline: without fail-fast this would take ~3s of
        // backoff retries; with fail-fast it returns in milliseconds.
        let fresh = std::env::temp_dir()
            .join(format!("toxicflow_bad_proxy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh);
        let err = record_session("BTCUSDT", 0.05, fresh.to_str().unwrap())
            .await
            .expect_err("bad proxy config must fail");
        let elapsed = t0.elapsed();
        match prev_lower {
            Some(v) => std::env::set_var("https_proxy", v),
            None => std::env::remove_var("https_proxy"),
        }
        match prev_upper {
            Some(v) => std::env::set_var("HTTPS_PROXY", v),
            None => std::env::remove_var("HTTPS_PROXY"),
        }
        let msg = err.to_string();
        assert!(
            msg.starts_with("invalid proxy configuration: "),
            "actionable error, got: {msg}"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "failed fast in {elapsed:?}, not after the deadline"
        );
    }
    /// Sink that refuses its first batch, then accepts everything
    /// and keeps every batch it accepted.
    struct FailOnceSink {
        fail_next: bool,
        written: Vec<JournalBatch>,
    }

    impl JournalSink for FailOnceSink {
        fn write_batch(&mut self, batch: &JournalBatch) -> Result<(), StorageError> {
            if self.fail_next {
                self.fail_next = false;
                return Err(StorageError::Io("synthetic sink failure".to_string()));
            }
            self.written.push(batch.clone());
            Ok(())
        }
    }

    #[test]
    fn audit_segment_increments_on_resync_merge() {
        let mut s = Session::new();
        buffer(&mut s, &depth_event(101, 101, &[(100.0, 6.0)], &[]));
        assert!(s.merge_snapshot(&snapshot(100)));
        assert_eq!(s.segment(), 0);
        assert_eq!(s.quotes.len(), 1);
        assert_eq!(s.quotes[0].segment, 0);
        // A fresh connection resyncs onto a new book: the quotes the
        // recovery merge emits open segment 1.
        s.reset_sync();
        buffer(&mut s, &depth_event(201, 201, &[(100.0, 7.0)], &[]));
        let mut snap2 = snapshot(100);
        snap2.last_update_id = 200;
        assert!(s.merge_snapshot(&snap2));
        assert_eq!(s.segment(), 1);
        assert_eq!(s.quotes.len(), 2);
        assert_eq!(s.quotes[1].segment, 1);
        // A failed merge emits nothing and does not advance the
        // segment.
        s.reset_sync();
        buffer(&mut s, &depth_event(401, 401, &[(100.0, 8.0)], &[]));
        assert!(!s.merge_snapshot(&snapshot(100)));
        assert_eq!(s.segment(), 1);
        assert_eq!(s.quotes.len(), 2);
    }

    #[test]
    fn audit_p1_3_finish_failure_publishes_nothing_and_retry_preserves_records() {
        let dir = std::env::temp_dir().join(format!(
            "toxicflow_finish_retry_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.to_str().unwrap().to_string();

        let mut s = Session::new();
        s.begin_journal("sess-retry", "BTCUSDT");
        buffer(&mut s, &depth_event(101, 101, &[(100.0, 6.0)], &[]));
        assert!(s.merge_snapshot(&snapshot(100)));

        // The sink refuses the final partial batch once: publishing
        // fails and no session files or complete metadata appear.
        let mut sink = FailOnceSink {
            fail_next: true,
            written: Vec::new(),
        };
        let err = publish_recorded_session(&mut s, &mut sink, "BTCUSDT", &out)
            .expect_err("journal finalization failure must fail the recording");
        assert!(err.to_string().contains("synthetic sink failure"), "got {err}");
        assert!(sink.written.is_empty());
        assert!(!dir.join("meta.json").exists(), "no complete metadata");
        assert!(!dir.join("trades.parquet").exists());
        assert!(!dir.join("quotes.parquet").exists());

        // Retrying with the now-working sink preserves every record
        // exactly once, in order, session_end included once.
        let meta = publish_recorded_session(&mut s, &mut sink, "BTCUSDT", &out).unwrap();
        assert_eq!(meta.n_quotes, 1);
        assert!(dir.join("meta.json").exists());
        let entries: Vec<_> = sink
            .written
            .iter()
            .flat_map(|b| b.entries.iter())
            .collect();
        let kinds: Vec<&str> = entries.iter().map(|e| e.record.kind_str()).collect();
        assert_eq!(
            kinds,
            vec!["session_start", "snapshot", "depth", "session_end"]
        );
        let seqs: Vec<u64> = entries.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![0, 1, 2, 3]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn audit_p1_4_second_record_into_occupied_dir_fails_untouched() {
        let dir = std::env::temp_dir().join(format!(
            "toxicflow_occupied_record_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("journal")).unwrap();
        std::fs::write(dir.join("meta.json"), b"first session meta").unwrap();
        std::fs::write(
            dir.join("journal").join("seg-000000.parquet"),
            b"first session journal",
        )
        .unwrap();
        let err = record_session("BTCUSDT", 0.01, dir.to_str().unwrap())
            .await
            .expect_err("occupied output directory must be refused");
        assert!(err.to_string().contains("not empty"), "got {err}");
        assert_eq!(
            std::fs::read(dir.join("meta.json")).unwrap(),
            b"first session meta"
        );
        assert_eq!(
            std::fs::read(dir.join("journal").join("seg-000000.parquet")).unwrap(),
            b"first session journal"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

}
