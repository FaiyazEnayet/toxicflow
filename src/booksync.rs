//! Shared book-synchronization state machine for the live paths.
//!
//! Both the recorder (`recorder::Session`) and the terminal dashboard
//! (`toxicflow live`) must keep a local book in sync with the exchange
//! diff-depth stream, and both used to carry private copies of the
//! procedure with the same failure shape: state changed before
//! validation finished, and malformed input was silently read as zero.
//!
//! This module is the single implementation:
//!
//! - Wire values enter as typed [`DepthEvent`] / [`SnapshotData`] values, validated at parse time (finite prices > 0, quantities >= 0, update ids in range). Prices are exact integer ticks parsed from the wire strings with integer arithmetic only, never through `f64`, so a price exact in decimal lands on its true tick and a price with a ninth decimal place is rejected whole. Invalid input is rejected with a diagnostic; it is never applied as zeros, and no part of a rejected event or snapshot commits.
//! - Snapshot merges are transactional. The snapshot and the buffered diffs are applied to a candidate book with a candidate quote buffer; both commit only after every buffered event applies cleanly and no intermediate state is crossed, the same per-event rule the live path applies. A failed merge leaves the committed book and the emitted quotes untouched and keeps the buffered events for the next attempt.
//! - A diff that would cross the synced book is treated as a gap: nothing commits, the machine drops back to syncing, and the event is kept as the head of the resync buffer.
//! - The buffer is bounded, and every gap or overflow is recorded as an explicit diagnostic instead of failing silently.

use crate::orderbook::{
    decimal_qty_to_scaled, decimal_to_ticks, OrderBook, SyncResult, TickFilter,
};

/// Maximum depth events held while a snapshot merge is outstanding.
/// At the 100 ms stream cadence this covers several minutes of
/// buffering; beyond it the oldest events are dropped (they are stale
/// relative to any snapshot fetched afterwards anyway) and the drop is
/// recorded as a diagnostic.
pub const MAX_BUFFERED_EVENTS: usize = 4096;

/// A validated depthUpdate event. Levels are (price ticks,
/// quantity): the price is the exact 1e-8 integer tick value parsed
/// from the wire string, so the book applies the price the exchange
/// sent, not the nearest `f64` to it. Convert ticks back to a
/// decimal price with `TickFilter::from_ticks` where a float price
/// is needed for display or journaling.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthEvent {
    pub event_ms: i64,
    pub u_first: i64,
    pub u_last: i64,
    pub bids: Vec<(i64, f64)>,
    pub asks: Vec<(i64, f64)>,
}

/// A validated REST depth snapshot. Levels are (price ticks,
/// quantity), exactly as in [`DepthEvent`].
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotData {
    pub last_update_id: i64,
    pub bids: Vec<(i64, f64)>,
    pub asks: Vec<(i64, f64)>,
}

/// Parse one price/quantity string pair under the wire rules,
/// exactly: the price must be a plain decimal string converting to
/// positive integer ticks, the quantity a plain decimal string with
/// at most eight fractional digits, non-negative (zero removes a
/// level, so it is legitimate). Returns the price as an `f64`
/// derived from the exact ticks and the quantity as an `f64`
/// magnitude, for callers that need float levels. Validation is the
/// exact integer parser either way, so this entry point cannot be
/// used to smuggle a ninth decimal place or an off-by-one-tick
/// price past the wire rules; prefer `parse_level_pair_ticks` where
/// the ticks themselves are what will be applied.
pub fn parse_level_pair(price: &str, qty: &str) -> Result<(f64, f64), String> {
    let (ticks, q) = parse_level_pair_ticks(price, qty, None)?;
    Ok((ticks as f64 / 1e8, q))
}

/// Parse one price/quantity string pair exactly: the price string
/// converts to ticks with integer arithmetic only (see
/// `orderbook::decimal_to_ticks`), so a price exact in decimal lands
/// on its true tick instead of one tick off through `f64`; with a
/// filter the price must also be an exact multiple of the tick size.
/// The quantity must be finite and non-negative; under a filter it
/// is additionally validated exactly (at most eight fractional
/// digits, an exact multiple of the lot step, at least the minimum).
/// Returns (price ticks, quantity as an `f64` magnitude). Any
/// failure is an error, never a zero.
pub fn parse_level_pair_ticks(
    price: &str,
    qty: &str,
    filter: Option<&TickFilter>,
) -> Result<(i64, f64), String> {
    let ticks = match filter {
        Some(f) => f.to_ticks_decimal(price).map_err(|e| e.to_string())?,
        None => decimal_to_ticks(price).map_err(|e| e.to_string())?,
    };
    if let Some(f) = filter {
        let scaled = decimal_qty_to_scaled(qty).map_err(|e| e.to_string())?;
        if scaled < 0 {
            return Err(format!("quantity {qty:?} is not finite and non-negative"));
        }
        f.check_qty_decimal(qty).map_err(|e| e.to_string())?;
        return Ok((ticks, scaled as f64 / 1e8));
    }
    // Without a lot filter the quantity is a magnitude, not an
    // identity: parse it as f64 (finite, non-negative) while the
    // price above stays exact in ticks.
    let q: f64 = qty
        .parse()
        .map_err(|_| format!("quantity {qty:?} is not a number"))?;
    if !q.is_finite() || q < 0.0 {
        return Err(format!("quantity {qty:?} is not finite and non-negative"));
    }
    Ok((ticks, q))
}

/// Parse the `b`/`a` level arrays of a depth message exactly, as
/// (price ticks, quantity) pairs. Every entry must be a [price,
/// quantity] pair of strings; anything else is an error, not a zero.
pub fn parse_levels_json_ticks(
    v: &serde_json::Value,
    filter: Option<&TickFilter>,
) -> Result<Vec<(i64, f64)>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "levels are not an array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let p = x[0]
            .as_str()
            .ok_or_else(|| "level price is not a string".to_string())?;
        let q = x[1]
            .as_str()
            .ok_or_else(|| "level quantity is not a string".to_string())?;
        out.push(parse_level_pair_ticks(p, q, filter)?);
    }
    Ok(out)
}

/// Parse the `b`/`a` level arrays of a depth message into float
/// levels, validating every entry with the exact integer parser
/// (see `parse_level_pair`). Every entry must be a [price, quantity]
/// pair of strings; anything else is an error, not a zero. The wire
/// path itself uses `parse_levels_json_ticks` and keeps the ticks.
pub fn parse_levels_json(v: &serde_json::Value) -> Result<Vec<(f64, f64)>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "levels are not an array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let p = x[0]
            .as_str()
            .ok_or_else(|| "level price is not a string".to_string())?;
        let q = x[1]
            .as_str()
            .ok_or_else(|| "level quantity is not a string".to_string())?;
        out.push(parse_level_pair(p, q)?);
    }
    Ok(out)
}

fn checked_id(v: &serde_json::Value, field: &str) -> Result<i64, String> {
    let id = v[field]
        .as_i64()
        .ok_or_else(|| format!("missing or non-integer {field}"))?;
    if id < 0 {
        return Err(format!("{field} = {id} is negative"));
    }
    Ok(id)
}

impl DepthEvent {
    /// Validate a raw depthUpdate payload into a typed event.
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let u_first = checked_id(v, "U")?;
        let u_last = checked_id(v, "u")?;
        if u_first < 1 || u_last < u_first {
            return Err(format!(
                "update id range [{u_first}, {u_last}] is out of order"
            ));
        }
        // The event time is required, like the update ids: a missing
        // or non-integer `E` must not default to the epoch, which
        // would stamp the quote it produces at time zero and break
        // the recorded session's monotonic timestamps.
        let event_ms = checked_id(v, "E")?;
        // Whole-event exact validation before the event exists as a
        // value: every level on both sides converts through the
        // integer decimal parser, so one bad level rejects the
        // entire event and nothing from it can commit or advance
        // the committed update id.
        Ok(Self {
            event_ms,
            u_first,
            u_last,
            bids: parse_levels_json_ticks(&v["b"], None)?,
            asks: parse_levels_json_ticks(&v["a"], None)?,
        })
    }
}

impl SnapshotData {
    /// Validate raw snapshot levels (string pairs, as the REST API
    /// returns them) into a typed snapshot.
    pub fn from_pairs(
        last_update_id: i64,
        bids: &[(String, String)],
        asks: &[(String, String)],
    ) -> Result<Self, String> {
        if last_update_id < 0 {
            return Err(format!("lastUpdateId {last_update_id} is negative"));
        }
        let conv = |lv: &[(String, String)]| -> Result<Vec<(i64, f64)>, String> {
            lv.iter()
                .map(|(p, q)| parse_level_pair_ticks(p, q, None))
                .collect()
        };
        Ok(Self {
            last_update_id,
            bids: conv(bids)?,
            asks: conv(asks)?,
        })
    }

    /// Validate a raw REST depth response body into a typed snapshot.
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let last_update_id = checked_id(v, "lastUpdateId")?;
        Ok(Self {
            last_update_id,
            bids: parse_levels_json_ticks(&v["bids"], None)?,
            asks: parse_levels_json_ticks(&v["asks"], None)?,
        })
    }
}

/// True when every level could apply whole: positive price ticks
/// and a finite, non-negative quantity. Events and snapshots parsed
/// from the wire always satisfy this; the check exists for values
/// constructed by hand, so the state machine can refuse a partly
/// invalid event or snapshot before any of it commits instead of
/// applying the valid remainder and advancing the update id past
/// the invalid part.
fn levels_valid(levels: &[(i64, f64)]) -> bool {
    levels
        .iter()
        .all(|(ticks, qty)| *ticks > 0 && qty.is_finite() && *qty >= 0.0)
}

fn event_valid(ev: &DepthEvent) -> bool {
    levels_valid(&ev.bids) && levels_valid(&ev.asks)
}

fn snapshot_valid(snap: &SnapshotData) -> bool {
    levels_valid(&snap.bids) && levels_valid(&snap.asks)
}

/// One committed quote observation: (event time, (bid px, bid sz,
/// ask px, ask sz)).
pub type TouchQuote = (i64, (f64, f64, f64, f64));

/// What one depth event did to the state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DepthOutcome {
    /// Applied to the synced book.
    Applied,
    /// Exact redelivery of the most recently applied event: the
    /// book already reflects it, so nothing changed. Callers must
    /// not journal or quote it again; reporting it as `Applied`
    /// made every redelivery append a duplicate journal depth
    /// record and a duplicate recorded quote at the same timestamp,
    /// while journal replay classified the duplicate as stale and
    /// emitted no second quote, so the live session and its journal
    /// disagreed.
    Duplicate,
    /// Older than the book; ignored.
    Stale,
    /// Held in the buffer while (re)syncing.
    Buffered,
    /// The event does not continue the committed book (sequence gap,
    /// an already-consumed id range carrying different content, a
    /// diff that would cross the book, or an invalid level).
    /// Nothing was committed; the machine is syncing again with this
    /// event as the buffer head, and `reason` says which case fired.
    /// The invalid-level case is the exception: that event is
    /// dropped instead of buffered, since no snapshot can make an
    /// invalid level applicable, and the resync snapshot covers its
    /// update ids.
    GapResync { reason: String },
}

/// What a snapshot merge attempt did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeOutcome {
    /// Candidate book and quotes committed; `applied` counts the
    /// buffered events replayed on top of the snapshot.
    Synced { applied: usize },
    /// Nothing committed: the snapshot cannot continue the buffered
    /// stream, or the merged result would be crossed. The caller
    /// should fetch a fresher snapshot; the buffer is retained.
    Refetch,
}

/// The shared sync state machine: one committed book, one bounded
/// buffer of events awaiting a snapshot, and gap diagnostics.
pub struct BookSync {
    book: OrderBook,
    synced: bool,
    buffer: Vec<DepthEvent>,
    /// Content of the most recently applied event, used to tell an
    /// idempotent redelivery apart from a conflicting reuse of an
    /// already-consumed id range.
    last_applied: Option<DepthEvent>,
    gaps: u32,
    last_gap: Option<String>,
}

impl Default for BookSync {
    fn default() -> Self {
        Self::new()
    }
}

impl BookSync {
    pub fn new() -> Self {
        Self {
            book: OrderBook::new(),
            synced: false,
            buffer: Vec::new(),
            last_applied: None,
            gaps: 0,
            last_gap: None,
        }
    }

    pub fn is_synced(&self) -> bool {
        self.synced
    }

    pub fn book(&self) -> &OrderBook {
        &self.book
    }

    pub fn buffered_len(&self) -> usize {
        self.buffer.len()
    }

    /// (number of gap/resync events, most recent diagnostic).
    pub fn gap_diagnostics(&self) -> (u32, Option<&str>) {
        (self.gaps, self.last_gap.as_deref())
    }

    /// Feed one validated depth event.
    pub fn on_depth(&mut self, ev: DepthEvent) -> DepthOutcome {
        if !event_valid(&ev) {
            // A partly invalid event never commits in part and never
            // advances the committed update id. It also cannot be
            // buffered for a later merge, since no snapshot makes an
            // invalid level valid, so it is dropped and the machine
            // resyncs from a fresh snapshot, which covers the ids
            // this event would have carried. Buffered events from
            // before are kept: they are still valid merge input.
            self.gaps += 1;
            self.last_gap = Some(format!(
                "invalid level in depth event (event U={}, u={}, book last_id={})",
                ev.u_first, ev.u_last, self.book.last_id
            ));
            if self.synced {
                self.synced = false;
                self.buffer.clear();
            }
            return DepthOutcome::GapResync {
                reason: "invalid level in depth event".to_string(),
            };
        }
        if !self.synced {
            self.push_buffer(ev);
            return DepthOutcome::Buffered;
        }
        // A redelivery of the last applied event is idempotent; the
        // same id range carrying different content conflicts with the
        // committed history and can only be resolved by a resync.
        if let Some(last) = &self.last_applied {
            if ev.u_first == last.u_first && ev.u_last == last.u_last {
                if ev.bids == last.bids && ev.asks == last.asks {
                    return DepthOutcome::Duplicate;
                }
                return self.gap(ev, "conflicting content for an applied update id range");
            }
        }
        // Apply to a candidate first: a diff that crosses the book
        // must not commit.
        let mut cand = self.book.clone();
        match cand.apply_diff_ticks(ev.u_first, ev.u_last, &ev.bids, &ev.asks) {
            SyncResult::Applied => {
                if cand.is_crossed() {
                    return self.gap(ev, "diff would cross the book");
                }
                self.book = cand;
                self.last_applied = Some(ev);
                DepthOutcome::Applied
            }
            SyncResult::Stale => DepthOutcome::Stale,
            SyncResult::Gap => {
                self.gap(ev, "sequence gap between the book and the event update ids")
            }
        }
    }

    /// Attempt the transactional snapshot merge. On `Synced`, returns
    /// the quotes produced by replaying the buffered events (one per
    /// event whose post-state has a touch) alongside via `quotes_out`;
    /// on `Refetch` nothing is committed and `quotes_out` is cleared.
    pub fn merge_snapshot(
        &mut self,
        snap: &SnapshotData,
        quotes_out: &mut Vec<TouchQuote>,
    ) -> MergeOutcome {
        let mut applied_events = Vec::new();
        self.merge_snapshot_applied(snap, quotes_out, &mut applied_events)
    }

    /// The snapshot merge, additionally reporting the buffered events
    /// it applied, in buffer order, via `applied_out`. These are the
    /// bridging updates between the snapshot and the live stream: a
    /// caller that journals the session must journal them right after
    /// the snapshot record, or the journal's first depth update starts
    /// past the snapshot and the book cannot be reconstructed from
    /// the journal alone. The first applied event straddles the
    /// snapshot (`u_first <= last_update_id + 1 <= u_last`); buffered
    /// events the snapshot already covers, and events the candidate
    /// book classifies as stale, are not reported because they were
    /// not applied. On `Refetch` nothing is committed and both output
    /// buffers are cleared.
    pub fn merge_snapshot_applied(
        &mut self,
        snap: &SnapshotData,
        quotes_out: &mut Vec<TouchQuote>,
        applied_out: &mut Vec<DepthEvent>,
    ) -> MergeOutcome {
        quotes_out.clear();
        applied_out.clear();
        // A partly invalid snapshot or buffered event never commits
        // in part. Wire-parsed values always pass; this refuses
        // hand-built ones before a candidate book exists.
        if !snapshot_valid(snap) || !self.buffer.iter().all(event_valid) {
            return MergeOutcome::Refetch;
        }
        // The first buffered event not fully covered by the snapshot
        // must continue it: U <= lastUpdateId + 1.
        let first_live = self.buffer.iter().find(|e| e.u_last > snap.last_update_id);
        if let Some(f) = first_live {
            if snap.last_update_id + 1 < f.u_first {
                return MergeOutcome::Refetch; // snapshot too old
            }
        }
        let mut cand = OrderBook::new();
        cand.from_snapshot_ticks(&snap.bids, &snap.asks, snap.last_update_id);
        if cand.is_crossed() {
            return MergeOutcome::Refetch; // a crossed snapshot never syncs
        }
        let mut cand_quotes: Vec<TouchQuote> = Vec::new();
        let mut cand_applied: Vec<DepthEvent> = Vec::new();
        for e in &self.buffer {
            if e.u_last <= snap.last_update_id {
                continue; // stale: fully covered by the snapshot
            }
            // A redelivery of the most recently applied buffered
            // event gets the same decision as on the synced path:
            // identical content is an idempotent duplicate (skipped,
            // no second quote, not counted as applied), while the
            // same id range carrying different content conflicts
            // with the history being committed and refuses the whole
            // merge. Without this the candidate book classified the
            // conflicting copy as stale and the merge silently
            // committed the first copy, a decision the synced path
            // would never make. Returning here commits nothing: the
            // candidate book, quotes, and applied list are dropped
            // and the buffer is retained for a fresher snapshot.
            if let Some(last) = cand_applied.last() {
                if e.u_first == last.u_first && e.u_last == last.u_last {
                    if e.bids == last.bids && e.asks == last.asks {
                        continue;
                    }
                    return MergeOutcome::Refetch;
                }
            }
            match cand.apply_diff_ticks(e.u_first, e.u_last, &e.bids, &e.asks) {
                SyncResult::Applied => {
                    // The live path refuses a diff that crosses the
                    // book; the merge applies the same rule per
                    // buffered event. Checking only the final state
                    // would commit a sequence that crossed midway
                    // and uncrossed by the last event, emitting the
                    // crossed touch as a recorded quote, and the
                    // session reader rejects crossed quotes, so one
                    // such quote would make the whole session
                    // unreadable. A fresher snapshot that covers the
                    // crossing sequence merges cleanly instead.
                    if cand.is_crossed() {
                        return MergeOutcome::Refetch;
                    }
                    cand_applied.push(e.clone());
                    if let Some(t) = cand.touch() {
                        cand_quotes.push((e.event_ms, t));
                    }
                }
                SyncResult::Stale => {}
                SyncResult::Gap => return MergeOutcome::Refetch,
            }
        }
        // Commit: book, quotes, applied events, and sync state change
        // together.
        let applied = cand_applied.len();
        self.last_applied = cand_applied.last().cloned();
        self.book = cand;
        self.buffer.clear();
        self.synced = true;
        *quotes_out = cand_quotes;
        *applied_out = cand_applied;
        MergeOutcome::Synced { applied }
    }

    fn gap(&mut self, ev: DepthEvent, reason: &str) -> DepthOutcome {
        self.gaps += 1;
        self.last_gap = Some(format!(
            "{reason} (event U={}, u={}, book last_id={})",
            ev.u_first, ev.u_last, self.book.last_id
        ));
        self.synced = false;
        self.buffer.clear();
        self.buffer.push(ev);
        DepthOutcome::GapResync {
            reason: reason.to_string(),
        }
    }

    fn push_buffer(&mut self, ev: DepthEvent) {
        if self.buffer.len() >= MAX_BUFFERED_EVENTS {
            // Bounded buffer: drop the oldest events, which any
            // snapshot fetched now would supersede anyway, and say so.
            let drop = self.buffer.len() + 1 - MAX_BUFFERED_EVENTS;
            self.buffer.drain(..drop);
            self.gaps += 1;
            self.last_gap = Some(format!(
                "event buffer overflow: dropped {drop} oldest buffered events"
            ));
        }
        self.buffer.push(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap() -> SnapshotData {
        SnapshotData::from_pairs(
            100,
            &[
                ("100.0".to_string(), "5.0".to_string()),
                ("99.9".to_string(), "3.0".to_string()),
            ],
            &[
                ("100.1".to_string(), "4.0".to_string()),
                ("100.2".to_string(), "2.0".to_string()),
            ],
        )
        .unwrap()
    }

    fn ev(u_first: i64, u_last: i64, bids: &[(f64, f64)], asks: &[(f64, f64)]) -> DepthEvent {
        // Test fixtures name prices as decimals; the event carries
        // exact ticks, so convert at the 1e-8 scale. Fixture prices
        // are small and exact at that scale.
        let ticks = |levels: &[(f64, f64)]| -> Vec<(i64, f64)> {
            levels
                .iter()
                .map(|(p, q)| ((p * 1e8).round() as i64, *q))
                .collect()
        };
        DepthEvent {
            event_ms: 1_700_000_000_000 + u_first,
            u_first,
            u_last,
            bids: ticks(bids),
            asks: ticks(asks),
        }
    }

    /// Audit fixture snapshot: last id 100, bid 100 x 5, ask 102 x 5.
    fn audit_snap() -> SnapshotData {
        SnapshotData::from_pairs(
            100,
            &[("100".to_string(), "5".to_string())],
            &[("102".to_string(), "5".to_string())],
        )
        .unwrap()
    }

    #[test]
    fn merge_commits_quotes_with_the_book() {
        let mut s = BookSync::new();
        s.on_depth(ev(101, 102, &[(100.0, 6.0)], &[]));
        s.on_depth(ev(103, 103, &[(99.9, 0.0)], &[(100.2, 9.0)]));
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&snap(), &mut q),
            MergeOutcome::Synced { applied: 2 }
        );
        assert_eq!(q.len(), 2);
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert!(s.is_synced());
    }

    #[test]
    fn merge_reports_the_applied_bridging_events() {
        let mut s = BookSync::new();
        // Fully covered by the snapshot: skipped, not applied.
        s.on_depth(ev(95, 98, &[(100.0, 99.0)], &[]));
        // Straddles the snapshot edge: the first applied event.
        s.on_depth(ev(99, 101, &[(100.0, 7.0)], &[]));
        s.on_depth(ev(102, 103, &[(99.9, 0.0)], &[]));
        let mut q = Vec::new();
        let mut applied = Vec::new();
        assert_eq!(
            s.merge_snapshot_applied(&snap(), &mut q, &mut applied),
            MergeOutcome::Synced { applied: 2 }
        );
        let ids: Vec<(i64, i64)> = applied.iter().map(|e| (e.u_first, e.u_last)).collect();
        assert_eq!(ids, vec![(99, 101), (102, 103)]);
        // The first applied event straddles last_update_id = 100.
        assert!(applied[0].u_first <= 101 && 101 <= applied[0].u_last);
    }

    #[test]
    fn failed_merge_reports_no_applied_events() {
        let mut s = BookSync::new();
        s.on_depth(ev(101, 102, &[(100.0, 6.0)], &[]));
        s.on_depth(ev(104, 104, &[(100.0, 8.0)], &[]));
        let mut q = Vec::new();
        let mut applied = vec![ev(1, 1, &[], &[])];
        assert_eq!(
            s.merge_snapshot_applied(&snap(), &mut q, &mut applied),
            MergeOutcome::Refetch
        );
        assert!(applied.is_empty());
        assert!(q.is_empty());
    }

    #[test]
    fn failed_merge_commits_nothing() {
        let mut s = BookSync::new();
        s.on_depth(ev(101, 102, &[(100.0, 6.0)], &[]));
        // update 103 never arrived; 104 cannot apply
        s.on_depth(ev(104, 104, &[(100.0, 8.0)], &[]));
        let mut q = Vec::new();
        assert_eq!(s.merge_snapshot(&snap(), &mut q), MergeOutcome::Refetch);
        assert!(q.is_empty());
        assert!(s.book().is_empty());
        assert_eq!(s.book().last_id, -1);
        assert_eq!(s.buffered_len(), 2);
        assert!(!s.is_synced());
    }

    #[test]
    fn audit_buffered_conflicting_duplicate_refuses_merge() {
        // Buffer holds [101, 101] bid 100 x 6 and then the same id
        // range carrying bid 100 x 42, against a snapshot at id 100
        // (bid 100 x 5, ask 102 x 5). The merge must not silently
        // commit the first copy: nothing commits, the buffer is
        // retained, and no quote or applied event is reported.
        let mut s = BookSync::new();
        assert_eq!(
            s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[])),
            DepthOutcome::Buffered
        );
        assert_eq!(
            s.on_depth(ev(101, 101, &[(100.0, 42.0)], &[])),
            DepthOutcome::Buffered
        );
        let mut q = Vec::new();
        let mut applied = Vec::new();
        assert_eq!(
            s.merge_snapshot_applied(&audit_snap(), &mut q, &mut applied),
            MergeOutcome::Refetch
        );
        assert!(q.is_empty());
        assert!(applied.is_empty());
        assert!(!s.is_synced());
        assert!(s.book().is_empty());
        assert_eq!(s.book().last_id, -1);
        assert_eq!(s.buffered_len(), 2);
    }

    #[test]
    fn audit_buffered_identical_duplicate_merges_once() {
        // The identical redelivery is fine: it merges exactly once,
        // with one quote and one applied event.
        let mut s = BookSync::new();
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        let mut q = Vec::new();
        let mut applied = Vec::new();
        assert_eq!(
            s.merge_snapshot_applied(&audit_snap(), &mut q, &mut applied),
            MergeOutcome::Synced { applied: 1 }
        );
        assert_eq!(q.len(), 1);
        assert_eq!(applied.len(), 1);
        assert!(s.is_synced());
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert_eq!(s.book().best_ask(), Some((102.0, 5.0)));
        assert_eq!(s.book().last_id, 101);
    }

    #[test]
    fn audit_duplicate_decision_same_before_and_after_sync() {
        // Conflicting duplicate after sync: gap and resync, with
        // the committed book and update id untouched, matching the
        // buffered refusal above.
        let mut s = BookSync::new();
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&audit_snap(), &mut q),
            MergeOutcome::Synced { applied: 1 }
        );
        match s.on_depth(ev(101, 101, &[(100.0, 42.0)], &[])) {
            DepthOutcome::GapResync { .. } => {}
            other => panic!("conflicting duplicate must resync, got {other:?}"),
        }
        assert!(!s.is_synced());
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert_eq!(s.book().last_id, 101);

        // Identical duplicate after sync: idempotent, matching the
        // buffered merge-once decision above.
        let mut s = BookSync::new();
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&audit_snap(), &mut q),
            MergeOutcome::Synced { applied: 1 }
        );
        assert_eq!(
            s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[])),
            DepthOutcome::Duplicate
        );
        assert!(s.is_synced());
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert_eq!(s.book().last_id, 101);
    }

    #[test]
    fn audit_wire_price_parses_to_exact_ticks() {
        // "87654321.98765432" is 8765432198765432 ticks exactly; the
        // old f64 route landed one tick low. The whole event,
        // snapshot included, must carry and commit the exact tick.
        let payload = serde_json::json!({
            "E": 1_700_000_000_000i64,
            "U": 101,
            "u": 101,
            "b": [["87654321.98765432", "1.5"]],
            "a": []
        });
        let event = DepthEvent::from_json(&payload).expect("exact price is valid");
        assert_eq!(event.bids, vec![(8_765_432_198_765_432i64, 1.5)]);

        let mut s = BookSync::new();
        assert_eq!(s.on_depth(event), DepthOutcome::Buffered);
        let snap = SnapshotData::from_json(&serde_json::json!({
            "lastUpdateId": 100,
            "bids": [["87654321.98765431", "5"]],
            "asks": [["87654322", "5"]]
        }))
        .expect("exact snapshot is valid");
        assert_eq!(snap.bids[0].0, 8_765_432_198_765_431i64);
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&snap, &mut q),
            MergeOutcome::Synced { applied: 1 }
        );
        assert_eq!(
            s.book().best_bid_ticks(),
            Some((8_765_432_198_765_432i64, 1.5))
        );
        assert_eq!(s.book().last_id, 101);
    }

    #[test]
    fn audit_wire_ninth_decimal_rejects_whole_event() {
        // One level with a ninth decimal place rejects the entire
        // event at parse time, including its valid levels, so
        // nothing can commit and the committed update id cannot
        // advance past it.
        let mut s = BookSync::new();
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&audit_snap(), &mut q),
            MergeOutcome::Synced { applied: 1 }
        );
        let payload = serde_json::json!({
            "E": 1_700_000_000_001i64,
            "U": 102,
            "u": 102,
            "b": [["100", "7"], ["100.000000001", "1"]],
            "a": [["102", "9"]]
        });
        assert!(DepthEvent::from_json(&payload).is_err());
        // The rejected event never reached the machine: book, id,
        // and sync state are exactly as before.
        assert!(s.is_synced());
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert_eq!(s.book().best_ask(), Some((102.0, 5.0)));
        assert_eq!(s.book().last_id, 101);

        // The same price in a snapshot rejects the whole snapshot.
        assert!(SnapshotData::from_pairs(
            100,
            &[("100.000000001".to_string(), "5".to_string())],
            &[("102".to_string(), "5".to_string())],
        )
        .is_err());
        assert!(SnapshotData::from_json(&serde_json::json!({
            "lastUpdateId": 100,
            "bids": [["100.000000001", "5"]],
            "asks": [["102", "5"]]
        }))
        .is_err());
    }

    #[test]
    fn audit_partly_invalid_event_commits_nothing() {
        // A hand-built event with one valid and one invalid level:
        // the valid part must not apply and the update id must not
        // advance.
        let mut s = BookSync::new();
        s.on_depth(ev(101, 101, &[(100.0, 6.0)], &[]));
        let mut q = Vec::new();
        assert_eq!(
            s.merge_snapshot(&audit_snap(), &mut q),
            MergeOutcome::Synced { applied: 1 }
        );
        let bad = DepthEvent {
            event_ms: 1_700_000_000_001,
            u_first: 102,
            u_last: 102,
            bids: vec![(10_000_000_000, 7.0), (0, 1.0)],
            asks: vec![(10_200_000_000, 9.0)],
        };
        match s.on_depth(bad) {
            DepthOutcome::GapResync { .. } => {}
            other => panic!("invalid event must resync, got {other:?}"),
        }
        assert_eq!(s.book().best_bid(), Some((100.0, 6.0)));
        assert_eq!(s.book().best_ask(), Some((102.0, 5.0)));
        assert_eq!(s.book().last_id, 101);
        assert_eq!(s.buffered_len(), 0);
    }
}
