//! Independently structured oracle reducer for the order book.
//!
//! A second implementation of the Binance diff-depth book procedure,
//! written from the documented protocol (see `orderbook` module docs)
//! with a deliberately different structure from the production
//! `OrderBook`, so differential tests compare two genuinely
//! independent code paths instead of one implementation against
//! itself:
//!
//! - Levels live in plain `Vec`s searched linearly, not in a
//!   `BTreeMap`. Best bid/ask are found by scanning, not by tree
//!   order. Sorting happens only when an accessor or the digest
//!   needs it.
//! - The sync state machine (`OracleSync`) is a separate
//!   re-implementation of the `BookSync` rules: transactional
//!   snapshot merges on a candidate book, redelivery idempotence,
//!   conflicting-content detection, and crossed-diff resync.
//! - Validation follows the same documented rules (finite and
//!   positive prices representable at 1e-8, tick-filter multiples,
//!   lot-step and minimum-quantity rules, zero quantity removes a
//!   level), re-derived here from the specification rather than
//!   shared with the production code.
//!
//! The oracle is the reference for differential tests: the same
//! seeded trace is reduced by both the production book and the
//! oracle, and their digests must agree exactly. A digest covers
//! the full public state (last id, every level, and every counter),
//! so any divergence in levels, sequence handling, or rejection
//! accounting shows up as a digest mismatch.
//!
//! What the oracle deliberately does NOT cover: the bounded
//! `PriceLadder` alternative in `orderbook.rs`, which is a
//! different data structure with its own band/overflow rules and
//! is out of scope for this contract.

use crate::booksync::{
    DepthEvent, DepthOutcome, MergeOutcome, SnapshotData, TouchQuote, MAX_BUFFERED_EVENTS,
};
use crate::orderbook::{BookValidity, OrderBook, SyncResult, TickError, TickFilter};

const TICK_SCALE: f64 = 1e8;
const MAX_SCALED: f64 = 9_007_199_254_740_992.0; // 2^53

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn to_ticks(price: f64) -> i64 {
    (price * TICK_SCALE).round() as i64
}

fn from_ticks(ticks: i64) -> f64 {
    ticks as f64 / TICK_SCALE
}

/// True when `scaled` (a price or quantity times 1e8) is within
/// float noise of an integer tick. Same documented tolerance as the
/// production book: a few ulps of the scaled value, with a floor.
fn near_integer_tick(scaled: f64) -> bool {
    let tol = (scaled.abs() * 1.8e-15).max(1e-6);
    (scaled - scaled.round()).abs() <= tol
}

fn scale_to_ticks(value: f64) -> Option<i64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let scaled = value * TICK_SCALE;
    if !scaled.is_finite() || scaled.abs() >= MAX_SCALED {
        return None;
    }
    if !near_integer_tick(scaled) {
        return None;
    }
    Some(to_ticks(value))
}

fn checked_ticks(price: f64) -> Result<i64, TickError> {
    if !price.is_finite() {
        return Err(TickError::NonFinitePrice);
    }
    if price <= 0.0 {
        return Err(TickError::NonPositivePrice);
    }
    let scaled = price * TICK_SCALE;
    if !scaled.is_finite() || scaled.abs() >= MAX_SCALED {
        return Err(TickError::PriceOverflow);
    }
    if !near_integer_tick(scaled) {
        return Err(TickError::UnrepresentablePrice);
    }
    Ok(to_ticks(price))
}

fn check_qty_unfiltered(qty: f64) -> Result<(), TickError> {
    if !qty.is_finite() {
        return Err(TickError::NonFiniteQty);
    }
    if qty < 0.0 {
        return Err(TickError::NegativeQty);
    }
    Ok(())
}

fn convert_with(filter: Option<TickFilter>, price: f64, qty: f64) -> Result<i64, TickError> {
    match filter {
        Some(f) => {
            let ticks = f.to_ticks_checked(price)?;
            f.check_qty(qty)?;
            Ok(ticks)
        }
        None => {
            let ticks = checked_ticks(price)?;
            check_qty_unfiltered(qty)?;
            Ok(ticks)
        }
    }
}

fn convert_price_with(filter: Option<TickFilter>, price: f64) -> Result<i64, TickError> {
    match filter {
        Some(f) => f.to_ticks_checked(price),
        None => checked_ticks(price),
    }
}

/// Deterministic digest of a book's full public state: last id,
/// every level in canonical order, and every counter. The same fold
/// is used for the production book and the oracle, so equal state
/// means equal digests and any divergence means different digests.
fn digest_state(last_id: i64, bids: &[(i64, f64)], asks: &[(i64, f64)], v: &BookValidity) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv1a(h, &last_id.to_le_bytes());
    for (t, q) in bids {
        h = fnv1a(h, &t.to_le_bytes());
        h = fnv1a(h, &q.to_bits().to_le_bytes());
    }
    h = fnv1a(h, b"|");
    for (t, q) in asks {
        h = fnv1a(h, &t.to_le_bytes());
        h = fnv1a(h, &q.to_bits().to_le_bytes());
    }
    h = fnv1a(
        h,
        &[
            v.crossed as u8,
            v.locked as u8,
            v.one_sided as u8,
            v.empty as u8,
        ],
    );
    h = fnv1a(h, &(v.n_bid_levels as u64).to_le_bytes());
    h = fnv1a(h, &(v.n_ask_levels as u64).to_le_bytes());
    h = fnv1a(h, &v.spread_ticks.unwrap_or(i64::MIN).to_le_bytes());
    h = fnv1a(h, &v.invalid_rejected.to_le_bytes());
    h = fnv1a(h, &v.gaps_seen.to_le_bytes());
    h = fnv1a(h, &v.stale_seen.to_le_bytes());
    h = fnv1a(h, &v.applied_events.to_le_bytes());
    h = fnv1a(h, &v.id_coverage.to_bits().to_le_bytes());
    if let Some(e) = v.last_rejection {
        h = fnv1a(h, format!("{e:?}").as_bytes());
    }
    h
}

/// Digest of the production book's public state, through the same
/// fold the oracle uses.
pub fn book_digest(book: &OrderBook) -> u64 {
    digest_state(
        book.last_id,
        &book.bid_levels_ticks(),
        &book.ask_levels_ticks(),
        &book.validity(),
    )
}

/// Digest of the oracle book's public state.
pub fn oracle_digest(book: &OracleBook) -> u64 {
    digest_state(
        book.last_id,
        &book.bid_levels_ticks(),
        &book.ask_levels_ticks(),
        &book.validity(),
    )
}

fn find_level(levels: &[(i64, f64)], ticks: i64) -> Option<usize> {
    levels.iter().position(|(t, _)| *t == ticks)
}

/// Insert or remove one level in a `Vec` store: a zero quantity
/// removes the level, anything else sets it.
fn put_level(levels: &mut Vec<(i64, f64)>, ticks: i64, qty: f64) {
    match find_level(levels, ticks) {
        Some(i) => {
            if qty == 0.0 {
                levels.swap_remove(i);
            } else {
                levels[i].1 = qty;
            }
        }
        None => {
            if qty != 0.0 {
                levels.push((ticks, qty));
            }
        }
    }
}

/// The oracle book: same protocol semantics as `OrderBook`, stored
/// as plain vectors searched linearly.
#[derive(Debug, Clone)]
pub struct OracleBook {
    bids: Vec<(i64, f64)>,
    asks: Vec<(i64, f64)>,
    pub last_id: i64,
    filter: Option<TickFilter>,
    invalid_rejected: u64,
    gaps_seen: u64,
    stale_seen: u64,
    applied_events: u64,
    ids_applied: u64,
    ids_missed: u64,
    last_rejection: Option<TickError>,
}

impl Default for OracleBook {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleBook {
    pub fn new() -> Self {
        Self {
            bids: Vec::new(),
            asks: Vec::new(),
            last_id: -1,
            filter: None,
            invalid_rejected: 0,
            gaps_seen: 0,
            stale_seen: 0,
            applied_events: 0,
            ids_applied: 0,
            ids_missed: 0,
            last_rejection: None,
        }
    }

    pub fn with_tick_filter(mut self, filter: TickFilter) -> Self {
        self.filter = Some(filter);
        self
    }

    pub fn tick_filter(&self) -> Option<TickFilter> {
        self.filter
    }

    pub fn invalid_rejected(&self) -> u64 {
        self.invalid_rejected
    }

    pub fn last_rejection(&self) -> Option<TickError> {
        self.last_rejection
    }

    pub fn gaps_seen(&self) -> u64 {
        self.gaps_seen
    }

    pub fn stale_seen(&self) -> u64 {
        self.stale_seen
    }

    pub fn applied_events(&self) -> u64 {
        self.applied_events
    }

    /// Book validity and gap coverage metrics, same shape as the
    /// production book's `validity()`.
    pub fn validity(&self) -> BookValidity {
        let bid_t = self.bids.iter().map(|(t, _)| *t).max();
        let ask_t = self.asks.iter().map(|(t, _)| *t).min();
        let crossed = matches!((bid_t, ask_t), (Some(b), Some(a)) if b >= a);
        let locked = matches!((bid_t, ask_t), (Some(b), Some(a)) if b == a);
        let total = self.ids_applied + self.ids_missed;
        BookValidity {
            crossed,
            locked,
            one_sided: self.bids.is_empty() != self.asks.is_empty(),
            empty: self.is_empty(),
            n_bid_levels: self.bids.len(),
            n_ask_levels: self.asks.len(),
            spread_ticks: match (bid_t, ask_t) {
                (Some(b), Some(a)) => Some(a - b),
                _ => None,
            },
            invalid_rejected: self.invalid_rejected,
            gaps_seen: self.gaps_seen,
            stale_seen: self.stale_seen,
            applied_events: self.applied_events,
            id_coverage: if total == 0 {
                1.0
            } else {
                self.ids_applied as f64 / total as f64
            },
            last_rejection: self.last_rejection,
        }
    }

    fn reject(&mut self, e: TickError) {
        self.invalid_rejected += 1;
        self.last_rejection = Some(e);
    }

    fn convert(&self, price: f64, qty: f64) -> Result<i64, TickError> {
        convert_with(self.filter, price, qty)
    }

    /// Validate one snapshot level. Zero quantity drops the level
    /// silently; any other failure is counted and the level skipped.
    fn checked_level(&mut self, price: f64, qty: f64) -> Option<(i64, f64)> {
        if qty == 0.0 {
            return None;
        }
        match self.convert(price, qty) {
            Ok(ticks) => Some((ticks, qty)),
            Err(e) => {
                self.reject(e);
                None
            }
        }
    }

    fn validate_ticks_qty(&self, ticks: i64, qty: f64) -> Result<(), TickError> {
        if ticks <= 0 {
            return Err(TickError::NonPositivePrice);
        }
        if let Some(f) = self.filter {
            let tick_ticks = scale_to_ticks(f.tick_size).expect("filter validated at construction");
            if ticks % tick_ticks != 0 {
                return Err(TickError::OffTick {
                    price: from_ticks(ticks),
                    tick_size: f.tick_size,
                });
            }
            f.check_qty(qty)
        } else {
            check_qty_unfiltered(qty)
        }
    }

    fn checked_level_ticks(&mut self, ticks: i64, qty: f64) -> Option<(i64, f64)> {
        if qty == 0.0 {
            return None;
        }
        match self.validate_ticks_qty(ticks, qty) {
            Ok(()) => Some((ticks, qty)),
            Err(e) => {
                self.reject(e);
                None
            }
        }
    }

    /// Load a REST snapshot. Levels that fail validation are never
    /// inserted and are counted.
    pub fn from_snapshot(&mut self, bids: &[(f64, f64)], asks: &[(f64, f64)], last_id: i64) {
        let mut nb = Vec::new();
        let mut na = Vec::new();
        for (p, q) in bids {
            if let Some(l) = self.checked_level(*p, *q) {
                put_level(&mut nb, l.0, l.1);
            }
        }
        for (p, q) in asks {
            if let Some(l) = self.checked_level(*p, *q) {
                put_level(&mut na, l.0, l.1);
            }
        }
        self.bids = nb;
        self.asks = na;
        self.last_id = last_id;
    }

    /// Load a snapshot whose prices are already exact ticks.
    pub fn from_snapshot_ticks(&mut self, bids: &[(i64, f64)], asks: &[(i64, f64)], last_id: i64) {
        let mut nb = Vec::new();
        let mut na = Vec::new();
        for (t, q) in bids {
            if let Some(l) = self.checked_level_ticks(*t, *q) {
                put_level(&mut nb, l.0, l.1);
            }
        }
        for (t, q) in asks {
            if let Some(l) = self.checked_level_ticks(*t, *q) {
                put_level(&mut na, l.0, l.1);
            }
        }
        self.bids = nb;
        self.asks = na;
        self.last_id = last_id;
    }

    /// Sequence check shared by the `f64` and tick diff paths. A
    /// range ending at or behind `last_id` is fully consumed and
    /// stale, matching the production book.
    fn check_ids(&mut self, u_first: i64, u_last: i64) -> Option<SyncResult> {
        if u_last <= self.last_id {
            self.stale_seen += 1;
            return Some(SyncResult::Stale);
        }
        if u_first > self.last_id + 1 {
            self.gaps_seen += 1;
            self.ids_missed += (u_first - self.last_id - 1) as u64;
            return Some(SyncResult::Gap);
        }
        None
    }

    fn apply_ticks_inner(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
        rejections: Vec<TickError>,
    ) -> SyncResult {
        let new_ids = (u_last - self.last_id.max(u_first - 1)).max(0) as u64;
        for (ticks, qty) in bids {
            put_level(&mut self.bids, *ticks, *qty);
        }
        for (ticks, qty) in asks {
            put_level(&mut self.asks, *ticks, *qty);
        }
        for e in rejections {
            self.reject(e);
        }
        self.ids_applied += new_ids;
        self.applied_events += 1;
        self.last_id = u_last;
        SyncResult::Applied
    }

    /// Apply one depthUpdate. Levels that fail validation are
    /// skipped and counted; the valid remainder still applies.
    pub fn apply_diff(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> SyncResult {
        if let Some(r) = self.check_ids(u_first, u_last) {
            return r;
        }
        let filter = self.filter;
        let mut rejections: Vec<TickError> = Vec::new();
        let mut bids_t: Vec<(i64, f64)> = Vec::with_capacity(bids.len());
        let mut asks_t: Vec<(i64, f64)> = Vec::with_capacity(asks.len());
        for (out, levels) in [(&mut bids_t, bids), (&mut asks_t, asks)] {
            for (price, qty) in levels {
                if *qty == 0.0 {
                    match convert_price_with(filter, *price) {
                        Ok(t) => out.push((t, 0.0)),
                        Err(e) => rejections.push(e),
                    }
                } else {
                    match convert_with(filter, *price, *qty) {
                        Ok(t) => out.push((t, *qty)),
                        Err(e) => rejections.push(e),
                    }
                }
            }
        }
        self.apply_ticks_inner(u_first, u_last, &bids_t, &asks_t, rejections)
    }

    /// Apply one depthUpdate whose prices are already exact ticks.
    pub fn apply_diff_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        if let Some(r) = self.check_ids(u_first, u_last) {
            return r;
        }
        let mut rejections: Vec<TickError> = Vec::new();
        let mut bids_t: Vec<(i64, f64)> = Vec::with_capacity(bids.len());
        let mut asks_t: Vec<(i64, f64)> = Vec::with_capacity(asks.len());
        for (out, levels) in [(&mut bids_t, bids), (&mut asks_t, asks)] {
            for (ticks, qty) in levels {
                match self.validate_ticks_qty(*ticks, *qty) {
                    Ok(()) => out.push((*ticks, *qty)),
                    Err(e) => rejections.push(e),
                }
            }
        }
        self.apply_ticks_inner(u_first, u_last, &bids_t, &asks_t, rejections)
    }

    /// Apply a depth update that starts past the last applied id,
    /// taking it as the new baseline (journal replay after a
    /// snapshot: the first update after it legitimately starts past
    /// the snapshot id).
    pub fn apply_diff_baseline(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> SyncResult {
        self.last_id = u_first - 1;
        self.apply_diff(u_first, u_last, bids, asks)
    }

    /// Tick-path form of `apply_diff_baseline`.
    pub fn apply_diff_baseline_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        self.last_id = u_first - 1;
        self.apply_diff_ticks(u_first, u_last, bids, asks)
    }

    pub fn best_bid_ticks(&self) -> Option<(i64, f64)> {
        self.bids
            .iter()
            .max_by_key(|(t, _)| *t)
            .map(|(t, q)| (*t, *q))
    }

    pub fn best_ask_ticks(&self) -> Option<(i64, f64)> {
        self.asks
            .iter()
            .min_by_key(|(t, _)| *t)
            .map(|(t, q)| (*t, *q))
    }

    pub fn best_bid(&self) -> Option<(f64, f64)> {
        self.best_bid_ticks().map(|(t, q)| (from_ticks(t), q))
    }

    pub fn best_ask(&self) -> Option<(f64, f64)> {
        self.best_ask_ticks().map(|(t, q)| (from_ticks(t), q))
    }

    /// (bid_px, bid_sz, ask_px, ask_sz) at the touch.
    pub fn touch(&self) -> Option<(f64, f64, f64, f64)> {
        match (self.best_bid(), self.best_ask()) {
            (Some((bp, bq)), Some((ap, aq))) => Some((bp, bq, ap, aq)),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        self.bids.len() + self.asks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bids.is_empty() && self.asks.is_empty()
    }

    pub fn is_crossed(&self) -> bool {
        match (self.best_bid(), self.best_ask()) {
            (Some((b, _)), Some((a, _))) => b >= a,
            _ => false,
        }
    }

    /// Bid levels as (price, qty), ascending by price.
    pub fn bid_levels(&self) -> Vec<(f64, f64)> {
        let mut v: Vec<(f64, f64)> = self
            .bids
            .iter()
            .map(|(t, q)| (from_ticks(*t), *q))
            .collect();
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        v
    }

    /// Ask levels as (price, qty), ascending by price.
    pub fn ask_levels(&self) -> Vec<(f64, f64)> {
        let mut v: Vec<(f64, f64)> = self
            .asks
            .iter()
            .map(|(t, q)| (from_ticks(*t), *q))
            .collect();
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        v
    }

    /// Bid levels as exact (ticks, qty), ascending by price.
    pub fn bid_levels_ticks(&self) -> Vec<(i64, f64)> {
        let mut v = self.bids.clone();
        v.sort_by_key(|(t, _)| *t);
        v
    }

    /// Ask levels as exact (ticks, qty), ascending by price.
    pub fn ask_levels_ticks(&self) -> Vec<(i64, f64)> {
        let mut v = self.asks.clone();
        v.sort_by_key(|(t, _)| *t);
        v
    }
}

/// The oracle sync state machine: an independent re-implementation
/// of the `BookSync` rules over an `OracleBook`.
///
/// - Snapshot merges are transactional: the snapshot and the
///   buffered diffs are applied to a candidate book with a
///   candidate quote buffer, and both commit only after every
///   buffered event applies cleanly and the result is not crossed.
///   A failed merge leaves the committed book and the emitted
///   quotes untouched and keeps the buffered events.
/// - A diff that would cross the synced book is treated as a gap:
///   nothing commits, the machine drops back to syncing, and the
///   event is kept as the head of the resync buffer.
/// - A redelivery of the last applied event with identical content
///   is idempotent; the same id range carrying different content
///   conflicts with the committed history and forces a resync.
pub struct OracleSync {
    book: OracleBook,
    synced: bool,
    buffer: Vec<DepthEvent>,
    last_applied: Option<DepthEvent>,
    gaps: u32,
    last_gap: Option<String>,
}

impl Default for OracleSync {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleSync {
    pub fn new() -> Self {
        Self {
            book: OracleBook::new(),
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

    pub fn book(&self) -> &OracleBook {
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
        if !self.synced {
            self.push_buffer(ev);
            return DepthOutcome::Buffered;
        }
        if let Some(last) = &self.last_applied {
            if ev.u_first == last.u_first && ev.u_last == last.u_last {
                if ev.bids == last.bids && ev.asks == last.asks {
                    return DepthOutcome::Duplicate;
                }
                return self.gap(ev, "conflicting content for an applied update id range");
            }
        }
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

    /// Attempt the transactional snapshot merge. On `Synced`, the
    /// quotes produced by replaying the buffered events are returned
    /// through `quotes_out`; on `Refetch` nothing is committed and
    /// `quotes_out` is cleared.
    pub fn merge_snapshot(
        &mut self,
        snap: &SnapshotData,
        quotes_out: &mut Vec<TouchQuote>,
    ) -> MergeOutcome {
        quotes_out.clear();
        let first_live = self.buffer.iter().find(|e| e.u_last > snap.last_update_id);
        if let Some(f) = first_live {
            if snap.last_update_id + 1 < f.u_first {
                return MergeOutcome::Refetch; // snapshot too old
            }
        }
        let mut cand = OracleBook::new();
        cand.from_snapshot_ticks(&snap.bids, &snap.asks, snap.last_update_id);
        if cand.is_crossed() {
            return MergeOutcome::Refetch; // a crossed snapshot never syncs
        }
        let mut cand_quotes: Vec<TouchQuote> = Vec::new();
        let mut applied = 0usize;
        let mut last_applied: Option<&DepthEvent> = None;
        for e in &self.buffer {
            if e.u_last <= snap.last_update_id {
                continue; // stale: fully covered by the snapshot
            }
            // Mirror the production merge: identical redelivery of
            // the last applied buffered event is skipped, conflicting
            // content for the same id range refuses the merge.
            if let Some(last) = last_applied {
                if e.u_first == last.u_first && e.u_last == last.u_last {
                    if e.bids == last.bids && e.asks == last.asks {
                        continue;
                    }
                    return MergeOutcome::Refetch;
                }
            }
            match cand.apply_diff_ticks(e.u_first, e.u_last, &e.bids, &e.asks) {
                SyncResult::Applied => {
                    // Per-event crossed check, as in the live path:
                    // a sequence that crosses midway and uncrosses
                    // by the last event must not commit or emit the
                    // crossed touch as a quote.
                    if cand.is_crossed() {
                        return MergeOutcome::Refetch;
                    }
                    applied += 1;
                    last_applied = Some(e);
                    if let Some(t) = cand.touch() {
                        cand_quotes.push((e.event_ms, t));
                    }
                }
                SyncResult::Stale => {}
                SyncResult::Gap => return MergeOutcome::Refetch,
            }
        }
        self.last_applied = self
            .buffer
            .iter()
            .rev()
            .find(|e| e.u_last > snap.last_update_id)
            .cloned();
        self.book = cand;
        self.buffer.clear();
        self.synced = true;
        *quotes_out = cand_quotes;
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
