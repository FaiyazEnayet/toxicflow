//! Typed L1/L2 as-of event-sourced microstructure replay engine.
//!
//! The journal (`storage::JournalRecord`) is the raw event record of a
//! session. This module replays it as a typed engine instead of a
//! one-shot rebuild:
//!
//! - Every observation carries two times: the exchange-stamped event
//!   time ([`EventTime::exchange_ms`], the `E`/`T` field on the wire,
//!   absent for REST snapshots) and the receive time, which the journal
//!   preserves only as receipt order, so the receipt identity is the
//!   journal sequence ([`ReceiptId`]).
//! - Every observation carries its exchange sequence identity
//!   ([`SequenceId`]): a depth update covers `[u_first, u_last]`, a
//!   snapshot carries its `last_update_id`.
//! - The reducer has typed validity ([`Validity`]): it is `Valid` only
//!   while the book is synced and uncrossed. While it is invalid it
//!   emits no features at all, and every stretch of invalidity is
//!   recorded as a [`ResyncInterval`] from the observation that lost
//!   sync until the snapshot that restored it.
//! - Every derived feature carries its lineage ([`Lineage`]): the
//!   observation IDs the pre-event book state was built from. By
//!   construction every cited ID is strictly earlier than the
//!   feature's own as-of receipt ID; the triggering event is named by
//!   the feature's as-of ID itself, never repeated in the lineage.
//!   Features in one snapshot segment share a single append-only
//!   lineage log and each records only how much of it it cites, so
//!   lineage memory grows with the number of observations, not with
//!   its square: a session journal holds one depth record per 100 ms
//!   update, and copying the full source list into every feature
//!   made long replays quadratic in time and memory.
//! - L2 unavailability is logged explicitly, with the observation ID,
//!   in the outcome log: no depth level beyond the touch is ever
//!   trusted while the reducer is invalid.
//!
//! The reference reducer is [`crate::storage::reconstruct_session`]:
//! on any journal the reference accepts, this engine reproduces its
//! trades and quotes exactly. The difference is what happens on a
//! journal the reference rejects: instead of failing the whole
//! replay, the engine marks the stretch invalid, logs it, records
//! the resync interval, and continues from the next snapshot, so the
//! valid stretches still yield their features with full lineage.
//! The snapshot join is strict in both reducers, with no degraded
//! baseline mode: a first depth update that starts past the
//! snapshot is a sequence gap and invalidates the reducer until the
//! next snapshot. Crossed snapshots, crossed diffs, stale updates
//! (including an equal terminal update id), and timestamps going
//! backwards within the depth or trade stream invalidate it the
//! same way. An overflow record additionally marks the source
//! incomplete ([`ReplayOutcome::source_complete`] stays `false`
//! even after a later snapshot restores book validity), because the
//! dropped records are unrecoverable. Quotes and features carry the
//! acquisition segment: segment 0 from the first snapshot,
//! incremented at each later snapshot.

use std::fmt;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::metrics::{Quote, Trade};
use crate::orderbook::{OrderBook, SyncResult};
use crate::storage::JournalRecord;

/// Top-of-book depth levels the L2 imbalance feature covers.
pub const IMBALANCE_LEVELS: usize = 5;

/// Receipt identity of one journal observation: its sequence number.
/// Receipt order is sequence order; the journal keeps no wall-clock
/// receipt timestamp, so the sequence is the receive time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReceiptId(pub u64);

/// One observation time: the exchange-stamped event time when the
/// exchange stamped one, plus the receipt identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventTime {
    /// Exchange event time in milliseconds (`E` for depth, `T` for
    /// trades). `None` for snapshots, which are REST-fetched at
    /// receipt and carry no exchange event time.
    pub exchange_ms: Option<i64>,
    /// Receipt identity: the journal sequence number.
    pub receipt: ReceiptId,
}

impl EventTime {
    pub fn observed(exchange_ms: Option<i64>, receipt: ReceiptId) -> Self {
        Self {
            exchange_ms,
            receipt,
        }
    }
}

/// Exchange sequence identity of one observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceId {
    /// First update id covered (`U` for depth, `last_update_id` for a
    /// snapshot).
    pub first: i64,
    /// Last update id covered (`u` for depth, `last_update_id` for a
    /// snapshot).
    pub last: i64,
}

impl SequenceId {
    pub fn for_depth(u_first: i64, u_last: i64) -> Self {
        Self {
            first: u_first,
            last: u_last,
        }
    }

    pub fn for_snapshot(last_update_id: i64) -> Self {
        Self {
            first: last_update_id,
            last: last_update_id,
        }
    }
}

/// Why the reducer is not valid. Typed so callers match on the cause
/// instead of parsing a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidReason {
    /// No snapshot has been applied yet.
    AwaitingSnapshot,
    /// A depth update arrived before the first snapshot.
    DepthBeforeSnapshot,
    /// A depth update skips past the book.
    SequenceGap {
        expected_first: i64,
        found_first: i64,
    },
    /// A depth update is older than the book.
    StaleUpdate { u_last: i64, book_last_id: i64 },
    /// The book would be crossed.
    CrossedBook,
    /// Timestamps went backwards within the depth or trade stream.
    BackwardsTimestamp { previous_ms: i64, found_ms: i64 },
    /// The journal overflowed and records were dropped: the source
    /// is incomplete, independent of book sync.
    IncompleteSource { dropped: u64 },
}

impl InvalidReason {
    pub fn describe(&self) -> String {
        match self {
            InvalidReason::AwaitingSnapshot => "awaiting first snapshot".to_string(),
            InvalidReason::DepthBeforeSnapshot => "depth update before first snapshot".to_string(),
            InvalidReason::SequenceGap {
                expected_first,
                found_first,
            } => {
                format!("sequence gap: expected first update {expected_first}, found {found_first}")
            }
            InvalidReason::StaleUpdate {
                u_last,
                book_last_id,
            } => format!("stale update: u_last {u_last} is older than book last_id {book_last_id}"),
            InvalidReason::CrossedBook => "book is crossed".to_string(),
            InvalidReason::BackwardsTimestamp {
                previous_ms,
                found_ms,
            } => {
                format!("timestamp {found_ms} goes backwards from previous timestamp {previous_ms}")
            }
            InvalidReason::IncompleteSource { dropped } => {
                format!("journal overflow: {dropped} records dropped; source is incomplete")
            }
        }
    }
}

/// Typed validity of the reducer. Features are emitted only while
/// `Valid`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Validity {
    Valid,
    Invalid(InvalidReason),
}

/// Append-only source log shared by every feature of one snapshot
/// segment. The engine appends each applied depth sequence as it
/// emits; a feature cites a prefix of the log, so later appends
/// never change what an earlier feature cites. Each entry also
/// carries the rolling FNV-1a hash of the prefix ending at it, so
/// the replay digest can cover a feature's whole lineage in O(1)
/// instead of formatting the expanded list.
#[derive(Debug, Default)]
struct LineageLog {
    inner: RwLock<LineageLogInner>,
}

#[derive(Debug, Default)]
struct LineageLogInner {
    sources: Vec<u64>,
    prefix_hashes: Vec<u64>,
}

impl LineageLog {
    fn empty() -> Self {
        Self::default()
    }

    fn with_first(seq: u64) -> Self {
        let log = Self::empty();
        log.push(seq);
        log
    }

    fn from_sources(sources: Vec<u64>) -> Self {
        let log = Self::empty();
        for seq in sources {
            log.push(seq);
        }
        log
    }

    fn read(&self) -> RwLockReadGuard<'_, LineageLogInner> {
        match self.inner.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn write(&self) -> RwLockWriteGuard<'_, LineageLogInner> {
        match self.inner.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn push(&self, seq: u64) {
        let mut inner = self.write();
        let prev = inner.prefix_hashes.last().copied().unwrap_or(FNV_OFFSET);
        let hash = fnv1a(prev, &seq.to_le_bytes());
        inner.sources.push(seq);
        inner.prefix_hashes.push(hash);
    }

    fn len(&self) -> usize {
        self.read().sources.len()
    }
}

/// Lineage of one derived feature: the observation IDs the
/// pre-event book state was built from. Every ID here is strictly
/// earlier than the feature's own as-of receipt ID.
///
/// The IDs live in a log shared with the other features of the same
/// snapshot segment; this value records only the shared log and the
/// length of the prefix it cites. Cloning a lineage is therefore
/// O(1), and retaining one lineage per feature costs O(1) memory
/// per feature on top of the one shared log. Read the cited IDs
/// with [`Lineage::iter`] or [`Lineage::sources`]; the latter
/// allocates a copy, at the caller's request.
#[derive(Clone)]
pub struct Lineage {
    log: Arc<LineageLog>,
    len: usize,
}

impl Lineage {
    /// An empty lineage citing no observations.
    pub fn empty() -> Self {
        Self {
            log: Arc::new(LineageLog::empty()),
            len: 0,
        }
    }

    /// A lineage citing exactly `sources`, in order. This builds a
    /// private log; lineages produced by replay share one log per
    /// snapshot segment instead.
    pub fn from_sources(sources: Vec<u64>) -> Self {
        let len = sources.len();
        Self {
            log: Arc::new(LineageLog::from_sources(sources)),
            len,
        }
    }

    /// Cite the whole current contents of a shared segment log.
    fn snapshot(log: &Arc<LineageLog>) -> Self {
        Self {
            log: Arc::clone(log),
            len: log.len(),
        }
    }

    /// Number of observation IDs cited.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no observation IDs are cited.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The cited observation IDs, in order, as an owned copy.
    pub fn sources(&self) -> Vec<u64> {
        self.log.read().sources[..self.len].to_vec()
    }

    /// Iterate the cited observation IDs in order, without copying.
    pub fn iter(&self) -> LineageIter<'_> {
        LineageIter {
            guard: self.log.read(),
            pos: 0,
            end: self.len,
        }
    }

    /// The most recent cited observation ID, if any.
    pub fn last(&self) -> Option<u64> {
        if self.len == 0 {
            None
        } else {
            Some(self.log.read().sources[self.len - 1])
        }
    }

    /// True when `seq` is among the cited observation IDs.
    pub fn contains(&self, seq: u64) -> bool {
        self.log.read().sources[..self.len].contains(&seq)
    }

    /// Rolling hash of the cited prefix, for the replay digest.
    fn prefix_hash(&self) -> u64 {
        if self.len == 0 {
            FNV_OFFSET
        } else {
            self.log.read().prefix_hashes[self.len - 1]
        }
    }
}

impl Default for Lineage {
    fn default() -> Self {
        Self::empty()
    }
}

impl PartialEq for Lineage {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if Arc::ptr_eq(&self.log, &other.log) {
            return true;
        }
        self.log.read().sources[..self.len] == other.log.read().sources[..other.len]
    }
}

impl Eq for Lineage {}

impl fmt::Debug for Lineage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lineage")
            .field("sources", &self.sources())
            .finish()
    }
}

/// Iterator over a [`Lineage`]'s cited observation IDs, in order.
pub struct LineageIter<'a> {
    guard: RwLockReadGuard<'a, LineageLogInner>,
    pos: usize,
    end: usize,
}

impl Iterator for LineageIter<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        if self.pos >= self.end {
            return None;
        }
        let seq = self.guard.sources[self.pos];
        self.pos += 1;
        Some(seq)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.end - self.pos;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for LineageIter<'_> {}

/// One L1 touch feature at an as-of point: best bid/ask, mid, spread.
#[derive(Debug, Clone, PartialEq)]
pub struct TouchFeature {
    pub as_of: ReceiptId,
    /// Acquisition segment of the book this feature was built from.
    pub segment: u32,
    pub exchange_ms: i64,
    pub sequence: SequenceId,
    pub bid_px: f64,
    pub bid_sz: f64,
    pub ask_px: f64,
    pub ask_sz: f64,
    pub mid: f64,
    pub spread: f64,
    pub lineage: Lineage,
}

impl TouchFeature {
    pub fn event_time(&self) -> EventTime {
        EventTime::observed(Some(self.exchange_ms), self.as_of)
    }
}

/// One L2 top-of-book imbalance feature at an as-of point.
#[derive(Debug, Clone, PartialEq)]
pub struct ImbalanceFeature {
    pub as_of: ReceiptId,
    /// Acquisition segment of the book this feature was built from.
    pub segment: u32,
    pub exchange_ms: i64,
    pub sequence: SequenceId,
    pub levels: usize,
    pub imbalance: f64,
    pub lineage: Lineage,
}

impl ImbalanceFeature {
    pub fn event_time(&self) -> EventTime {
        EventTime::observed(Some(self.exchange_ms), self.as_of)
    }
}

/// One interval where the reducer was not valid: from the observation
/// that lost sync until the snapshot that restored it (`None` when
/// the journal ends still invalid).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResyncInterval {
    pub start_seq: u64,
    pub end_seq: Option<u64>,
    pub reason: InvalidReason,
}

/// Outcome of replaying a whole journal.
#[derive(Debug)]
pub struct ReplayOutcome {
    /// Deterministic digest of the reduced state. Replaying the same
    /// records in another process reproduces it exactly.
    pub digest: String,
    /// Trades, in journal order. Trades are observations, not derived
    /// signals, so they are kept even while the reducer is invalid.
    pub trades: Vec<Trade>,
    /// Touch quotes, one per applied depth update with a touch.
    pub quotes: Vec<Quote>,
    /// L1 touch features, one per applied depth update with a touch.
    pub touches: Vec<TouchFeature>,
    /// L2 imbalance features, one per applied depth update.
    pub imbalances: Vec<ImbalanceFeature>,
    /// Every invalid stretch, in order.
    pub resyncs: Vec<ResyncInterval>,
    /// Explicit diagnostics, including every L2 unavailability with
    /// its observation ID.
    pub log: Vec<String>,
    /// Validity at the end of the journal.
    pub validity: Validity,
    /// False once an overflow record has been seen: records were
    /// dropped and the source is incomplete. This is independent of
    /// book sync; a later snapshot can restore `validity` to
    /// `Valid`, but `source_complete` never returns to `true`.
    /// Consumers deciding source health must check this field, not
    /// validity alone.
    pub source_complete: bool,
    /// Total records an overflow record reported dropped.
    pub overflow_dropped: u64,
    /// Features that would have been emitted while invalid. Must stay
    /// zero: the emitter counts instead of emitting.
    pub features_while_invalid: usize,
    /// Journal records folded.
    pub records_applied: usize,
}

/// As-of event reducer over journal records.
pub struct ReplayEngine {
    book: OrderBook,
    synced: bool,
    validity: Validity,
    /// Shared append-only log of the snapshot seq plus applied
    /// depth seqs since the snapshot, in order. The next feature's
    /// lineage cites this log as it stands before its triggering
    /// event, so every cited ID is earlier. A fresh log starts at
    /// each snapshot, so features from an earlier segment keep
    /// citing their own segment's sources.
    lineage_log: Arc<LineageLog>,
    open_resync: Option<(u64, InvalidReason)>,
    segment: u32,
    snapshots_seen: u64,
    prev_depth_time_ms: Option<i64>,
    prev_trade_time_ms: Option<i64>,
    source_complete: bool,
    overflow_dropped: u64,
    join_mode: crate::storage::JoinMode,
    just_snapshot: bool,
    touches: Vec<TouchFeature>,
    imbalances: Vec<ImbalanceFeature>,
    trades: Vec<Trade>,
    quotes: Vec<Quote>,
    resyncs: Vec<ResyncInterval>,
    log: Vec<String>,
    features_while_invalid: usize,
    records_applied: usize,
}

impl Default for ReplayEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplayEngine {
    pub fn new() -> Self {
        Self {
            book: OrderBook::new(),
            synced: false,
            validity: Validity::Invalid(InvalidReason::AwaitingSnapshot),
            lineage_log: Arc::new(LineageLog::empty()),
            open_resync: None,
            segment: 0,
            snapshots_seen: 0,
            prev_depth_time_ms: None,
            prev_trade_time_ms: None,
            source_complete: true,
            overflow_dropped: 0,
            join_mode: crate::storage::JoinMode::Strict,
            just_snapshot: false,
            touches: Vec::new(),
            imbalances: Vec::new(),
            trades: Vec::new(),
            quotes: Vec::new(),
            resyncs: Vec::new(),
            log: Vec::new(),
            features_while_invalid: 0,
            records_applied: 0,
        }
    }

    /// Engine with an explicit snapshot-join policy. Strict is the
    /// default; LegacyDegraded only for pre-bridging journals.
    pub fn with_join_mode(join_mode: crate::storage::JoinMode) -> Self {
        let mut e = Self::new();
        e.join_mode = join_mode;
        e
    }

    pub fn validity(&self) -> &Validity {
        &self.validity
    }

    /// False once an overflow record has been seen. Independent of
    /// book sync: a snapshot can restore validity, never this.
    pub fn source_complete(&self) -> bool {
        self.source_complete
    }

    /// True once an overflow record has made the source incomplete.
    pub fn incomplete_source(&self) -> bool {
        !self.source_complete
    }

    /// Current acquisition segment id.
    pub fn segment(&self) -> u32 {
        self.segment
    }

    /// Latest L1 touch feature at or before `seq`, if any.
    pub fn touch_as_of(&self, seq: u64) -> Option<&TouchFeature> {
        let idx = self.touches.partition_point(|f| f.as_of.0 <= seq);
        if idx == 0 {
            None
        } else {
            Some(&self.touches[idx - 1])
        }
    }

    /// Latest L2 imbalance feature at or before `seq`, if any. An L2
    /// query over an invalid stretch answers with the last valid
    /// feature, never with a value built from an untrusted book.
    pub fn imbalance_as_of(&self, seq: u64) -> Option<&ImbalanceFeature> {
        let idx = self.imbalances.partition_point(|f| f.as_of.0 <= seq);
        if idx == 0 {
            None
        } else {
            Some(&self.imbalances[idx - 1])
        }
    }

    fn open_resync(&mut self, seq: u64, reason: InvalidReason) {
        if self.open_resync.is_none() {
            self.log
                .push(format!("L2 unavailable: {} (seq {seq})", reason.describe()));
            self.open_resync = Some((seq, reason));
        }
    }

    fn close_resync(&mut self, seq: u64) {
        if let Some((start, reason)) = self.open_resync.take() {
            self.resyncs.push(ResyncInterval {
                start_seq: start,
                end_seq: Some(seq),
                reason,
            });
        }
    }

    fn invalidate(&mut self, seq: u64, reason: InvalidReason) {
        self.validity = Validity::Invalid(reason.clone());
        self.synced = false;
        self.open_resync(seq, reason);
    }

    /// Fold one journal record, in sequence order.
    pub fn apply(&mut self, seq: u64, record: &JournalRecord) {
        self.records_applied += 1;
        match record {
            JournalRecord::SessionStart { .. } => {
                self.book = OrderBook::new();
                self.synced = false;
                self.prev_depth_time_ms = None;
                self.prev_trade_time_ms = None;
                self.lineage_log = Arc::new(LineageLog::empty());
                self.validity = Validity::Invalid(InvalidReason::AwaitingSnapshot);
                self.open_resync(seq, InvalidReason::AwaitingSnapshot);
            }
            JournalRecord::Snapshot {
                last_update_id,
                bids,
                asks,
            } => {
                if self.snapshots_seen > 0 {
                    self.segment = self.segment.saturating_add(1);
                }
                self.snapshots_seen += 1;
                let mut cand = OrderBook::new();
                cand.from_snapshot(bids, asks, *last_update_id);
                if cand.is_crossed() {
                    self.invalidate(seq, InvalidReason::CrossedBook);
                    return;
                }
                self.book = cand;
                self.synced = true;
                self.just_snapshot = true;
                self.validity = Validity::Valid;
                self.lineage_log = Arc::new(LineageLog::with_first(seq));
                self.close_resync(seq);
            }
            JournalRecord::Depth {
                time_ms,
                u_first,
                u_last,
                bids,
                asks,
            } => {
                if let Some(prev) = self.prev_depth_time_ms {
                    if *time_ms < prev && self.synced {
                        self.invalidate(
                            seq,
                            InvalidReason::BackwardsTimestamp {
                                previous_ms: prev,
                                found_ms: *time_ms,
                            },
                        );
                        return;
                    }
                }
                self.prev_depth_time_ms = Some(
                    self.prev_depth_time_ms
                        .map_or(*time_ms, |p| p.max(*time_ms)),
                );
                if !self.synced {
                    self.log.push(format!(
                        "L2 unavailable: depth update before first snapshot (seq {seq})"
                    ));
                    // The first cause of invalidity stands until a
                    // snapshot restores validity: a depth arriving
                    // after a crossed snapshot must not relabel the
                    // crossed book as merely awaiting a snapshot.
                    self.open_resync(seq, InvalidReason::DepthBeforeSnapshot);
                    return;
                }
                // Apply to a candidate first: a diff that would cross
                // the book must not commit. The snapshot join is
                // strict: no baseline retry when the first depth
                // after a snapshot starts past it, so missing update
                // ids at the join invalidate like any other gap.
                let mut cand = self.book.clone();
                let outcome = if self.join_mode == crate::storage::JoinMode::LegacyDegraded
                    && self.just_snapshot
                {
                    cand.apply_diff_baseline(*u_first, *u_last, bids, asks)
                } else {
                    cand.apply_diff(*u_first, *u_last, bids, asks)
                };
                self.just_snapshot = false;
                match outcome {
                    SyncResult::Applied => {
                        if cand.is_crossed() {
                            self.invalidate(seq, InvalidReason::CrossedBook);
                            return;
                        }
                        self.book = cand;
                        self.emit_touch(seq, *time_ms, *u_first, *u_last);
                    }
                    SyncResult::Stale => {
                        self.invalidate(
                            seq,
                            InvalidReason::StaleUpdate {
                                u_last: *u_last,
                                book_last_id: self.book.last_id,
                            },
                        );
                    }
                    SyncResult::Gap => {
                        self.invalidate(
                            seq,
                            InvalidReason::SequenceGap {
                                expected_first: self.book.last_id + 1,
                                found_first: *u_first,
                            },
                        );
                    }
                }
            }
            JournalRecord::Trade {
                time_ms,
                price,
                qty,
                is_buyer_maker,
            } => {
                if let Some(prev) = self.prev_trade_time_ms {
                    if *time_ms < prev {
                        self.log.push(format!(
                            "L2 unavailable: trade timestamp {time_ms} goes backwards from previous trade timestamp {prev} (seq {seq})"
                        ));
                        if matches!(
                            self.validity,
                            Validity::Valid | Validity::Invalid(InvalidReason::AwaitingSnapshot)
                        ) {
                            self.invalidate(
                                seq,
                                InvalidReason::BackwardsTimestamp {
                                    previous_ms: prev,
                                    found_ms: *time_ms,
                                },
                            );
                        }
                        return;
                    }
                }
                self.prev_trade_time_ms = Some(
                    self.prev_trade_time_ms
                        .map_or(*time_ms, |p| p.max(*time_ms)),
                );
                self.trades.push(Trade {
                    time_ms: *time_ms,
                    price: *price,
                    qty: *qty,
                    is_buyer_maker: *is_buyer_maker,
                });
            }
            JournalRecord::Overflow { dropped } => {
                self.source_complete = false;
                self.overflow_dropped = self.overflow_dropped.saturating_add(*dropped);
                self.log.push(format!(
                    "journal overflow: {dropped} records dropped before seq {seq}; source is incomplete and lineage after this point is incomplete"
                ));
                // Dropped records may have changed the book or the
                // trade stream: invalidate until the next snapshot.
                // Continuous depth after the overflow does not
                // restore validity, and even a snapshot restores
                // only book validity, never source completeness.
                self.invalidate(seq, InvalidReason::IncompleteSource { dropped: *dropped });
            }
            JournalRecord::SessionEnd { .. } => {}
        }
    }

    /// Emit the L1/L2 features for an applied depth update. The guard
    /// is the point of the engine: while the reducer is invalid,
    /// nothing is emitted and the attempt is counted.
    fn emit_touch(&mut self, seq: u64, time_ms: i64, u_first: i64, u_last: i64) {
        if !matches!(self.validity, Validity::Valid) {
            self.features_while_invalid += 1;
            return;
        }
        let Some((bp, bq, ap, aq)) = self.book.touch() else {
            return;
        };
        let lineage = Lineage::snapshot(&self.lineage_log);
        let sequence = SequenceId::for_depth(u_first, u_last);
        let mid = (bp + ap) / 2.0;
        self.touches.push(TouchFeature {
            as_of: ReceiptId(seq),
            segment: self.segment,
            exchange_ms: time_ms,
            sequence,
            bid_px: bp,
            bid_sz: bq,
            ask_px: ap,
            ask_sz: aq,
            mid,
            spread: ap - bp,
            lineage: lineage.clone(),
        });
        self.quotes.push(Quote {
            time_ms,
            bid_px: bp,
            bid_sz: bq,
            ask_px: ap,
            ask_sz: aq,
            segment: self.segment,
        });
        if let Some(imb) = self.book.imbalance(IMBALANCE_LEVELS) {
            self.imbalances.push(ImbalanceFeature {
                as_of: ReceiptId(seq),
                segment: self.segment,
                exchange_ms: time_ms,
                sequence,
                levels: IMBALANCE_LEVELS,
                imbalance: imb,
                lineage,
            });
        }
        self.lineage_log.push(seq);
    }

    /// Finish the replay: close out the digest and hand back the
    /// outcome. An interval still open at the end stays open
    /// (`end_seq` is `None`).
    pub fn finish(mut self) -> ReplayOutcome {
        if let Some((start, reason)) = self.open_resync.take() {
            self.resyncs.push(ResyncInterval {
                start_seq: start,
                end_seq: None,
                reason,
            });
        }
        let mut outcome = ReplayOutcome {
            digest: String::new(),
            trades: std::mem::take(&mut self.trades),
            quotes: std::mem::take(&mut self.quotes),
            touches: std::mem::take(&mut self.touches),
            imbalances: std::mem::take(&mut self.imbalances),
            resyncs: std::mem::take(&mut self.resyncs),
            log: std::mem::take(&mut self.log),
            validity: self.validity.clone(),
            source_complete: self.source_complete,
            overflow_dropped: self.overflow_dropped,
            features_while_invalid: self.features_while_invalid,
            records_applied: self.records_applied,
        };
        outcome.digest = replay_digest(&outcome);
        outcome
    }
}

/// Replay a whole journal in sequence order.
pub fn replay(records: &[JournalRecord]) -> ReplayOutcome {
    replay_with_mode(records, crate::storage::JoinMode::Strict)
}

/// Replay with an explicit snapshot-join policy; see
/// `storage::JoinMode`. Strict unless the caller opts in.
pub fn replay_with_mode(
    records: &[JournalRecord],
    join_mode: crate::storage::JoinMode,
) -> ReplayOutcome {
    let mut engine = ReplayEngine::with_join_mode(join_mode);
    for (seq, record) in records.iter().enumerate() {
        engine.apply(seq as u64, record);
    }
    engine.finish()
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn bits(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

/// Deterministic digest of the reduced state. The fold covers every
/// emitted feature (with bit-exact floats and lineage), every trade
/// and quote, and every resync interval, in order. A feature's
/// lineage enters as its length plus the rolling hash of its cited
/// prefix, so covering the lineage of every feature costs O(1) per
/// feature; formatting the expanded source list per feature made
/// the digest quadratic in the journal length. Nothing in it
/// depends on wall-clock time, hash-map order, or process state, so
/// two clean processes replaying the same journal agree exactly.
/// Digest values are not comparable with the expanded-list fold
/// used before the shared lineage log.
pub fn replay_digest(outcome: &ReplayOutcome) -> String {
    let mut h = FNV_OFFSET;
    for f in &outcome.touches {
        h = fnv1a(
            h,
            format!(
                "touch {} {} {} {} {} {} {} {} {} lineage:{}:{:016x}\n",
                f.as_of.0,
                f.segment,
                f.exchange_ms,
                bits(f.bid_px),
                bits(f.bid_sz),
                bits(f.ask_px),
                bits(f.ask_sz),
                bits(f.mid),
                bits(f.spread),
                f.lineage.len(),
                f.lineage.prefix_hash(),
            )
            .as_bytes(),
        );
    }
    for f in &outcome.imbalances {
        h = fnv1a(
            h,
            format!(
                "imbalance {} {} {} {} lineage:{}:{:016x}\n",
                f.as_of.0,
                f.exchange_ms,
                f.levels,
                bits(f.imbalance),
                f.lineage.len(),
                f.lineage.prefix_hash(),
            )
            .as_bytes(),
        );
    }
    for t in &outcome.trades {
        h = fnv1a(
            h,
            format!(
                "trade {} {} {} {}\n",
                t.time_ms,
                bits(t.price),
                bits(t.qty),
                t.is_buyer_maker
            )
            .as_bytes(),
        );
    }
    for q in &outcome.quotes {
        h = fnv1a(
            h,
            format!(
                "quote {} {} {} {} {} {}\n",
                q.time_ms,
                q.segment,
                bits(q.bid_px),
                bits(q.bid_sz),
                bits(q.ask_px),
                bits(q.ask_sz),
            )
            .as_bytes(),
        );
    }
    h = fnv1a(
        h,
        format!(
            "source_complete {} overflow_dropped {}\n",
            outcome.source_complete, outcome.overflow_dropped
        )
        .as_bytes(),
    );
    for r in &outcome.resyncs {
        h = fnv1a(
            h,
            format!("resync {} {:?} {:?}\n", r.start_seq, r.end_seq, r.reason,).as_bytes(),
        );
    }
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::JournalRecord;

    fn snap(id: i64) -> JournalRecord {
        JournalRecord::Snapshot {
            last_update_id: id,
            bids: vec![(100.0, 5.0), (99.9, 3.0)],
            asks: vec![(100.1, 4.0), (100.2, 2.0)],
        }
    }

    fn depth(time_ms: i64, u_first: i64, u_last: i64) -> JournalRecord {
        JournalRecord::Depth {
            time_ms,
            u_first,
            u_last,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        }
    }

    #[test]
    fn a1_validity_transitions_on_snapshot_and_gap() {
        let mut e = ReplayEngine::new();
        assert!(matches!(
            e.validity(),
            Validity::Invalid(InvalidReason::AwaitingSnapshot)
        ));
        e.apply(
            0,
            &JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
        );
        assert!(matches!(e.validity(), Validity::Invalid(_)));
        e.apply(1, &snap(100));
        assert!(matches!(e.validity(), Validity::Valid));
        e.apply(2, &depth(1_700_000_000_000, 101, 101));
        assert!(matches!(e.validity(), Validity::Valid));
        // update 102 never arrives: 103 is a gap.
        e.apply(3, &depth(1_700_000_000_100, 103, 103));
        assert!(matches!(
            e.validity(),
            Validity::Invalid(InvalidReason::SequenceGap { .. })
        ));
        e.apply(4, &snap(102));
        assert!(matches!(e.validity(), Validity::Valid));
    }

    #[test]
    fn a1_stale_update_invalidates_and_logs() {
        let mut e = ReplayEngine::new();
        e.apply(
            0,
            &JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
        );
        e.apply(1, &snap(100));
        e.apply(2, &depth(1_700_000_000_000, 101, 101));
        e.apply(3, &depth(1_700_000_000_100, 90, 95));
        assert!(matches!(
            e.validity(),
            Validity::Invalid(InvalidReason::StaleUpdate { .. })
        ));
        let out = e.finish();
        assert_eq!(out.features_while_invalid, 0);
        assert!(out.log.iter().any(|l| l.contains("L2 unavailable")));
        assert!(out.log.iter().any(|l| l.contains("seq 3")));
    }

    #[test]
    fn audit_p1_2_strict_snapshot_join_invalidates_replay() {
        // Snapshot at 100, first depth at 105: update ids 101-104 are
        // missing at the join. The typed reducer invalidates with a
        // sequence gap and emits nothing; the reference reducer and
        // the validator reject the same journal. No silent baseline.
        let records = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            depth(1_700_000_000_000, 105, 105),
            JournalRecord::SessionEnd { records: 3 },
        ];
        let out = replay(&records);
        assert!(matches!(
            out.validity,
            Validity::Invalid(InvalidReason::SequenceGap {
                expected_first: 101,
                found_first: 105
            })
        ));
        assert!(out.quotes.is_empty());
        assert!(out.touches.is_empty());
        assert_eq!(out.features_while_invalid, 0);
        assert!(crate::storage::reconstruct_session(&records).is_err());
        assert!(!crate::storage::validate_journal_records(&records).is_empty());
        // A valid straddling join still works and matches the
        // reference reducer exactly, segment included.
        let ok = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            depth(1_700_000_000_000, 100, 101),
            JournalRecord::SessionEnd { records: 3 },
        ];
        let out = replay(&ok);
        let (ref_trades, ref_quotes) = crate::storage::reconstruct_session(&ok).unwrap();
        assert_eq!(out.trades, ref_trades);
        assert_eq!(out.quotes, ref_quotes);
        assert_eq!(out.touches.len(), 1);
        assert_eq!(out.touches[0].segment, 0);
        assert_eq!(out.touches[0].lineage.sources(), vec![1]);
        assert!(matches!(out.validity, Validity::Valid));
        assert!(out.source_complete);
    }

    #[test]
    fn a1_digest_stable_across_replays_of_same_records() {
        let records = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            depth(1_700_000_000_000, 101, 101),
            depth(1_700_000_000_100, 102, 102),
            JournalRecord::SessionEnd { records: 4 },
        ];
        assert_eq!(replay(&records).digest, replay(&records).digest);
        // One changed quantity changes the digest.
        let mut changed = records.clone();
        if let JournalRecord::Depth { bids, .. } = &mut changed[2] {
            bids[0].1 = 6.5;
        }
        assert_ne!(replay(&records).digest, replay(&changed).digest);
    }

    #[test]
    fn audit_p2_9_overflow_invalidates_and_source_stays_incomplete() {
        // Overflow after the snapshot: the continuous depth update
        // that follows does not restore validity and emits nothing.
        let records = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            JournalRecord::Overflow { dropped: 3 },
            depth(1_700_000_000_000, 101, 101),
            JournalRecord::SessionEnd { records: 4 },
        ];
        let out = replay(&records);
        assert!(out.log.iter().any(|l| l.contains("overflow")));
        assert!(out.log.iter().any(|l| l.contains("seq 2")));
        assert!(out.touches.is_empty());
        assert!(out.quotes.is_empty());
        assert!(matches!(
            out.validity,
            Validity::Invalid(InvalidReason::IncompleteSource { dropped: 3 })
        ));
        assert!(!out.source_complete);
        assert_eq!(out.overflow_dropped, 3);
        // A later snapshot restores book validity and the new segment
        // emits, but the source stays incomplete forever.
        let recovered = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            JournalRecord::Overflow { dropped: 3 },
            depth(1_700_000_000_000, 101, 101),
            snap(101),
            depth(1_700_000_000_100, 102, 102),
            JournalRecord::SessionEnd { records: 6 },
        ];
        let out = replay(&recovered);
        assert!(matches!(out.validity, Validity::Valid));
        assert!(!out.source_complete);
        assert_eq!(out.overflow_dropped, 3);
        assert_eq!(out.quotes.len(), 1);
        assert_eq!(out.quotes[0].segment, 1);
    }

    #[test]
    fn a1_event_time_and_sequence_ids_are_typed() {
        let records = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            depth(1_700_000_000_000, 101, 102),
            JournalRecord::SessionEnd { records: 3 },
        ];
        let out = replay(&records);
        let f = &out.touches[0];
        assert_eq!(f.sequence, SequenceId::for_depth(101, 102));
        assert_eq!(
            f.event_time(),
            EventTime::observed(Some(1_700_000_000_000), ReceiptId(2))
        );
        assert_eq!(f.as_of, ReceiptId(2));
    }
    #[test]
    fn audit_p1_5_shared_invariants_invalidate_replay() {
        let start = || JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        };
        let crossed_snap = JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(102.0, 5.0)],
            asks: vec![(101.0, 4.0)],
        };
        let wide_snap = JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(100.0, 5.0)],
            asks: vec![(102.0, 4.0)],
        };
        let crossing_depth = JournalRecord::Depth {
            time_ms: 1_700_000_000_000,
            u_first: 101,
            u_last: 101,
            bids: vec![(103.0, 6.0)],
            asks: vec![],
        };
        let trade = |time_ms: i64| JournalRecord::Trade {
            time_ms,
            price: 100.05,
            qty: 0.5,
            is_buyer_maker: false,
        };
        let cases: Vec<(&str, Vec<JournalRecord>)> = vec![
            (
                "crossed snapshot",
                vec![start(), crossed_snap, depth(1_700_000_000_000, 101, 101)],
            ),
            ("crossed diff", vec![start(), wide_snap, crossing_depth]),
            (
                "equal terminal update id",
                vec![
                    start(),
                    snap(100),
                    depth(1_700_000_000_000, 101, 102),
                    depth(1_700_000_000_100, 102, 102),
                ],
            ),
            (
                "backwards depth timestamp",
                vec![
                    start(),
                    snap(100),
                    depth(1_700_000_000_100, 101, 101),
                    depth(1_700_000_000_000, 102, 102),
                ],
            ),
            (
                "backwards trade timestamp",
                vec![
                    start(),
                    snap(100),
                    depth(1_700_000_000_000, 101, 101),
                    trade(1_700_000_000_200),
                    trade(1_700_000_000_100),
                ],
            ),
        ];
        for (name, mut records) in cases {
            let claimed = records.len() as u64;
            records.push(JournalRecord::SessionEnd { records: claimed });
            let out = replay(&records);
            assert!(
                matches!(out.validity, Validity::Invalid(_)),
                "{name} must invalidate replay, got {:?}",
                out.validity
            );
            assert_eq!(out.features_while_invalid, 0, "{name}");
            assert!(
                crate::storage::reconstruct_session(&records).is_err(),
                "{name} must reject reconstruction"
            );
            assert!(
                !crate::storage::validate_journal_records(&records).is_empty(),
                "{name} must be a validation violation"
            );
        }
        // A valid overlapping range stays valid in all three.
        let ok = vec![
            start(),
            snap(100),
            depth(1_700_000_000_000, 101, 102),
            depth(1_700_000_000_100, 102, 103),
            JournalRecord::SessionEnd { records: 4 },
        ];
        let out = replay(&ok);
        assert!(matches!(out.validity, Validity::Valid));
        assert_eq!(out.quotes.len(), 2);
        assert!(crate::storage::validate_journal_records(&ok).is_empty());
    }

    #[test]
    fn audit_segment_increments_at_recovery_snapshot() {
        let records = vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            snap(100),
            depth(1_700_000_000_000, 101, 101),
            // 102 never arrives: gap, then recovery snapshot.
            depth(1_700_000_000_100, 103, 103),
            snap(102),
            depth(1_700_000_000_200, 103, 103),
            JournalRecord::SessionEnd { records: 6 },
        ];
        let out = replay(&records);
        let quote_segments: Vec<u32> = out.quotes.iter().map(|q| q.segment).collect();
        assert_eq!(quote_segments, vec![0, 1]);
        let touch_segments: Vec<u32> = out.touches.iter().map(|f| f.segment).collect();
        assert_eq!(touch_segments, vec![0, 1]);
        assert!(matches!(out.validity, Validity::Valid));
    }
}
