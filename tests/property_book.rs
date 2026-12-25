//! Differential order-book reducer and mutation verification (A3).
//!
//! The production `OrderBook` / `BookSync` are reduced alongside the
//! independently structured oracle (`OracleBook` / `OracleSync`,
//! `Vec`-based levels and a separately written state machine) over
//! the same seeded traces. After every operation the two must agree
//! on the outcome (`SyncResult` / `DepthOutcome` / `MergeOutcome`)
//! and on the full-state digest; any divergence in levels, sequence
//! handling, or rejection accounting shows up as a digest mismatch.
//!
//! The traces cover the whole delivery surface: protocol-valid
//! continuations, dropped updates (gaps), duplicated redelivery,
//! stale redelivery of older events, overlapping events, invalid
//! levels (off-tick prices, below-minimum and negative quantities),
//! zero-quantity removals, and resync snapshots after a gap.
//!
//! Crash recovery is checked at the journal layer: a journal with a
//! missing required update must fail loudly in the strict reference
//! reducer (`reconstruct_session` returns `Err`) and must end
//! invalid with an explicit, logged sequence-gap interval in the
//! as-of replay engine, emitting nothing while invalid.
//!
//! Mutation verification seeds two known faults into the merge
//! logic and requires the harness to catch both: a stale-snapshot
//! merge that accepts a snapshot older than the buffered stream
//! and re-baselines past the missing updates, and a partial-commit
//! merge that keeps the events applied before a mid-buffer gap.
//! Both mutants wrongly claim success, so the digest comparison is
//! what catches them.

use toxicflow::booksync::{BookSync, DepthEvent, MergeOutcome, SnapshotData};
use toxicflow::oracle::{book_digest, oracle_digest, OracleBook, OracleSync};
use toxicflow::orderbook::{OrderBook, SyncResult, TickFilter};
use toxicflow::replay::{replay, InvalidReason, Validity};
use toxicflow::storage::{reconstruct_session, JournalRecord};

/// Deterministic xorshift PRNG (same family as the other
/// integration tests).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A side of the book as (price ticks, quantity) levels.
type Levels = Vec<(i64, f64)>;

/// One tick is 0.01 at the 1e-8 scale.
const TICK: i64 = 1_000_000;
/// Bid grid: 99.50..99.99. Ask grid: 100.10..100.59. Bids always
/// stay below asks, so generated streams never cross by
/// construction; crossing is covered by a targeted scenario.
const BID_BASE: i64 = 9_950_000_000;
const ASK_BASE: i64 = 10_010_000_000;

fn filter() -> TickFilter {
    TickFilter::btc_usdt()
}

/// Random levels on the grids. `invalid` injects one level that the
/// filter must reject (off-tick price, below-minimum quantity, or
/// negative quantity); `removals` makes most levels zero-quantity
/// removals of random grid prices.
fn gen_levels(rng: &mut Rng, side_bids: bool, invalid: bool, removals: bool) -> Vec<(i64, f64)> {
    let n = 1 + rng.below(3) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let slot = rng.below(50) as i64;
        let price = if side_bids {
            BID_BASE + slot * TICK
        } else {
            ASK_BASE + slot * TICK
        };
        let qty = if removals && rng.below(100) < 70 {
            0.0
        } else {
            (1 + rng.below(10_000)) as f64 * 0.001
        };
        out.push((price, qty));
    }
    if invalid {
        match rng.below(3) {
            // Off-tick by a single 1e-8 unit.
            0 => out.push((BID_BASE + 1, 1.0)),
            // Below the 0.001 minimum quantity.
            1 => out.push((BID_BASE, 0.0005)),
            // Negative quantity.
            _ => out.push((ASK_BASE, -1.0)),
        }
    }
    out
}

fn gen_snapshot_levels(rng: &mut Rng) -> (Levels, Levels) {
    let mut bids = Vec::new();
    let mut asks = Vec::new();
    for _ in 0..(6 + rng.below(9)) {
        let slot = rng.below(50) as i64;
        bids.push((
            BID_BASE + slot * TICK,
            (1 + rng.below(10_000)) as f64 * 0.001,
        ));
    }
    for _ in 0..(6 + rng.below(9)) {
        let slot = rng.below(50) as i64;
        asks.push((
            ASK_BASE + slot * TICK,
            (1 + rng.below(10_000)) as f64 * 0.001,
        ));
    }
    (bids, asks)
}

#[derive(Debug, Clone)]
struct TickEvent {
    u_first: i64,
    u_last: i64,
    bids: Vec<(i64, f64)>,
    asks: Vec<(i64, f64)>,
}

#[derive(Debug, Clone)]
enum TickOp {
    Snapshot {
        bids: Vec<(i64, f64)>,
        asks: Vec<(i64, f64)>,
        last_id: i64,
    },
    Diff(TickEvent),
}

/// A seeded trace of snapshot and diff operations. The generator
/// simulates only the id state machine (applies iff
/// `u_first <= last_id + 1` and `u_last > last_id`, else stale or
/// gap) so it can keep emitting meaningful continuations after a
/// fault; it never simulates levels.
fn gen_tick_trace(seed: u64, n_ops: usize) -> Vec<TickOp> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let (bids, asks) = gen_snapshot_levels(&mut rng);
    let mut ops = vec![TickOp::Snapshot {
        bids,
        asks,
        last_id: 100,
    }];
    let mut gen_last_id: i64 = 100;
    let mut last_diff: Option<TickEvent> = None;
    let mut history: Vec<TickEvent> = Vec::new();
    let mut i = 0;
    while i < n_ops {
        let roll = rng.below(100);
        if roll < 50 {
            // Valid continuation.
            let ev = gen_diff(&mut rng, gen_last_id + 1, false, false);
            gen_last_id = ev.u_last;
            last_diff = Some(ev.clone());
            history.push(ev.clone());
            ops.push(TickOp::Diff(ev));
        } else if roll < 58 {
            // Duplicate redelivery of the last event.
            if let Some(ev) = &last_diff {
                ops.push(TickOp::Diff(ev.clone()));
            }
        } else if roll < 64 {
            // Stale redelivery of an older event.
            if history.len() > 1 {
                let idx = rng.below((history.len() - 1) as u64) as usize;
                let ev = history[idx].clone();
                if ev.u_last < gen_last_id {
                    ops.push(TickOp::Diff(ev));
                }
            }
        } else if roll < 72 {
            // Overlapping event: starts at the last applied id.
            let u_first = gen_last_id;
            let span = 1 + rng.below(2) as i64;
            let ev = TickEvent {
                u_first,
                u_last: u_first + span,
                bids: gen_levels(&mut rng, true, false, false),
                asks: gen_levels(&mut rng, false, false, false),
            };
            gen_last_id = ev.u_last;
            last_diff = Some(ev.clone());
            history.push(ev.clone());
            ops.push(TickOp::Diff(ev));
        } else if roll < 82 {
            // Drop: skip 1..3 ids, so the event gaps; then resync
            // with a fresh snapshot covering the hole.
            let skipped = 1 + rng.below(3) as i64;
            let u_first = gen_last_id + 1 + skipped;
            let ev = gen_diff(&mut rng, u_first, false, false);
            last_diff = Some(ev.clone());
            history.push(ev.clone());
            ops.push(TickOp::Diff(ev.clone()));
            let (bids, asks) = gen_snapshot_levels(&mut rng);
            ops.push(TickOp::Snapshot {
                bids,
                asks,
                last_id: ev.u_last,
            });
            gen_last_id = ev.u_last;
        } else if roll < 90 {
            // Valid continuation carrying an invalid level.
            let ev = gen_diff(&mut rng, gen_last_id + 1, true, false);
            gen_last_id = ev.u_last;
            last_diff = Some(ev.clone());
            history.push(ev.clone());
            ops.push(TickOp::Diff(ev));
        } else {
            // Removal-heavy valid continuation.
            let ev = gen_diff(&mut rng, gen_last_id + 1, false, true);
            gen_last_id = ev.u_last;
            last_diff = Some(ev.clone());
            history.push(ev.clone());
            ops.push(TickOp::Diff(ev));
        }
        i += 1;
    }
    ops
}

fn gen_diff(rng: &mut Rng, u_first: i64, invalid: bool, removals: bool) -> TickEvent {
    let span = rng.below(3) as i64;
    TickEvent {
        u_first,
        u_last: u_first + span,
        bids: gen_levels(rng, true, invalid, removals),
        asks: gen_levels(rng, false, invalid, removals),
    }
}

/// Drive one tick trace through both books, asserting per-operation
/// outcome agreement and final digest agreement. Returns the
/// production book's validity counters for coverage assertions.
fn run_tick_trace(ops: &[TickOp]) -> (u64, u64, u64, u64, u64) {
    let f = filter();
    let mut prod = OrderBook::new().with_tick_filter(f);
    let mut oracle = OracleBook::new().with_tick_filter(f);
    for op in ops {
        match op {
            TickOp::Snapshot {
                bids,
                asks,
                last_id,
            } => {
                prod.from_snapshot_ticks(bids, asks, *last_id);
                oracle.from_snapshot_ticks(bids, asks, *last_id);
            }
            TickOp::Diff(ev) => {
                let r1 = prod.apply_diff_ticks(ev.u_first, ev.u_last, &ev.bids, &ev.asks);
                let r2 = oracle.apply_diff_ticks(ev.u_first, ev.u_last, &ev.bids, &ev.asks);
                assert_eq!(r1, r2, "SyncResult diverged on {ev:?}");
            }
        }
        assert_eq!(
            book_digest(&prod),
            oracle_digest(&oracle),
            "digest diverged after {op:?}"
        );
    }
    let v = prod.validity();
    (
        v.gaps_seen,
        v.stale_seen,
        v.applied_events,
        v.invalid_rejected,
        book_digest(&prod),
    )
}

#[test]
fn a3_oracle_matches_production_on_100_seeded_traces() {
    // 100 seeded traces match the reference digest in valid states.
    let mut gaps = 0u64;
    let mut stales = 0u64;
    let mut applied = 0u64;
    let mut rejected = 0u64;
    for seed in 0..100u64 {
        let ops = gen_tick_trace(seed, 25);
        let (g, s, a, r, _) = run_tick_trace(&ops);
        gaps += g;
        stales += s;
        applied += a;
        rejected += r;
    }
    // The traces genuinely exercised every fault class; a passing
    // suite that never saw a gap or a rejection would prove nothing.
    assert!(gaps > 0, "no gaps seen across 100 traces");
    assert!(stales > 0, "no stale redeliveries seen across 100 traces");
    assert!(applied > 0, "no events applied across 100 traces");
    assert!(rejected > 0, "no invalid levels rejected across 100 traces");
}

#[test]
fn a3_oracle_matches_production_on_f64_path() {
    // The same seeded traces through the f64 entry points, where
    // prices pass through float conversion under the filter.
    let f = filter();
    for seed in 0..20u64 {
        let ops = gen_tick_trace(seed, 25);
        let mut prod = OrderBook::new().with_tick_filter(f);
        let mut oracle = OracleBook::new().with_tick_filter(f);
        for op in ops {
            match op {
                TickOp::Snapshot {
                    bids,
                    asks,
                    last_id,
                } => {
                    let bf: Vec<(f64, f64)> =
                        bids.iter().map(|(t, q)| (*t as f64 / 1e8, *q)).collect();
                    let af: Vec<(f64, f64)> =
                        asks.iter().map(|(t, q)| (*t as f64 / 1e8, *q)).collect();
                    prod.from_snapshot(&bf, &af, last_id);
                    oracle.from_snapshot(&bf, &af, last_id);
                }
                TickOp::Diff(ev) => {
                    let bf: Vec<(f64, f64)> =
                        ev.bids.iter().map(|(t, q)| (*t as f64 / 1e8, *q)).collect();
                    let af: Vec<(f64, f64)> =
                        ev.asks.iter().map(|(t, q)| (*t as f64 / 1e8, *q)).collect();
                    let r1 = prod.apply_diff(ev.u_first, ev.u_last, &bf, &af);
                    let r2 = oracle.apply_diff(ev.u_first, ev.u_last, &bf, &af);
                    assert_eq!(r1, r2, "SyncResult diverged on f64 path for {ev:?}");
                }
            }
            assert_eq!(book_digest(&prod), oracle_digest(&oracle));
        }
    }
}

fn snap_data(last_update_id: i64) -> SnapshotData {
    SnapshotData {
        last_update_id,
        bids: vec![(10_000_000_000, 5.0), (9_990_000_000, 3.0)],
        asks: vec![(10_010_000_000, 4.0), (10_020_000_000, 2.0)],
    }
}

fn depth_event(u_first: i64, u_last: i64, bids: &[(f64, f64)], asks: &[(f64, f64)]) -> DepthEvent {
    DepthEvent {
        event_ms: 1_700_000_000_000 + u_first,
        u_first,
        u_last,
        bids: bids
            .iter()
            .map(|(p, q)| ((p * 1e8).round() as i64, *q))
            .collect(),
        asks: asks
            .iter()
            .map(|(p, q)| ((p * 1e8).round() as i64, *q))
            .collect(),
    }
}

/// Drive one event through both sync machines and assert outcome
/// and digest agreement.
fn step_both(prod: &mut BookSync, oracle: &mut OracleSync, ev: DepthEvent) {
    let r1 = prod.on_depth(ev.clone());
    let r2 = oracle.on_depth(ev);
    assert_eq!(r1, r2, "DepthOutcome diverged");
    assert_eq!(prod.is_synced(), oracle.is_synced(), "synced flag diverged");
    assert_eq!(
        prod.buffered_len(),
        oracle.buffered_len(),
        "buffer length diverged"
    );
    assert_eq!(
        book_digest(prod.book()),
        oracle_digest(oracle.book()),
        "sync book digest diverged"
    );
}

fn merge_both(
    prod: &mut BookSync,
    oracle: &mut OracleSync,
    snap: &SnapshotData,
) -> (MergeOutcome, MergeOutcome) {
    let mut q1 = Vec::new();
    let mut q2 = Vec::new();
    let r1 = prod.merge_snapshot(snap, &mut q1);
    let r2 = oracle.merge_snapshot(snap, &mut q2);
    assert_eq!(r1, r2, "MergeOutcome diverged");
    assert_eq!(q1, q2, "merge quotes diverged");
    assert_eq!(prod.is_synced(), oracle.is_synced(), "synced flag diverged");
    assert_eq!(
        book_digest(prod.book()),
        oracle_digest(oracle.book()),
        "merged book digest diverged"
    );
    (r1, r2)
}

#[test]
fn a3_sync_machine_matches_production() {
    // Valid merge: buffered events replay on the snapshot.
    let mut prod = BookSync::new();
    let mut oracle = OracleSync::new();
    step_both(
        &mut prod,
        &mut oracle,
        depth_event(101, 102, &[(100.0, 6.0)], &[]),
    );
    step_both(
        &mut prod,
        &mut oracle,
        depth_event(103, 103, &[(99.9, 0.0)], &[(100.2, 9.0)]),
    );
    let (r1, _) = merge_both(&mut prod, &mut oracle, &snap_data(100));
    assert_eq!(r1, MergeOutcome::Synced { applied: 2 });
    assert_eq!(prod.book().best_bid(), Some((100.0, 6.0)));
    assert_eq!(prod.book().last_id, 103);

    // Identical redelivery of the last applied event is idempotent:
    // same outcome, no state change.
    let before = book_digest(prod.book());
    step_both(
        &mut prod,
        &mut oracle,
        depth_event(103, 103, &[(99.9, 0.0)], &[(100.2, 9.0)]),
    );
    assert_eq!(book_digest(prod.book()), before);

    // Same id range, different content: conflict forces a resync.
    let mut prod2 = BookSync::new();
    let mut oracle2 = OracleSync::new();
    step_both(&mut prod2, &mut oracle2, depth_event(101, 101, &[], &[]));
    merge_both(&mut prod2, &mut oracle2, &snap_data(100));
    step_both(
        &mut prod2,
        &mut oracle2,
        depth_event(101, 101, &[(100.0, 99.0)], &[]),
    );
    assert!(!prod2.is_synced());
    assert_eq!(prod2.buffered_len(), 1);

    // A stale event after sync leaves the book alone.
    let before = book_digest(prod.book());
    step_both(
        &mut prod,
        &mut oracle,
        depth_event(90, 95, &[(100.0, 1.0)], &[]),
    );
    assert_eq!(book_digest(prod.book()), before);

    // A diff that would cross the book forces a resync and commits
    // nothing.
    let mut prod3 = BookSync::new();
    let mut oracle3 = OracleSync::new();
    step_both(&mut prod3, &mut oracle3, depth_event(101, 101, &[], &[]));
    merge_both(&mut prod3, &mut oracle3, &snap_data(100));
    let before = book_digest(prod3.book());
    step_both(
        &mut prod3,
        &mut oracle3,
        depth_event(102, 102, &[(100.15, 5.0)], &[]),
    );
    assert!(!prod3.is_synced());
    assert_eq!(book_digest(prod3.book()), before);
    assert_eq!(prod3.buffered_len(), 1);
}

#[test]
fn a3_sync_machine_random_traces() {
    // Random buffers and snapshots: valid merges, too-old
    // snapshots, and gaps inside the buffer, then post-sync events.
    for seed in 200..220u64 {
        let mut rng = Rng(0x0051_ed3e_ad7f_4a11 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut prod = BookSync::new();
        let mut oracle = OracleSync::new();
        // Buffer 1..5 events starting near id 101.
        let n_buf = 1 + rng.below(5);
        let mut next = 101i64;
        for _ in 0..n_buf {
            // Sometimes drop an id inside the buffer: the next
            // event starts past the hole.
            if rng.below(100) < 20 {
                next += 1;
            }
            let span = rng.below(3) as i64;
            let ev = depth_event(
                next,
                next + span,
                &[(100.0, 1.0 + rng.below(9) as f64)],
                &[],
            );
            next = ev.u_last + 1;
            step_both(&mut prod, &mut oracle, ev);
        }
        // Snapshot: usually continuing, sometimes too old.
        let snap_id = if rng.below(100) < 25 { 50 } else { 100 };
        merge_both(&mut prod, &mut oracle, &snap_data(snap_id));
        // Post-merge events: valid, stale, or conflicting.
        for _ in 0..3 {
            let roll = rng.below(100);
            let ev = if roll < 60 {
                depth_event(
                    prod.book().last_id + 1,
                    prod.book().last_id + 1,
                    &[(99.95, 2.0)],
                    &[],
                )
            } else if roll < 80 {
                depth_event(90, 95, &[(100.0, 1.0)], &[])
            } else {
                depth_event(500, 501, &[(100.0, 1.0)], &[])
            };
            step_both(&mut prod, &mut oracle, ev);
        }
    }
}

/// A journal with a missing required update: the strict reference
/// reducer must fail loudly, and the as-of replay engine must end
/// invalid with an explicit, logged sequence-gap interval, emitting
/// nothing while invalid. Zero silent recovery.
#[test]
fn a3_crash_recovery_missing_update_is_not_silent() {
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
    let start = || JournalRecord::SessionStart {
        symbol: "BTCUSDT".to_string(),
    };
    let end = JournalRecord::SessionEnd { records: 5 };

    // A complete journal reconstructs cleanly.
    let good = vec![
        start(),
        snap(100),
        depth(1_700_000_000_000, 101, 101),
        depth(1_700_000_000_100, 102, 102),
        end.clone(),
    ];
    assert!(reconstruct_session(&good).is_ok());

    // Update 102 never arrives: 103 follows 101.
    let gapped = vec![
        start(),
        snap(100),
        depth(1_700_000_000_000, 101, 101),
        depth(1_700_000_000_100, 103, 103),
        end.clone(),
    ];
    let err = reconstruct_session(&gapped).expect_err("gap must fail loudly");
    assert!(
        err.to_string().contains("skips past the book"),
        "unexpected error: {err}"
    );
    let out = replay(&gapped);
    assert!(
        matches!(
            out.validity,
            Validity::Invalid(InvalidReason::SequenceGap { .. })
        ),
        "replay must end invalid on a gap, got {:?}",
        out.validity
    );
    assert_eq!(out.features_while_invalid, 0);
    // Two intervals: the session starts invalid until the first
    // snapshot (awaiting snapshot, seq 0..1), then the gap opens a
    // second interval at seq 3 that no later snapshot closes.
    assert_eq!(out.resyncs.len(), 2);
    assert_eq!(out.resyncs[0].start_seq, 0);
    assert_eq!(out.resyncs[0].end_seq, Some(1));
    assert!(matches!(
        out.resyncs[0].reason,
        InvalidReason::AwaitingSnapshot
    ));
    assert_eq!(out.resyncs[1].start_seq, 3);
    assert_eq!(out.resyncs[1].end_seq, None);
    assert!(matches!(
        out.resyncs[1].reason,
        InvalidReason::SequenceGap { .. }
    ));
    assert!(out.log.iter().any(|l| l.contains("sequence gap")));
    assert!(out.log.iter().any(|l| l.contains("seq 3")));

    // A stale update is also rejected loudly.
    let stale = vec![
        start(),
        snap(100),
        depth(1_700_000_000_000, 101, 101),
        depth(1_700_000_000_100, 90, 95),
        end.clone(),
    ];
    assert!(reconstruct_session(&stale).is_err());
    let out = replay(&stale);
    assert!(matches!(
        out.validity,
        Validity::Invalid(InvalidReason::StaleUpdate { .. })
    ));

    // A depth update before any snapshot is rejected loudly.
    let nosnap = vec![start(), depth(1_700_000_000_000, 101, 101), end];
    assert!(reconstruct_session(&nosnap).is_err());
}

/// A merge that skips the snapshot-too-old check and re-baselines
/// the first live event, silently dropping every update between the
/// snapshot and the buffer head. This is the stale-snapshot fault
/// class: it claims sync while missing data.
fn stale_snapshot_merge(
    book: &mut OracleBook,
    buffer: &[DepthEvent],
    snap: &SnapshotData,
) -> MergeOutcome {
    let mut cand = OracleBook::new();
    cand.from_snapshot_ticks(&snap.bids, &snap.asks, snap.last_update_id);
    if cand.is_crossed() {
        return MergeOutcome::Refetch;
    }
    let mut applied = 0usize;
    let mut first_live = true;
    for e in buffer {
        if e.u_last <= snap.last_update_id {
            continue;
        }
        let r = if first_live {
            first_live = false;
            cand.apply_diff_baseline_ticks(e.u_first, e.u_last, &e.bids, &e.asks)
        } else {
            cand.apply_diff_ticks(e.u_first, e.u_last, &e.bids, &e.asks)
        };
        match r {
            SyncResult::Applied => applied += 1,
            SyncResult::Stale => {}
            SyncResult::Gap => return MergeOutcome::Refetch,
        }
    }
    if cand.is_crossed() {
        return MergeOutcome::Refetch;
    }
    *book = cand;
    MergeOutcome::Synced { applied }
}

/// A merge that applies buffered events straight onto the committed
/// book and keeps whatever applied before a mid-buffer gap instead
/// of rolling back. This is the partial-commit fault class.
fn partial_commit_merge(
    book: &mut OracleBook,
    buffer: &[DepthEvent],
    snap: &SnapshotData,
) -> MergeOutcome {
    book.from_snapshot_ticks(&snap.bids, &snap.asks, snap.last_update_id);
    let mut applied = 0usize;
    for e in buffer {
        if e.u_last <= snap.last_update_id {
            continue;
        }
        match book.apply_diff_ticks(e.u_first, e.u_last, &e.bids, &e.asks) {
            SyncResult::Applied => applied += 1,
            SyncResult::Stale => {}
            SyncResult::Gap => break, // keeps the partial application
        }
    }
    MergeOutcome::Synced { applied }
}

#[test]
fn a3_stale_snapshot_mutant_detected() {
    // The buffer head starts at 201; the snapshot at 100 is too old
    // to continue it.
    let snap = snap_data(100);
    let ev = depth_event(201, 202, &[(100.0, 6.0)], &[]);
    let mut prod = BookSync::new();
    let mut oracle = OracleSync::new();
    prod.on_depth(ev.clone());
    oracle.on_depth(ev.clone());
    let mut q1 = Vec::new();
    let mut q2 = Vec::new();
    assert_eq!(prod.merge_snapshot(&snap, &mut q1), MergeOutcome::Refetch);
    assert_eq!(oracle.merge_snapshot(&snap, &mut q2), MergeOutcome::Refetch);
    // Transactional: the failed merge commits nothing.
    assert!(prod.book().is_empty());
    assert_eq!(prod.book().last_id, -1);
    assert!(q1.is_empty() && q2.is_empty());
    assert_eq!(book_digest(prod.book()), oracle_digest(oracle.book()));
    let reference = oracle_digest(oracle.book());

    // The mutant merges anyway and wrongly claims sync, silently
    // dropping updates 101..200. The harness must catch it.
    let mut mutant_book = OracleBook::new();
    let outcome = stale_snapshot_merge(&mut mutant_book, &[ev], &snap);
    assert_eq!(outcome, MergeOutcome::Synced { applied: 1 });
    assert_ne!(
        oracle_digest(&mutant_book),
        reference,
        "stale-snapshot mutant was NOT detected"
    );
}

#[test]
fn a3_partial_commit_mutant_detected() {
    // The buffer has a gap inside it: 101-102 applies, 104 follows
    // missing 103.
    let snap = snap_data(100);
    let buffer = vec![
        depth_event(101, 102, &[(100.0, 6.0)], &[]),
        depth_event(104, 104, &[(100.0, 8.0)], &[]),
    ];
    let mut prod = BookSync::new();
    let mut oracle = OracleSync::new();
    for ev in &buffer {
        prod.on_depth(ev.clone());
        oracle.on_depth(ev.clone());
    }
    let mut q1 = Vec::new();
    let mut q2 = Vec::new();
    assert_eq!(prod.merge_snapshot(&snap, &mut q1), MergeOutcome::Refetch);
    assert_eq!(oracle.merge_snapshot(&snap, &mut q2), MergeOutcome::Refetch);
    // Transactional: the failed merge commits nothing and emits no
    // quotes.
    assert!(prod.book().is_empty());
    assert_eq!(prod.book().last_id, -1);
    assert!(q1.is_empty() && q2.is_empty());
    assert_eq!(book_digest(prod.book()), oracle_digest(oracle.book()));
    let reference = oracle_digest(oracle.book());

    // The mutant keeps the first event's application and wrongly
    // claims sync with update 103 missing. The harness must catch it.
    let mut mutant_book = OracleBook::new();
    let outcome = partial_commit_merge(&mut mutant_book, &buffer, &snap);
    assert_eq!(outcome, MergeOutcome::Synced { applied: 1 });
    assert_eq!(mutant_book.last_id, 102);
    assert_ne!(
        oracle_digest(&mutant_book),
        reference,
        "partial-commit mutant was NOT detected"
    );
}
