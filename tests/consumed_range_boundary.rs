//! Boundary rule for fully consumed update ranges.
//!
//! A diff whose last update id is at or behind the book's last id
//! carries no new ids, so every book implementation classifies it
//! as stale and leaves the committed levels untouched, even when
//! the redelivered content conflicts with them. Ranges that reach
//! past the boundary still apply, and the sync layer keeps its own
//! exact-redelivery rule for the most recently applied event.

use toxicflow::booksync::{BookSync, DepthEvent, DepthOutcome, MergeOutcome, SnapshotData};
use toxicflow::oracle::{book_digest, oracle_digest, OracleBook};
use toxicflow::orderbook::{OrderBook, PriceLadder, SyncResult, TickFilter};

const BID_TICKS: i64 = 10_000_000_000; // 100.0 at the 1e-8 scale
const ASK_TICKS: i64 = 10_010_000_000; // 100.1 at the 1e-8 scale

fn book_at_10() -> OrderBook {
    let mut b = OrderBook::new();
    b.from_snapshot(&[(100.0, 5.0)], &[(100.1, 4.0)], 10);
    b
}

fn oracle_at_10() -> OracleBook {
    let mut b = OracleBook::new();
    b.from_snapshot(&[(100.0, 5.0)], &[(100.1, 4.0)], 10);
    b
}

fn ladder_at_10() -> PriceLadder {
    let mut l = PriceLadder::new(TickFilter::btc_usdt(), BID_TICKS, 2_000);
    l.from_snapshot_ticks(&[(BID_TICKS, 5.0)], &[(ASK_TICKS, 4.0)], 10);
    l
}

#[test]
fn conflicting_consumed_ranges_are_stale_and_leave_books_unchanged() {
    // Exact boundary: [10, 10] ends at the snapshot id.
    let mut b = book_at_10();
    assert_eq!(
        b.apply_diff(10, 10, &[(100.0, 99.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    assert_eq!(b.last_id, 10);
    assert_eq!(b.validity().stale_seen, 1);
    assert_eq!(b.validity().applied_events, 0);

    // Subrange ending at the boundary: [9, 10].
    let mut b = book_at_10();
    assert_eq!(
        b.apply_diff(9, 10, &[(100.0, 77.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    assert_eq!(b.last_id, 10);
    assert_eq!(b.validity().stale_seen, 1);
    assert_eq!(b.validity().applied_events, 0);

    // The oracle book follows the same boundary.
    let mut o = oracle_at_10();
    assert_eq!(
        o.apply_diff(10, 10, &[(100.0, 99.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(o.best_bid(), Some((100.0, 5.0)));
    let mut o = oracle_at_10();
    assert_eq!(
        o.apply_diff(9, 10, &[(100.0, 77.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(o.best_bid(), Some((100.0, 5.0)));
    assert_eq!(o.last_id, 10);
    assert_eq!(o.stale_seen(), 1);
    assert_eq!(o.applied_events(), 0);

    // So does the bounded ladder, on the tick entry point.
    let mut l = ladder_at_10();
    assert_eq!(
        l.apply_diff_ticks(10, 10, &[(BID_TICKS, 99.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(l.best_bid(), Some((100.0, 5.0)));
    let mut l = ladder_at_10();
    assert_eq!(
        l.apply_diff_ticks(9, 10, &[(BID_TICKS, 77.0)], &[]),
        SyncResult::Stale
    );
    assert_eq!(l.best_bid(), Some((100.0, 5.0)));
    assert_eq!(l.last_id, 10);
    assert_eq!(l.stale_seen(), 1);
    assert_eq!(l.applied_events(), 0);
}

#[test]
fn straddling_and_next_ranges_still_apply() {
    // Straddling the boundary: [10, 11] carries one new id.
    let mut b = book_at_10();
    assert_eq!(
        b.apply_diff(10, 11, &[(100.0, 9.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(b.best_bid(), Some((100.0, 9.0)));
    assert_eq!(b.last_id, 11);

    // The exact next update: [11, 11].
    let mut b = book_at_10();
    assert_eq!(
        b.apply_diff(11, 11, &[(100.0, 8.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(b.best_bid(), Some((100.0, 8.0)));
    assert_eq!(b.last_id, 11);

    // Oracle and ladder agree on both shapes.
    let mut o = oracle_at_10();
    assert_eq!(
        o.apply_diff(10, 11, &[(100.0, 9.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(o.last_id, 11);
    let mut o = oracle_at_10();
    assert_eq!(
        o.apply_diff(11, 11, &[(100.0, 8.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(o.last_id, 11);

    let mut l = ladder_at_10();
    assert_eq!(
        l.apply_diff_ticks(10, 11, &[(BID_TICKS, 9.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(l.last_id, 11);
    let mut l = ladder_at_10();
    assert_eq!(
        l.apply_diff_ticks(11, 11, &[(BID_TICKS, 8.0)], &[]),
        SyncResult::Applied
    );
    assert_eq!(l.last_id, 11);
}

#[test]
fn production_and_oracle_agree_across_the_boundary() {
    // One sequence crossing the boundary in every direction:
    // consumed exact range, consumed subrange, straddle, exact
    // next, then a redelivery of the now-consumed straddle tail.
    let steps: [(i64, i64, f64); 6] = [
        (10, 10, 99.0),
        (9, 10, 77.0),
        (10, 11, 9.0),
        (12, 12, 8.0),
        (11, 12, 66.0),
        (12, 13, 7.0),
    ];
    let mut prod = book_at_10();
    let mut oracle = oracle_at_10();
    for (u_first, u_last, qty) in steps {
        let r1 = prod.apply_diff(u_first, u_last, &[(100.0, qty)], &[]);
        let r2 = oracle.apply_diff(u_first, u_last, &[(100.0, qty)], &[]);
        assert_eq!(r1, r2, "outcome diverged on [{u_first}, {u_last}]");
        assert_eq!(
            book_digest(&prod),
            oracle_digest(&oracle),
            "digest diverged after [{u_first}, {u_last}]"
        );
    }
    assert_eq!(prod.best_bid(), Some((100.0, 7.0)));
    assert_eq!(prod.last_id, 13);
    assert_eq!(prod.validity().stale_seen, 3);
    assert_eq!(prod.validity().applied_events, 3);
}

#[test]
fn booksync_exact_redelivery_is_duplicate_and_conflict_resyncs() {
    let snap = SnapshotData::from_pairs(
        10,
        &[("100.0".to_string(), "5.0".to_string())],
        &[("100.1".to_string(), "4.0".to_string())],
    )
    .unwrap();
    let ev = |u_first: i64, u_last: i64, qty: f64| DepthEvent {
        event_ms: 1_700_000_000_000 + u_first,
        u_first,
        u_last,
        bids: vec![(10_000_000_000, qty)],
        asks: Vec::new(),
    };

    let mut sync = BookSync::new();
    assert_eq!(sync.on_depth(ev(11, 11, 6.0)), DepthOutcome::Buffered);
    let mut quotes = Vec::new();
    assert_eq!(
        sync.merge_snapshot(&snap, &mut quotes),
        MergeOutcome::Synced { applied: 1 }
    );
    assert_eq!(sync.book().best_bid(), Some((100.0, 6.0)));

    // Exact redelivery of the last applied event reports Duplicate
    // through the sync layer's idempotence guard, state unchanged,
    // so callers do not journal or quote it a second time.
    assert_eq!(sync.on_depth(ev(11, 11, 6.0)), DepthOutcome::Duplicate);
    assert_eq!(sync.book().best_bid(), Some((100.0, 6.0)));
    assert!(sync.is_synced());

    // The same range with different content still forces a resync.
    let out = sync.on_depth(ev(11, 11, 42.0));
    assert!(matches!(out, DepthOutcome::GapResync { .. }), "got {out:?}");
    assert!(!sync.is_synced());
    assert_eq!(sync.book().best_bid(), Some((100.0, 6.0)));
}
