//! A snapshot merge must not commit a crossed intermediate state.
//!
//! The live path treats a diff that would cross the synced book as a
//! gap and commits nothing. The merge path only checked the final
//! merged book, so a buffered sequence that crossed midway and
//! uncrossed by the last event committed anyway and emitted the
//! crossed touch as a recorded quote. The session reader rejects
//! crossed quotes, so one such quote made the whole recorded session
//! unreadable. The merge now applies the same per-event rule as the
//! live path: any crossed intermediate state refuses the merge and
//! asks for a fresher snapshot, with the buffer retained.

use toxicflow::booksync::{BookSync, DepthEvent, MergeOutcome, SnapshotData};
use toxicflow::oracle::OracleSync;
use toxicflow::recorder::Session;

fn ev(u: i64, bids: &[(f64, f64)], asks: &[(f64, f64)]) -> DepthEvent {
    DepthEvent {
        event_ms: 1_700_000_000_000 + u * 100,
        u_first: u,
        u_last: u,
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

fn snap(last_update_id: i64) -> SnapshotData {
    SnapshotData {
        last_update_id,
        bids: vec![(10_000_000_000, 5.0), (9_990_000_000, 3.0)],
        asks: vec![(10_010_000_000, 4.0), (10_020_000_000, 2.0)],
    }
}

/// Buffered replay that crosses at update 101 (bid 100.2 over the
/// 100.1 ask) and uncrosses at 102 (both asks lifted to 100.3).
fn crossing_buffer() -> Vec<DepthEvent> {
    vec![
        ev(101, &[(100.2, 1.0)], &[]),
        ev(102, &[], &[(100.1, 0.0), (100.2, 0.0), (100.3, 1.0)]),
    ]
}

#[test]
fn merge_refuses_a_crossed_intermediate_state() {
    let mut sync = BookSync::new();
    for e in crossing_buffer() {
        sync.on_depth(e);
    }
    let mut quotes = Vec::new();
    let mut applied = Vec::new();
    let outcome = sync.merge_snapshot_applied(&snap(100), &mut quotes, &mut applied);
    assert_eq!(outcome, MergeOutcome::Refetch);
    assert!(quotes.is_empty(), "no crossed quote may be emitted");
    assert!(applied.is_empty(), "a refused merge applies nothing");
    assert!(!sync.is_synced());
    assert_eq!(sync.buffered_len(), 2, "buffer retained for the refetch");
    assert!(sync.book().is_empty());
    assert_eq!(sync.book().last_id, -1);

    // A fresher snapshot that already covers the crossing sequence
    // merges cleanly: the buffered events are stale against it.
    let fresh = SnapshotData {
        last_update_id: 102,
        bids: vec![(10_020_000_000, 1.0), (10_000_000_000, 5.0)],
        asks: vec![(10_030_000_000, 1.0)],
    };
    let outcome = sync.merge_snapshot_applied(&fresh, &mut quotes, &mut applied);
    assert_eq!(outcome, MergeOutcome::Synced { applied: 0 });
    assert!(sync.is_synced());
    assert_eq!(sync.book().best_bid(), Some((100.2, 1.0)));
    assert_eq!(sync.book().best_ask(), Some((100.3, 1.0)));
}

#[test]
fn oracle_merge_refuses_the_same_crossed_intermediate_state() {
    let mut sync = OracleSync::new();
    for e in crossing_buffer() {
        sync.on_depth(e);
    }
    let mut quotes = Vec::new();
    assert_eq!(
        sync.merge_snapshot(&snap(100), &mut quotes),
        MergeOutcome::Refetch
    );
    assert!(quotes.is_empty());
    assert!(!sync.is_synced());
    assert_eq!(sync.buffered_len(), 2);
}

#[test]
fn recorder_merge_emits_no_crossed_quote() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let mut sess = Session::new();
        let depth = |u: i64, b: serde_json::Value, a: serde_json::Value| {
            serde_json::json!({
                "e": "depthUpdate",
                "E": 1_700_000_000_000i64 + u * 100,
                "U": u,
                "u": u,
                "b": b,
                "a": a,
            })
        };
        sess.on_depth(
            &depth(
                101,
                serde_json::json!([["100.2", "1.0"]]),
                serde_json::json!([]),
            ),
            "BTCUSDT",
        );
        sess.on_depth(
            &depth(
                102,
                serde_json::json!([]),
                serde_json::json!([["100.1", "0"], ["100.2", "0"], ["100.3", "1.0"]]),
            ),
            "BTCUSDT",
        );
        assert!(
            !sess.merge_snapshot_data(&snap(100)),
            "crossed intermediate state must refuse the merge"
        );
        assert!(sess.quotes().is_empty());
        assert!(!sess.is_synced());
    });
}
