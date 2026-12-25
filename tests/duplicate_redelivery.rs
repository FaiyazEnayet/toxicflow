//! An exact redelivery of the last applied depth event must be
//! idempotent end to end, not only inside the book.
//!
//! The sync machine recognised the redelivery and left the book
//! unchanged, but reported it as `Applied`, so the recorder treated
//! it as a fresh event: every redelivery appended another journal
//! depth record and another recorded quote at the same timestamp.
//! The live session file and the journal then disagreed, since
//! journal replay classifies the duplicate depth record as stale
//! and emits no second quote, and the duplicated quotes double
//! counted one touch in quote counts and depth means. The sync
//! machine now reports `Duplicate`, and the recorder journals and
//! quotes only genuinely applied events.

use toxicflow::booksync::{BookSync, DepthEvent, DepthOutcome, MergeOutcome, SnapshotData};
use toxicflow::oracle::OracleSync;
use toxicflow::recorder::Session;
use toxicflow::storage::{JournalBatch, JournalSink, StorageError};

fn ev(u: i64, qty: f64) -> DepthEvent {
    DepthEvent {
        event_ms: 1_700_000_000_000 + u * 100,
        u_first: u,
        u_last: u,
        bids: vec![(10_000_000_000, qty)],
        asks: Vec::new(),
    }
}

fn snap() -> SnapshotData {
    SnapshotData {
        last_update_id: 100,
        bids: vec![(10_000_000_000, 5.0), (9_990_000_000, 3.0)],
        asks: vec![(10_010_000_000, 4.0), (10_020_000_000, 2.0)],
    }
}

#[test]
fn exact_redelivery_reports_duplicate_and_changes_nothing() {
    let mut sync = BookSync::new();
    sync.on_depth(ev(101, 6.0));
    let mut quotes = Vec::new();
    assert_eq!(
        sync.merge_snapshot(&snap(), &mut quotes),
        MergeOutcome::Synced { applied: 1 }
    );
    assert_eq!(sync.on_depth(ev(102, 7.0)), DepthOutcome::Applied);
    let levels = sync.book().bid_levels();
    let validity = sync.book().validity();
    for _ in 0..3 {
        assert_eq!(sync.on_depth(ev(102, 7.0)), DepthOutcome::Duplicate);
    }
    assert!(sync.is_synced());
    assert_eq!(sync.book().bid_levels(), levels);
    assert_eq!(sync.book().last_id, 102);
    assert_eq!(
        sync.book().validity().applied_events,
        validity.applied_events
    );
    // The next genuine event still applies normally.
    assert_eq!(sync.on_depth(ev(103, 8.0)), DepthOutcome::Applied);
    assert_eq!(sync.book().best_bid(), Some((100.0, 8.0)));
}

#[test]
fn oracle_reports_the_same_duplicate_outcome() {
    let mut sync = OracleSync::new();
    sync.on_depth(ev(101, 6.0));
    let mut quotes = Vec::new();
    assert_eq!(
        sync.merge_snapshot(&snap(), &mut quotes),
        MergeOutcome::Synced { applied: 1 }
    );
    assert_eq!(sync.on_depth(ev(102, 7.0)), DepthOutcome::Applied);
    assert_eq!(sync.on_depth(ev(102, 7.0)), DepthOutcome::Duplicate);
    assert!(sync.is_synced());
    assert_eq!(sync.book().best_bid(), Some((100.0, 7.0)));
}

#[derive(Default)]
struct MemorySink {
    kinds: Vec<&'static str>,
}

impl JournalSink for MemorySink {
    fn write_batch(&mut self, batch: &JournalBatch) -> Result<(), StorageError> {
        for entry in &batch.entries {
            self.kinds.push(entry.record.kind_str());
        }
        Ok(())
    }
}

#[test]
fn recorder_journals_and_quotes_a_redelivery_once() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let mut sess = Session::new();
        sess.begin_journal("sess-dup", "BTCUSDT");
        let depth = |u: i64, qty: &str| {
            serde_json::json!({
                "e": "depthUpdate",
                "E": 1_700_000_000_000i64 + u * 100,
                "U": u,
                "u": u,
                "b": [["100.0", qty]],
                "a": [],
            })
        };
        sess.on_depth(&depth(101, "6.0"), "BTCUSDT");
        assert!(sess.merge_snapshot_data(&snap()));
        assert_eq!(sess.quotes().len(), 1);
        sess.on_depth(&depth(102, "7.0"), "BTCUSDT");
        // Two exact redeliveries of update 102.
        sess.on_depth(&depth(102, "7.0"), "BTCUSDT");
        sess.on_depth(&depth(102, "7.0"), "BTCUSDT");
        assert_eq!(
            sess.quotes().len(),
            2,
            "one quote per applied event, redeliveries add none"
        );
        let mut sink = MemorySink::default();
        sess.finish_journal(&mut sink).unwrap();
        assert_eq!(
            sink.kinds,
            vec!["session_start", "snapshot", "depth", "depth", "session_end"],
            "journal holds each applied depth event exactly once"
        );
    });
}
