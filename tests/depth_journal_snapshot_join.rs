//! Regression tests for the depth-journal snapshot join.
//!
//! The defect: a snapshot merge applied the buffered diffs to the
//! book and emitted their quotes, but journaled only the snapshot
//! record. The first journaled depth update therefore started past
//! the snapshot `last_update_id`, and a book reconstructed from
//! snapshot plus journal was wrong until stale levels happened to be
//! overwritten. These tests drive a synthetic session through
//! `Session` (buffered diffs, snapshot merge, live diffs, a gap and
//! a resync), journal it to real segment files, and then validate
//! and reconstruct from the journal alone.
//!
//! Clock alignment: the recorded quotes and the reconstructed quotes
//! both stamp the depth message event time (`E`), with no clock
//! conversion on either side, so the alignment tolerance is 0 ms:
//! quotes pair up at exactly equal `time_ms` and must then match at
//! the touch exactly.

use std::path::PathBuf;

use toxicflow::booksync::SnapshotData;
use toxicflow::recorder::Session;
use toxicflow::storage::{
    reconstruct_session, replay_journal, validate_journal_dir, validate_journal_records,
    JournalCore, JournalFileSink, JournalRecord, JournalSink,
};

const T0: i64 = 1_700_000_000_000;
/// Stated clock-alignment tolerance for quote comparison, in ms.
const CLOCK_TOLERANCE_MS: i64 = 0;

fn depth_json(
    event_ms: i64,
    u_first: i64,
    u_last: i64,
    bids: &[(&str, &str)],
    asks: &[(&str, &str)],
) -> serde_json::Value {
    let pairs = |lv: &[(&str, &str)]| {
        lv.iter()
            .map(|(p, q)| vec![p.to_string(), q.to_string()])
            .collect::<Vec<_>>()
    };
    serde_json::json!({
        "e": "depthUpdate",
        "E": event_ms,
        "U": u_first,
        "u": u_last,
        "b": pairs(bids),
        "a": pairs(asks),
    })
}

fn snapshot(last_update_id: i64, bids: &[(&str, &str)], asks: &[(&str, &str)]) -> SnapshotData {
    let conv = |lv: &[(&str, &str)]| {
        lv.iter()
            .map(|(p, q)| (p.to_string(), q.to_string()))
            .collect::<Vec<_>>()
    };
    SnapshotData::from_pairs(last_update_id, &conv(bids), &conv(asks)).unwrap()
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "toxicflow_depth_journal_{}_{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn journal_reconstructs_the_full_session_from_the_first_quote() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tmpdir("session");
        let journal_dir = dir.join("journal");
        let mut sink = JournalFileSink::create(&journal_dir).unwrap();
        let mut s = Session::new();
        s.begin_journal("synthetic-1", "BTCUSDT");

        // Buffered while the snapshot is outstanding: one event the
        // snapshot already covers, then the bridging updates. The
        // first bridging update straddles last_update_id = 100 and
        // the second removes the snapshot best ask and a bid level,
        // so a reconstruction missing the bridging updates keeps a
        // stale touch.
        s.on_depth(
            &depth_json(T0 - 100, 90, 95, &[("100.0", "99.0")], &[]),
            "BTCUSDT",
        );
        s.on_depth(
            &depth_json(T0, 98, 101, &[("100.0", "6.0")], &[]),
            "BTCUSDT",
        );
        s.on_depth(
            &depth_json(T0 + 100, 102, 103, &[("99.9", "0")], &[("100.1", "0")]),
            "BTCUSDT",
        );
        assert!(s.merge_snapshot_data(&snapshot(
            100,
            &[("100.0", "5.0"), ("99.9", "3.0")],
            &[("100.1", "4.0"), ("100.2", "2.0")],
        )));
        assert!(s.is_synced());

        // Live updates after the merge.
        s.on_depth(
            &depth_json(T0 + 200, 104, 104, &[("100.0", "7.0")], &[]),
            "BTCUSDT",
        );
        s.on_depth(
            &depth_json(T0 + 300, 105, 106, &[], &[("100.2", "1.0")]),
            "BTCUSDT",
        );

        // A gap drops the session back to syncing with the triggering
        // event retained; one more event buffers behind it, and the
        // resync snapshot merge must journal its bridging updates
        // exactly like the first merge.
        s.on_depth(
            &depth_json(T0 + 400, 120, 121, &[("100.0", "8.0")], &[]),
            "BTCUSDT",
        );
        assert!(!s.is_synced());
        s.on_depth(
            &depth_json(T0 + 500, 122, 122, &[], &[("100.15", "3.0")]),
            "BTCUSDT",
        );
        assert!(s.merge_snapshot_data(&snapshot(
            119,
            &[("100.0", "5.0"), ("99.8", "3.0")],
            &[("100.1", "4.0"), ("100.3", "2.0")],
        )));
        assert!(s.is_synced());
        s.on_depth(
            &depth_json(T0 + 600, 123, 123, &[("100.0", "0")], &[]),
            "BTCUSDT",
        );

        let recorded: Vec<(i64, f64, f64, f64, f64)> = s
            .quotes()
            .iter()
            .map(|q| (q.time_ms, q.bid_px, q.bid_sz, q.ask_px, q.ask_sz))
            .collect();
        assert_eq!(recorded.len(), 7);
        s.finish_journal(&mut sink).unwrap();
        drop(sink);

        // The journal directory validates end to end, with segment
        // hashes and row counts for the capture log.
        let report = validate_journal_dir(&journal_dir).unwrap();
        assert!(report.is_valid(), "violations: {:?}", report.violations);
        assert_eq!(report.session_id.as_deref(), Some("synthetic-1"));
        assert_eq!(report.snapshots, 2);
        assert_eq!(report.depth_records, 7);
        assert!(!report.segments.is_empty());
        let segment_rows: u64 = report.segments.iter().map(|seg| seg.rows).sum();
        assert_eq!(segment_rows, report.records);
        for seg in &report.segments {
            assert_eq!(seg.sha256.len(), 64);
            assert!(seg.sha256.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert!(report.render_log().starts_with("journal_validation: ok\n"));

        // Every snapshot is followed by a depth record that straddles
        // it, the bridging updates are journaled in buffer order, and
        // the snapshot-covered event is not journaled at all.
        let replay = replay_journal(&journal_dir).unwrap();
        let mut pending_snapshot: Option<i64> = None;
        let mut depth_ids: Vec<(i64, i64)> = Vec::new();
        for record in &replay.records {
            match record {
                JournalRecord::Snapshot { last_update_id, .. } => {
                    pending_snapshot = Some(*last_update_id);
                }
                JournalRecord::Depth {
                    u_first, u_last, ..
                } => {
                    if let Some(snap_id) = pending_snapshot.take() {
                        assert!(
                            *u_first <= snap_id + 1 && snap_id < *u_last,
                            "first depth [{u_first}, {u_last}] must straddle \
                             last_update_id {snap_id}"
                        );
                    }
                    depth_ids.push((*u_first, *u_last));
                }
                _ => {}
            }
        }
        assert_eq!(
            depth_ids,
            vec![
                (98, 101),
                (102, 103),
                (104, 104),
                (105, 106),
                (120, 121),
                (122, 122),
                (123, 123),
            ]
        );

        // Reconstruction from the journal alone reproduces every
        // recorded quote, from the first one on, at the stated
        // clock-alignment tolerance.
        let (_trades, quotes) = reconstruct_session(&replay.records).unwrap();
        assert_eq!(quotes.len(), recorded.len());
        for (recon, rec) in quotes.iter().zip(recorded.iter()) {
            assert!(
                (recon.time_ms - rec.0).abs() <= CLOCK_TOLERANCE_MS,
                "quote time {} vs recorded {}",
                recon.time_ms,
                rec.0
            );
            assert_eq!(
                (recon.bid_px, recon.bid_sz, recon.ask_px, recon.ask_sz),
                (rec.1, rec.2, rec.3, rec.4),
                "touch at {} must match the recorded session",
                rec.0
            );
        }
        // The first quote is the one the old journal lost: it comes
        // from the first bridging update, before any live update.
        assert_eq!(quotes[0].time_ms, T0);
        assert_eq!((quotes[0].bid_px, quotes[0].bid_sz), (100.0, 6.0));

        std::fs::remove_dir_all(&dir).unwrap();
    });
}

#[test]
fn failed_merge_journals_nothing() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = tmpdir("failed");
        let journal_dir = dir.join("journal");
        let mut sink = JournalFileSink::create(&journal_dir).unwrap();
        let mut s = Session::new();
        s.begin_journal("synthetic-failed", "BTCUSDT");
        // The buffered stream starts past the snapshot: no straddle,
        // so the merge refuses and journals nothing.
        s.on_depth(
            &depth_json(T0, 201, 202, &[("100.0", "6.0")], &[]),
            "BTCUSDT",
        );
        assert!(!s.merge_snapshot_data(&snapshot(100, &[("100.0", "5.0")], &[("100.1", "4.0")],)));
        s.finish_journal(&mut sink).unwrap();
        drop(sink);
        let replay = replay_journal(&journal_dir).unwrap();
        let kinds: Vec<&str> = replay.records.iter().map(|r| r.kind_str()).collect();
        assert_eq!(kinds, vec!["session_start", "session_end"]);
        std::fs::remove_dir_all(&dir).unwrap();
    });
}

#[test]
fn validation_flags_a_gapped_legacy_journal() {
    // The pre-fix journal shape: snapshot, then a first depth record
    // starting well past it. Validation must name the join gap
    // instead of passing the journal.
    let records = vec![
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(100.0, 5.0)],
            asks: vec![(100.1, 4.0)],
        },
        JournalRecord::Depth {
            time_ms: T0,
            u_first: 204,
            u_last: 210,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        },
        JournalRecord::Depth {
            time_ms: T0 + 100,
            u_first: 215,
            u_last: 215,
            bids: vec![],
            asks: vec![(100.1, 3.0)],
        },
        JournalRecord::SessionEnd { records: 4 },
    ];
    let violations = validate_journal_records(&records);
    assert_eq!(violations.len(), 2, "violations: {violations:?}");
    assert!(
        violations[0].contains("does not straddle last_update_id 100")
            && violations[0].contains("103 update ids missing"),
        "got: {}",
        violations[0]
    );
    assert!(
        violations[1].contains("depth update id gap"),
        "got: {}",
        violations[1]
    );
}

#[test]
fn validation_flags_overflow_and_missing_session_end() {
    let records = vec![
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(100.0, 5.0)],
            asks: vec![(100.1, 4.0)],
        },
        JournalRecord::Depth {
            time_ms: T0,
            u_first: 101,
            u_last: 101,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        },
        JournalRecord::Overflow { dropped: 3 },
    ];
    let violations = validate_journal_records(&records);
    assert_eq!(violations.len(), 2, "violations: {violations:?}");
    assert!(violations[0].contains("overflow"), "got: {}", violations[0]);
    assert!(
        violations[1].contains("no session_end"),
        "got: {}",
        violations[1]
    );
}

#[test]
fn directory_validation_reports_hashes_even_when_invalid() {
    // A gapped journal written through the real segment sink:
    // validation fails it, and the per-segment hash and row count
    // are still reported for the capture log.
    let dir = tmpdir("gapped_dir");
    let journal_dir = dir.join("journal");
    let mut sink = JournalFileSink::create(&journal_dir).unwrap();
    let mut core = JournalCore::new("synthetic-gapped", 2, 4);
    for record in [
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(100.0, 5.0)],
            asks: vec![(100.1, 4.0)],
        },
        JournalRecord::Depth {
            time_ms: T0,
            u_first: 260,
            u_last: 260,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        },
        JournalRecord::SessionEnd { records: 3 },
    ] {
        core.append(record);
        while let Some(batch) = core.take_batch() {
            sink.write_batch(&batch).unwrap();
        }
    }
    if let Some(batch) = core.finish() {
        sink.write_batch(&batch).unwrap();
    }
    drop(sink);

    let report = validate_journal_dir(&journal_dir).unwrap();
    assert!(!report.is_valid());
    assert_eq!(report.records, 4);
    assert_eq!(report.segments.len(), 2);
    assert_eq!(report.segments[0].rows, 2);
    assert_eq!(report.segments[0].sha256.len(), 64);
    assert!(
        report
            .violations
            .iter()
            .any(|v| v.contains("does not straddle last_update_id 100")),
        "violations: {:?}",
        report.violations
    );
    let log = report.render_log();
    assert!(log.starts_with("journal_validation: FAILED\n"));
    assert!(log.contains("segment seg-000000.parquet sha256="));
    std::fs::remove_dir_all(&dir).unwrap();
}
