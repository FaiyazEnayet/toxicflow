//! Stage 3 A4: shadow-only online drift and calibration monitor.
//!
//! End-to-end on files: a synthetic journal in JSON-lines form plus a
//! `fold_models.json` written by the N4 ledger writer, through the
//! read-only loader and the monitor runner. The monitor never places
//! orders: it only reads files and reports a quality state.

use toxicflow::online::{run_monitor, QualityState, ReadOnlyModel, LIVE_REPLAY_TOL};
use toxicflow::predict::{build_dataset, walk_forward_detailed, write_prediction_ledger};
use toxicflow::replay::replay;
use toxicflow::storage::{load_journal_jsonl, JournalRecord};

/// Deterministic xorshift, so the fixture journal is identical on
/// every run.
fn rng(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state as f64) / (u64::MAX as f64) - 0.5
}

/// A fixed synthetic journal: one snapshot, then one depth update per
/// second with a mid random walk on 0.01 ticks, plus two trades per
/// second. `gap_at` skips one depth update id at that bar, which the
/// replay engine reports as a sequence gap (a corrupt source).
/// `n_bars` counts 10 s bars; quotes arrive every second.
fn synth_journal(n_bars: usize, gap_at: Option<usize>) -> Vec<JournalRecord> {
    let t0: i64 = 1_700_000_000_000;
    let mut records = vec![JournalRecord::SessionStart {
        symbol: "BTCUSDT".to_string(),
    }];
    records.push(JournalRecord::Snapshot {
        last_update_id: 100,
        bids: vec![(100.0, 5.0), (99.9, 3.0)],
        asks: vec![(100.1, 4.0), (100.2, 2.0)],
    });
    let mut s: u64 = 0xA4A4_0101_0000_0001;
    let mut mid: f64 = 100.0;
    let mut prev_bid = 100.0;
    let mut prev_ask = 100.1;
    let mut next_id: i64 = 101;
    let mut first = true;
    for bar in 0..n_bars {
        for sec in 0..10 {
            let t = t0 + (bar * 10 + sec) as i64 * 1000;
            // Mid random walk, one tick at a time, kept in bounds.
            let step = if rng(&mut s) > 0.0 { 0.01 } else { -0.01 };
            mid = (mid + step).clamp(99.5, 100.5);
            let bid = ((mid - 0.05) * 100.0).round() / 100.0;
            let ask = ((mid + 0.05) * 100.0).round() / 100.0;
            // Skip one update id at the gap bar: the engine must
            // report a sequence gap instead of silently continuing.
            if gap_at == Some(bar) && sec == 5 {
                next_id += 1;
                continue;
            }
            let mut bids = vec![(bid, 5.0)];
            let mut asks = vec![(ask, 4.0)];
            if first {
                // Clear the snapshot's levels so only the current
                // touch ever defines the mid: the deeper levels and
                // the snapshot's own touch.
                bids.push((99.9, 0.0));
                bids.push((100.0, 0.0));
                asks.push((100.2, 0.0));
                asks.push((100.1, 0.0));
                first = false;
            } else {
                // Remove the previous touch levels (qty 0).
                if prev_bid != bid {
                    bids.push((prev_bid, 0.0));
                }
                if prev_ask != ask {
                    asks.push((prev_ask, 0.0));
                }
            }
            prev_bid = bid;
            prev_ask = ask;
            records.push(JournalRecord::Depth {
                time_ms: t,
                u_first: next_id,
                u_last: next_id,
                bids,
                asks,
            });
            next_id += 1;
            for k in 0..2 {
                // Prices are quantized to the 0.01 tick, as an
                // exchange would print them: the raw f64 random
                // walk lands one ulp off a short decimal (e.g.
                // 99.97999999999999), and serde_json without the
                // float_roundtrip feature parses such 17-digit
                // decimals one ulp off, so an unquantized price
                // does not survive the JSON-lines round-trip.
                let price = (mid * 100.0).round() / 100.0;
                records.push(JournalRecord::Trade {
                    time_ms: t + 100 + k as i64 * 100,
                    price,
                    qty: 0.05,
                    is_buyer_maker: (bar + sec + k) % 2 == 0,
                });
            }
        }
    }
    records.push(JournalRecord::SessionEnd {
        records: records.len() as u64,
    });
    records
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("toxicflow_a4_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fnv1a_checksum(payload: &str) -> u64 {
    // The shared journal checksum rule (storage::record_checksum):
    // FNV-1a-64 over the canonical payload bytes. Reimplemented
    // here because the helper is private; the loader re-checks it,
    // so a wrong constant fails loudly instead of silently.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in payload.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn record_time_ms(record: &JournalRecord) -> i64 {
    match record {
        JournalRecord::Depth { time_ms, .. } | JournalRecord::Trade { time_ms, .. } => {
            *time_ms
        }
        _ => 0,
    }
}

/// Write the journal in the JSON-lines form `load_journal_jsonl`
/// reads: one row per record with its sequence number, session id,
/// kind, timestamp, and payload checksum. The payload is the same
/// canonical JSON the parquet journal stores.
fn write_jsonl(path: &std::path::Path, records: &[JournalRecord]) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).unwrap();
    for (seq, r) in records.iter().enumerate() {
        let payload = serde_json::to_string(r).unwrap();
        let row = serde_json::json!({
            "seq": seq,
            "session_id": "a4-fixture",
            "kind": r.kind_str(),
            "time_ms": record_time_ms(r),
            "checksum": fnv1a_checksum(&payload) as i64,
            "payload": payload,
        });
        writeln!(f, "{row}").unwrap();
    }
}

/// Fit a fold model on the synthetic session and persist it with the
/// N4 ledger writer, exactly as the export path does.
fn fit_and_persist(dir: &std::path::Path, records: &[JournalRecord]) -> std::path::PathBuf {
    let outcome = replay(records);
    assert!(
        matches!(outcome.validity, toxicflow::replay::Validity::Valid),
        "fixture journal must replay valid"
    );
    let ds = build_dataset(&outcome.quotes, &outcome.trades, 10_000, 3)
        .expect("fixture dataset builds");
    assert!(ds.len() >= 150, "fixture too short: {} rows", ds.len());
    let detail = walk_forward_detailed(&ds, 4, 3).expect("walk-forward fits");
    let run = dir.join("run");
    let (models_path, _) =
        write_prediction_ledger(&run, &detail, 10_000, 1_700_000_000_000).unwrap();
    models_path
}

#[test]
fn a4_monitor_on_files_is_healthy_and_matches_replay() {
    let dir = tmp_dir("files");
    let records = synth_journal(250, None);
    let journal_path = dir.join("journal.jsonl");
    write_jsonl(&journal_path, &records);
    // The journal round-trips through the loader record for record.
    // (Compared element-wise so a mismatch names the record instead
    // of dumping both 7,502-record vectors.)
    let loaded = load_journal_jsonl(&journal_path).unwrap();
    assert_eq!(loaded.len(), records.len(), "round-trip changed record count");
    for (i, (got, want)) in loaded.iter().zip(records.iter()).enumerate() {
        assert_eq!(got, want, "round-trip changed record {i}");
    }

    let models_path = fit_and_persist(&dir, &records);
    let model = ReadOnlyModel::from_file(&models_path, 0).expect("read-only model loads");
    assert_eq!(model.horizon_bars, 3);

    let report = run_monitor(&loaded, &model, 10_000, 0.05);
    assert_eq!(report.n_prefixes_compared, 100);
    assert!(
        report.max_live_replay_diff < LIVE_REPLAY_TOL,
        "live vs replay diff {} exceeds {LIVE_REPLAY_TOL}",
        report.max_live_replay_diff
    );
    assert!(report.n_matured > 100, "too few matured labels");
    assert!(report.brier.is_some());
    assert_eq!(
        report.state,
        QualityState::Healthy {
            brier: report.brier.unwrap(),
            n_matured: report.n_matured,
        },
        "clean fixture must assess Healthy, got {:?}",
        report.state
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a4_monitor_on_corrupt_journal_is_unreliable() {
    let dir = tmp_dir("corrupt");
    let clean = synth_journal(250, None);
    let models_path = fit_and_persist(&dir, &clean);
    let model = ReadOnlyModel::from_file(&models_path, 0).expect("read-only model loads");

    // Same session, but one depth update id skipped at bar 100: the
    // source is corrupt, so the monitor must say Unreliable, never
    // drift, no matter what the calibration looks like.
    let corrupt = synth_journal(250, Some(100));
    let outcome = replay(&corrupt);
    assert!(
        !outcome.resyncs.is_empty(),
        "gap fixture must produce a resync"
    );
    let report = run_monitor(&corrupt, &model, 10_000, 0.05);
    assert!(
        matches!(report.state, QualityState::Unreliable { .. }),
        "corrupt source must assess Unreliable, got {:?}",
        report.state
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
