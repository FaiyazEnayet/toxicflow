//! P5 part 2 independent-oracle tests: hand-computed scoring,
//! leave-one-session-out isolation, the frozen selection rule, exact
//! sign-flip known answers, regime median splits, and revalidation
//! of the committed results artifact against the part 1 manifest.

use toxicflow::predict::Bar;
use toxicflow::session_study::{
    heterogeneity, records_from_manifest_json, validate_manifest, Partition, SessionBaseline,
    SessionRecord, P5_CONFIRMATION_SESSIONS,
};
use toxicflow::session_transfer::{
    leave_one_session_out, regime_groups, score_probabilities, select_candidate, sign_flip_p_value,
    summarize_diffs, Candidate, SessionBars, SessionScores,
};

fn bar(ofi: f64, target: u8) -> Bar {
    Bar {
        time_ms: 0,
        ofi,
        ofi_z: ofi,
        imbalance: 0.0,
        spread_z: 0.0,
        spread_degenerate: false,
        signed_vol: ofi,
        target,
    }
}

fn record(id: &str, t0_ms: i64, partition: Partition) -> SessionRecord {
    SessionRecord {
        id: id.to_string(),
        symbol: "BTCUSDT".to_string(),
        t0_ms,
        t1_ms: t0_ms + 1_800_000,
        n_trades: 100,
        n_quotes: 100,
        resyncs: 1,
        trades_sha256: "a".repeat(64),
        trades_bytes: 10,
        quotes_sha256: "b".repeat(64),
        quotes_bytes: 10,
        meta_sha256: "c".repeat(64),
        meta_bytes: 10,
        partition,
    }
}

fn session(id: &str, t0_ms: i64, signal: f64, rows: usize) -> SessionBars {
    // Target follows the sign of the signal feature exactly.
    let bars = (0..rows)
        .map(|i| {
            let value = if i % 2 == 0 { signal } else { -signal };
            bar(value, u8::from(value > 0.0))
        })
        .collect();
    SessionBars {
        record: record(id, t0_ms, Partition::Development),
        bars,
        excluded_pre_quote_trades: 0,
    }
}

#[test]
fn stage3_toxicflow_5_part_2_scoring_known_answer() {
    // Hand-computed: predictions [1, 0, 1, 0] against targets
    // [1, 0, 0, 0] give accuracy 3/4, majority (label 0) accuracy
    // 3/4, paired diff 0, balanced accuracy (1 + 2/3) / 2.
    let scores = score_probabilities("s", &[0.9, 0.1, 0.8, 0.4], &[1, 0, 0, 0], 0);
    assert_eq!(scores.n, 4);
    assert_eq!(scores.n_pos, 1);
    assert!((scores.accuracy - 0.75).abs() < 1e-12);
    assert!((scores.majority_accuracy - 0.75).abs() < 1e-12);
    assert!(scores.paired_diff.abs() < 1e-12);
    assert!((scores.balanced_accuracy - (1.0 + 2.0 / 3.0) / 2.0).abs() < 1e-12);
    let expected_brier = (0.01 + 0.01 + 0.64 + 0.16) / 4.0;
    assert!((scores.brier - expected_brier).abs() < 1e-12);
}

#[test]
fn stage3_toxicflow_5_part_2_loso_learns_across_sessions() {
    // Three sessions share one exact signal rule; the held session
    // must be scored near perfectly by a model that never saw it,
    // and clearly ahead of the majority prior.
    let day = 86_400_000;
    let development = vec![
        session("a", 0, 2.0, 60),
        session("b", day, 3.0, 60),
        session("c", 2 * day, 1.5, 60),
    ];
    let results = leave_one_session_out(&development);
    assert_eq!(results.len(), 3);
    for result in &results {
        assert!(result.loso.accuracy > 0.95, "{:?}", result.loso);
        assert!(result.loso.paired_diff > 0.4, "{:?}", result.loso);
        assert_eq!(result.loso.n, 60);
    }
}

#[test]
fn stage3_toxicflow_5_part_2_selection_rule_freezes_on_development() {
    let ahead = summarize_diffs(&[scores("a", 0.10), scores("b", 0.02)]);
    assert_eq!(select_candidate(&ahead), Candidate::PooledLogistic);
    let behind = summarize_diffs(&[scores("a", -0.10), scores("b", 0.02)]);
    assert_eq!(select_candidate(&behind), Candidate::MajorityPrior);
    let tied = summarize_diffs(&[scores("a", 0.05), scores("b", -0.05)]);
    assert_eq!(select_candidate(&tied), Candidate::MajorityPrior);
}

fn scores(id: &str, paired_diff: f64) -> SessionScores {
    SessionScores {
        id: id.to_string(),
        n: 100,
        n_pos: 50,
        accuracy: 0.5 + paired_diff,
        balanced_accuracy: 0.5,
        brier: 0.25,
        log_loss: 0.69,
        majority_accuracy: 0.5,
        paired_diff,
    }
}

#[test]
fn stage3_toxicflow_5_part_2_sign_flip_known_answers() {
    // All four diffs positive and equal: only the two all-same-sign
    // assignments reach the observed sum, p = 2/16.
    assert!((sign_flip_p_value(&[0.1, 0.1, 0.1, 0.1]) - 0.125).abs() < 1e-12);
    // Perfectly cancelling diffs: every assignment is at least as
    // extreme as zero, p = 1.
    assert!((sign_flip_p_value(&[0.1, -0.1]) - 1.0).abs() < 1e-12);
    // One session can never be significant two-sided.
    assert!((sign_flip_p_value(&[0.5]) - 1.0).abs() < 1e-12);
}

#[test]
fn stage3_toxicflow_5_part_2_regime_median_splits() {
    let day = 86_400_000;
    // 2026-11-01 was a Sunday; start sessions on consecutive days
    // from a known Sunday epoch (2026-11-01T01:36Z).
    let sunday = 1_793_496_960_000;
    let development: Vec<SessionBars> = (0..4)
        .map(|i| session(&format!("s{i}"), sunday + i * day, 2.0, 60))
        .collect();
    let baselines: Vec<SessionBaseline> = (0..4)
        .map(|i| SessionBaseline {
            id: format!("s{i}"),
            duration_s: 1800.0,
            trade_rate_per_s: (i + 1) as f64,
            volume_btc: 1.0,
            signed_imbalance: 0.0,
            mean_spread_bps: (i + 1) as f64,
            median_spread_bps: (i + 1) as f64,
            realized_vol_bps: (i + 1) as f64,
            hourly_vol_bps: (i + 1) as f64 * 10.0,
            mid_change_bps: 0.0,
            max_quote_gap_ms: 100.0,
            quote_coverage: 1.0,
            resyncs: 1,
        })
        .collect();
    let results = leave_one_session_out(&development);
    let groups = regime_groups(&development, &baselines, &results);
    let vol: Vec<_> = groups
        .iter()
        .filter(|g| g.quantity == "hourly_vol_bps")
        .collect();
    assert_eq!(vol.len(), 2);
    assert_eq!(vol[0].sessions, 2);
    assert_eq!(vol[1].sessions, 2);
    let weekday: Vec<_> = groups
        .iter()
        .filter(|g| g.quantity == "weekday_start")
        .collect();
    assert_eq!(weekday.len(), 2);
    assert_eq!(weekday[0].group, "sunday");
    assert_eq!(weekday[0].sessions, 1);
    assert_eq!(weekday[1].sessions, 3);
}

#[test]
fn stage3_toxicflow_5_part_2_committed_results_revalidate() {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../experiments/p5/manifest.json")).unwrap();
    let records = records_from_manifest_json(&manifest).unwrap();
    validate_manifest(&records, P5_CONFIRMATION_SESSIONS).unwrap();

    let results: serde_json::Value =
        serde_json::from_str(include_str!("../experiments/p5/results.json")).unwrap();
    assert_eq!(results["schema"], "toxicflow.p5-results/v1");
    assert_eq!(results["confirmation"]["reads"], 1);

    // Every scored session is a manifest session, in manifest order,
    // carrying the manifest checksums; partitions match part 1.
    let development = results["development"]["sessions"].as_array().unwrap();
    let confirmation = results["confirmation"]["sessions"].as_array().unwrap();
    assert_eq!(development.len(), 20);
    assert_eq!(confirmation.len(), P5_CONFIRMATION_SESSIONS);
    for (rows, expected) in [
        (development, Partition::Development),
        (confirmation, Partition::Confirmation),
    ] {
        for row in rows {
            let record = records
                .iter()
                .find(|r| r.id == row["id"].as_str().unwrap())
                .expect("scored session is in the manifest");
            assert_eq!(record.partition, expected);
            assert_eq!(row["trades_sha256"].as_str().unwrap(), record.trades_sha256);
            assert_eq!(row["quotes_sha256"].as_str().unwrap(), record.quotes_sha256);
            assert!(row["n"].as_u64().unwrap() > 0);
        }
    }

    // Summaries recompute from their own per-session rows.
    for section in ["development", "confirmation"] {
        let rows = results[section]["sessions"].as_array().unwrap();
        let diffs: Vec<f64> = rows
            .iter()
            .map(|r| r["paired_diff"].as_f64().unwrap())
            .collect();
        let summary = &results[section]["summary"];
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        assert!((summary["mean_paired_diff"].as_f64().unwrap() - mean).abs() < 1e-12);
        let spread = heterogeneity(&diffs);
        let stored = &summary["paired_diff_heterogeneity"];
        assert!((stored["min"].as_f64().unwrap() - spread.min).abs() < 1e-12);
        assert!((stored["max"].as_f64().unwrap() - spread.max).abs() < 1e-12);
        assert!((stored["median"].as_f64().unwrap() - spread.median).abs() < 1e-12);
        let ahead = diffs.iter().filter(|&&d| d > 0.0).count();
        assert_eq!(summary["sessions_ahead"].as_u64().unwrap(), ahead as u64);
        let p = sign_flip_p_value(&diffs);
        assert!((summary["sign_flip_p"].as_f64().unwrap() - p).abs() < 1e-12);
    }

    // The frozen candidate follows the declared rule on the
    // development mean, and the frozen model trained on development
    // sessions only.
    let development_mean = results["development"]["summary"]["mean_paired_diff"]
        .as_f64()
        .unwrap();
    let expected = if development_mean > 0.0 {
        "pooled_logistic"
    } else {
        "majority_prior"
    };
    assert_eq!(results["frozen_candidate"]["candidate"], expected);
    assert_eq!(results["frozen_candidate"]["train_sessions"], 20);
    assert_eq!(
        results["frozen_candidate"]["weights"]
            .as_array()
            .unwrap()
            .len(),
        6
    );

    // Regime groups cover the development sessions exactly once per
    // quantity.
    let groups = results["development"]["regime_groups"].as_array().unwrap();
    for quantity in ["hourly_vol_bps", "trade_rate_per_s", "mean_spread_bps"] {
        let covered: u64 = groups
            .iter()
            .filter(|g| g["quantity"] == quantity)
            .map(|g| g["sessions"].as_u64().unwrap())
            .sum();
        assert_eq!(covered, 20, "{quantity}");
    }
}
