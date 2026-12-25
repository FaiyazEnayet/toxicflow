//! Stage 3 toxicflow P5 part 1: multi-session source contract,
//! baseline capture, and independent oracle.
//!
//! The oracle fixtures are hand-computed: known calendar facts, a
//! four-quote session whose spread, volatility, imbalance, and gaps
//! are worked out in the test, and heterogeneity of a known sample.
//! The committed artifacts under `experiments/p5/` are then checked
//! against the same library rules, including that no confirmation
//! session appears in the baseline capture.

use std::path::{Path, PathBuf};

use serde_json::Value;
use toxicflow::metrics::{Quote, Trade};
use toxicflow::session_study::{
    assign_partitions, heterogeneity, median, records_from_manifest_json, regime_coverage,
    session_baseline, validate_manifest, weekday, weekday_name, Partition, SessionRecord,
    P5_CONFIRMATION_SESSIONS, P5_SYMBOL,
};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn record(id: &str, t0_ms: i64, partition: Partition) -> SessionRecord {
    // Distinct, well-formed checksums derived from the id length so
    // fixture records never collide by accident.
    let seed = format!("{:02x}", id.len());
    SessionRecord {
        id: id.to_string(),
        symbol: P5_SYMBOL.to_string(),
        t0_ms,
        t1_ms: t0_ms + 1_800_000,
        n_trades: 1_000,
        n_quotes: 18_000,
        resyncs: 1,
        trades_sha256: seed.repeat(32),
        trades_bytes: 100,
        quotes_sha256: "ab".repeat(32),
        quotes_bytes: 200,
        meta_sha256: "cd".repeat(32),
        meta_bytes: 206,
        partition,
    }
}

fn fixture_records() -> Vec<SessionRecord> {
    // Four sessions two days apart starting 2026-10-30T14:36:26.961Z,
    // a Friday. Confirmation count 1 for the fixture.
    let start = 1_793_370_986_961_i64;
    let day = 86_400_000_i64;
    let mut records = vec![
        record("session-a", start, Partition::Development),
        record("session-bb", start + 2 * day, Partition::Development),
        record("session-ccc", start + 4 * day, Partition::Development),
        record("session-dddd", start + 6 * day, Partition::Development),
    ];
    assign_partitions(&mut records, 1);
    records
}

#[test]
fn stage3_toxicflow_5_part_1_calendar_oracle() {
    // 1970-01-01 was a Thursday.
    assert_eq!(weekday_name(weekday(0)), "Thursday");
    // 2026-10-30 was a Friday; 2026-11-01 was a Sunday.
    assert_eq!(weekday_name(weekday(1_793_370_986_961)), "Friday");
    assert_eq!(weekday_name(weekday(1_793_565_558_338)), "Sunday");
}

#[test]
fn stage3_toxicflow_5_part_1_partition_is_chronological_suffix() {
    let records = fixture_records();
    let partitions: Vec<Partition> = records.iter().map(|r| r.partition).collect();
    assert_eq!(
        partitions,
        vec![
            Partition::Development,
            Partition::Development,
            Partition::Development,
            Partition::Confirmation,
        ]
    );
    validate_manifest(&records, 1).expect("fixture manifest must validate");
    let coverage = regime_coverage(&records);
    assert_eq!(coverage.sessions, 4);
    assert_eq!(coverage.utc_hours, vec![14]);
    assert_eq!(coverage.weekend_sessions, 1, "2026-11-01 is a Sunday");
    // Gaps: two days minus the 30-minute session span.
    assert!((coverage.min_gap_s - (2.0 * 86_400.0 - 1_800.0)).abs() < 1e-9);
    assert!((coverage.max_gap_s - coverage.min_gap_s).abs() < 1e-9);
}

#[test]
fn stage3_toxicflow_5_part_1_manifest_rejections() {
    let base = fixture_records();

    let mut overlapping = base.clone();
    overlapping[1].t0_ms = overlapping[0].t1_ms - 1;
    let failures = validate_manifest(&overlapping, 1).unwrap_err();
    assert!(
        failures.iter().any(|f| f.contains("overlaps")),
        "{failures:?}"
    );

    let mut duplicate = base.clone();
    duplicate[1].id = duplicate[0].id.clone();
    duplicate[1].trades_sha256 = duplicate[0].trades_sha256.clone();
    let failures = validate_manifest(&duplicate, 1).unwrap_err();
    assert!(
        failures.iter().any(|f| f.contains("duplicate")),
        "{failures:?}"
    );

    let mut tampered = base.clone();
    tampered[0].trades_sha256 = "not-a-checksum".to_string();
    let failures = validate_manifest(&tampered, 1).unwrap_err();
    assert!(
        failures.iter().any(|f| f.contains("SHA-256")),
        "{failures:?}"
    );

    // Confirmation leakage: a confirmation session inside the
    // development block breaks the suffix rule.
    let mut leaked = base.clone();
    leaked[0].partition = Partition::Confirmation;
    let failures = validate_manifest(&leaked, 1).unwrap_err();
    assert!(
        failures.iter().any(|f| f.contains("suffix rule")),
        "{failures:?}"
    );

    let mut wrong_symbol = base.clone();
    wrong_symbol[2].symbol = "ETHUSDT".to_string();
    let failures = validate_manifest(&wrong_symbol, 1).unwrap_err();
    assert!(
        failures.iter().any(|f| f.contains("contract symbol")),
        "{failures:?}"
    );

    // A confirmation set that swallows every session is refused.
    assert!(validate_manifest(&base, 4).is_err());
    assert!(validate_manifest(&[], 1).is_err());
}

#[test]
fn stage3_toxicflow_5_part_1_baseline_known_answer() {
    // Quotes: mid 100, 101, 100, 100 at 0, 1000, 2000, 4000 ms.
    // Spreads: 0.02/100, 0.02/101, 0.04/100, 0.04/100 in bps.
    let quotes = vec![
        Quote {
            segment: 0,
            time_ms: 0,
            bid_px: 99.99,
            bid_sz: 1.0,
            ask_px: 100.01,
            ask_sz: 1.0,
        },
        Quote {
            segment: 0,
            time_ms: 1000,
            bid_px: 100.99,
            bid_sz: 1.0,
            ask_px: 101.01,
            ask_sz: 1.0,
        },
        Quote {
            segment: 0,
            time_ms: 2000,
            bid_px: 99.98,
            bid_sz: 1.0,
            ask_px: 100.02,
            ask_sz: 1.0,
        },
        Quote {
            segment: 0,
            time_ms: 4000,
            bid_px: 99.98,
            bid_sz: 1.0,
            ask_px: 100.02,
            ask_sz: 1.0,
        },
    ];
    // Buyer-initiated 3 BTC, seller-initiated 1 BTC.
    let trades = vec![
        Trade {
            time_ms: 100,
            price: 100.0,
            qty: 3.0,
            is_buyer_maker: false,
        },
        Trade {
            time_ms: 200,
            price: 100.0,
            qty: 1.0,
            is_buyer_maker: true,
        },
    ];
    let baseline = session_baseline("fixture", &trades, &quotes, 1).unwrap();
    assert!((baseline.duration_s - 4.0).abs() < 1e-12);
    assert!((baseline.trade_rate_per_s - 0.5).abs() < 1e-12);
    assert!((baseline.volume_btc - 4.0).abs() < 1e-12);
    assert!((baseline.signed_imbalance - 0.5).abs() < 1e-12);
    let spreads = [2.0, 0.02 / 101.0 * 10_000.0, 4.0, 4.0];
    let mean_spread = spreads.iter().sum::<f64>() / 4.0;
    assert!((baseline.mean_spread_bps - mean_spread).abs() < 1e-9);
    // Sorted spreads: 1.9802, 2, 4, 4, so the median is 3.
    assert!((baseline.median_spread_bps - 3.0).abs() < 1e-9);
    // Log mid returns: ln(1.01), ln(100/101), 0.
    let r = (101.0_f64 / 100.0).ln();
    let realized = (2.0 * r * r).sqrt() * 10_000.0;
    assert!((baseline.realized_vol_bps - realized).abs() < 1e-9);
    assert!((baseline.hourly_vol_bps - realized * (3600.0_f64 / 4.0).sqrt()).abs() < 1e-9);
    assert!(baseline.mid_change_bps.abs() < 1e-12);
    assert!((baseline.max_quote_gap_ms - 2000.0).abs() < 1e-12);
    // 4 quotes over a nominal 40-quote 100 ms cadence window.
    assert!((baseline.quote_coverage - 0.1).abs() < 1e-12);

    // Rejections: crossed quote, decreasing timestamps, empty input.
    let crossed = vec![Quote {
        segment: 0,
        time_ms: 0,
        bid_px: 101.0,
        bid_sz: 1.0,
        ask_px: 100.0,
        ask_sz: 1.0,
    }];
    assert!(session_baseline("fixture", &trades, &crossed, 1).is_err());
    let mut decreasing = quotes.clone();
    decreasing.swap(0, 1);
    assert!(session_baseline("fixture", &trades, &decreasing, 1).is_err());
    assert!(session_baseline("fixture", &[], &quotes, 1).is_err());
}

#[test]
fn stage3_toxicflow_5_part_1_heterogeneity_known_answer() {
    let summary = heterogeneity(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(summary.n, 4);
    assert!((summary.min - 1.0).abs() < 1e-12);
    assert!((summary.median - 2.5).abs() < 1e-12);
    assert!((summary.max - 4.0).abs() < 1e-12);
    assert!((summary.mean - 2.5).abs() < 1e-12);
    // Population variance of 1,2,3,4 is 1.25.
    assert!((summary.std - 1.25_f64.sqrt()).abs() < 1e-12);
    assert!((summary.max_over_min - 4.0).abs() < 1e-12);
    assert!((median(&[5.0, 1.0, 3.0]) - 3.0).abs() < 1e-12);
}

fn load_json(rel: &str) -> Value {
    let text =
        std::fs::read_to_string(repo_path(rel)).unwrap_or_else(|e| panic!("{rel} must exist: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{rel} must parse: {e}"))
}

#[test]
fn stage3_toxicflow_5_part_1_committed_manifest_validates() {
    let manifest = load_json("experiments/p5/manifest.json");
    let records = records_from_manifest_json(&manifest).expect("manifest must parse");
    validate_manifest(&records, P5_CONFIRMATION_SESSIONS)
        .expect("committed manifest must satisfy the source contract");
    assert_eq!(records.len(), 26, "26 valid captured sessions");
    let development: Vec<&SessionRecord> = records
        .iter()
        .filter(|r| r.partition == Partition::Development)
        .collect();
    let confirmation: Vec<&SessionRecord> = records
        .iter()
        .filter(|r| r.partition == Partition::Confirmation)
        .collect();
    assert_eq!(development.len(), 20);
    assert_eq!(confirmation.len(), P5_CONFIRMATION_SESSIONS);
    // Every session is a roughly 30-minute capture.
    for record in &records {
        assert!(
            (1700.0..1900.0).contains(&record.duration_s()),
            "{} duration {} s",
            record.id,
            record.duration_s()
        );
        assert_eq!(record.resyncs, 1, "{} resyncs", record.id);
    }
    let coverage = regime_coverage(&records);
    assert_eq!(coverage.total_trades, 1_057_229);
    assert_eq!(coverage.total_quotes, 466_484);
    // Four UTC capture windows, weekdays plus Sunday sessions.
    for hour in [1, 7, 14, 20] {
        assert!(coverage.utc_hours.contains(&hour), "hour {hour} covered");
    }
    assert!(coverage.weekend_sessions >= 4);
    assert!(
        coverage.span_days > 44.0,
        "span {} days",
        coverage.span_days
    );
    // Both partitions cover all four UTC windows and a weekend day,
    // so the confirmation set is not a single-regime slice.
    for part in [&development, &confirmation] {
        let owned: Vec<SessionRecord> = part.iter().map(|r| (*r).clone()).collect();
        let part_coverage = regime_coverage(&owned);
        for hour in [1, 7, 14, 20] {
            assert!(
                part_coverage.utc_hours.contains(&hour),
                "partition misses UTC hour {hour}"
            );
        }
        assert!(part_coverage.weekend_sessions >= 1);
    }
}

#[test]
fn stage3_toxicflow_5_part_1_committed_baseline_is_development_only() {
    let manifest = load_json("experiments/p5/manifest.json");
    let records = records_from_manifest_json(&manifest).expect("manifest must parse");
    let baseline = load_json("experiments/p5/baseline.json");
    let rows = baseline["sessions"].as_array().expect("baseline rows");
    assert_eq!(rows.len(), 20, "one baseline row per development session");
    let confirmation_ids: Vec<&str> = records
        .iter()
        .filter(|r| r.partition == Partition::Confirmation)
        .map(|r| r.id.as_str())
        .collect();
    let development_ids: Vec<&str> = records
        .iter()
        .filter(|r| r.partition == Partition::Development)
        .map(|r| r.id.as_str())
        .collect();
    for row in rows {
        let id = row["id"].as_str().expect("row id");
        assert!(development_ids.contains(&id), "{id} is not development");
        assert!(
            !confirmation_ids.contains(&id),
            "{id} leaks the confirmation set into the baseline"
        );
        // Measured regimes are finite and physically sane.
        for key in [
            "trade_rate_per_s",
            "mean_spread_bps",
            "hourly_vol_bps",
            "quote_coverage",
        ] {
            let value = row[key].as_f64().expect(key);
            assert!(value.is_finite() && value > 0.0, "{id} {key} = {value}");
        }
        assert_eq!(row["resyncs"].as_i64(), Some(1));
    }
    // Heterogeneity in the artifact recomputes from its own rows.
    for key in ["trade_rate_per_s", "mean_spread_bps", "hourly_vol_bps"] {
        let values: Vec<f64> = rows.iter().map(|row| row[key].as_f64().unwrap()).collect();
        let recomputed = heterogeneity(&values);
        let stored = &baseline["heterogeneity"][key];
        for (field, expected) in [
            ("min", recomputed.min),
            ("median", recomputed.median),
            ("max", recomputed.max),
            ("mean", recomputed.mean),
            ("std", recomputed.std),
            ("max_over_min", recomputed.max_over_min),
        ] {
            let actual = stored[field].as_f64().expect(field);
            assert!(
                (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                "{key}.{field}: stored {actual}, recomputed {expected}"
            );
        }
    }
    // The development sessions genuinely contrast: the busiest session
    // trades at several times the rate of the quietest, so regime
    // transfer in part 2 is tested across measured conditions, not
    // assumed from the calendar.
    let contrast = baseline["heterogeneity"]["trade_rate_per_s"]["max_over_min"]
        .as_f64()
        .unwrap();
    assert!(contrast > 3.0, "trade-rate contrast {contrast}");
}
