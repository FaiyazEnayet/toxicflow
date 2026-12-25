//! Stage 3 toxicflow N5: censored next-nonzero price-move hazard baseline.
//!
//! The hazard baseline freezes a competing-event / next-move-time target
//! over the same decision rows P1 labels: an event is the first nonzero
//! mid change within a frozen 10-bar cutoff, up and down are competing
//! events, and rows are censored with a recorded reason when no move is
//! observed (complete window, window past the last bar, or window
//! touching an unobserved bar). Every row carries valid
//! t_observe <= t_decision <= t_outcome, or explicit censoring.
//!
//! The fixtures below are hand-labeled before the implementation
//! exists: flats, a planted gap, and a move visible only across a gap
//! (which must be censored, never labeled).
//!
//! Stage 3 toxicflow P8 part 1 (same file: the N5 and P8 units share
//! the `stage3_toxicflow_8` target): the forecast quality score and
//! abstention gate, implementation plus deterministic fixtures. The
//! score ranks how much the current book can be trusted from
//! knowable-at-decision features only (time since last resync, quote
//! age, sequence validity, arrival skew, recent reconnects, spread and
//! depth); an invalid book never produces a prediction, and a score
//! below the preregistered threshold abstains. The tests below pin the
//! score values on hand-computed fixtures, the hard gate on all 20
//! deterministic fault traces, the no-lookahead property (later events
//! cannot change earlier decisions), the coverage strata counts, the
//! matched-coverage controls, and the checked-in pilot manifest.
//! Part 2 (the full study on independent sessions) is not in scope.

use std::path::{Path, PathBuf};

use toxicflow::hazard::{
    build_hazard_dataset, hazard_grid_from_json, preregistered_hazard_grid, CensorReason,
};
use toxicflow::metrics::Quote;
use toxicflow::predict::{build_p1_dataset, P1_DEFAULT_CONFIG, P1_NONZERO_CUTOFF_BARS};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// One quote per 10s bar at a scripted mid, constant one-tick spread.
fn quote(time_ms: i64, mid: f64) -> Quote {
    Quote {
        segment: 0,
        time_ms,
        bid_px: mid - 0.05,
        bid_sz: 5.0,
        ask_px: mid + 0.05,
        ask_sz: 5.0,
    }
}

fn bar_quotes(mids: &[f64]) -> Vec<Quote> {
    mids.iter()
        .enumerate()
        .map(|(i, &m)| quote(i as i64 * 10_000 + 1_000, m))
        .collect()
}

/// Fixture A: the P1 fixture A mids. 60 bars: 100.0 for bars 0..39,
/// 100.10 for bars 40..49, 99.90 for bars 50..59. Hand-counted at
/// cutoff 10 (checked against the P1 counts for the same mids before
/// the test was written): 56 decision rows; 20 events (10 up, 10
/// down); 36 censored (26 no move, 10 past the end, 0 gap).
fn fixture_a_mids() -> Vec<f64> {
    let mut mids = vec![100.0; 40];
    mids.extend(vec![100.10; 10]);
    mids.extend(vec![99.90; 10]);
    mids
}

/// Fixture B: a planted gap. 60 bars with no quotes on bars 20..24;
/// mids 100.0 through bar 39, 100.10 from bar 40. Hand-counted at
/// cutoff 10: decision rows are bars 4..19 and 54..59 only (22 rows);
/// 0 events; 22 censored (6 no move, 6 past the end, 10 gap).
fn fixture_b_quotes() -> Vec<Quote> {
    let mut qs = Vec::new();
    for i in 0..60 {
        if (20..25).contains(&i) {
            continue;
        }
        let mid = if i < 40 { 100.0 } else { 100.10 };
        qs.push(quote(i as i64 * 10_000 + 1_000, mid));
    }
    qs
}

/// Fixture C: a move visible only across a gap. 60 bars with no
/// quotes on bars 30..32; mids 100.0 through bar 29, 100.10 from bar
/// 33. Hand-counted at cutoff 10: decision rows are bars 4..29 only
/// (26 rows); 0 events, even though the move at bar 33 is visible;
/// 26 censored (16 no move, 0 past the end, 10 gap).
fn fixture_c_quotes() -> Vec<Quote> {
    let mut qs = Vec::new();
    for i in 0..60 {
        if (30..33).contains(&i) {
            continue;
        }
        let mid = if i < 33 { 100.0 } else { 100.10 };
        qs.push(quote(i as i64 * 10_000 + 1_000, mid));
    }
    qs
}

#[test]
fn n5_fixture_a_counts() {
    let ds = build_hazard_dataset(&bar_quotes(&fixture_a_mids()), 10_000, 10);
    let c = &ds.counts;
    assert_eq!(c.n_bars, 60);
    assert_eq!(c.n_decision, 56);
    assert_eq!(c.n_events, 20);
    assert_eq!(c.n_up, 10);
    assert_eq!(c.n_down, 10);
    assert_eq!(c.n_censored, 36);
    assert_eq!(c.censored_no_move, 26);
    assert_eq!(c.censored_incomplete, 10);
    assert_eq!(c.censored_gap, 0);
    assert_eq!(c.n_events + c.n_censored, c.n_decision);
}

#[test]
fn n5_fixture_b_gap_counts() {
    let ds = build_hazard_dataset(&fixture_b_quotes(), 10_000, 10);
    let c = &ds.counts;
    assert_eq!(c.n_bars, 60);
    assert_eq!(c.n_decision, 22);
    assert_eq!(c.n_events, 0);
    assert_eq!(c.n_censored, 22);
    assert_eq!(c.censored_no_move, 6);
    assert_eq!(c.censored_incomplete, 6);
    assert_eq!(c.censored_gap, 10);
}

#[test]
fn n5_fixture_c_move_across_gap_censored() {
    let ds = build_hazard_dataset(&fixture_c_quotes(), 10_000, 10);
    let c = &ds.counts;
    assert_eq!(c.n_decision, 26);
    // The move at bar 33 is visible, but its timing crosses the
    // unobserved bars 30..32, so it must never label a row.
    assert_eq!(c.n_events, 0, "0 gap-crossing labels");
    assert_eq!(c.n_up, 0);
    assert_eq!(c.n_down, 0);
    assert_eq!(c.censored_no_move, 16);
    assert_eq!(c.censored_incomplete, 0);
    assert_eq!(c.censored_gap, 10);
}

#[test]
fn n5_time_ordering_invariants() {
    for qs in [
        bar_quotes(&fixture_a_mids()),
        fixture_b_quotes(),
        fixture_c_quotes(),
    ] {
        let ds = build_hazard_dataset(&qs, 10_000, 10);
        for r in &ds.rows {
            assert!(
                r.t_observe_ms <= r.t_decision_ms,
                "t_observe <= t_decision: {r:?}"
            );
            assert_eq!(r.t_decision_ms - r.t_observe_ms, 10_000);
            if r.event {
                assert!(r.t_decision_ms <= r.t_outcome_ms.unwrap());
                assert!(r.wait_bars >= 1);
                assert!(r.direction.is_some());
                assert_eq!(r.censor, None);
                assert_eq!(r.move_bar.unwrap() - r.decision_bar, r.wait_bars);
                assert_eq!(
                    r.t_outcome_ms.unwrap() - r.t_decision_ms,
                    (r.wait_bars as i64 - 1) * 10_000,
                    "move first visible at the start of the move bar"
                );
            } else {
                assert_eq!(r.t_outcome_ms, None);
                assert_eq!(r.direction, None);
                assert!(r.censor.is_some());
                assert!(r.t_decision_ms <= r.t_censor_ms);
                assert_eq!(
                    r.t_censor_ms - r.t_decision_ms,
                    r.wait_bars as i64 * 10_000,
                    "censoring time is the end of the last observed at-risk bar"
                );
                match r.censor.unwrap() {
                    CensorReason::NoMove => assert_eq!(r.wait_bars, 10),
                    CensorReason::Incomplete => assert!(r.wait_bars < 10),
                    CensorReason::Gap => assert!(r.wait_bars < 10),
                }
            }
        }
    }
}

#[test]
fn n5_no_event_window_crosses_gap() {
    // On every fixture, no event row's outcome window touches an
    // unobserved bar: re-derive observation status and check the
    // bars strictly between the decision bar and the move bar.
    for qs in [
        bar_quotes(&fixture_a_mids()),
        fixture_b_quotes(),
        fixture_c_quotes(),
    ] {
        let ds = build_hazard_dataset(&qs, 10_000, 10);
        let status = toxicflow::metrics::bar_status(&qs, 10_000);
        for r in ds.rows.iter().filter(|r| r.event) {
            let j = r.move_bar.unwrap();
            assert!(
                status[r.decision_bar + 1..=j].iter().all(|s| s.observed),
                "event window crosses a gap: {r:?}"
            );
        }
    }
}

#[test]
fn n5_p1_nonzero_agreement() {
    // The hazard rows are the same decision rows P1 labels, and the
    // event rows are exactly P1's next-nonzero labeled rows.
    let qs = bar_quotes(&fixture_a_mids());
    let p1 = build_p1_dataset(&qs, &[], 10_000, P1_DEFAULT_CONFIG, P1_NONZERO_CUTOFF_BARS);
    let hz = build_hazard_dataset(&qs, 10_000, P1_NONZERO_CUTOFF_BARS);
    let p1_bars: Vec<usize> = p1.rows.iter().map(|r| r.decision_bar).collect();
    let hz_bars: Vec<usize> = hz.rows.iter().map(|r| r.decision_bar).collect();
    assert_eq!(hz_bars, p1_bars, "same decision rows as P1");
    let p1_events: Vec<(usize, usize, u8)> = p1
        .rows
        .iter()
        .filter_map(|r| {
            r.nonzero
                .map(|d| (r.decision_bar, r.nonzero_move_bar.unwrap(), d))
        })
        .collect();
    let hz_events: Vec<(usize, usize, u8)> = hz
        .rows
        .iter()
        .filter(|r| r.event)
        .map(|r| (r.decision_bar, r.move_bar.unwrap(), r.direction.unwrap()))
        .collect();
    assert_eq!(hz_events, p1_events, "same events as P1 nonzero track");
    assert_eq!(hz.counts.n_events, p1.counts.nonzero_labeled);
    assert_eq!(hz.counts.n_up, p1.counts.nonzero_up);
    assert_eq!(hz.counts.n_down, p1.counts.nonzero_down);
    assert_eq!(
        hz.counts.censored_no_move,
        p1.counts.nonzero_censored_no_move
    );
    assert_eq!(
        hz.counts.censored_incomplete,
        p1.counts.nonzero_censored_incomplete
    );
    assert_eq!(hz.counts.censored_gap, p1.counts.nonzero_censored_gap);
    // The move timestamps agree with P1's target timestamps.
    for r in hz.rows.iter().filter(|r| r.event) {
        let p = p1
            .rows
            .iter()
            .find(|p| p.decision_bar == r.decision_bar)
            .unwrap();
        assert_eq!(r.t_outcome_ms, p.nonzero_target_time_ms);
    }
}

#[test]
fn n5_grid_file_matches_library() {
    let text = std::fs::read_to_string(repo_path("experiments/n5/grid.json"))
        .expect("experiments/n5/grid.json must exist");
    let file_grid = hazard_grid_from_json(&text).expect("grid.json must parse");
    let lib_grid = preregistered_hazard_grid();
    assert_eq!(file_grid, lib_grid, "grid file must match the library grid");
}

#[test]
fn n5_thin_data_yields_no_rows() {
    let qs = bar_quotes(&[100.0; 20]);
    let ds = build_hazard_dataset(&qs, 10_000, 10);
    assert!(ds.rows.is_empty());
    assert_eq!(ds.counts.n_decision, 0);
}

// ---------------------------------------------------------------------------
// Stage 3 toxicflow P8 part 1: forecast quality score and abstention gate.
// ---------------------------------------------------------------------------

use toxicflow::fault_injection::{run_twenty_traces, IntegrityState};
use toxicflow::quality::{
    assess_trace as assess_trace_quality, coverage_report, decide, matched_controls,
    preregistered_quality_config, quality_manifest, quality_score, run_pilot, CoverageReport,
    QualityConfig, QualityFeatures, QualityTracker, TrackedDecision, TrackerObservation,
};

/// Hand-computed score checks: the neutral reference is 0.95 (every
/// component 1.0 except depth 10.0 / (10.0 + 10.0) = 0.5), and the
/// all-worst case is 0.45 * 2^-10 + 0.15 * 0.1 = 0.015439453125.
#[test]
fn p8_score_exact_hand_computed() {
    let cfg = preregistered_quality_config();
    let neutral = quality_score(&QualityFeatures::default(), &cfg);
    assert!((neutral - 0.95).abs() < 1e-12, "neutral score {neutral}");
    let worst = QualityFeatures {
        ms_since_resync: 600_000,
        quote_age_ms: Some(50_000),
        sequence_valid: false,
        arrival_skew_ms: 10_000,
        recent_reconnects: 9,
        spread_ticks: Some(5.0),
        depth_top5: Some(0.0),
    };
    let worst_score = quality_score(&worst, &cfg);
    assert!(
        (worst_score - 0.015439453125).abs() < 1e-12,
        "worst score {worst_score}"
    );
}

/// One touch quote, one-tick spread.
fn p8_touch() -> (f64, f64, f64, f64) {
    (100.0, 5.0, 100.1, 4.0)
}

/// Scripted five-observation fixture, every score hand-computed
/// before the test was written (verified independently in Python):
///   obs0 t=0, clean: 0.95, Predict.
///   obs1 t=1000, clean: 0.9477028040705793, Predict.
///   obs2 t=2000, sequence gap, invalid book: 0.6760145781812679,
///     Abstain by the hard gate even though the score passes.
///   obs3 t=3000, valid after a resync: 0.875, Predict.
///   obs4 t=123000, stale book, no fresh quote: 0.4250000089406967,
///     Abstain on the score.
#[test]
fn p8_tracker_hand_computed_fixture() {
    let cfg = preregistered_quality_config();
    let mut tracker = QualityTracker::new(cfg.clone());
    let valid = IntegrityState::Valid;
    let d0 = tracker.observe(TrackerObservation {
        event_ms: 0,
        u_first: 101,
        u_last: 101,
        integrity: valid.clone(),
        touch: Some(p8_touch()),
        resynced: false,
        diagnostics: None,
    });
    assert!((d0.score - 0.95).abs() < 1e-12, "obs0 score {}", d0.score);
    assert!(d0.decision.is_predict());
    assert_eq!(d0.features.ms_since_resync, 0);
    assert_eq!(d0.features.quote_age_ms, Some(0));
    assert!(d0.features.sequence_valid);

    let d1 = tracker.observe(TrackerObservation {
        event_ms: 1_000,
        u_first: 102,
        u_last: 102,
        integrity: valid.clone(),
        touch: Some(p8_touch()),
        resynced: false,
        diagnostics: None,
    });
    assert!(
        (d1.score - 0.9477028040705793).abs() < 1e-9,
        "obs1 score {}",
        d1.score
    );
    assert!(d1.decision.is_predict());

    // A gap in the update ids (105 after 102) with an invalid book.
    // The score still passes 0.5, so only the hard gate abstains.
    let d2 = tracker.observe(TrackerObservation {
        event_ms: 2_000,
        u_first: 105,
        u_last: 105,
        integrity: IntegrityState::Invalid {
            reason: "sequence gap: update 103 missing".to_string(),
        },
        touch: None,
        resynced: false,
        diagnostics: None,
    });
    assert!(
        (d2.score - 0.6760145781812679).abs() < 1e-9,
        "obs2 score {}",
        d2.score
    );
    assert!(!d2.features.sequence_valid);
    assert_eq!(d2.features.quote_age_ms, Some(1_000));
    assert!(!d2.decision.is_predict());
    assert!(d2.decision.reason().unwrap().starts_with("invalid book"));

    // Valid again after a resync: freshness resets, but the resync
    // itself counts as one recent reconnect.
    let d3 = tracker.observe(TrackerObservation {
        event_ms: 3_000,
        u_first: 106,
        u_last: 106,
        integrity: valid.clone(),
        touch: Some(p8_touch()),
        resynced: true,
        diagnostics: None,
    });
    assert!((d3.score - 0.875).abs() < 1e-12, "obs3 score {}", d3.score);
    assert_eq!(d3.features.recent_reconnects, 1);
    assert_eq!(d3.features.ms_since_resync, 0);
    assert!(d3.decision.is_predict());

    // Two quiet minutes, no fresh quote: freshness, quote age, and
    // arrival skew all collapse at once.
    let d4 = tracker.observe(TrackerObservation {
        event_ms: 123_000,
        u_first: 107,
        u_last: 107,
        integrity: valid.clone(),
        touch: None,
        resynced: false,
        diagnostics: None,
    });
    assert!(
        (d4.score - 0.4250000089406967).abs() < 1e-6,
        "obs4 score {}",
        d4.score
    );
    assert_eq!(d4.features.arrival_skew_ms, 119_000);
    assert!(!d4.decision.is_predict());
    assert!(d4.decision.reason().unwrap().contains("below threshold"));
}

/// The hard gate, over all 20 deterministic fault traces: no
/// observation with an invalid book ever yields a prediction, and
/// every invalid observation is counted as abstained-by-gate.
#[test]
fn p8_tracker_no_invalid_book_predicts_on_twenty_traces() {
    let (traces, _ledger) = run_twenty_traces();
    assert_eq!(traces.len(), 20);
    let mut n_invalid = 0usize;
    let mut n_predicted = 0usize;
    for trace in &traces {
        let assessed = assess_trace_quality(trace);
        assert_eq!(assessed.len(), trace.observations.len());
        for (o, d) in trace.observations.iter().zip(assessed.iter()) {
            if !o.integrity.is_valid() {
                n_invalid += 1;
                assert!(
                    !d.decision.is_predict(),
                    "trace {} event {} predicted from an invalid book (score {})",
                    trace.trace_id,
                    o.event_index,
                    d.score
                );
            }
            if d.decision.is_predict() {
                n_predicted += 1;
            }
        }
    }
    // Faults really happened: the traces are not all clean.
    assert!(n_invalid > 0, "no invalid observation in any trace");
    assert!(n_predicted > 0, "no prediction in any trace");
    // The pilot summary must agree with this direct count.
    let pilot = run_pilot();
    assert_eq!(pilot.n_invalid, n_invalid);
    assert_eq!(pilot.n_predicted, n_predicted);
    assert_eq!(pilot.n_abstained_invalid, n_invalid);
}

/// No-lookahead: two trackers fed the same 20-observation prefix,
/// then different suffixes (one faulted, one clean), must produce
/// bit-identical decisions for the shared prefix.
#[test]
fn p8_tracker_decisions_use_only_previous_diagnostics() {
    fn clean_obs(i: usize) -> TrackerObservation {
        TrackerObservation {
            event_ms: i as i64 * 1_000,
            u_first: 101 + i as i64,
            u_last: 101 + i as i64,
            integrity: IntegrityState::Valid,
            touch: Some(p8_touch()),
            resynced: false,
            diagnostics: None,
        }
    }
    let cfg = preregistered_quality_config();
    let mut a = QualityTracker::new(cfg.clone());
    let mut b = QualityTracker::new(cfg.clone());
    let mut prefix_a = Vec::new();
    let mut prefix_b = Vec::new();
    for i in 0..20 {
        prefix_a.push(a.observe(clean_obs(i)));
        prefix_b.push(b.observe(clean_obs(i)));
    }
    // Tracker A: a faulted suffix (gap, invalid book, stale quotes).
    for i in 20..30 {
        a.observe(TrackerObservation {
            event_ms: 20_000 + (i - 20) as i64 * 60_000,
            u_first: 200 + i as i64,
            u_last: 200 + i as i64,
            integrity: IntegrityState::Invalid {
                reason: "sequence gap".to_string(),
            },
            touch: None,
            resynced: false,
            diagnostics: None,
        });
    }
    // Tracker B: a clean continuation at a different cadence.
    for i in 20..30 {
        b.observe(TrackerObservation {
            event_ms: 20_000 + (i - 20) as i64 * 500,
            u_first: 121 + (i - 20) as i64,
            u_last: 121 + (i - 20) as i64,
            integrity: IntegrityState::Valid,
            touch: Some(p8_touch()),
            resynced: false,
            diagnostics: None,
        });
    }
    assert_eq!(prefix_a.len(), prefix_b.len());
    for (da, db) in prefix_a.iter().zip(prefix_b.iter()) {
        assert_eq!(da.event_index, db.event_index);
        assert!(
            da.score.to_bits() == db.score.to_bits(),
            "prefix score moved at event {}: {} vs {}",
            da.event_index,
            da.score,
            db.score
        );
        assert_eq!(da.decision.is_predict(), db.decision.is_predict());
        assert_eq!(da.features, db.features);
    }
}

/// Coverage strata on ten hand-set scores at threshold 0.5:
/// [0, 0.25): 2 total, 0 accepted; [0.25, 0.5): 2 total, 0 accepted;
/// [0.5, 0.75): 3 total, 3 accepted; [0.75, 0.9): 1 total, 1
/// accepted; [0.9, 1.0]: 2 total, 2 accepted.
#[test]
fn p8_coverage_strata_count_accepted() {
    let cfg: QualityConfig = preregistered_quality_config();
    let scores = [0.1, 0.2, 0.3, 0.45, 0.5, 0.6, 0.7, 0.8, 0.95, 1.0];
    let decisions: Vec<TrackedDecision> = scores
        .iter()
        .enumerate()
        .map(|(i, &score)| TrackedDecision {
            event_index: i,
            event_ms: i as i64 * 1_000,
            features: QualityFeatures::default(),
            score,
            decision: decide(&IntegrityState::Valid, score, cfg.threshold),
            activity: 0,
        })
        .collect();
    let report: CoverageReport = coverage_report(&decisions);
    assert_eq!(report.total, 10);
    assert_eq!(report.accepted, 6);
    let expected = [(2, 0), (2, 0), (3, 3), (1, 1), (2, 2)];
    for (stratum, (n_total, n_accepted)) in report.strata.iter().zip(expected.iter()) {
        assert_eq!(stratum.n_total, *n_total, "stratum {:?}", stratum);
        assert_eq!(stratum.n_accepted, *n_accepted, "stratum {:?}", stratum);
    }
    // The digest is stable across runs.
    assert_eq!(report.digest(), coverage_report(&decisions).digest());
}

/// Matched-coverage controls: same size as the accepted set,
/// activity-only picks the most active, random is seeded and
/// deterministic, and the empty/full edges behave.
#[test]
fn p8_matched_controls_match_coverage_and_are_deterministic() {
    let activity = [5usize, 1, 9, 2, 8, 3, 7, 4, 6, 0];
    let accepted = [1usize, 3, 5];
    let first = matched_controls(10, &accepted, &activity, 7);
    let second = matched_controls(10, &accepted, &activity, 7);
    assert_eq!(first, second, "seeded random control must repeat");
    assert_eq!(first.activity_only, vec![2, 4, 6]);
    assert_eq!(first.activity_only.len(), accepted.len());
    assert_eq!(first.random.len(), accepted.len());
    assert!(first.random.iter().all(|&i| i < 10));
    // A different seed may shuffle differently but keeps the size.
    let other = matched_controls(10, &accepted, &activity, 8);
    assert_eq!(other.random.len(), accepted.len());
    // Edges: empty accepted set, and everything accepted.
    let empty = matched_controls(10, &[], &activity, 7);
    assert!(empty.activity_only.is_empty() && empty.random.is_empty());
    let all: Vec<usize> = (0..10).collect();
    let full = matched_controls(10, &all, &activity, 7);
    assert_eq!(full.activity_only, all);
    assert_eq!(full.random, all);
}

/// Pilot invariants: every observation is accounted for exactly
/// once, the gate abstentions equal the invalid count, the coverage
/// totals match, the controls match the accepted size, and no
/// prediction ever came from an invalid book.
#[test]
fn p8_pilot_counts_are_honest() {
    let pilot = run_pilot();
    assert_eq!(pilot.n_traces, 20);
    assert!(pilot.n_observations > 0);
    assert_eq!(pilot.n_valid + pilot.n_invalid, pilot.n_observations);
    assert_eq!(
        pilot.n_predicted + pilot.n_abstained_invalid + pilot.n_abstained_score,
        pilot.n_observations
    );
    assert_eq!(pilot.n_abstained_invalid, pilot.n_invalid);
    assert_eq!(pilot.coverage.total, pilot.n_observations);
    assert_eq!(pilot.coverage.accepted, pilot.n_predicted);
    assert_eq!(pilot.controls.activity_only.len(), pilot.n_predicted);
    assert_eq!(pilot.controls.random.len(), pilot.n_predicted);
    assert_eq!(pilot.decisions.len(), pilot.n_observations);
    // The pilot is deterministic: a second run agrees exactly.
    let again = run_pilot();
    assert_eq!(pilot.coverage, again.coverage);
    assert_eq!(pilot.n_predicted, again.n_predicted);
    assert_eq!(pilot.controls, again.controls);
    // No prediction from an invalid book, checked against the trace
    // observations themselves (the summary carries no integrity flag).
    let (traces, _ledger) = run_twenty_traces();
    let mut offset = 0usize;
    for trace in &traces {
        for (j, o) in trace.observations.iter().enumerate() {
            let d = &pilot.decisions[offset + j];
            if !o.integrity.is_valid() {
                assert!(!d.decision.is_predict());
            }
        }
        offset += trace.observations.len();
    }
    assert_eq!(offset, pilot.n_observations);
}

/// The checked-in manifest must match what the library generates.
#[test]
fn p8_manifest_file_matches_library() {
    let text = std::fs::read_to_string(repo_path("experiments/p8/manifest.json"))
        .expect("experiments/p8/manifest.json must exist");
    assert_eq!(
        text,
        quality_manifest(),
        "manifest file must match the library"
    );
}
