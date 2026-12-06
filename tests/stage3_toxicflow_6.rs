//! Stage 3 toxicflow H6: the CI workflow must run the fmt and clippy gates
//! alongside the test suite.
//!
//! These tests read the workflow file itself, so a future edit that drops a
//! gate fails the suite instead of failing silently in CI.
//!
//! Stage 3 toxicflow P6 (same file: the H6 and P6 units share the
//! `stage3_toxicflow_6` target): the model ladder, calibrated linear
//! to compact nonlinear to sequences. The ladder tests pin the
//! preregistered grid, the parameter counts, Platt calibration, and
//! the selection rule on deterministic synthetic fixtures with known
//! ground truth: a linear fixture (selection keeps the linear rung),
//! a nonlinear fixture (the FM beats the logistic and is selected),
//! and a sequence fixture (the label depends on the previous two
//! bars, which no per-row feature sees, so the sequence rung wins).

use std::path::{Path, PathBuf};

use toxicflow::model_ladder::{
    ablation_variants, eval_variant, evaluate_ladder, fit_platt, ladder_summary, main_rungs,
    p6_grid_from_json, preregistered_p6_grid, Platt, LADDER_FM_L2, LADDER_FM_RANK,
    LADDER_PLATT_PRIOR,
};
use toxicflow::predict::P2Bar;

/// The workflow file, embedded at compile time so the tests work no matter
/// which directory the test binary runs from.
const CI_YML: &str = include_str!("../.github/workflows/ci.yml");

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// Fixed-seed xorshift; deterministic, no randomness at test time.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() as f64) / (u64::MAX as f64)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn bernoulli(&mut self, p: f64) -> u8 {
        u8::from(self.uniform() < p)
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Which ground-truth signal drives the fixture labels.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Signal {
    /// eta = 2 * x0: a linear signal the logistic rung can learn.
    Linear,
    /// eta = 2 * x0 * x1: an interaction no linear model sees.
    Interaction,
    /// eta = 1.5 * (x0[i-1] + x0[i-2]): a lag-1/lag-2 signal that
    /// no per-row feature carries (the v4 frame holds lags 3 and
    /// 10 only), so only the sequence rung can learn it.
    Sequence,
}

/// Deterministic synthetic P2 rows: all 15 features iid standard
/// normal, labels Bernoulli(sigmoid(eta)) under the chosen signal.
/// Rows are consecutive 10 s bars, so every sequence window is
/// valid and every rung scores the same rows.
fn fixture_rows(n: usize, seed: u64, signal: Signal) -> Vec<P2Bar> {
    let mut rng = Rng(seed);
    let mut feats: Vec<[f64; 15]> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut f = [0.0; 15];
        for x in f.iter_mut() {
            *x = rng.normal();
        }
        feats.push(f);
    }
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let eta = match signal {
            Signal::Linear => 2.0 * feats[i][0],
            Signal::Interaction => 2.0 * feats[i][0] * feats[i][1],
            Signal::Sequence => {
                if i < 2 {
                    0.0
                } else {
                    1.5 * (feats[i - 1][0] + feats[i - 2][0])
                }
            }
        };
        rows.push(P2Bar {
            time_ms: i as i64 * 10_000,
            features: feats[i],
            target: rng.bernoulli(sigmoid(eta)),
            spread_degenerate: false,
        });
    }
    rows
}

fn rung<'a>(
    ev: &'a toxicflow::model_ladder::LadderEval,
    id: &str,
) -> &'a toxicflow::model_ladder::RungEval {
    ev.rungs.iter().find(|r| r.id == id).unwrap()
}

#[test]
fn stage3_toxicflow_6_preregistered_grid_matches_grid_file() {
    let text = std::fs::read_to_string(repo_path("experiments/p6/grid.json"))
        .expect("experiments/p6/grid.json must exist");
    let file_grid = p6_grid_from_json(&text).expect("grid.json must parse");
    let lib_grid = preregistered_p6_grid();
    assert_eq!(file_grid.len(), 8, "grid must hold 8 configs");
    assert_eq!(lib_grid.len(), 8, "library grid must hold 8 configs");
    for (from_file, from_lib) in file_grid.iter().zip(lib_grid.iter()) {
        assert_eq!(from_file, from_lib, "grid file must match the library grid");
    }
    let ids: Vec<&str> = lib_grid.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "majority",
            "linear-calibrated",
            "fm",
            "sequence",
            "linear-v3",
            "fm-k2",
            "fm-k8",
            "sequence-w3"
        ],
        "grid ids must be the four rungs then the four ablations"
    );
    let grid: serde_json::Value = serde_json::from_str(&text).expect("grid.json must parse");
    let rule = grid["selection_rule"].as_str().unwrap_or("");
    assert!(
        rule.contains("one bootstrap standard error"),
        "grid must state the one-SE selection rule: {rule}"
    );
    let note = grid["note"].as_str().unwrap_or("");
    assert!(
        note.contains("No test outcome"),
        "grid must state that no test outcome is used for selection: {note}"
    );
    assert_eq!(
        grid["schema_version"].as_str(),
        Some("toxicflow.p6-grid/v1"),
        "grid must carry the p6 schema version"
    );
    // Preregistered hyperparameters recorded in the grid must match
    // the library constants.
    assert_eq!(
        grid["fm_l2"].as_f64(),
        Some(LADDER_FM_L2),
        "grid fm_l2 must match LADDER_FM_L2"
    );
    assert_eq!(
        grid["fm_rank"].as_u64(),
        Some(LADDER_FM_RANK as u64),
        "grid fm_rank must match LADDER_FM_RANK"
    );
    assert_eq!(
        grid["platt_prior_lambda"].as_f64(),
        Some(LADDER_PLATT_PRIOR),
        "grid platt_prior_lambda must match LADDER_PLATT_PRIOR"
    );
}

#[test]
fn stage3_toxicflow_6_param_counts() {
    let rungs = main_rungs();
    assert_eq!(rungs.len(), 4);
    // Majority: the training positive rate. Linear: 15 weights +
    // intercept + 2 Platt parameters. FM: 15 linear + 1 intercept
    // + 15x4 embeddings + 2 Platt parameters.
    // Sequence: 4x5 + 4x4 + 4 + 4 + 1 + 2.
    assert_eq!(rungs[0].n_params(), 1, "majority params");
    assert_eq!(rungs[1].n_params(), 18, "linear params");
    assert_eq!(rungs[2].n_params(), 78, "fm params");
    assert_eq!(rungs[3].n_params(), 47, "sequence params");
    assert!(
        rungs[0].n_params() < rungs[1].n_params()
            && rungs[1].n_params() < rungs[3].n_params()
            && rungs[3].n_params() < rungs[2].n_params(),
        "parameter counts must order majority < linear < sequence < fm"
    );
    let ablations = ablation_variants();
    assert_eq!(ablations.len(), 4);
    assert_eq!(ablations[0].n_params(), 8, "linear-v3 params");
    assert_eq!(ablations[1].n_params(), 48, "fm-k2 params");
    assert_eq!(ablations[2].n_params(), 138, "fm-k8 params");
    assert_eq!(ablations[3].n_params(), 47, "sequence-w3 params");
}

#[test]
fn stage3_toxicflow_6_platt_calibration_known_answer() {
    // True map p = sigmoid(2z + 0.5): Platt must recover it, and the
    // calibrated log loss must beat the raw log loss.
    let mut rng = Rng(0xCA11_B8A7);
    let n = 2000;
    let mut logits = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for _ in 0..n {
        let z = rng.normal() * 2.0;
        logits.push(z);
        labels.push(rng.bernoulli(sigmoid(2.0 * z + 0.5)));
    }
    let platt = fit_platt(&logits, &labels);
    assert!(
        (platt.a - 2.0).abs() < 0.3,
        "Platt slope must recover 2, got {}",
        platt.a
    );
    assert!(
        (platt.b - 0.5).abs() < 0.3,
        "Platt intercept must recover 0.5, got {}",
        platt.b
    );
    let ll = |f: &dyn Fn(f64) -> f64| {
        logits
            .iter()
            .zip(labels.iter())
            .map(|(&z, &y)| {
                let p = f(z).clamp(1e-15, 1.0 - 1e-15);
                if y == 1 {
                    -p.ln()
                } else {
                    -(1.0 - p).ln()
                }
            })
            .sum::<f64>()
            / n as f64
    };
    let raw_ll = ll(&|z| sigmoid(z));
    let cal_ll = ll(&|z| platt.apply(sigmoid(z)));
    assert!(
        cal_ll < raw_ll - 0.03,
        "calibrated log loss {cal_ll} must beat raw {raw_ll}"
    );
    // Degenerate calibration sets calibrate nothing.
    assert_eq!(fit_platt(&[], &[]), Platt::IDENTITY);
    assert_eq!(fit_platt(&[0.5, -0.5], &[1, 1]), Platt::IDENTITY);
}

#[test]
fn stage3_toxicflow_6_linear_fixture_selects_linear() {
    let bars = fixture_rows(480, 0x111E, Signal::Linear);
    let ev = evaluate_ladder(&bars, 10_000, 4, 3).expect("ladder must evaluate");
    assert_eq!(ev.selected, "linear-calibrated");
    assert_eq!(ev.rungs.len(), 4);
    let n_oos = rung(&ev, "linear-calibrated").n_oos;
    assert_eq!(n_oos, 384, "4 folds of 96 rows");
    for r in &ev.rungs {
        assert_eq!(r.n_oos, n_oos, "every rung scores the same rows");
        assert_eq!(r.n_unscored, 480 - n_oos);
        assert_eq!(r.per_fold.len(), 4, "one entry per fold");
        assert!(r.fit_ms >= 0.0 && r.predict_ms >= 0.0, "cost recorded");
        assert!(r.brier.is_finite() && r.log_loss.is_finite());
        assert!(r.brier_ci.0 <= r.brier && r.brier <= r.brier_ci.1);
    }
    let lin = rung(&ev, "linear-calibrated");
    let maj = rung(&ev, "majority");
    assert!(
        lin.brier < maj.brier - 0.05,
        "linear brier {} must beat majority {}",
        lin.brier,
        maj.brier
    );
    assert!(
        lin.accuracy > maj.baseline - 1e-12,
        "linear accuracy must beat its own majority baseline"
    );
    // The majority rung is worse than linear by a clear paired
    // margin: its paired Brier difference CI excludes zero.
    let (diff, ci) = maj.paired_brier_vs_linear.expect("paired diff");
    assert!(diff > 0.05, "majority minus linear brier must be positive");
    assert!(ci.0 > 0.0, "paired CI must exclude zero: {ci:?}");
    // The FM and sequence rungs do not beat the linear rung here,
    // so the one-SE rule discards the extra complexity.
    assert!(rung(&ev, "fm").brier > lin.brier - 0.02);
    assert!(rung(&ev, "sequence").brier > lin.brier - 0.02);
    assert!(ladder_summary(&ev).contains("linear-calibrated"));
}

#[test]
fn stage3_toxicflow_6_nonlinear_fixture_selects_fm() {
    let bars = fixture_rows(480, 0x1A73_9AC7, Signal::Interaction);
    let ev = evaluate_ladder(&bars, 10_000, 4, 3).expect("ladder must evaluate");
    assert_eq!(ev.selected, "fm");
    let lin = rung(&ev, "linear-calibrated");
    let fm = rung(&ev, "fm");
    assert!(
        fm.brier < lin.brier - 0.02,
        "fm brier {} must beat linear {} on the interaction fixture",
        fm.brier,
        lin.brier
    );
    let (diff, ci) = fm.paired_brier_vs_linear.expect("paired diff");
    assert!(
        diff < -0.02,
        "paired fm-minus-linear brier must be negative"
    );
    assert!(ci.1 < 0.0, "paired CI must exclude zero: {ci:?}");
    assert!(fm.log_loss < lin.log_loss, "fm must win on log loss too");
    // Ablations: every ablation is a full evaluation on the same
    // rows, and the higher-rank FM still sees the interaction.
    assert_eq!(ev.ablations.len(), 4, "four ablations reported");
    for a in &ev.ablations {
        assert_eq!(a.n_oos, lin.n_oos, "ablation {} scores the same rows", a.id);
        assert!(a.brier.is_finite() && a.log_loss.is_finite());
    }
    let k8 = ev.ablations.iter().find(|a| a.id == "fm-k8").unwrap();
    assert!(
        k8.brier < lin.brier,
        "fm-k8 brier {} must beat linear {}",
        k8.brier,
        lin.brier
    );
    let v3 = ev.ablations.iter().find(|a| a.id == "linear-v3").unwrap();
    assert!(
        (v3.brier - lin.brier).abs() < 0.03,
        "linear-v3 and linear-full agree when only v3 columns carry signal"
    );
}

#[test]
fn stage3_toxicflow_6_sequence_fixture_selects_sequence() {
    let bars = fixture_rows(480, 0x5EED_07E9, Signal::Sequence);
    let ev = evaluate_ladder(&bars, 10_000, 4, 3).expect("ladder must evaluate");
    assert_eq!(ev.selected, "sequence");
    let lin = rung(&ev, "linear-calibrated");
    let seq = rung(&ev, "sequence");
    assert!(
        seq.brier < lin.brier - 0.03,
        "sequence brier {} must beat linear {} on the lag fixture",
        seq.brier,
        lin.brier
    );
    let (diff, ci) = seq.paired_brier_vs_linear.expect("paired diff");
    assert!(
        diff < -0.02,
        "paired sequence-minus-linear brier must be negative"
    );
    assert!(ci.1 < 0.0, "paired CI must exclude zero: {ci:?}");
    // The per-row models cannot see lags 1-2 at all, so they sit
    // near the majority Brier of 0.25.
    assert!(
        lin.brier > 0.22,
        "linear must stay near chance on the lag fixture, got {}",
        lin.brier
    );
    assert!(
        rung(&ev, "fm").brier > 0.22,
        "fm must stay near chance on the lag fixture, got {}",
        rung(&ev, "fm").brier
    );
    let w3 = ev.ablations.iter().find(|a| a.id == "sequence-w3").unwrap();
    assert!(
        w3.brier < lin.brier,
        "sequence-w3 brier {} must beat linear {}",
        w3.brier,
        lin.brier
    );
}

#[test]
fn stage3_toxicflow_6_ladder_is_deterministic_and_reports_cost() {
    let bars = fixture_rows(480, 0x000D_E7E9, Signal::Linear);
    let a = evaluate_ladder(&bars, 10_000, 4, 3).expect("ladder must evaluate");
    let b = evaluate_ladder(&bars, 10_000, 4, 3).expect("ladder must evaluate");
    assert_eq!(a.selected, b.selected);
    for (ra, rb) in a.rungs.iter().zip(b.rungs.iter()) {
        assert_eq!(ra.id, rb.id);
        assert_eq!(ra.brier, rb.brier, "brier must be deterministic");
        assert_eq!(ra.log_loss, rb.log_loss, "log loss must be deterministic");
        assert_eq!(ra.accuracy, rb.accuracy, "accuracy must be deterministic");
        assert_eq!(ra.n_oos, rb.n_oos);
        // Cost is recorded per rung and per fold, and is the only
        // part of the report allowed to vary between runs.
        assert!(ra.fit_ms >= 0.0 && ra.predict_ms >= 0.0);
        for f in &ra.per_fold {
            assert!(f.fit_ms >= 0.0 && f.predict_ms >= 0.0);
        }
    }
}

#[test]
fn stage3_toxicflow_6_thin_data_returns_none() {
    let bars = fixture_rows(30, 1, Signal::Linear);
    assert!(evaluate_ladder(&bars, 10_000, 4, 3).is_none());
    let spec = main_rungs().into_iter().nth(1).unwrap();
    assert!(eval_variant(&bars, 10_000, 4, 3, &spec).is_none());
}

#[test]
fn stage3_toxicflow_6_ci_fmt_gate_present() {
    assert!(
        CI_YML.contains("cargo fmt --check"),
        "ci.yml must run `cargo fmt --check`:\n{CI_YML}"
    );
}

#[test]
fn stage3_toxicflow_6_ci_clippy_gate_present() {
    assert!(
        CI_YML.contains("cargo clippy --all-targets -- -D warnings"),
        "ci.yml must run `cargo clippy --all-targets -- -D warnings`:\n{CI_YML}"
    );
}

#[test]
fn stage3_toxicflow_6_ci_test_gate_present() {
    assert!(
        CI_YML.contains("cargo test"),
        "ci.yml must keep running `cargo test`:\n{CI_YML}"
    );
}

#[test]
fn stage3_toxicflow_6_ci_gates_run_on_pull_request() {
    assert!(
        CI_YML.contains("pull_request"),
        "ci.yml must trigger on pull_request so the gates run on PRs:\n{CI_YML}"
    );
}
