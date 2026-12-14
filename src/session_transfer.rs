//! Cross-session model comparisons, regime transfer, and the single
//! confirmation read (P5 part 2).
//!
//! Part 1 froze 26 independent BTCUSDT sessions into 20 development
//! sessions and a final 6-session confirmation set that was hashed
//! for provenance but never parsed. Part 2 answers the transfer
//! question on exactly that partition, in a fixed order:
//!
//! 1. Development comparisons. Leave-one-session-out pooled logistic
//!    regression (train on the other 19 development sessions, score
//!    the held session) against the training-majority prior, paired
//!    per session, plus the existing within-session purged
//!    walk-forward as a comparator. Regime groupings split the
//!    development sessions at the median of each measured baseline
//!    quantity (volatility, trade rate, spread) and by UTC window
//!    and Sunday versus weekday start.
//! 2. Candidate selection freezes on development results alone, by
//!    the rule in [`select_candidate`], declared here before any
//!    confirmation session is parsed.
//! 3. One confirmation read. The pooled model trained on all 20
//!    development sessions and the frozen majority prior are scored
//!    once on each confirmation session. No refit, no tuning, and no
//!    second read: the runner parses confirmation parquet files only
//!    after steps 1 and 2 complete, and verifies every file checksum
//!    against the part 1 manifest before parsing it.
//!
//! The effective sample unit is one independent session. Bars inside
//! a session are serially dependent and are never pooled into a
//! significance claim; uncertainty resamples whole sessions, and an
//! exact sign-flip permutation over per-session paired differences
//! is reported as a falsification check. Coverage limits from part 1
//! bound every claim: weekend means Sunday only, there are no
//! Saturday, Tuesday, or Thursday sessions, and event-time versus
//! arrival-time skew is not recorded in the capture format, so it is
//! noted rather than estimated.

use serde_json::{json, Value};

use crate::predict::{
    block_bootstrap_mean_ci, evaluate_session, fit_logistic, predict_proba, Bar, SessionEval,
    BOOTSTRAP_RESAMPLES, FEATURE_NAMES, FEATURE_VERSION, FIT_ITERS, FIT_L2, FIT_LR, N_FEATURES,
    PILOT_BOOTSTRAP_SEED,
};
use crate::session_study::{
    heterogeneity, median, weekday_name, Heterogeneity, Partition, SessionBaseline, SessionRecord,
};

/// Schema identifier for the committed P5 part 2 results artifact.
pub const P5_RESULTS_SCHEMA: &str = "toxicflow.p5-results/v1";
/// Bar grid shared with the existing prediction reports: 10 s bars.
pub const P5_BAR_MS: i64 = 10_000;
/// Prediction horizon in bars: 3 bars, a 30 s horizon.
pub const P5_HORIZON_BARS: usize = 3;
/// Walk-forward splits for the within-session comparator.
pub const P5_WITHIN_SPLITS: usize = 4;

/// Feature vector of one bar, in [`FEATURE_NAMES`] order.
pub fn bar_features(bar: &Bar) -> [f64; N_FEATURES] {
    [
        bar.ofi,
        bar.ofi_z,
        bar.imbalance,
        bar.spread_z,
        bar.signed_vol,
    ]
}

/// One session's labeled bars plus its manifest provenance.
#[derive(Debug, Clone)]
pub struct SessionBars {
    /// Manifest record for the session, checksums included.
    pub record: SessionRecord,
    /// Labeled feature/target rows from `build_dataset`.
    pub bars: Vec<Bar>,
    /// Trades before the first quote bar bucket, excluded because
    /// no observed quote precedes them on the bar grid.
    pub excluded_pre_quote_trades: usize,
}

/// Scores of one predictor on one session's rows, paired against the
/// training-majority prior on exactly the same rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionScores {
    /// Session identifier, matching the manifest record.
    pub id: String,
    /// Labeled rows scored.
    pub n: usize,
    /// Rows with a positive target.
    pub n_pos: usize,
    /// Model accuracy at the 0.5 probability threshold.
    pub accuracy: f64,
    /// Balanced accuracy (mean per-class recall).
    pub balanced_accuracy: f64,
    /// Brier score of the model probabilities.
    pub brier: f64,
    /// Log loss of the model probabilities, clipped at 1e-15.
    pub log_loss: f64,
    /// Accuracy of the training-majority prior on the same rows.
    pub majority_accuracy: f64,
    /// Model accuracy minus majority accuracy, paired per row.
    pub paired_diff: f64,
}

/// Score probabilities against targets, paired with a majority label
/// that comes from training data only.
pub fn score_probabilities(
    id: &str,
    probabilities: &[f64],
    targets: &[u8],
    majority_label: u8,
) -> SessionScores {
    let n = targets.len();
    let n_pos = targets.iter().filter(|&&y| y == 1).count();
    let (mut correct, mut majority_correct) = (0usize, 0usize);
    let (mut tp, mut tn) = (0usize, 0usize);
    let (mut brier, mut log_loss) = (0.0, 0.0);
    for (&p, &y) in probabilities.iter().zip(targets.iter()) {
        let predicted = u8::from(p > 0.5);
        correct += usize::from(predicted == y);
        majority_correct += usize::from(majority_label == y);
        tp += usize::from(predicted == 1 && y == 1);
        tn += usize::from(predicted == 0 && y == 0);
        let err = p - y as f64;
        brier += err * err;
        let clipped = p.clamp(1e-15, 1.0 - 1e-15);
        log_loss -= if y == 1 {
            clipped.ln()
        } else {
            (1.0 - clipped).ln()
        };
    }
    let n_f = n as f64;
    let recall_pos = if n_pos > 0 {
        tp as f64 / n_pos as f64
    } else {
        0.0
    };
    let recall_neg = if n > n_pos {
        tn as f64 / (n - n_pos) as f64
    } else {
        0.0
    };
    SessionScores {
        id: id.to_string(),
        n,
        n_pos,
        accuracy: correct as f64 / n_f,
        balanced_accuracy: (recall_pos + recall_neg) / 2.0,
        brier: brier / n_f,
        log_loss: log_loss / n_f,
        majority_accuracy: majority_correct as f64 / n_f,
        paired_diff: (correct as f64 - majority_correct as f64) / n_f,
    }
}

/// A pooled logistic model frozen after training: raw-space weights,
/// the training-majority label, and the training positive rate.
#[derive(Debug, Clone, PartialEq)]
pub struct FrozenModel {
    /// Raw-space weights, intercept last, in [`FEATURE_NAMES`] order.
    pub weights: [f64; N_FEATURES + 1],
    /// Majority label of the training rows (ties go to 0).
    pub majority_label: u8,
    /// Positive-target rate of the training rows.
    pub train_positive_rate: f64,
    /// Training rows the model was fit on.
    pub train_rows: usize,
    /// Training sessions the model was fit on.
    pub train_sessions: usize,
}

/// Train the pooled logistic model on whole sessions. The caller
/// decides which sessions are training sessions; this function never
/// sees a held or confirmation session unless handed one.
pub fn train_pooled(sessions: &[SessionBars]) -> FrozenModel {
    let mut xs: Vec<[f64; N_FEATURES]> = Vec::new();
    let mut ys: Vec<u8> = Vec::new();
    for session in sessions {
        for bar in &session.bars {
            xs.push(bar_features(bar));
            ys.push(bar.target);
        }
    }
    let n_pos = ys.iter().filter(|&&y| y == 1).count();
    FrozenModel {
        weights: fit_logistic(&xs, &ys, FIT_L2, FIT_ITERS, FIT_LR),
        majority_label: u8::from(n_pos * 2 > ys.len()),
        train_positive_rate: n_pos as f64 / ys.len() as f64,
        train_rows: ys.len(),
        train_sessions: sessions.len(),
    }
}

/// Score a frozen model on one session, paired with its frozen
/// majority prior. This is the only scoring path confirmation
/// sessions ever take.
pub fn score_frozen(model: &FrozenModel, session: &SessionBars) -> SessionScores {
    let probabilities: Vec<f64> = session
        .bars
        .iter()
        .map(|bar| predict_proba(&bar_features(bar), &model.weights))
        .collect();
    let targets: Vec<u8> = session.bars.iter().map(|bar| bar.target).collect();
    score_probabilities(
        &session.record.id,
        &probabilities,
        &targets,
        model.majority_label,
    )
}

/// Development result for one held session: the leave-one-session-out
/// pooled model and the within-session walk-forward comparator.
#[derive(Debug, Clone)]
pub struct DevelopmentResult {
    /// Leave-one-session-out pooled scores on the held session.
    pub loso: SessionScores,
    /// Within-session purged walk-forward result, when the session
    /// carries enough rows for the frozen split count.
    pub within: Option<SessionEval>,
}

/// Leave-one-session-out over the development sessions: each session
/// is scored by a model trained on every other development session,
/// so no bar of the scored session influences its own prediction.
/// The within-session comparator runs the existing purged
/// walk-forward on the same session.
pub fn leave_one_session_out(development: &[SessionBars]) -> Vec<DevelopmentResult> {
    development
        .iter()
        .enumerate()
        .map(|(held, session)| {
            let training: Vec<SessionBars> = development
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != held)
                .map(|(_, s)| s.clone())
                .collect();
            let model = train_pooled(&training);
            DevelopmentResult {
                loso: score_frozen(&model, session),
                within: evaluate_session(
                    &session.record.id,
                    &session.bars,
                    P5_WITHIN_SPLITS,
                    P5_HORIZON_BARS,
                ),
            }
        })
        .collect()
}

/// Cross-session summary of per-session paired differences.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffSummary {
    /// Sessions summarized.
    pub sessions: usize,
    /// Unweighted mean paired difference across sessions.
    pub mean_paired_diff: f64,
    /// Heterogeneity of the per-session paired differences.
    pub heterogeneity: Heterogeneity,
    /// Bootstrap interval for the mean, resampling whole sessions.
    pub session_bootstrap_ci: (f64, f64),
    /// Sessions where the model beat the majority prior.
    pub sessions_ahead: usize,
    /// Sessions where the model tied the majority prior.
    pub sessions_tied: usize,
    /// Exact two-sided sign-flip permutation p-value for the mean.
    pub sign_flip_p: f64,
}

/// Exact two-sided sign-flip permutation p-value for the mean of
/// per-session differences: every sign assignment is enumerated, so
/// the value is exact for the session counts this study carries.
pub fn sign_flip_p_value(diffs: &[f64]) -> f64 {
    let n = diffs.len();
    if n == 0 || n > 30 {
        return f64::NAN;
    }
    let observed = diffs.iter().sum::<f64>().abs();
    let total = 1usize << n;
    let mut extreme = 0usize;
    for mask in 0..total {
        let mut sum = 0.0;
        for (i, diff) in diffs.iter().enumerate() {
            sum += if mask & (1 << i) != 0 { *diff } else { -*diff };
        }
        if sum.abs() >= observed - 1e-12 {
            extreme += 1;
        }
    }
    extreme as f64 / total as f64
}

/// Summarize per-session scores as paired differences against the
/// majority prior, with session-level uncertainty.
pub fn summarize_diffs(scores: &[SessionScores]) -> DiffSummary {
    let diffs: Vec<f64> = scores.iter().map(|s| s.paired_diff).collect();
    DiffSummary {
        sessions: scores.len(),
        mean_paired_diff: diffs.iter().sum::<f64>() / diffs.len() as f64,
        heterogeneity: heterogeneity(&diffs),
        session_bootstrap_ci: block_bootstrap_mean_ci(
            &diffs,
            1,
            BOOTSTRAP_RESAMPLES,
            PILOT_BOOTSTRAP_SEED,
        ),
        sessions_ahead: diffs.iter().filter(|&&d| d > 0.0).count(),
        sessions_tied: diffs.iter().filter(|&&d| d == 0.0).count(),
        sign_flip_p: sign_flip_p_value(&diffs),
    }
}

/// One regime grouping of development sessions and its mean paired
/// difference, so transfer can be read by measured condition.
#[derive(Debug, Clone, PartialEq)]
pub struct RegimeGroup {
    /// Grouping quantity, for example `hourly_vol_bps`.
    pub quantity: String,
    /// Group label, for example `at_or_below_median`.
    pub group: String,
    /// Sessions in the group.
    pub sessions: usize,
    /// Mean leave-one-session-out paired difference in the group.
    pub mean_paired_diff: f64,
    /// Mean leave-one-session-out accuracy in the group.
    pub mean_accuracy: f64,
    /// Mean majority-prior accuracy in the group.
    pub mean_majority_accuracy: f64,
}

fn regime_group(quantity: &str, group: &str, scores: &[&SessionScores]) -> RegimeGroup {
    let mean = |f: &dyn Fn(&SessionScores) -> f64| {
        scores.iter().map(|s| f(s)).sum::<f64>() / scores.len() as f64
    };
    RegimeGroup {
        quantity: quantity.to_string(),
        group: group.to_string(),
        sessions: scores.len(),
        mean_paired_diff: mean(&|s| s.paired_diff),
        mean_accuracy: mean(&|s| s.accuracy),
        mean_majority_accuracy: mean(&|s| s.majority_accuracy),
    }
}

/// Regime groupings over development sessions: median splits of the
/// measured baseline quantities from part 1, UTC start window, and
/// Sunday versus weekday start. Inputs are aligned by session order.
pub fn regime_groups(
    development: &[SessionBars],
    baselines: &[SessionBaseline],
    results: &[DevelopmentResult],
) -> Vec<RegimeGroup> {
    let mut groups = Vec::new();
    type BaselineQuantity<'a> = (&'a str, &'a dyn Fn(&SessionBaseline) -> f64);
    let quantities: [BaselineQuantity; 3] = [
        ("hourly_vol_bps", &|b| b.hourly_vol_bps),
        ("trade_rate_per_s", &|b| b.trade_rate_per_s),
        ("mean_spread_bps", &|b| b.mean_spread_bps),
    ];
    for (name, pick) in quantities {
        let values: Vec<f64> = baselines.iter().map(pick).collect();
        let split = median(&values);
        let (mut low, mut high) = (Vec::new(), Vec::new());
        for (value, result) in values.iter().zip(results.iter()) {
            if *value <= split {
                low.push(&result.loso);
            } else {
                high.push(&result.loso);
            }
        }
        groups.push(regime_group(name, "at_or_below_median", &low));
        groups.push(regime_group(name, "above_median", &high));
    }
    let mut hours: Vec<u32> = development.iter().map(|s| s.record.utc_hour()).collect();
    hours.sort_unstable();
    hours.dedup();
    for hour in hours {
        let members: Vec<&SessionScores> = development
            .iter()
            .zip(results.iter())
            .filter(|(s, _)| s.record.utc_hour() == hour)
            .map(|(_, r)| &r.loso)
            .collect();
        groups.push(regime_group(
            "utc_start_hour",
            &format!("{hour:02}"),
            &members,
        ));
    }
    for (label, sunday) in [("sunday", true), ("weekday", false)] {
        let members: Vec<&SessionScores> = development
            .iter()
            .zip(results.iter())
            .filter(|(s, _)| (s.record.weekday() == 0) == sunday)
            .map(|(_, r)| &r.loso)
            .collect();
        if !members.is_empty() {
            groups.push(regime_group("weekday_start", label, &members));
        }
    }
    groups
}

/// The candidate carried into the confirmation read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Candidate {
    /// Pooled logistic model trained on all development sessions.
    PooledLogistic,
    /// Frozen training-majority prior.
    MajorityPrior,
}

impl Candidate {
    /// Stable string form used in the committed artifact.
    pub fn as_str(&self) -> &'static str {
        match self {
            Candidate::PooledLogistic => "pooled_logistic",
            Candidate::MajorityPrior => "majority_prior",
        }
    }
}

/// Candidate selection rule, frozen before the confirmation read:
/// the pooled logistic model is carried forward only when its mean
/// leave-one-session-out paired difference on development sessions
/// is positive; otherwise the majority prior is the candidate and
/// the development result stands as a null. Confirmation outcomes
/// never enter this decision.
pub fn select_candidate(development: &DiffSummary) -> Candidate {
    if development.mean_paired_diff > 0.0 {
        Candidate::PooledLogistic
    } else {
        Candidate::MajorityPrior
    }
}

fn scores_json(scores: &SessionScores, session: &SessionBars) -> Value {
    let record = &session.record;
    json!({
        "id": scores.id,
        "partition": record.partition.as_str(),
        "utc_start_hour": record.utc_hour(),
        "weekday": weekday_name(record.weekday()),
        "trades_sha256": record.trades_sha256,
        "quotes_sha256": record.quotes_sha256,
        "excluded_pre_quote_trades": session.excluded_pre_quote_trades,
        "n": scores.n,
        "n_pos": scores.n_pos,
        "accuracy": scores.accuracy,
        "balanced_accuracy": scores.balanced_accuracy,
        "brier": scores.brier,
        "log_loss": scores.log_loss,
        "majority_accuracy": scores.majority_accuracy,
        "paired_diff": scores.paired_diff,
    })
}

fn summary_json(summary: &DiffSummary) -> Value {
    json!({
        "sessions": summary.sessions,
        "mean_paired_diff": summary.mean_paired_diff,
        "paired_diff_heterogeneity": {
            "min": summary.heterogeneity.min,
            "median": summary.heterogeneity.median,
            "max": summary.heterogeneity.max,
            "mean": summary.heterogeneity.mean,
            "std": summary.heterogeneity.std,
        },
        "session_bootstrap_ci": [summary.session_bootstrap_ci.0, summary.session_bootstrap_ci.1],
        "sessions_ahead": summary.sessions_ahead,
        "sessions_tied": summary.sessions_tied,
        "sign_flip_p": summary.sign_flip_p,
    })
}

/// Serialize the part 2 results artifact: protocol, development
/// per-session comparisons with regime groups, the frozen candidate
/// and model, and the single confirmation read. Raw captures are
/// referenced by manifest checksum only and stay local.
#[allow(clippy::too_many_arguments)]
pub fn results_json(
    development: &[SessionBars],
    results: &[DevelopmentResult],
    groups: &[RegimeGroup],
    development_summary: &DiffSummary,
    candidate: Candidate,
    frozen: &FrozenModel,
    confirmation: &[SessionBars],
    confirmation_scores: &[SessionScores],
    confirmation_summary: &DiffSummary,
) -> Value {
    let within: Vec<Value> = development
        .iter()
        .zip(results.iter())
        .map(|(session, result)| match &result.within {
            Some(eval) => json!({
                "id": session.record.id,
                "n_oos": eval.n_oos,
                "accuracy": eval.accuracy,
                "balanced_accuracy": eval.balanced_accuracy,
                "brier": eval.brier,
                "train_majority_accuracy": eval.train_majority_accuracy,
                "paired_diff": eval.paired_diff,
            }),
            None => json!({"id": session.record.id, "n_oos": 0, "paired_diff": Value::Null}),
        })
        .collect();
    let within_diffs: Vec<f64> = results
        .iter()
        .filter_map(|r| r.within.as_ref().map(|eval| eval.paired_diff))
        .collect();
    json!({
        "schema": P5_RESULTS_SCHEMA,
        "study": "P5 multi-session regime transfer and falsification, part 2 of 2",
        "protocol": {
            "partition": "part 1 frozen partition: 20 development sessions, final 6 confirmation sessions, whole-session and gap-aware",
            "bar_ms": P5_BAR_MS,
            "horizon_bars": P5_HORIZON_BARS,
            "feature_version": FEATURE_VERSION,
            "features": FEATURE_NAMES,
            "fit": {"l2": FIT_L2, "iterations": FIT_ITERS, "learning_rate": FIT_LR},
            "development_comparison": "leave-one-session-out pooled logistic against the training-majority prior, paired per session; within-session purged walk-forward as comparator",
            "selection_rule": "pooled logistic is the candidate only when its mean development leave-one-session-out paired difference is positive; otherwise the majority prior is the candidate",
            "confirmation": "one read: the model trained on all development sessions and the frozen majority prior scored once per confirmation session, no refit and no tuning on confirmation outcomes",
            "effective_sample_unit": "one independent recording session; bars are never pooled into a significance claim",
            "coverage_limits": "weekend means Sunday only; no Saturday, Tuesday, or Thursday sessions; event-time versus arrival-time skew is not recorded in the capture format and is noted, not estimated",
            "pre_quote_trades": "trades before the first quote bar bucket are excluded and counted per session, because no observed quote precedes them on the bar grid",
            "raw_data": "raw captures stay local; sessions are referenced by the part 1 manifest checksums",
        },
        "development": {
            "sessions": development.iter().zip(results.iter())
                .map(|(session, result)| scores_json(&result.loso, session))
                .collect::<Vec<_>>(),
            "summary": summary_json(development_summary),
            "within_session_comparator": {
                "sessions_scored": within_diffs.len(),
                "mean_paired_diff": within_diffs.iter().sum::<f64>() / within_diffs.len().max(1) as f64,
                "sessions": within,
            },
            "regime_groups": groups.iter().map(|group| json!({
                "quantity": group.quantity,
                "group": group.group,
                "sessions": group.sessions,
                "mean_paired_diff": group.mean_paired_diff,
                "mean_accuracy": group.mean_accuracy,
                "mean_majority_accuracy": group.mean_majority_accuracy,
            })).collect::<Vec<_>>(),
        },
        "frozen_candidate": {
            "candidate": candidate.as_str(),
            "selected_on": "development sessions only, before any confirmation session was parsed",
            "train_sessions": frozen.train_sessions,
            "train_rows": frozen.train_rows,
            "train_positive_rate": frozen.train_positive_rate,
            "majority_label": frozen.majority_label,
            "weights": frozen.weights,
            "weight_order": ["ofi", "ofi_z", "imbalance", "spread_z", "signed_vol", "intercept"],
        },
        "verdict": verdict(candidate, development_summary, confirmation_summary),
        "confirmation": {
            "reads": 1,
            "sessions": confirmation.iter().zip(confirmation_scores.iter())
                .map(|(session, scores)| scores_json(scores, session))
                .collect::<Vec<_>>(),
            "summary": summary_json(confirmation_summary),
        },
    })
}

/// Partition check for the runner: development records first, then
/// confirmation, matching the part 1 suffix rule.
pub fn partition_counts(records: &[SessionRecord]) -> (usize, usize) {
    let development = records
        .iter()
        .filter(|r| r.partition == Partition::Development)
        .count();
    (development, records.len() - development)
}

/// Plain-language verdict computed from the two summaries, so the
/// artifact states its own limit next to its numbers. A confirmation
/// interval covering zero is reported as not establishing transfer,
/// however the development comparison read.
pub fn verdict(
    candidate: Candidate,
    development: &DiffSummary,
    confirmation: &DiffSummary,
) -> String {
    if candidate == Candidate::MajorityPrior {
        return "Development leave-one-session-out did not put the pooled model ahead of the majority prior, so the majority prior was the frozen candidate; the cross-session result is a null on these sessions, and a larger session sample is the forward path.".to_string();
    }
    let (lo, hi) = confirmation.session_bootstrap_ci;
    if lo > 0.0 {
        format!(
            "The pooled model was ahead of the majority prior on development sessions (mean paired difference {:+.4}) and the single confirmation read stayed ahead with its session interval above zero ({:+.4}, interval [{:+.4}, {:+.4}]), supporting transfer across these captured regimes within the stated coverage limits.",
            development.mean_paired_diff, confirmation.mean_paired_diff, lo, hi
        )
    } else {
        format!(
            "The pooled model was ahead of the majority prior on development sessions (mean paired difference {:+.4}), and it finished ahead in {} of {} confirmation sessions, but the single confirmation read (mean {:+.4}, session interval [{:+.4}, {:+.4}]) does not establish that the edge transfers at this session count; more independent sessions, including Saturday, Tuesday, and Thursday coverage, are the forward path.",
            development.mean_paired_diff,
            confirmation.sessions_ahead,
            confirmation.sessions,
            confirmation.mean_paired_diff,
            lo,
            hi
        )
    }
}
