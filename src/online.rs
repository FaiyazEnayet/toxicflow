//! Shadow-only online drift and calibration monitor (Stage 3 A4).
//!
//! The monitor watches the live prediction path against the
//! deterministic offline replay, with delayed labels and a quality
//! state that tells drift apart from broken collection:
//!
//! - [`ReadOnlyModel`] loads one fold's weights from a saved
//!   `fold_models.json` (N4) and scores feature rows with them. It
//!   only reads the file; it never writes, and it holds no mutable
//!   model state, so a live process cannot retrain or drift the
//!   model it scores with.
//! - [`DelayedLabelBook`] registers a prediction at decision time and
//!   releases its label only once the forward target window has
//!   closed (decision row + horizon). No label is ever released
//!   before maturity, so the monitor cannot peek at the answer it
//!   is about to score.
//! - [`Monitor`] scores dataset rows as they arrive, matures labels
//!   as bars complete, and assesses the segment: `Healthy` while the
//!   matured Brier stays near the offline baseline, `DriftSuspected`
//!   once it exceeds the baseline plus a margin, and `Unreliable`
//!   whenever the source itself is corrupt (resyncs, gaps, or an
//!   invalid replay). A corrupt segment is never read as drift.
//! - [`score_prefix_live_vs_replay`] feeds the same fixed event
//!   prefix through the incremental live engine and the batch
//!   replay and compares the predictions: the live path must
//!   reproduce the offline replay within [`LIVE_REPLAY_TOL`].
//!
//! The monitor never places orders: this module holds no reference
//! to the strategy module, its only outputs are scores and states,
//! and the CLI command built on it reads files and prints a report.
//!
//! Real drift rates remain unvalidated until independent sessions:
//! the monitor measures calibration on the sessions it is given,
//! and a `DriftSuspected` verdict on one session is evidence about
//! that session, not a measured drift rate.

use std::path::Path;

use crate::metrics::bar_status;
use crate::predict::{
    build_dataset, load_fold_models, predict_proba, Bar, FoldModelsFile, FEATURE_VERSION,
    FOLD_MODELS_SCHEMA, N_FEATURES,
};
use crate::replay::{replay, InvalidReason, ReplayEngine, Validity};
use crate::storage::JournalRecord;

/// Tolerance for live-prefix vs offline-replay agreement (acceptance).
pub const LIVE_REPLAY_TOL: f64 = 1e-8;

/// Default Brier margin above the offline baseline that counts as drift.
pub const DEFAULT_DRIFT_MARGIN: f64 = 0.05;

/// Feature-frame version the monitor builds rows with
/// (`predict::build_dataset`). A model saved under any other
/// version was fitted on different feature semantics and must
/// never be scored against these rows.
pub const MONITOR_FEATURE_VERSION: &str = FEATURE_VERSION;

/// Validate the model contract before any scoring: the monitor
/// bar grid must be the grid the model was fitted on, the model
/// feature version must be the version the monitor builds, and
/// the horizon must be positive (a zero horizon matures labels
/// instantly and is not a prediction). This is the exact check
/// the CLI must run (through `run_monitor_checked`, which calls
/// it first) so a mismatched invocation is rejected instead of
/// silently scoring rows the weights were never fitted on: a
/// 10,000 ms model under a 1,000 ms monitor, or a model saved
/// under another feature version, is an error here, never a
/// report.
pub fn validate_monitor_contract(model: &ReadOnlyModel, bar_ms: i64) -> Result<(), String> {
    if bar_ms <= 0 {
        return Err(format!("monitor bar_ms must be positive, got {bar_ms}"));
    }
    if model.bar_ms <= 0 {
        return Err(format!(
            "model bar_ms must be positive, got {}",
            model.bar_ms
        ));
    }
    if bar_ms != model.bar_ms {
        return Err(format!(
            "monitor bar_ms {bar_ms} does not match model bar_ms {}",
            model.bar_ms
        ));
    }
    if model.feature_version != MONITOR_FEATURE_VERSION {
        return Err(format!(
            "model feature version {} does not match monitor feature version {}",
            model.feature_version, MONITOR_FEATURE_VERSION
        ));
    }
    if model.horizon_bars == 0 {
        return Err("model horizon_bars must be positive, got 0".to_string());
    }
    Ok(())
}

/// Feature values of one dataset row, in `FEATURE_NAMES` order.
pub fn bar_features(bar: &Bar) -> [f64; N_FEATURES] {
    [
        bar.ofi,
        bar.ofi_z,
        bar.imbalance,
        bar.spread_z,
        bar.signed_vol,
    ]
}

/// One fold's model, loaded read-only from a saved `fold_models.json`.
#[derive(Debug, Clone)]
pub struct ReadOnlyModel {
    pub schema: String,
    pub feature_version: String,
    pub dataset_sha256: String,
    /// Forward target window, in bars, the fold was evaluated with.
    pub horizon_bars: usize,
    pub bar_ms: i64,
    /// Offline Brier score from the saved report: the baseline the
    /// monitor compares matured labels against.
    pub report_brier: f64,
    pub fold: usize,
    pub weights: [f64; N_FEATURES],
    pub intercept: f64,
}

impl ReadOnlyModel {
    /// Load one fold from a `fold_models.json` document. Reads only.
    pub fn from_json(json: &str, fold: usize) -> Result<Self, String> {
        let file = load_fold_models(json)?;
        Self::from_fold_models(&file, fold)
    }

    /// Load one fold from a `fold_models.json` file. Reads only: the
    /// file is opened for reading and never written or modified.
    pub fn from_file(path: &Path, fold: usize) -> Result<Self, String> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Self::from_json(&json, fold)
    }

    /// Build from an already-parsed `FoldModelsFile`.
    pub fn from_fold_models(file: &FoldModelsFile, fold: usize) -> Result<Self, String> {
        if file.schema != FOLD_MODELS_SCHEMA {
            return Err(format!("unknown fold models schema: {}", file.schema));
        }
        let f = file
            .folds
            .iter()
            .find(|f| f.fold == fold)
            .ok_or_else(|| format!("fold {fold} not in fold_models.json"))?;
        Ok(Self {
            schema: file.schema.clone(),
            feature_version: file.feature_version.clone(),
            dataset_sha256: file.dataset_sha256.clone(),
            horizon_bars: file.horizon_bars,
            bar_ms: file.bar_ms,
            report_brier: file.report.brier,
            fold,
            weights: f.weights,
            intercept: f.intercept,
        })
    }

    /// Validate this model against a monitor bar grid before
    /// scoring. See `validate_monitor_contract`.
    pub fn validate_monitor_contract(&self, bar_ms: i64) -> Result<(), String> {
        validate_monitor_contract(self, bar_ms)
    }

    /// Score one raw feature row with the loaded fold's weights.
    pub fn predict_proba(&self, features: &[f64; N_FEATURES]) -> f64 {
        let mut w = [0.0; N_FEATURES + 1];
        w[..N_FEATURES].copy_from_slice(&self.weights);
        w[N_FEATURES] = self.intercept;
        predict_proba(features, &w)
    }
}

/// One label released once its forward window has closed.
#[derive(Debug, Clone, PartialEq)]
pub struct MaturedLabel {
    /// Dataset row the prediction was registered on.
    pub decision_bar: usize,
    pub time_ms: i64,
    pub proba: f64,
    pub target: u8,
}

/// Predictions registered at decision time, released only after
/// maturity. A prediction on row `i` matures once row `i + horizon`
/// exists, i.e. once the forward target window has closed; before
/// that its label is not released, so the monitor never scores a
/// prediction against a label that was not yet observable.
#[derive(Debug, Default)]
pub struct DelayedLabelBook {
    horizon: usize,
    pending: Vec<(usize, i64, f64)>,
    released: usize,
}

impl DelayedLabelBook {
    pub fn new(horizon: usize) -> Self {
        Self {
            horizon,
            pending: Vec::new(),
            released: 0,
        }
    }

    /// Register a prediction made on dataset row `decision_bar`.
    pub fn record(&mut self, decision_bar: usize, time_ms: i64, proba: f64) {
        self.pending.push((decision_bar, time_ms, proba));
    }

    /// Release every pending prediction whose target window has
    /// closed given the rows visible in `bars` (the current bar is
    /// `bars.len() - 1`). Each prediction is released at most once.
    /// Returns the newly matured labels, in decision order.
    pub fn matured_up_to(&mut self, bars: &[Bar]) -> Vec<MaturedLabel> {
        if bars.is_empty() {
            return Vec::new();
        }
        let current = bars.len() - 1;
        let mut out = Vec::new();
        let mut still_pending = Vec::with_capacity(self.pending.len());
        for (row, time_ms, proba) in self.pending.drain(..) {
            if current >= row + self.horizon {
                out.push(MaturedLabel {
                    decision_bar: row,
                    time_ms,
                    proba,
                    target: bars[row].target,
                });
                self.released += 1;
            } else {
                still_pending.push((row, time_ms, proba));
            }
        }
        self.pending = still_pending;
        out
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn released_count(&self) -> usize {
        self.released
    }
}

/// Health of the event source behind one assessed segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceHealth {
    pub valid: bool,
    pub reason: String,
}

impl SourceHealth {
    pub fn healthy() -> Self {
        Self {
            valid: true,
            reason: String::new(),
        }
    }

    pub fn corrupt(reason: impl Into<String>) -> Self {
        Self {
            valid: false,
            reason: reason.into(),
        }
    }
}

/// Completeness of the journal behind a segment, from the
/// records themselves. An overflow record means records were
/// dropped because the sink could not keep up, and a missing,
/// miscounted, or non-final session-end record means the capture
/// is incomplete: either way the source is corrupt and the
/// segment assesses Unreliable, even when depth stayed continuous
/// and every bar was observed, because the missing records are
/// exactly what those checks cannot see.
///
/// Replay exposes overflow incompleteness itself as
/// `ReplayOutcome::source_complete` / `overflow_dropped`, and
/// `run_monitor_checked` consumes that field directly; this
/// scan additionally covers the session-end completeness that
/// replay does not expose.
pub fn source_completeness(records: &[JournalRecord]) -> SourceHealth {
    let mut session_end: Option<usize> = None;
    for (seq, record) in records.iter().enumerate() {
        match record {
            JournalRecord::Overflow { dropped } => {
                return SourceHealth::corrupt(format!(
                    "journal overflow at seq {seq}: {dropped} record(s) dropped; source is incomplete"
                ));
            }
            JournalRecord::SessionEnd { records: claimed } => {
                if session_end.is_some() {
                    return SourceHealth::corrupt(format!(
                        "multiple session_end records (second at seq {seq}); source is incomplete"
                    ));
                }
                if *claimed != seq as u64 {
                    return SourceHealth::corrupt(format!(
                        "session_end at seq {seq} claims {claimed} records before it; source is incomplete"
                    ));
                }
                session_end = Some(seq);
            }
            _ => {}
        }
    }
    match session_end {
        None => SourceHealth::corrupt(
            "journal has no session_end record; source is incomplete".to_string(),
        ),
        Some(seq) if seq + 1 != records.len() => SourceHealth::corrupt(format!(
            "{} record(s) after session_end at seq {seq}; source is incomplete",
            records.len() - seq - 1
        )),
        Some(_) => SourceHealth::healthy(),
    }
}

/// Quality verdict for one assessed segment.
#[derive(Debug, Clone, PartialEq)]
pub enum QualityState {
    /// Matured calibration is near the offline baseline.
    Healthy { brier: f64, n_matured: usize },
    /// Matured Brier exceeds the offline baseline plus the margin.
    DriftSuspected {
        brier: f64,
        expected_brier: f64,
        n_matured: usize,
    },
    /// The source behind the segment is corrupt (resyncs, gaps, or
    /// an invalid replay). Never read as drift.
    Unreliable { reason: String },
    /// Too few matured labels to judge calibration at all.
    InsufficientData { n_matured: usize },
}

/// Shadow-only monitor: scores rows with a read-only model, matures
/// delayed labels as bars complete, and assesses calibration. It
/// never places orders and never writes: scoring and labeling are
/// pure functions of the rows it is shown.
pub struct Monitor {
    model: ReadOnlyModel,
    book: DelayedLabelBook,
    drift_margin: f64,
    matured: Vec<MaturedLabel>,
}

impl Monitor {
    pub fn new(model: ReadOnlyModel, drift_margin: f64) -> Self {
        let horizon = model.horizon_bars;
        Self {
            model,
            book: DelayedLabelBook::new(horizon),
            drift_margin,
            matured: Vec::new(),
        }
    }

    /// Build a monitor only when the model contract matches the
    /// monitor bar grid (see `validate_monitor_contract`). The
    /// CLI path uses this through `run_monitor_checked`; `new`
    /// remains for callers that have already validated.
    pub fn try_new(
        model: ReadOnlyModel,
        drift_margin: f64,
        bar_ms: i64,
    ) -> Result<Self, String> {
        validate_monitor_contract(&model, bar_ms)?;
        Ok(Self::new(model, drift_margin))
    }

    /// Score one dataset row through the read-only model and register
    /// the prediction for delayed labeling. Returns the probability.
    pub fn observe_row(&mut self, row: usize, bar: &Bar) -> f64 {
        let p = self.model.predict_proba(&bar_features(bar));
        self.book.record(row, bar.time_ms, p);
        p
    }

    /// Advance the label clock to the rows visible in `bars`,
    /// releasing newly matured labels into the calibration window.
    /// Returns how many labels matured in this call.
    pub fn mature_up_to(&mut self, bars: &[Bar]) -> usize {
        let fresh = self.book.matured_up_to(bars);
        let n = fresh.len();
        self.matured.extend(fresh);
        n
    }

    /// Brier score over the matured labels so far, or `None` when
    /// none have matured yet.
    pub fn brier(&self) -> Option<f64> {
        if self.matured.is_empty() {
            return None;
        }
        Some(
            self.matured
                .iter()
                .map(|m| (m.proba - f64::from(m.target)).powi(2))
                .sum::<f64>()
                / self.matured.len() as f64,
        )
    }

    pub fn n_matured(&self) -> usize {
        self.matured.len()
    }

    pub fn pending_count(&self) -> usize {
        self.book.pending_count()
    }

    /// Assess the observed segment. A corrupt source reports
    /// Unreliable and is never read as drift; otherwise the matured
    /// Brier is compared against the offline baseline plus the
    /// margin. With no matured labels the segment cannot be judged.
    pub fn assess(&self, source: &SourceHealth) -> QualityState {
        if !source.valid {
            return QualityState::Unreliable {
                reason: source.reason.clone(),
            };
        }
        match self.brier() {
            None => QualityState::InsufficientData { n_matured: 0 },
            Some(b) if b > self.model.report_brier + self.drift_margin => {
                QualityState::DriftSuspected {
                    brier: b,
                    expected_brier: self.model.report_brier,
                    n_matured: self.matured.len(),
                }
            }
            Some(b) => QualityState::Healthy {
                brier: b,
                n_matured: self.matured.len(),
            },
        }
    }
}

/// Score the last dataset row of an event prefix two ways and return
/// (live, replay). Live feeds the prefix into a fresh `ReplayEngine`
/// record by record, as a live process would; replay runs the
/// deterministic batch `replay` on the same prefix. Both build the
/// dataset from the quotes and trades they produced and score the
/// last row with the same read-only model. Returns `None` when the
/// prefix yields no dataset rows.
pub fn score_prefix_live_vs_replay(
    records: &[JournalRecord],
    model: &ReadOnlyModel,
    bar_ms: i64,
) -> Option<(f64, f64)> {
    // No scoring under a mismatched contract.
    validate_monitor_contract(model, bar_ms).ok()?;
    let mut engine = ReplayEngine::new();
    for (seq, record) in records.iter().enumerate() {
        engine.apply(seq as u64, record);
    }
    let live_out = engine.finish();
    let live_ds = build_dataset(
        &live_out.quotes,
        &live_out.trades,
        bar_ms,
        model.horizon_bars,
    )
    .ok()?;
    let live_row = live_ds.last()?;
    let live = model.predict_proba(&bar_features(live_row));

    let rep_out = replay(records);
    let rep_ds =
        build_dataset(&rep_out.quotes, &rep_out.trades, bar_ms, model.horizon_bars).ok()?;
    let rep_row = rep_ds.last()?;
    let replay_p = model.predict_proba(&bar_features(rep_row));
    Some((live, replay_p))
}

/// Record ends for the live-vs-replay comparison: up to `count`
/// evenly spaced depth-update ends whose bar index is at least
/// `min_bar`, so every chosen prefix yields dataset rows. Bar
/// indices are measured from the first depth update's time.
fn prefix_ends(records: &[JournalRecord], count: usize, min_bar: usize, bar_ms: i64) -> Vec<usize> {
    if bar_ms <= 0 {
        return Vec::new();
    }
    let t0 = records.iter().find_map(|r| match r {
        JournalRecord::Depth { time_ms, .. } => Some(*time_ms),
        _ => None,
    });
    let Some(t0) = t0 else {
        return Vec::new();
    };
    let mut ends: Vec<usize> = Vec::new();
    for (i, r) in records.iter().enumerate() {
        if let JournalRecord::Depth { time_ms, .. } = r {
            let bar = (*time_ms - t0) / bar_ms;
            if bar as usize >= min_bar {
                ends.push(i + 1);
            }
        }
    }
    if ends.len() <= count {
        return ends;
    }
    // Evenly spaced subsample of exactly `count` ends, keeping the
    // last end: the final entry is forced to the last end instead
    // of appended after the loop, which used to yield count + 1.
    let step = ends.len() as f64 / count as f64;
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let idx = if k == count - 1 {
            ends.len() - 1
        } else {
            ((k as f64 * step) as usize).min(ends.len() - 1)
        };
        if out.last() != Some(&ends[idx]) {
            out.push(ends[idx]);
        }
    }
    out
}

/// Outcome of running the monitor over one journal.
#[derive(Debug)]
pub struct MonitorReport {
    pub model_schema: String,
    pub feature_version: String,
    pub dataset_sha256: String,
    pub fold: usize,
    pub n_rows: usize,
    pub n_matured: usize,
    pub n_pending: usize,
    pub brier: Option<f64>,
    pub expected_brier: f64,
    /// Largest |live - replay| probability difference over the
    /// compared prefixes.
    pub max_live_replay_diff: f64,
    pub n_prefixes_compared: usize,
    pub state: QualityState,
    pub source_valid: bool,
    pub source_reason: String,
}

/// Run the shadow-only monitor over a whole journal: batch-replay
/// the source (which decides source health), score every dataset row
/// with the read-only model while maturing delayed labels, compare
/// live-prefix scoring against the offline replay on up to 100 fixed
/// prefixes, and assess the segment. Reads only; places no orders.
///
/// The model contract is validated before any scoring: a bar grid
/// or feature version that does not match the model, or a
/// non-positive horizon, is rejected with `Err` and nothing is
/// scored. This is the entry point the CLI must call, propagating
/// the error, so a mismatched invocation fails instead of
/// printing a quality verdict computed on the wrong rows.
pub fn run_monitor_checked(
    records: &[JournalRecord],
    model: &ReadOnlyModel,
    bar_ms: i64,
    drift_margin: f64,
) -> Result<MonitorReport, String> {
    validate_monitor_contract(model, bar_ms)?;
    let outcome = replay(records);
    // The resync interval a SessionStart opens while the reducer
    // awaits the first snapshot is the normal start-of-session
    // handshake, not broken collection: every journal opens one
    // and the first snapshot closes it before any feature is
    // emitted. Only resyncs from another cause (sequence gaps,
    // stale updates, crossed books) mark the source corrupt.
    let unexpected_resyncs = outcome
        .resyncs
        .iter()
        .filter(|r| r.reason != InvalidReason::AwaitingSnapshot)
        .count();
    let (source_valid, source_reason) = match &outcome.validity {
        Validity::Valid if unexpected_resyncs == 0 && outcome.features_while_invalid == 0 => {
            (true, String::new())
        }
        Validity::Valid => (
            false,
            format!(
                "{unexpected_resyncs} resync interval(s); {} feature(s) suppressed while invalid",
                outcome.features_while_invalid
            ),
        ),
        Validity::Invalid(reason) => (false, format!("replay invalid: {}", reason.describe())),
    };
    // An incomplete source (journal overflow, missing or
    // miscounted session end) is corrupt even when depth stayed
    // continuous and every bar was observed: the dropped records
    // are invisible to the replay and bar checks below.
    let completeness = source_completeness(records);
    let (source_valid, source_reason) = if !outcome.source_complete {
        (
            false,
            format!(
                "journal overflow: {} record(s) dropped; source is incomplete",
                outcome.overflow_dropped
            ),
        )
    } else if !completeness.valid {
        (false, completeness.reason)
    } else {
        (source_valid, source_reason)
    };
    // A gap in the bar grid is broken collection even when the
    // replay engine itself stayed valid.
    let (source_valid, source_reason) = if source_valid {
        let status = bar_status(&outcome.quotes, bar_ms);
        let unobserved = status.iter().filter(|s| !s.observed).count();
        if unobserved > 0 {
            (
                false,
                format!("{unobserved} unobserved bar(s) on the {bar_ms} ms grid"),
            )
        } else {
            (true, String::new())
        }
    } else {
        (source_valid, source_reason)
    };

    let rows = build_dataset(&outcome.quotes, &outcome.trades, bar_ms, model.horizon_bars)
        .unwrap_or_default();
    let mut monitor = Monitor::try_new(model.clone(), drift_margin, bar_ms)
        .expect("contract validated at entry");
    for (i, row) in rows.iter().enumerate() {
        monitor.observe_row(i, row);
        monitor.mature_up_to(&rows[..=i]);
    }
    // Mature everything the full row set allows.
    monitor.mature_up_to(&rows);

    let ends = prefix_ends(records, 100, 45, bar_ms);
    let mut max_diff = 0.0f64;
    let mut n_compared = 0usize;
    for end in &ends {
        if let Some((live, replay_p)) = score_prefix_live_vs_replay(&records[..*end], model, bar_ms)
        {
            max_diff = max_diff.max((live - replay_p).abs());
            n_compared += 1;
        }
    }

    let source = if source_valid {
        SourceHealth::healthy()
    } else {
        SourceHealth::corrupt(source_reason.clone())
    };
    let state = monitor.assess(&source);
    Ok(MonitorReport {
        model_schema: model.schema.clone(),
        feature_version: model.feature_version.clone(),
        dataset_sha256: model.dataset_sha256.clone(),
        fold: model.fold,
        n_rows: rows.len(),
        n_matured: monitor.n_matured(),
        n_pending: monitor.pending_count(),
        brier: monitor.brier(),
        expected_brier: model.report_brier,
        max_live_replay_diff: max_diff,
        n_prefixes_compared: n_compared,
        state,
        source_valid,
        source_reason,
    })
}

/// Legacy infallible wrapper around `run_monitor_checked`, kept
/// for existing callers. A contract mismatch scores nothing and
/// reports Unreliable with the rejection as the reason; new
/// callers (the CLI in particular) must use
/// `run_monitor_checked` and propagate the error instead.
pub fn run_monitor(
    records: &[JournalRecord],
    model: &ReadOnlyModel,
    bar_ms: i64,
    drift_margin: f64,
) -> MonitorReport {
    match run_monitor_checked(records, model, bar_ms, drift_margin) {
        Ok(report) => report,
        Err(reason) => MonitorReport {
            model_schema: model.schema.clone(),
            feature_version: model.feature_version.clone(),
            dataset_sha256: model.dataset_sha256.clone(),
            fold: model.fold,
            n_rows: 0,
            n_matured: 0,
            n_pending: 0,
            brier: None,
            expected_brier: model.report_brier,
            max_live_replay_diff: 0.0,
            n_prefixes_compared: 0,
            state: QualityState::Unreliable {
                reason: reason.clone(),
            },
            source_valid: false,
            source_reason: reason,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::{build_fold_models_file, walk_forward_detailed, FOLD_MODELS_SCHEMA};
    use crate::storage::JournalRecord;

    /// Deterministic xorshift, so every fixture is identical on
    /// every run.
    fn rng(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state as f64) / (u64::MAX as f64) - 0.5
    }

    /// Fixed synthetic journal: one snapshot, then one depth update
    /// per second with a mid random walk on 0.01 ticks, plus two
    /// trades per second. `falling` makes the mid strictly decrease,
    /// so every forward return is negative and every label is 0.
    /// `gap_at` skips one depth update id at that bar (corrupt
    /// source). `n_bars` counts 10 s bars.
    fn synth_journal(n_bars: usize, falling: bool, gap_at: Option<usize>) -> Vec<JournalRecord> {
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
                let step = if falling {
                    -0.01
                } else if rng(&mut s) > 0.0 {
                    0.01
                } else {
                    -0.01
                };
                mid = if falling {
                    mid + step
                } else {
                    (mid + step).clamp(99.5, 100.5)
                };
                let bid = ((mid - 0.05) * 100.0).round() / 100.0;
                let ask = ((mid + 0.05) * 100.0).round() / 100.0;
                if gap_at == Some(bar) && sec == 5 {
                    next_id += 1;
                    continue;
                }
                let mut bids = vec![(bid, 5.0)];
                let mut asks = vec![(ask, 4.0)];
                if first {
                    bids.push((99.9, 0.0));
                    bids.push((100.0, 0.0));
                    asks.push((100.2, 0.0));
                    asks.push((100.1, 0.0));
                    first = false;
                } else {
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
                    records.push(JournalRecord::Trade {
                        time_ms: t + 100 + k as i64 * 100,
                        price: mid,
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

    /// Fit a real fold model on the synthetic session and load it
    /// through the read-only loader, exactly as production does.
    fn fitted_model() -> ReadOnlyModel {
        let records = synth_journal(250, false, None);
        let outcome = replay(&records);
        assert!(matches!(outcome.validity, Validity::Valid));
        let ds = build_dataset(&outcome.quotes, &outcome.trades, 10_000, 3).unwrap();
        let detail = walk_forward_detailed(&ds, 4, 3).unwrap();
        let file = build_fold_models_file(&detail, 10_000, 1_700_000_000_000);
        ReadOnlyModel::from_json(&file.to_json(), 0).unwrap()
    }

    fn dataset() -> Vec<Bar> {
        let records = synth_journal(250, false, None);
        let outcome = replay(&records);
        build_dataset(&outcome.quotes, &outcome.trades, 10_000, 3).unwrap()
    }

    #[test]
    fn a4_read_only_model_loader_scores_saved_fold() {
        let model = fitted_model();
        assert_eq!(model.schema, FOLD_MODELS_SCHEMA);
        assert_eq!(model.horizon_bars, 3);
        assert_eq!(model.bar_ms, 10_000);
        assert!(!model.dataset_sha256.is_empty());
        // Scores the same row the saved weights score it at, by
        // direct recomputation from the fold's own numbers.
        let rows = dataset();
        let row = &rows[rows.len() / 2];
        let direct = {
            let mut w = [0.0; N_FEATURES + 1];
            w[..N_FEATURES].copy_from_slice(&model.weights);
            w[N_FEATURES] = model.intercept;
            predict_proba(&bar_features(row), &w)
        };
        assert!((model.predict_proba(&bar_features(row)) - direct).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&direct));
    }

    #[test]
    fn a4_read_only_model_loader_rejects_bad_input() {
        let json = {
            let records = synth_journal(250, false, None);
            let outcome = replay(&records);
            let ds = build_dataset(&outcome.quotes, &outcome.trades, 10_000, 3).unwrap();
            let detail = walk_forward_detailed(&ds, 4, 3).unwrap();
            build_fold_models_file(&detail, 10_000, 1_700_000_000_000).to_json()
        };
        assert!(ReadOnlyModel::from_json("not json", 0).is_err());
        assert!(ReadOnlyModel::from_json(&json, 99).is_err(), "unknown fold");
        let wrong_schema = json.replace(FOLD_MODELS_SCHEMA, "toxicflow.other/v9");
        assert!(
            ReadOnlyModel::from_json(&wrong_schema, 0).is_err(),
            "wrong schema must be rejected"
        );
    }

    #[test]
    fn a4_no_label_updates_before_maturity() {
        let rows = dataset();
        let mut book = DelayedLabelBook::new(3);
        for (i, row) in rows.iter().enumerate().take(10) {
            book.record(i, row.time_ms, 0.5);
        }
        // Current bar 7: rows 0..=4 have their forward window
        // closed (row + 3 <= 7) and mature; rows 5..=9 need bars
        // 8..=12, which do not exist yet.
        let fresh = book.matured_up_to(&rows[..8]);
        assert_eq!(
            fresh.iter().map(|m| m.decision_bar).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(book.pending_count(), 5);
        assert_eq!(book.released_count(), 5);
        // Current bar 11: rows 5..=8 mature, row 9 stays pending.
        let fresh = book.matured_up_to(&rows[..12]);
        assert_eq!(fresh.len(), 4);
        assert_eq!(
            fresh.iter().map(|m| m.decision_bar).collect::<Vec<_>>(),
            vec![5, 6, 7, 8]
        );
        for m in &fresh {
            assert_eq!(m.target, rows[m.decision_bar].target);
        }
        assert_eq!(book.pending_count(), 1);
        assert_eq!(book.released_count(), 9);
        // Releasing again over the same rows releases nothing twice.
        let fresh = book.matured_up_to(&rows[..12]);
        assert!(fresh.is_empty(), "a label was released twice");
    }

    #[test]
    fn prefix_ends_rejects_non_positive_bar_ms_without_panicking() {
        let records = synth_journal(10, false, None);
        assert!(prefix_ends(&records, 100, 0, 0).is_empty());
        assert!(prefix_ends(&records, 100, 0, -1000).is_empty());
        assert!(!prefix_ends(&records, 100, 0, 10_000).is_empty());
    }

    #[test]
    fn a4_live_prefix_matches_offline_replay_within_1e_minus_8_on_100_prefixes() {
        let records = synth_journal(250, false, None);
        let model = fitted_model();
        let ends = prefix_ends(&records, 100, 45, 10_000);
        assert_eq!(ends.len(), 100, "fixture must yield 100 prefixes");
        let mut max_diff = 0.0f64;
        let mut compared = 0usize;
        for end in &ends {
            let (live, replay_p) = score_prefix_live_vs_replay(&records[..*end], &model, 10_000)
                .expect("prefix yields rows");
            max_diff = max_diff.max((live - replay_p).abs());
            compared += 1;
        }
        assert_eq!(compared, 100);
        assert!(
            max_diff < LIVE_REPLAY_TOL,
            "max live-vs-replay diff {max_diff} exceeds {LIVE_REPLAY_TOL}"
        );
    }

    #[test]
    fn a4_corrupt_source_segment_is_unreliable() {
        let records = synth_journal(250, false, Some(100));
        let outcome = replay(&records);
        assert!(!outcome.resyncs.is_empty());
        let model = fitted_model();
        let report = run_monitor(&records, &model, 10_000, 0.05);
        assert!(
            matches!(report.state, QualityState::Unreliable { .. }),
            "corrupt source must assess Unreliable, got {:?}",
            report.state
        );
        assert!(!report.source_valid);
    }

    #[test]
    fn a4_clean_session_is_healthy() {
        let records = synth_journal(250, false, None);
        let model = fitted_model();
        let report = run_monitor(&records, &model, 10_000, 0.05);
        assert!(report.source_valid, "clean fixture must be valid");
        assert_eq!(report.n_prefixes_compared, 100);
        assert!(report.max_live_replay_diff < LIVE_REPLAY_TOL);
        assert!(report.n_matured > 100);
        assert!(
            matches!(report.state, QualityState::Healthy { .. }),
            "clean fixture must assess Healthy, got {:?} (brier {:?} vs expected {})",
            report.state,
            report.brier,
            report.expected_brier
        );
    }

    #[test]
    fn a4_drift_suspected_when_matured_brier_exceeds_expected() {
        // A confidently wrong model on a falling market: every label
        // is 0 while the model predicts ~0.993, so the matured Brier
        // is ~0.986 against an offline baseline of 0.25.
        let records = synth_journal(250, true, None);
        let outcome = replay(&records);
        let rows = build_dataset(&outcome.quotes, &outcome.trades, 10_000, 3).unwrap();
        assert!(rows.iter().all(|r| r.target == 0));
        // The model file is built from a normal two-class session,
        // as in production: a model trained on one session is scored
        // on a later session. Building it from the falling session
        // is not possible: with one class absent, the walk-forward
        // balanced accuracy is NaN, which serializes as null and
        // fails to reload (pre-existing predict.rs behavior).
        let mut file = {
            let train_records = synth_journal(250, false, None);
            let train_outcome = replay(&train_records);
            let train_ds =
                build_dataset(&train_outcome.quotes, &train_outcome.trades, 10_000, 3).unwrap();
            let detail = walk_forward_detailed(&train_ds, 4, 3).unwrap();
            build_fold_models_file(&detail, 10_000, 1_700_000_000_000)
        };
        file.report.brier = 0.25;
        for f in file.folds.iter_mut() {
            f.weights = [0.0; N_FEATURES];
            f.intercept = 5.0;
        }
        let model = ReadOnlyModel::from_json(&file.to_json(), 0).unwrap();
        let report = run_monitor(&records, &model, 10_000, 0.05);
        assert!(report.source_valid);
        assert!(
            matches!(report.state, QualityState::DriftSuspected { .. }),
            "confidently wrong model must assess DriftSuspected, got {:?} (brier {:?})",
            report.state,
            report.brier
        );
        let brier = report.brier.unwrap();
        assert!(
            brier > 0.9,
            "matured Brier should be near 0.986, got {brier}"
        );
    }

    #[test]
    fn a4_monitor_with_no_matured_labels_is_insufficient_data() {
        // Ten bars cannot mature anything at horizon 3 with the
        // rolling windows, and the dataset is empty, so the monitor
        // reports that calibration cannot be judged rather than
        // inventing a verdict.
        let records = synth_journal(3, false, None);
        let model = fitted_model();
        let report = run_monitor(&records, &model, 10_000, 0.05);
        assert_eq!(report.n_rows, 0);
        assert_eq!(report.n_matured, 0);
        assert!(
            matches!(report.state, QualityState::InsufficientData { .. }),
            "got {:?}",
            report.state
        );
    }

    #[test]
    fn monitor_contract_rejects_bar_grid_feature_version_and_horizon_mismatch() {
        // The fitted model is a 10,000 ms, current-feature-version,
        // horizon-3 model. A 1,000 ms monitor, a model saved under
        // another feature version, and a zero horizon are each
        // rejected before scoring, through every entry point.
        let records = synth_journal(250, false, None);
        let model = fitted_model();
        assert_eq!(model.bar_ms, 10_000);
        assert!(validate_monitor_contract(&model, 10_000).is_ok());
        assert!(run_monitor_checked(&records, &model, 10_000, 0.05).is_ok());

        let err = run_monitor_checked(&records, &model, 1_000, 0.05)
            .expect_err("1,000 ms monitor on a 10,000 ms model must be rejected");
        assert!(err.contains("bar_ms"), "unexpected error: {err}");
        assert!(Monitor::try_new(model.clone(), 0.05, 1_000).is_err());
        assert!(score_prefix_live_vs_replay(&records, &model, 1_000).is_none());
        // The legacy wrapper scores nothing under the mismatch.
        let legacy = run_monitor(&records, &model, 1_000, 0.05);
        assert_eq!(legacy.n_rows, 0);
        assert!(matches!(legacy.state, QualityState::Unreliable { .. }));

        let mut wrong_version = model.clone();
        wrong_version.feature_version = "v999".to_string();
        let err = run_monitor_checked(&records, &wrong_version, 10_000, 0.05)
            .expect_err("mismatched feature version must be rejected");
        assert!(err.contains("feature version"), "unexpected error: {err}");
        assert!(wrong_version.validate_monitor_contract(10_000).is_err());

        let mut zero_horizon = model.clone();
        zero_horizon.horizon_bars = 0;
        let err = run_monitor_checked(&records, &zero_horizon, 10_000, 0.05)
            .expect_err("zero horizon must be rejected");
        assert!(err.contains("horizon"), "unexpected error: {err}");
    }

    #[test]
    fn overflow_or_incomplete_source_is_unreliable_despite_continuous_depth() {
        // Continuous depth, a quote in every bar, valid replay:
        // only the overflow record says records were dropped.
        // The segment must still assess Unreliable.
        let model = fitted_model();
        let mut records = synth_journal(250, false, None);
        let end = records.pop().expect("session end");
        let claimed = match end {
            JournalRecord::SessionEnd { records } => records,
            other => panic!("expected session end, got {other:?}"),
        };
        records.push(JournalRecord::Overflow { dropped: 7 });
        records.push(JournalRecord::SessionEnd {
            records: claimed + 1,
        });
        let outcome = replay(&records);
        assert!(!outcome.source_complete);
        assert_eq!(outcome.overflow_dropped, 7);
        let status = bar_status(&outcome.quotes, 10_000);
        assert!(
            status.iter().all(|s| s.observed),
            "fixture must have an observed quote in every bar"
        );
        assert!(!source_completeness(&records).valid);
        let report = run_monitor_checked(&records, &model, 10_000, 0.05)
            .expect("contract matches, so a report is produced");
        assert!(!report.source_valid);
        assert!(
            report.source_reason.contains("overflow"),
            "reason: {}",
            report.source_reason
        );
        assert!(
            matches!(report.state, QualityState::Unreliable { .. }),
            "overflow source must assess Unreliable, got {:?}",
            report.state
        );

        // A journal with no session end is an incomplete capture
        // and is likewise Unreliable, not Healthy.
        let mut truncated = synth_journal(250, false, None);
        truncated.pop();
        assert!(!source_completeness(&truncated).valid);
        let report = run_monitor_checked(&truncated, &model, 10_000, 0.05)
            .expect("contract matches, so a report is produced");
        assert!(!report.source_valid);
        assert!(
            report.source_reason.contains("session_end"),
            "reason: {}",
            report.source_reason
        );
        assert!(matches!(report.state, QualityState::Unreliable { .. }));
    }
}
