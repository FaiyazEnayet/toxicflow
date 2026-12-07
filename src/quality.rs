//! Forecast quality score and abstention gate (P8 part 1: implementation
//! and deterministic fixtures).
//!
//! The score ranks how much the current book can be trusted, from
//! features knowable at decision time only:
//!   - time since the last successful resync,
//!   - quote age (time since the latest touch quote),
//!   - sequence validity (no gap in the update-id chain),
//!   - update arrival skew (the latest inter-arrival gap against the
//!     median of the gaps before it),
//!   - recent reconnects (resyncs in the trailing observation window),
//!   - spread in ticks,
//!   - top-5 depth.
//!
//! The score never predicts returns: no return, price, or future
//! information enters any feature, and no weight is fitted to returns.
//! The weights and the default threshold are preregistered below; the
//! threshold is selected from training data in part 2, not here.
//!
//! The abstention gate is strict: an invalid book never produces a
//! prediction, whatever the score says, and a score below the threshold
//! abstains. Every decision uses only diagnostics available at or
//! before its own event; appending later events cannot change earlier
//! decisions (pinned by the no-lookahead tests).
//!
//! What this part does NOT do: it makes no claim about predictive
//! performance on real data. The fixture pilot (`run_pilot`) runs the
//! score over the deterministic fault traces and reports counts only.
//! Whether abstention improves reliability at matched coverage is the
//! part 2 study on independent sessions.

use crate::direction_manifest::sha256_hex;
use crate::fault_injection::{
    run_twenty_traces, FaultLedger, IntegrityState, SeededRng, TraceResult,
};
use crate::orderbook::OrderBook;

/// Preregistered quality configuration: every weight, scale, and
/// threshold the score uses. Nothing here is fitted to returns; the
/// values are fixed before any pilot run, and the threshold is
/// re-selected from training data in part 2.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityConfig {
    /// Weight of the resync-freshness component.
    pub weight_freshness: f64,
    /// Weight of the quote-age component.
    pub weight_quote_age: f64,
    /// Weight of the sequence-validity component.
    pub weight_sequence: f64,
    /// Weight of the arrival-skew component.
    pub weight_skew: f64,
    /// Weight of the recent-reconnects component.
    pub weight_reconnects: f64,
    /// Weight of the spread component.
    pub weight_spread: f64,
    /// Weight of the depth component.
    pub weight_depth: f64,
    /// Score below this abstains. Preregistered default; part 2
    /// selects it from training data.
    pub threshold: f64,
    /// Half-life for the resync-freshness decay, in ms.
    pub resync_half_life_ms: i64,
    /// Half-life for the quote-age decay, in ms.
    pub quote_age_half_life_ms: i64,
    /// Scale for the arrival-skew decay, in ms.
    pub skew_scale_ms: i64,
    /// Trailing observation window counted for recent reconnects.
    pub reconnect_window: usize,
    /// Spread, in ticks, at which the spread component reaches zero.
    pub spread_cap_ticks: f64,
    /// Depth scale for the saturating depth component, in base units.
    pub depth_scale: f64,
    /// Tick size used to express spreads in ticks.
    pub tick_size: f64,
    /// Trailing window for the activity count, in ms.
    pub activity_window_ms: i64,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            weight_freshness: 0.20,
            weight_quote_age: 0.15,
            weight_sequence: 0.20,
            weight_skew: 0.10,
            weight_reconnects: 0.15,
            weight_spread: 0.10,
            weight_depth: 0.10,
            threshold: 0.50,
            resync_half_life_ms: 60_000,
            quote_age_half_life_ms: 5_000,
            skew_scale_ms: 1_000,
            reconnect_window: 20,
            spread_cap_ticks: 5.0,
            depth_scale: 10.0,
            tick_size: 0.10,
            activity_window_ms: 60_000,
        }
    }
}

impl QualityConfig {
    /// Sum of the component weights; the preregistered default sums
    /// to exactly 1.0.
    pub fn weights_sum(&self) -> f64 {
        self.weight_freshness
            + self.weight_quote_age
            + self.weight_sequence
            + self.weight_skew
            + self.weight_reconnects
            + self.weight_spread
            + self.weight_depth
    }

    /// One stable line carrying the whole config, used by the pilot
    /// manifest so a config change is visible in the checked-in file.
    pub fn canonical_line(&self) -> String {
        format!(
            "threshold={:.2} weights freshness={:.2} quote_age={:.2} sequence={:.2} skew={:.2} reconnects={:.2} spread={:.2} depth={:.2} resync_half_life_ms={} quote_age_half_life_ms={} skew_scale_ms={} reconnect_window={} spread_cap_ticks={:.2} depth_scale={:.2} tick_size={:.2} activity_window_ms={}",
            self.threshold,
            self.weight_freshness,
            self.weight_quote_age,
            self.weight_sequence,
            self.weight_skew,
            self.weight_reconnects,
            self.weight_spread,
            self.weight_depth,
            self.resync_half_life_ms,
            self.quote_age_half_life_ms,
            self.skew_scale_ms,
            self.reconnect_window,
            self.spread_cap_ticks,
            self.depth_scale,
            self.tick_size,
            self.activity_window_ms,
        )
    }
}

/// The preregistered configuration (the `Default`, named so the
/// preregistration is explicit at every call site).
pub fn preregistered_quality_config() -> QualityConfig {
    QualityConfig::default()
}

/// Knowable-at-decision features for one observation. Every field is
/// computed from events at or before the decision event; nothing here
/// looks ahead.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityFeatures {
    /// Milliseconds since the last successful resync. The opening
    /// snapshot counts as the initial sync, so this is measured from
    /// the first observation when no resync has happened yet.
    pub ms_since_resync: i64,
    /// Milliseconds since the latest touch quote at decision time.
    /// `None` when no touch quote has ever been observed: the book
    /// cannot be shown fresh, so the component scores zero.
    pub quote_age_ms: Option<i64>,
    /// False when the update-id chain has a gap at or before this
    /// event (an update id was skipped). A duplicate or stale
    /// redelivery does not break the chain: the book is complete,
    /// just redundant.
    pub sequence_valid: bool,
    /// Latest inter-arrival gap minus the median of the gaps before
    /// it, in ms. Zero while fewer than three previous gaps exist:
    /// with no history there is no evidence of lateness.
    pub arrival_skew_ms: i64,
    /// Resyncs among the trailing `reconnect_window` observations,
    /// including this one. A resync fixes the book but signals an
    /// unstable feed, so it counts against the score even as
    /// `ms_since_resync` resets to zero.
    pub recent_reconnects: u32,
    /// Current spread in ticks. `None` when no touch quote exists at
    /// decision time; the component is then neutral (0.5), not zero:
    /// an unmeasured spread is no evidence either way.
    pub spread_ticks: Option<f64>,
    /// Top-5 bid plus top-5 ask size, in base units. `None` when the
    /// caller could not measure depth; neutral (0.5) like the spread.
    pub depth_top5: Option<f64>,
}

impl Default for QualityFeatures {
    /// Neutral reference features: a fresh, valid, one-tick book with
    /// moderate depth. Scores 0.95 under the preregistered config.
    fn default() -> Self {
        Self {
            ms_since_resync: 0,
            quote_age_ms: Some(0),
            sequence_valid: true,
            arrival_skew_ms: 0,
            recent_reconnects: 0,
            spread_ticks: Some(1.0),
            depth_top5: Some(10.0),
        }
    }
}

/// One component of the score, always in [0, 1]. The direction is
/// fixed: fresher is better, older is worse, valid beats invalid,
/// late arrivals, reconnects, wide spreads, and thin books all lower
/// the score.
fn freshness_component(ms_since_resync: i64, half_life_ms: i64) -> f64 {
    let ms = ms_since_resync.max(0) as f64;
    2f64.powf(-ms / half_life_ms.max(1) as f64)
}

fn quote_age_component(quote_age_ms: Option<i64>, half_life_ms: i64) -> f64 {
    match quote_age_ms {
        None => 0.0,
        Some(age) => {
            let age = age.max(0) as f64;
            2f64.powf(-age / half_life_ms.max(1) as f64)
        }
    }
}

fn skew_component(arrival_skew_ms: i64, scale_ms: i64) -> f64 {
    if arrival_skew_ms <= 0 {
        1.0
    } else {
        2f64.powf(-arrival_skew_ms as f64 / scale_ms.max(1) as f64)
    }
}

fn reconnects_component(recent_reconnects: u32) -> f64 {
    1.0 / (1.0 + recent_reconnects as f64)
}

fn spread_component(spread_ticks: Option<f64>, cap_ticks: f64) -> f64 {
    match spread_ticks {
        None => 0.5,
        Some(t) => {
            if !t.is_finite() {
                return 0.5;
            }
            if t < 0.0 {
                // A crossed book has a negative spread; that is the
                // worst case for trust, not the best.
                0.0
            } else if t <= 1.0 {
                1.0
            } else {
                (1.0 - (t - 1.0) / (cap_ticks - 1.0).max(1.0)).max(0.0)
            }
        }
    }
}

fn depth_component(depth_top5: Option<f64>, scale: f64) -> f64 {
    match depth_top5 {
        None => 0.5,
        Some(d) => {
            if !d.is_finite() || d <= 0.0 {
                0.0
            } else {
                d / (d + scale.max(0.0))
            }
        }
    }
}

/// The forecast quality score for one observation, in [0, 1]: the
/// weight-weighted mean of the seven components. A pure function of
/// the features and the config: no randomness, no returns, no future
/// information.
pub fn quality_score(features: &QualityFeatures, config: &QualityConfig) -> f64 {
    let weighted = config.weight_freshness
        * freshness_component(features.ms_since_resync, config.resync_half_life_ms)
        + config.weight_quote_age
            * quote_age_component(features.quote_age_ms, config.quote_age_half_life_ms)
        + config.weight_sequence * if features.sequence_valid { 1.0 } else { 0.0 }
        + config.weight_skew * skew_component(features.arrival_skew_ms, config.skew_scale_ms)
        + config.weight_reconnects * reconnects_component(features.recent_reconnects)
        + config.weight_spread * spread_component(features.spread_ticks, config.spread_cap_ticks)
        + config.weight_depth * depth_component(features.depth_top5, config.depth_scale);
    let score = weighted / config.weights_sum();
    score.clamp(0.0, 1.0)
}

/// The outcome of the abstention gate for one observation.
#[derive(Debug, Clone, PartialEq)]
pub enum QualityDecision {
    /// The book may be used for a prediction.
    Predict { score: f64 },
    /// No prediction from this observation, with the reason recorded.
    Abstain { score: f64, reason: String },
}

impl QualityDecision {
    pub fn is_predict(&self) -> bool {
        matches!(self, QualityDecision::Predict { .. })
    }

    pub fn score(&self) -> f64 {
        match self {
            QualityDecision::Predict { score } | QualityDecision::Abstain { score, .. } => *score,
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            QualityDecision::Predict { .. } => None,
            QualityDecision::Abstain { reason, .. } => Some(reason),
        }
    }
}

/// Apply the abstention gate. The integrity check comes first and is
/// absolute: an invalid book never produces a prediction, whatever
/// the score says. A valid book with a score below the threshold
/// abstains on the score; at or above it, it predicts.
pub fn decide(integrity: &IntegrityState, score: f64, threshold: f64) -> QualityDecision {
    match integrity {
        IntegrityState::Invalid { reason } => QualityDecision::Abstain {
            score,
            reason: format!("invalid book: {reason}"),
        },
        IntegrityState::Valid => {
            if score < threshold {
                QualityDecision::Abstain {
                    score,
                    reason: format!("quality score {score:.4} below threshold {threshold:.4}"),
                }
            } else {
                QualityDecision::Predict { score }
            }
        }
    }
}

/// Spread and depth diagnostics read off a book at decision time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BookDiagnostics {
    /// (best ask - best bid) / tick size.
    pub spread_ticks: f64,
    /// Sum of the top-5 bid sizes plus the top-5 ask sizes.
    pub depth_top5: f64,
}

/// Read spread and top-5 depth off a book. `None` when the book has
/// no best bid or no best ask: a one-sided or empty book carries no
/// spread diagnostic.
pub fn diagnostics_from_book(book: &OrderBook, tick_size: f64) -> Option<BookDiagnostics> {
    let (bp, _) = book.best_bid()?;
    let (ap, _) = book.best_ask()?;
    let tick = if tick_size > 0.0 && tick_size.is_finite() {
        tick_size
    } else {
        1.0
    };
    let depth_top5: f64 = book
        .bid_levels()
        .iter()
        .take(5)
        .map(|(_, q)| *q)
        .sum::<f64>()
        + book
            .ask_levels()
            .iter()
            .take(5)
            .map(|(_, q)| *q)
            .sum::<f64>();
    Some(BookDiagnostics {
        spread_ticks: (ap - bp) / tick,
        depth_top5,
    })
}

/// One observation fed to the tracker: a single depth event after it
/// has been applied to the book, with the diagnostics the decision
/// may use. Everything here is at or before the decision event.
#[derive(Debug, Clone)]
pub struct TrackerObservation {
    /// Exchange timestamp of the event, in ms.
    pub event_ms: i64,
    /// First update id of the event.
    pub u_first: i64,
    /// Last update id of the event.
    pub u_last: i64,
    /// Integrity of the book after the event.
    pub integrity: IntegrityState,
    /// Touch quote after the event, if the book has one.
    pub touch: Option<(f64, f64, f64, f64)>,
    /// True when this event follows a successful resync (the book
    /// was re-synced from a snapshot for this event).
    pub resynced: bool,
    /// Spread/depth diagnostics read off the book, when the caller
    /// measured them. When absent, the spread comes from the touch
    /// quote and the depth component is neutral.
    pub diagnostics: Option<BookDiagnostics>,
}

/// One assessed observation: its features, score, gate decision, and
/// trailing activity.
#[derive(Debug, Clone)]
pub struct TrackedDecision {
    pub event_index: usize,
    pub event_ms: i64,
    pub features: QualityFeatures,
    pub score: f64,
    pub decision: QualityDecision,
    /// Depth events in the trailing `activity_window_ms` ending at
    /// this event, including this one. The activity-only control
    /// selects on this, never on the score.
    pub activity: usize,
}

/// Per-observation quality tracker. It accumulates only diagnostics
/// from events it has already seen: the features for event `i` never
/// depend on any event after `i`.
#[derive(Debug)]
pub struct QualityTracker {
    config: QualityConfig,
    last_u: Option<i64>,
    last_touch_ms: Option<i64>,
    gaps: Vec<i64>,
    last_event_ms: Option<i64>,
    resync_flags: Vec<bool>,
    last_resync_ms: Option<i64>,
    event_times: Vec<i64>,
    n_observed: usize,
}

impl QualityTracker {
    pub fn new(config: QualityConfig) -> Self {
        Self {
            config,
            last_u: None,
            last_touch_ms: None,
            gaps: Vec::new(),
            last_event_ms: None,
            resync_flags: Vec::new(),
            last_resync_ms: None,
            event_times: Vec::new(),
            n_observed: 0,
        }
    }

    pub fn config(&self) -> &QualityConfig {
        &self.config
    }

    /// Assess one observation and advance the tracker. The decision
    /// for this event uses only this event and earlier ones.
    pub fn observe(&mut self, obs: TrackerObservation) -> TrackedDecision {
        let event_index = self.n_observed;
        // Sequence validity: a gap is an update id skipped past the
        // last one seen. A duplicate or stale redelivery (u_first at
        // or below the last id) keeps the chain intact.
        let sequence_valid = match self.last_u {
            None => true,
            Some(last) => obs.u_first <= last + 1,
        };
        if let Some(last) = self.last_u {
            if obs.u_last > last {
                self.last_u = Some(obs.u_last);
            }
        } else {
            self.last_u = Some(obs.u_last);
        }
        // The opening snapshot is the initial sync: the resync clock
        // starts at the first observation.
        if self.last_resync_ms.is_none() {
            self.last_resync_ms = Some(obs.event_ms);
        }
        if obs.resynced {
            self.last_resync_ms = Some(obs.event_ms);
        }
        let ms_since_resync = obs.event_ms - self.last_resync_ms.expect("clock started");
        // Quote age: the current touch, when there is one, is the
        // latest quote at decision time.
        let quote_age_ms = match obs.touch {
            Some(_) => {
                self.last_touch_ms = Some(obs.event_ms);
                Some(0)
            }
            None => self.last_touch_ms.map(|t| obs.event_ms - t),
        };
        // Arrival skew against the median of the gaps before this
        // one; no history yet means no evidence of lateness.
        let arrival_skew_ms = match self.last_event_ms {
            None => 0,
            Some(prev) => {
                let gap = obs.event_ms - prev;
                let skew = if self.gaps.len() >= 3 {
                    gap - median_i64(&self.gaps)
                } else {
                    0
                };
                self.gaps.push(gap);
                skew
            }
        };
        self.last_event_ms = Some(obs.event_ms);
        // Recent reconnects over the trailing window, this event
        // included.
        self.resync_flags.push(obs.resynced);
        let window = self.config.reconnect_window.max(1);
        let start = self.resync_flags.len().saturating_sub(window);
        let recent_reconnects = self.resync_flags[start..].iter().filter(|f| **f).count() as u32;
        // Spread from the measured diagnostics, else from the touch
        // quote; depth only from the measured diagnostics.
        let tick = self.config.tick_size;
        let (spread_ticks, depth_top5) = match obs.diagnostics {
            Some(d) => (Some(d.spread_ticks), Some(d.depth_top5)),
            None => (obs.touch.map(|(bp, _, ap, _)| (ap - bp) / tick), None),
        };
        let features = QualityFeatures {
            ms_since_resync,
            quote_age_ms,
            sequence_valid,
            arrival_skew_ms,
            recent_reconnects,
            spread_ticks,
            depth_top5,
        };
        let score = quality_score(&features, &self.config);
        let decision = decide(&obs.integrity, score, self.config.threshold);
        // Trailing activity: events in the activity window ending at
        // this event, this one included.
        self.event_times.push(obs.event_ms);
        let window_start = obs.event_ms - self.config.activity_window_ms;
        let activity = self
            .event_times
            .iter()
            .filter(|t| **t >= window_start)
            .count();
        self.n_observed += 1;
        TrackedDecision {
            event_index,
            event_ms: obs.event_ms,
            features,
            score,
            decision,
            activity,
        }
    }
}

/// Median of a nonempty slice of i64. Even counts take the mean of
/// the two middle values (integer division, rounded down).
fn median_i64(xs: &[i64]) -> i64 {
    debug_assert!(!xs.is_empty());
    let mut sorted = xs.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    }
}

/// Assess every observation of one fault-injection trace with a fresh
/// tracker. A resync is marked where the trace returns to Valid after
/// an Invalid observation: that is the event the sync machine
/// re-synced the book for. The fault traces carry single-id events,
/// so `u_first == u_last == update_id`.
pub fn assess_trace(trace: &TraceResult) -> Vec<TrackedDecision> {
    assess_trace_with_config(trace, &preregistered_quality_config())
}

/// Same as `assess_trace` with an explicit config.
pub fn assess_trace_with_config(
    trace: &TraceResult,
    config: &QualityConfig,
) -> Vec<TrackedDecision> {
    let mut tracker = QualityTracker::new(config.clone());
    let mut out = Vec::with_capacity(trace.observations.len());
    for (i, o) in trace.observations.iter().enumerate() {
        let resynced =
            i > 0 && !trace.observations[i - 1].integrity.is_valid() && o.integrity.is_valid();
        out.push(tracker.observe(TrackerObservation {
            event_ms: o.event_ms,
            u_first: o.update_id,
            u_last: o.update_id,
            integrity: o.integrity.clone(),
            touch: o.touch,
            resynced,
            diagnostics: None,
        }));
    }
    out
}

/// Per-stratum counts for the coverage report: score bands with the
/// number of observations and the number accepted (predicted) in each.
#[derive(Debug, Clone, PartialEq)]
pub struct StratumCounts {
    pub lo: f64,
    pub hi: f64,
    pub n_total: usize,
    pub n_accepted: usize,
}

/// Score bands for the coverage report: [0, 0.25), [0.25, 0.5),
/// [0.5, 0.75), [0.75, 0.9), [0.9, 1.0]. The top band includes 1.0.
pub const STRATA_EDGES: [f64; 6] = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0];

/// Coverage report over assessed decisions: per-stratum totals and
/// acceptances, plus the overall accepted-opportunity count. Counts
/// only; no performance claim is attached to them here.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageReport {
    pub strata: Vec<StratumCounts>,
    pub total: usize,
    pub accepted: usize,
}

impl CoverageReport {
    /// Digest of the canonical per-stratum counts, for the manifest.
    pub fn digest(&self) -> String {
        let mut text = String::new();
        for s in &self.strata {
            text.push_str(&format!(
                "{}-{}:{}:{}\n",
                s.lo, s.hi, s.n_total, s.n_accepted
            ));
        }
        sha256_hex(text.as_bytes())
    }
}

/// Build the coverage report for a set of assessed decisions.
pub fn coverage_report(decisions: &[TrackedDecision]) -> CoverageReport {
    let mut strata: Vec<StratumCounts> = STRATA_EDGES
        .windows(2)
        .map(|w| StratumCounts {
            lo: w[0],
            hi: w[1],
            n_total: 0,
            n_accepted: 0,
        })
        .collect();
    let mut accepted = 0usize;
    for d in decisions {
        let score = d.score.clamp(0.0, 1.0);
        let idx = if score >= 1.0 {
            strata.len() - 1
        } else {
            STRATA_EDGES
                .windows(2)
                .position(|w| score >= w[0] && score < w[1])
                .unwrap_or(strata.len() - 1)
        };
        strata[idx].n_total += 1;
        if d.decision.is_predict() {
            strata[idx].n_accepted += 1;
            accepted += 1;
        }
    }
    CoverageReport {
        strata,
        total: decisions.len(),
        accepted,
    }
}

/// Matched-coverage control sets for one accepted set: the same
/// number of observations, selected without the score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedControls {
    /// The most active observations (highest trailing activity,
    /// ties broken by earliest index).
    pub activity_only: Vec<usize>,
    /// A seeded shuffle of all observations (deterministic).
    pub random: Vec<usize>,
}

/// Select the matched-coverage controls. `accepted` holds the indices
/// of the predicted observations; `activity` holds every
/// observation's trailing activity. Both control sets have exactly
/// `accepted.len()` members, so a part 2 comparison at matched
/// coverage compares equal-sized sets.
pub fn matched_controls(
    n_total: usize,
    accepted: &[usize],
    activity: &[usize],
    seed: u64,
) -> MatchedControls {
    let k = accepted.len();
    let mut by_activity: Vec<usize> = (0..n_total).collect();
    by_activity.sort_by(|&a, &b| {
        activity
            .get(b)
            .copied()
            .unwrap_or(0)
            .cmp(&activity.get(a).copied().unwrap_or(0))
            .then(a.cmp(&b))
    });
    let mut activity_only: Vec<usize> = by_activity.into_iter().take(k).collect();
    activity_only.sort_unstable();
    let mut shuffled: Vec<usize> = (0..n_total).collect();
    let mut rng = SeededRng::new(seed);
    for i in (1..shuffled.len()).rev() {
        let j = rng.below(i + 1);
        shuffled.swap(i, j);
    }
    let mut random: Vec<usize> = shuffled.into_iter().take(k).collect();
    random.sort_unstable();
    MatchedControls {
        activity_only,
        random,
    }
}

/// Digest of an index set, for the manifest.
pub fn digest_indices(indices: &[usize]) -> String {
    let text: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
    sha256_hex(text.join(",").as_bytes())
}

/// Outcome of the fixture pilot: the 20 deterministic fault traces
/// assessed with the preregistered config, aggregated. Counts only.
#[derive(Debug, Clone)]
pub struct PilotSummary {
    pub n_traces: usize,
    pub n_observations: usize,
    pub n_valid: usize,
    pub n_invalid: usize,
    pub n_predicted: usize,
    pub n_abstained_invalid: usize,
    pub n_abstained_score: usize,
    pub coverage: CoverageReport,
    /// Every assessed decision, pooled across traces in trace order.
    pub decisions: Vec<TrackedDecision>,
    /// Matched-coverage controls over the pooled accepted set.
    pub controls: MatchedControls,
}

/// Run the fixture pilot: assess all 20 deterministic fault traces
/// and aggregate the counts. Deterministic: the same code always
/// produces the same summary.
pub fn run_pilot() -> PilotSummary {
    run_pilot_with_config(&preregistered_quality_config())
}

/// Same as `run_pilot` with an explicit config.
pub fn run_pilot_with_config(config: &QualityConfig) -> PilotSummary {
    let (traces, _ledger) = run_twenty_traces();
    let mut decisions: Vec<TrackedDecision> = Vec::new();
    let mut n_valid = 0usize;
    let mut n_invalid = 0usize;
    for trace in &traces {
        let assessed = assess_trace_with_config(trace, config);
        for d in assessed {
            decisions.push(d);
        }
        n_valid += trace
            .observations
            .iter()
            .filter(|o| o.integrity.is_valid())
            .count();
        n_invalid += trace
            .observations
            .iter()
            .filter(|o| !o.integrity.is_valid())
            .count();
    }
    let n_predicted = decisions.iter().filter(|d| d.decision.is_predict()).count();
    let n_abstained_invalid = decisions
        .iter()
        .filter(|d| {
            matches!(d.decision, QualityDecision::Abstain { ref reason, .. } if reason.starts_with("invalid book"))
        })
        .count();
    let n_abstained_score = decisions.len() - n_predicted - n_abstained_invalid;
    let coverage = coverage_report(&decisions);
    let accepted: Vec<usize> = decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.decision.is_predict())
        .map(|(i, _)| i)
        .collect();
    let activity: Vec<usize> = decisions.iter().map(|d| d.activity).collect();
    let controls = matched_controls(decisions.len(), &accepted, &activity, 20261212);
    PilotSummary {
        n_traces: traces.len(),
        n_observations: decisions.len(),
        n_valid,
        n_invalid,
        n_predicted,
        n_abstained_invalid,
        n_abstained_score,
        coverage,
        decisions,
        controls,
    }
}

/// The honest pilot statement, published with the counts: what the
/// fixture pilot does and does not support.
pub const PILOT_NULL_STATEMENT: &str = "null: no predictive-performance claim is supported by this fixture pilot; the score and threshold are preregistered, not fitted to returns, and the traces are synthetic fault fixtures, not real sessions; whether abstention improves reliability at matched coverage is part 2 on independent sessions";

/// Deterministic manifest text for the pilot: preregistered config,
/// fixture inputs, pilot counts, per-stratum counts, and control
/// digests. The checked-in `experiments/p8/manifest.json` must match
/// this text exactly.
pub fn quality_manifest() -> String {
    let config = preregistered_quality_config();
    let pilot = run_pilot();
    let mut out = String::new();
    out.push_str("toxicflow P8 part 1 quality pilot manifest v1\n");
    out.push_str(&format!("config {}\n", config.canonical_line()));
    out.push_str("fixtures traces=20 seeds=20261212..20261231 events_per_trace=40\n");
    out.push_str(&format!(
        "pilot observations={} valid={} invalid={} predicted={} abstained_invalid={} abstained_score={}\n",
        pilot.n_observations,
        pilot.n_valid,
        pilot.n_invalid,
        pilot.n_predicted,
        pilot.n_abstained_invalid,
        pilot.n_abstained_score,
    ));
    out.push_str("strata");
    for s in &pilot.coverage.strata {
        out.push_str(&format!(
            " [{:.2}-{:.2}: total={} accepted={}]",
            s.lo, s.hi, s.n_total, s.n_accepted
        ));
    }
    out.push('\n');
    out.push_str(&format!(
        "controls activity_only_digest={} random_digest={}\n",
        digest_indices(&pilot.controls.activity_only),
        digest_indices(&pilot.controls.random),
    ));
    out.push_str(PILOT_NULL_STATEMENT);
    out.push('\n');
    out
}

/// The fault and coverage ledger behind the pilot traces, for callers
/// that need the injected-fault record alongside the quality counts.
pub fn pilot_ledger() -> FaultLedger {
    let (_, ledger) = run_twenty_traces();
    ledger
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p8_preregistered_weights_sum_to_one() {
        let cfg = preregistered_quality_config();
        assert!((cfg.weights_sum() - 1.0).abs() < 1e-12);
        assert_eq!(cfg.threshold, 0.50);
    }

    #[test]
    fn p8_score_neutral_reference_is_095() {
        // Default features: every component 1.0 except depth 0.5
        // (10.0 / (10.0 + 10.0)), so the score is 1.0 - 0.10 * 0.5.
        let score = quality_score(&QualityFeatures::default(), &preregistered_quality_config());
        assert!((score - 0.95).abs() < 1e-12, "score {score}");
    }

    #[test]
    fn p8_score_is_monotone_in_each_feature() {
        let cfg = preregistered_quality_config();
        let base = QualityFeatures::default();
        // Fresher resync scores higher.
        let stale = QualityFeatures {
            ms_since_resync: 600_000,
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&stale, &cfg));
        // Older quote scores lower.
        let old_quote = QualityFeatures {
            quote_age_ms: Some(60_000),
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&old_quote, &cfg));
        // No quote at all scores lower still (component zero).
        let no_quote = QualityFeatures {
            quote_age_ms: None,
            ..base.clone()
        };
        assert!(quality_score(&old_quote, &cfg) > quality_score(&no_quote, &cfg));
        // An invalid sequence scores lower.
        let gap = QualityFeatures {
            sequence_valid: false,
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&gap, &cfg));
        // A late arrival scores lower.
        let late = QualityFeatures {
            arrival_skew_ms: 5_000,
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&late, &cfg));
        // More reconnects score lower.
        let reconnected = QualityFeatures {
            recent_reconnects: 3,
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&reconnected, &cfg));
        // A wider spread scores lower; a crossed book scores worst.
        let wide = QualityFeatures {
            spread_ticks: Some(4.0),
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&wide, &cfg));
        let crossed = QualityFeatures {
            spread_ticks: Some(-1.0),
            ..base.clone()
        };
        assert!(quality_score(&wide, &cfg) > quality_score(&crossed, &cfg));
        // A thinner book scores lower.
        let thin = QualityFeatures {
            depth_top5: Some(0.5),
            ..base.clone()
        };
        assert!(quality_score(&base, &cfg) > quality_score(&thin, &cfg));
    }

    #[test]
    fn p8_score_stays_in_unit_interval() {
        let cfg = preregistered_quality_config();
        for features in [
            QualityFeatures {
                ms_since_resync: i64::MAX,
                quote_age_ms: Some(i64::MAX),
                sequence_valid: false,
                arrival_skew_ms: i64::MAX,
                recent_reconnects: u32::MAX,
                spread_ticks: Some(1e9),
                depth_top5: Some(0.0),
            },
            QualityFeatures {
                ms_since_resync: -5,
                quote_age_ms: Some(-5),
                sequence_valid: true,
                arrival_skew_ms: -100,
                recent_reconnects: 0,
                spread_ticks: Some(f64::NAN),
                depth_top5: Some(f64::INFINITY),
            },
        ] {
            let s = quality_score(&features, &cfg);
            assert!(s.is_finite() && (0.0..=1.0).contains(&s), "score {s}");
        }
    }

    #[test]
    fn p8_decide_gate_overrides_a_passing_score() {
        let cfg = preregistered_quality_config();
        let d = decide(
            &IntegrityState::Invalid {
                reason: "sequence gap".to_string(),
            },
            1.0,
            cfg.threshold,
        );
        assert!(!d.is_predict());
        assert!(d.reason().unwrap().starts_with("invalid book"));
        assert_eq!(d.score(), 1.0);
    }

    #[test]
    fn p8_decide_threshold_boundary_predicts() {
        let cfg = preregistered_quality_config();
        assert!(decide(&IntegrityState::Valid, cfg.threshold, cfg.threshold).is_predict());
        assert!(!decide(&IntegrityState::Valid, cfg.threshold - 1e-9, cfg.threshold).is_predict());
    }

    #[test]
    fn p8_diagnostics_from_book_reads_spread_and_depth() {
        let mut book = OrderBook::new();
        book.from_snapshot(
            &[(100.0, 5.0), (99.9, 3.0), (99.8, 2.0)],
            &[(100.1, 4.0), (100.2, 2.0), (100.3, 1.0)],
            100,
        );
        let d = diagnostics_from_book(&book, 0.10).expect("two-sided book");
        assert!((d.spread_ticks - 1.0).abs() < 1e-12);
        assert!((d.depth_top5 - 17.0).abs() < 1e-12);
        let empty = OrderBook::new();
        assert!(diagnostics_from_book(&empty, 0.10).is_none());
    }

    #[test]
    fn p8_median_i64_is_exact() {
        assert_eq!(median_i64(&[5]), 5);
        assert_eq!(median_i64(&[1, 3, 2]), 2);
        assert_eq!(median_i64(&[1, 2, 3, 4]), 2);
        assert_eq!(median_i64(&[10, 0, 10]), 10);
    }
}
