//! Event-time and volume-time signal survival (P7 part 1: implementation
//! and deterministic fixtures).
//!
//! The question is whether predictive usefulness follows the count of
//! price-change, trade, or depth events rather than a fixed calendar
//! horizon: '30 seconds' may be too long during fast markets and too
//! short during quiet markets. This module builds the machinery to ask
//! it honestly: decision rows on the 10 s bar grid, with clock-time
//! labels (1, 3, 6, 30 bars) alongside event-time labels (future
//! mid-change counts, future quote counts, future traded-volume
//! thresholds), all read from observations strictly after the decision
//! bar close.
//!
//! The invariants, enforced by construction and pinned by fixture:
//!   - Monotonic timestamps: a non-monotonic quote or trade sequence
//!     is a typed error, never a silently reordered frame.
//!   - No future reach: a label for a decision bar uses only bars and
//!     quotes after that bar's close. Features use only the decision
//!     bar itself. Appending later quotes never changes an earlier
//!     row (prefix invariance).
//!   - Gap censoring: any horizon window touching a bar with no
//!     observed quote is censored with its reason recorded, never
//!     dropped silently and never crossed. A horizon running past the
//!     end of the data is censored as incomplete.
//!   - Full grid retained: the pilot reports every cell of the
//!     preregistered grid (`experiments/p7/grid.json`); no
//!     cherry-picked optimum. The half-life is read off the full
//!     curve, never off a selected horizon.
//!   - Signal half-life: the horizon at which the held-out accuracy of
//!     the fixed OFI-sign rule falls halfway from its peak to the
//!     majority baseline, linearly interpolated between grid points.
//!     When the curve never reaches half its peak inside the grid, or
//!     never rises above chance at all, the half-life is absent
//!     (`None`), not extrapolated. Intervals come from a moving-block
//!     bootstrap over held-out rows (30-row blocks, fixed seed).
//!
//! What this part does NOT do: it makes no claim about predictive
//! performance on real data. The pilot (`run_pilot`) runs the builder
//! and the half-life estimator over deterministic synthetic fixtures
//! with an injected decaying signal, and reports counts and curves
//! only. Whether the event-time framing beats clock time on real
//! sessions is the part 2 study on independent sessions. On the pilot
//! fixture every quote moves the mid, so the mid-change and
//! quote-count families coincide there by construction; they differ on
//! real quote streams, where most quotes leave the mid unchanged, and
//! the hand-built fixtures keep the two families distinct.

use crate::fault_injection::SeededRng;
use crate::metrics::{bar_status, ofi_bars, ofi_events, BarError, Quote, Trade};

/// Bar length the event-time frame is built on, in ms (10 s, the same
/// grid as the v3/v4/v5 frames).
pub const P7_BAR_MS: i64 = 10_000;

/// Preregistered clock-time horizons, in bars (10 s, 30 s, 60 s, 300 s).
pub const P7_CLOCK_HORIZONS_BARS: [usize; 4] = [1, 3, 6, 30];

/// Preregistered event-time horizons, in future mid-change events.
pub const P7_MID_EVENT_HORIZONS: [usize; 5] = [1, 3, 6, 10, 20];

/// Preregistered event-time horizons, in future quote events.
pub const P7_QUOTE_EVENT_HORIZONS: [usize; 4] = [10, 25, 50, 100];

/// Preregistered volume-time horizons, in BTC of future traded volume.
pub const P7_VOLUME_HORIZONS_BTC: [f64; 4] = [1.0, 5.0, 15.0, 50.0];

/// Chronological train split: the first two thirds of decision rows
/// are the train rows (any calibration is learned there only); the
/// held-out metric is computed on the last third.
pub const P7_TRAIN_FRACTION: f64 = 2.0 / 3.0;

/// Block length, in decision rows, for the moving-block bootstrap
/// intervals (30 rows, matching the 30-bar dependence the rolling
/// feature windows carry elsewhere in this codebase).
pub const P7_BLOCK_ROWS: usize = 30;

/// Bootstrap resamples for the half-life interval.
pub const P7_BOOTSTRAP_RESAMPLES: usize = 1000;

/// Fixed seed for the half-life bootstrap. Deterministic: the same
/// rows always give the same interval.
pub const P7_BOOTSTRAP_SEED: u64 = 0x5EED_07A1_0000_1208;

/// Seed for the deterministic pilot fixture.
pub const P7_PILOT_SEED: u64 = 2026_1208;

/// Bars in the deterministic pilot fixture (40 minutes on the 10 s grid).
pub const P7_PILOT_BARS: usize = 240;

/// Quotes per bar in the deterministic pilot fixture.
pub const P7_PILOT_QUOTES_PER_BAR: usize = 5;

/// Trades per bar in the deterministic pilot fixture.
pub const P7_PILOT_TRADES_PER_BAR: usize = 2;

/// Quantity of one pilot trade, in BTC.
pub const P7_PILOT_TRADE_QTY_BTC: f64 = 0.5;

/// Why a label has no value. Censored rows are counted per horizon
/// and per reason, never dropped silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CensorReason {
    /// The horizon runs past the end of the available data.
    Incomplete,
    /// The horizon window touches a bar with no observed quote.
    Gap,
}

impl CensorReason {
    /// Short stable name for reports and manifests.
    pub fn as_str(&self) -> &'static str {
        match self {
            CensorReason::Incomplete => "incomplete",
            CensorReason::Gap => "gap",
        }
    }
}

/// One horizon label: the sign of the forward mid move over that
/// horizon (1 = up, 0 = down or flat), or a recorded censoring
/// reason when the horizon could not be read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventLabel {
    /// 1 when the mid at the horizon is strictly above the decision
    /// mid, 0 otherwise. `None` when censored.
    pub value: Option<u8>,
    /// Why the label is missing, when it is.
    pub censored: Option<CensorReason>,
    /// Milliseconds from the decision bar close to the observation
    /// the label was read from. `None` when censored. Event-time
    /// horizons are variable elapsed times: the elapsed time is part
    /// of the label, never hidden.
    pub elapsed_ms: Option<i64>,
}

/// One decision row: a bar close, the OFI knowable at that close,
/// and one label per horizon in each family.
#[derive(Debug, Clone)]
pub struct EventTimeRow {
    /// Decision time: the close of the decision bar (bar start +
    /// bar length). Every label is read from observations at or
    /// after this time.
    pub decision_ms: i64,
    /// Index of the decision bar on the OFI bar grid.
    pub bar_index: usize,
    /// OFI of the decision bar itself, knowable at decision time.
    pub decision_ofi: f64,
    /// Mid of the decision bar (last observed mid in the bar).
    pub decision_mid: f64,
    /// Clock-time labels, one per `P7_CLOCK_HORIZONS_BARS` entry.
    pub clock: Vec<EventLabel>,
    /// Mid-change-event labels, one per `P7_MID_EVENT_HORIZONS` entry.
    pub mid_event: Vec<EventLabel>,
    /// Quote-event labels, one per `P7_QUOTE_EVENT_HORIZONS` entry.
    pub quote_event: Vec<EventLabel>,
    /// Volume-time labels, one per `P7_VOLUME_HORIZONS_BTC` entry.
    pub volume: Vec<EventLabel>,
}

/// What went wrong while building the event-time frame. Invalid
/// configuration or input is a typed error, never a silently empty
/// frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventTimeError {
    /// No quotes were supplied, so no bar grid exists.
    EmptyInput,
    /// The bar size must be positive; zero or negative sizes cannot
    /// partition time.
    InvalidBarSize { bar_ms: i64 },
    /// Quote timestamps must be nondecreasing.
    NonMonotonicQuotes {
        index: usize,
        previous: i64,
        current: i64,
    },
    /// Trade timestamps must be nondecreasing.
    NonMonotonicTrades {
        index: usize,
        previous: i64,
        current: i64,
    },
    /// A trade falls before the first bar start, so its bar index
    /// would be negative.
    TradeBeforeStart {
        index: usize,
        time_ms: i64,
        bar_start: i64,
    },
    /// A timestamp could not be computed without overflowing i64.
    TimestampOverflow { time_ms: i64 },
    /// The quote span implies more bars than the grid cap.
    TooManyBars { bars: u64 },
}

impl From<BarError> for EventTimeError {
    fn from(e: BarError) -> Self {
        match e {
            BarError::EmptyInput => EventTimeError::EmptyInput,
            BarError::InvalidBarSize { bar_ms } => EventTimeError::InvalidBarSize { bar_ms },
            BarError::MismatchedEvents { .. } => EventTimeError::EmptyInput,
            BarError::NonMonotonic {
                index,
                previous,
                current,
            } => EventTimeError::NonMonotonicQuotes {
                index,
                previous,
                current,
            },
            BarError::TimestampOverflow { time_ms } => {
                EventTimeError::TimestampOverflow { time_ms }
            }
            BarError::TooManyBars { bars } => EventTimeError::TooManyBars { bars },
        }
    }
}

impl std::fmt::Display for EventTimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EventTimeError::EmptyInput => write!(f, "no quotes supplied for event-time rows"),
            EventTimeError::InvalidBarSize { bar_ms } => {
                write!(f, "bar size must be positive, got {bar_ms} ms")
            }
            EventTimeError::NonMonotonicQuotes {
                index,
                previous,
                current,
            } => write!(
                f,
                "quote timestamps are not nondecreasing at index {index}: {previous} then {current}"
            ),
            EventTimeError::NonMonotonicTrades {
                index,
                previous,
                current,
            } => write!(
                f,
                "trade timestamps are not nondecreasing at index {index}: {previous} then {current}"
            ),
            EventTimeError::TradeBeforeStart {
                index,
                time_ms,
                bar_start,
            } => write!(
                f,
                "trade {index} at {time_ms} falls before the first bar start {bar_start}"
            ),
            EventTimeError::TimestampOverflow { time_ms } => {
                write!(f, "timestamp overflows i64 near {time_ms}")
            }
            EventTimeError::TooManyBars { bars } => {
                write!(f, "bar grid of {bars} bars exceeds the cap")
            }
        }
    }
}

impl std::error::Error for EventTimeError {}

/// One horizon family: which label vector of a row a curve is scored on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HorizonFamily {
    /// Fixed clock-time horizons, in bars.
    Clock,
    /// Future mid-change event counts.
    MidEvent,
    /// Future quote event counts.
    QuoteEvent,
    /// Future traded-volume thresholds, in BTC.
    Volume,
}

impl HorizonFamily {
    fn name(&self) -> &'static str {
        match self {
            HorizonFamily::Clock => "clock",
            HorizonFamily::MidEvent => "mid_event",
            HorizonFamily::QuoteEvent => "quote_event",
            HorizonFamily::Volume => "volume",
        }
    }

    /// Horizon values in the family's own units, as f64.
    fn horizons(&self) -> Vec<f64> {
        match self {
            HorizonFamily::Clock => P7_CLOCK_HORIZONS_BARS.iter().map(|&h| h as f64).collect(),
            HorizonFamily::MidEvent => P7_MID_EVENT_HORIZONS.iter().map(|&h| h as f64).collect(),
            HorizonFamily::QuoteEvent => {
                P7_QUOTE_EVENT_HORIZONS.iter().map(|&h| h as f64).collect()
            }
            HorizonFamily::Volume => P7_VOLUME_HORIZONS_BTC.to_vec(),
        }
    }

    fn labels<'a>(&self, row: &'a EventTimeRow) -> &'a [EventLabel] {
        match self {
            HorizonFamily::Clock => &row.clock,
            HorizonFamily::MidEvent => &row.mid_event,
            HorizonFamily::QuoteEvent => &row.quote_event,
            HorizonFamily::Volume => &row.volume,
        }
    }
}

/// All four horizon families, in grid order.
pub const HORIZON_FAMILIES: [HorizonFamily; 4] = [
    HorizonFamily::Clock,
    HorizonFamily::MidEvent,
    HorizonFamily::QuoteEvent,
    HorizonFamily::Volume,
];

/// Build the event-time frame: one decision row per observed bar.
///
/// Rows are built only for bars that were actually observed (a
/// carried-forward bar is never a decision bar). Labels are read from
/// observations strictly after the decision bar close; a horizon that
/// runs past the data is censored `Incomplete`, and one whose window
/// touches an unobserved bar is censored `Gap`. Returns `Err` on an
/// invalid bar grid, non-monotonic quotes or trades, a trade before
/// the first bar start, or a timestamp that would overflow i64.
pub fn build_event_time_rows(
    quotes: &[Quote],
    trades: &[Trade],
    bar_ms: i64,
) -> Result<Vec<EventTimeRow>, EventTimeError> {
    if bar_ms <= 0 {
        return Err(EventTimeError::InvalidBarSize { bar_ms });
    }
    if quotes.is_empty() {
        return Err(EventTimeError::EmptyInput);
    }
    let events = ofi_events(quotes);
    let bars = ofi_bars(quotes, &events, bar_ms)?;
    let n = bars.len();
    let mids: Vec<f64> = bars.iter().map(|b| b.2).collect();
    let t0 = bars[0].0;
    let status = bar_status(quotes, bar_ms);

    // Unsigned traded volume per bar, for the volume-time family.
    // Trades must arrive in nondecreasing time order and on or after
    // the first bar start; trades after the last bar have no bar to
    // land in and are dropped, as in `build_dataset`.
    let mut volume = vec![0.0f64; n];
    let mut prev_trade: Option<i64> = None;
    for (i, t) in trades.iter().enumerate() {
        if let Some(prev) = prev_trade {
            if t.time_ms < prev {
                return Err(EventTimeError::NonMonotonicTrades {
                    index: i,
                    previous: prev,
                    current: t.time_ms,
                });
            }
        }
        prev_trade = Some(t.time_ms);
        let offset = t
            .time_ms
            .checked_sub(t0)
            .ok_or(EventTimeError::TimestampOverflow { time_ms: t.time_ms })?;
        if offset < 0 {
            return Err(EventTimeError::TradeBeforeStart {
                index: i,
                time_ms: t.time_ms,
                bar_start: t0,
            });
        }
        let idx = (offset / bar_ms) as usize;
        if idx < n {
            volume[idx] += t.qty;
        }
    }
    // Prefix sums of unsigned volume, for the volume-time lookup.
    let mut volume_prefix = vec![0.0f64; n];
    let mut run = 0.0;
    for (i, v) in volume.iter().enumerate() {
        run += *v;
        volume_prefix[i] = run;
    }

    // Mid-change events on the quote stream: (time, mid) for every
    // quote whose mid differs from the previous quote's mid.
    let mut mid_events: Vec<(i64, f64)> = Vec::new();
    for w in quotes.windows(2) {
        if w[1].mid() != w[0].mid() {
            mid_events.push((w[1].time_ms, w[1].mid()));
        }
    }
    let quote_times: Vec<i64> = quotes.iter().map(|q| q.time_ms).collect();
    let mid_times: Vec<i64> = mid_events.iter().map(|e| e.0).collect();

    // A bar range is gap-free when every bar in it was observed.
    let window_observed = |lo: usize, hi: usize| -> bool {
        if status.len() != n {
            return true;
        }
        status[lo..=hi].iter().all(|s| s.observed)
    };
    let bar_index_of = |time_ms: i64| -> usize { ((time_ms - t0) / bar_ms).max(0) as usize };

    let mut out = Vec::new();
    for i in 0..n {
        if status.len() == n && !status[i].observed {
            continue;
        }
        let decision_close = bars[i]
            .0
            .checked_add(bar_ms)
            .ok_or(EventTimeError::TimestampOverflow { time_ms: bars[i].0 })?;
        let decision_mid = mids[i];

        // Clock-time labels: the mid h bars ahead.
        let mut clock = Vec::with_capacity(P7_CLOCK_HORIZONS_BARS.len());
        for &h in &P7_CLOCK_HORIZONS_BARS {
            let j = i + h;
            if j >= n {
                clock.push(EventLabel {
                    value: None,
                    censored: Some(CensorReason::Incomplete),
                    elapsed_ms: None,
                });
            } else if !window_observed(i + 1, j) {
                clock.push(EventLabel {
                    value: None,
                    censored: Some(CensorReason::Gap),
                    elapsed_ms: None,
                });
            } else {
                clock.push(EventLabel {
                    value: Some(u8::from(mids[j] > decision_mid)),
                    censored: None,
                    elapsed_ms: Some(h as i64 * bar_ms),
                });
            }
        }

        // Mid-change-event labels: the mid at the k-th mid-change
        // event at or after the decision close.
        let mut mid_event = Vec::with_capacity(P7_MID_EVENT_HORIZONS.len());
        let first_mid = mid_times.partition_point(|&t| t < decision_close);
        for &k in &P7_MID_EVENT_HORIZONS {
            let at = first_mid + k - 1;
            if at >= mid_events.len() {
                mid_event.push(EventLabel {
                    value: None,
                    censored: Some(CensorReason::Incomplete),
                    elapsed_ms: None,
                });
            } else {
                let (etime, emid) = mid_events[at];
                let ebar = bar_index_of(etime).min(n - 1);
                if ebar > i && !window_observed(i + 1, ebar) {
                    mid_event.push(EventLabel {
                        value: None,
                        censored: Some(CensorReason::Gap),
                        elapsed_ms: None,
                    });
                } else {
                    mid_event.push(EventLabel {
                        value: Some(u8::from(emid > decision_mid)),
                        censored: None,
                        elapsed_ms: Some(etime - decision_close),
                    });
                }
            }
        }

        // Quote-event labels: the mid of the k-th quote at or after
        // the decision close.
        let mut quote_event = Vec::with_capacity(P7_QUOTE_EVENT_HORIZONS.len());
        let first_quote = quote_times.partition_point(|&t| t < decision_close);
        for &k in &P7_QUOTE_EVENT_HORIZONS {
            let at = first_quote + k - 1;
            if at >= quotes.len() {
                quote_event.push(EventLabel {
                    value: None,
                    censored: Some(CensorReason::Incomplete),
                    elapsed_ms: None,
                });
            } else {
                let q = &quotes[at];
                let ebar = bar_index_of(q.time_ms).min(n - 1);
                if ebar > i && !window_observed(i + 1, ebar) {
                    quote_event.push(EventLabel {
                        value: None,
                        censored: Some(CensorReason::Gap),
                        elapsed_ms: None,
                    });
                } else {
                    quote_event.push(EventLabel {
                        value: Some(u8::from(q.mid() > decision_mid)),
                        censored: None,
                        elapsed_ms: Some(q.time_ms - decision_close),
                    });
                }
            }
        }

        // Volume-time labels: the mid of the first bar whose
        // cumulative traded volume after the decision bar reaches the
        // threshold.
        let mut volume_labels = Vec::with_capacity(P7_VOLUME_HORIZONS_BTC.len());
        for &threshold in &P7_VOLUME_HORIZONS_BTC {
            let target = volume_prefix[i] + threshold;
            // First bar j > i with prefix[j] >= target (1e-9 slack:
            // the volumes are exact decimals in fixtures, and the
            // slack only absorbs float summation noise).
            let mut found: Option<usize> = None;
            for (j, &prefix) in volume_prefix.iter().enumerate().skip(i + 1) {
                if prefix + 1e-9 >= target {
                    found = Some(j);
                    break;
                }
            }
            match found {
                None => volume_labels.push(EventLabel {
                    value: None,
                    censored: Some(CensorReason::Incomplete),
                    elapsed_ms: None,
                }),
                Some(j) => {
                    if !window_observed(i + 1, j) {
                        volume_labels.push(EventLabel {
                            value: None,
                            censored: Some(CensorReason::Gap),
                            elapsed_ms: None,
                        });
                    } else {
                        volume_labels.push(EventLabel {
                            value: Some(u8::from(mids[j] > decision_mid)),
                            censored: None,
                            elapsed_ms: Some((j - i) as i64 * bar_ms),
                        });
                    }
                }
            }
        }

        out.push(EventTimeRow {
            decision_ms: decision_close,
            bar_index: i,
            decision_ofi: bars[i].1,
            decision_mid,
            clock,
            mid_event,
            quote_event,
            volume: volume_labels,
        });
    }
    Ok(out)
}

/// One horizon family's held-out curve for the fixed OFI-sign rule
/// (predict up exactly when the decision bar's OFI is positive).
/// `chance` is the held-out majority rate per horizon: the accuracy
/// a rule that always predicts the majority label would score on the
/// same labeled rows.
#[derive(Debug, Clone)]
pub struct HorizonCurve {
    pub family: HorizonFamily,
    /// Horizon values in the family's own units.
    pub horizons: Vec<f64>,
    /// Held-out accuracy of the OFI-sign rule; NaN where a horizon
    /// has no labeled held-out rows.
    pub accuracy: Vec<f64>,
    /// Held-out majority rate per horizon; NaN where a horizon has
    /// no labeled held-out rows.
    pub chance: Vec<f64>,
    /// Labeled held-out rows per horizon.
    pub n: Vec<usize>,
    /// Censored held-out rows per horizon.
    pub censored: Vec<usize>,
}

/// Score one family's full curve on held-out rows. The rows must
/// already be the held-out set, in decision-time order; the rule and
/// the majority baseline are both scored on exactly the same rows.
pub fn score_family_curve(rows: &[EventTimeRow], family: HorizonFamily) -> HorizonCurve {
    let horizons = family.horizons();
    let mut accuracy = Vec::with_capacity(horizons.len());
    let mut chance = Vec::with_capacity(horizons.len());
    let mut n = Vec::with_capacity(horizons.len());
    let mut censored = Vec::with_capacity(horizons.len());
    for h in 0..horizons.len() {
        let mut correct = 0usize;
        let mut total = 0usize;
        let mut positives = 0usize;
        let mut cens = 0usize;
        for row in rows {
            let label = &family.labels(row)[h];
            match label.value {
                Some(v) => {
                    total += 1;
                    positives += usize::from(v);
                    let predicted = u8::from(row.decision_ofi > 0.0);
                    if predicted == v {
                        correct += 1;
                    }
                }
                None => {
                    cens += 1;
                }
            }
        }
        n.push(total);
        censored.push(cens);
        if total == 0 {
            accuracy.push(f64::NAN);
            chance.push(f64::NAN);
        } else {
            accuracy.push(correct as f64 / total as f64);
            let pos_rate = positives as f64 / total as f64;
            chance.push(pos_rate.max(1.0 - pos_rate));
        }
    }
    HorizonCurve {
        family,
        horizons,
        accuracy,
        chance,
        n,
        censored,
    }
}

/// Split decision rows chronologically into train and held-out sets:
/// the first `P7_TRAIN_FRACTION` of rows are train, the rest are
/// held-out. The split is by row order, which is decision-time
/// order by construction.
pub fn train_heldout_split(rows: &[EventTimeRow]) -> (&[EventTimeRow], &[EventTimeRow]) {
    let cut = ((rows.len() as f64) * P7_TRAIN_FRACTION) as usize;
    let cut = cut.min(rows.len());
    (&rows[..cut], &rows[cut..])
}

/// Score the full grid (all four families) on held-out rows.
pub fn score_all_curves(rows: &[EventTimeRow]) -> Vec<HorizonCurve> {
    HORIZON_FAMILIES
        .iter()
        .map(|&f| score_family_curve(rows, f))
        .collect()
}

/// A signal half-life read off a horizon curve: the horizon at which
/// the accuracy excess over chance falls to half its peak, linearly
/// interpolated between grid points. `peak_excess` is the largest
/// (accuracy - chance) over the curve, and `peak_horizon` is the
/// first horizon attaining it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfLife {
    /// Interpolated horizon in the family's own units.
    pub horizon: f64,
    /// Largest accuracy excess over chance on the curve.
    pub peak_excess: f64,
    /// First horizon attaining the peak excess.
    pub peak_horizon: f64,
}

/// Read the half-life off a scored curve. `None` when the curve never
/// rises above chance (no signal to halve) or never falls to half its
/// peak inside the grid (no extrapolation past the grid).
pub fn estimate_half_life(curve: &HorizonCurve) -> Option<HalfLife> {
    let mut peak_excess = 0.0f64;
    let mut peak_idx: Option<usize> = None;
    for (i, (&acc, &ch)) in curve.accuracy.iter().zip(curve.chance.iter()).enumerate() {
        if acc.is_nan() || ch.is_nan() {
            continue;
        }
        let excess = acc - ch;
        if excess > peak_excess {
            peak_excess = excess;
            peak_idx = Some(i);
        }
    }
    let peak_idx = peak_idx?;
    if peak_excess <= 0.0 {
        return None;
    }
    let target = peak_excess / 2.0;
    let peak_horizon = curve.horizons[peak_idx];
    // First grid point after the peak whose excess is at or below
    // the target. The previous non-NaN point anchors the
    // interpolation, so a gap in the curve cannot poison it.
    let mut prev_h = peak_horizon;
    let mut prev_e = peak_excess;
    for i in (peak_idx + 1)..curve.horizons.len() {
        let (acc, ch) = (curve.accuracy[i], curve.chance[i]);
        if acc.is_nan() || ch.is_nan() {
            continue;
        }
        let excess = acc - ch;
        if excess <= target {
            let h_here = curve.horizons[i];
            if (prev_e - target).abs() < 1e-12 {
                return Some(HalfLife {
                    horizon: prev_h,
                    peak_excess,
                    peak_horizon,
                });
            }
            // Linear interpolation between (prev_h, prev_e) and
            // (h_here, excess); prev_e > target >= excess by the
            // scan, so the denominator is nonzero.
            let frac = (prev_e - target) / (prev_e - excess);
            return Some(HalfLife {
                horizon: prev_h + frac * (h_here - prev_h),
                peak_excess,
                peak_horizon,
            });
        }
        prev_h = curve.horizons[i];
        prev_e = excess;
    }
    None
}

/// A moving-block bootstrap interval for the half-life, resampling
/// held-out rows in 30-row blocks with a fixed seed. Only resamples
/// whose curve yields a half-life count as defined; the interval is
/// the 2.5 / 97.5 percentiles over the defined resamples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfLifeCi {
    pub lo: Option<f64>,
    pub hi: Option<f64>,
    /// Resamples whose curve yielded a half-life.
    pub defined: usize,
    /// Resamples drawn.
    pub resamples: usize,
}

pub fn bootstrap_half_life_ci(
    rows: &[EventTimeRow],
    family: HorizonFamily,
    resamples: usize,
    seed: u64,
) -> HalfLifeCi {
    let n = rows.len();
    if n == 0 || resamples == 0 {
        return HalfLifeCi {
            lo: None,
            hi: None,
            defined: 0,
            resamples: 0,
        };
    }
    let block = P7_BLOCK_ROWS.max(1).min(n);
    let blocks_per = n.div_ceil(block);
    let mut rng = SeededRng::new(seed);
    let mut values: Vec<f64> = Vec::new();
    for _ in 0..resamples {
        let mut sample: Vec<EventTimeRow> = Vec::with_capacity(n);
        for _ in 0..blocks_per {
            let start = rng.below(n);
            for j in 0..block {
                if sample.len() == n {
                    break;
                }
                sample.push(rows[(start + j) % n].clone());
            }
        }
        let curve = score_family_curve(&sample, family);
        if let Some(hl) = estimate_half_life(&curve) {
            values.push(hl.horizon);
        }
    }
    let defined = values.len();
    if defined == 0 {
        return HalfLifeCi {
            lo: None,
            hi: None,
            defined: 0,
            resamples,
        };
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = values[((0.025 * defined as f64) as usize).min(defined - 1)];
    let hi = values[((0.975 * defined as f64) as usize).min(defined - 1)];
    HalfLifeCi {
        lo: Some(lo),
        hi: Some(hi),
        defined,
        resamples,
    }
}

/// One family's pilot result: the full held-out curve, the half-life
/// read off it, and the bootstrap interval.
#[derive(Debug, Clone)]
pub struct FamilyPilot {
    pub family: HorizonFamily,
    pub curve: HorizonCurve,
    pub half_life: Option<HalfLife>,
    pub ci: HalfLifeCi,
}

/// The deterministic pilot report: decision rows, the held-out split,
/// and one result per horizon family.
#[derive(Debug, Clone)]
pub struct PilotReport {
    pub n_rows: usize,
    pub n_train: usize,
    pub n_heldout: usize,
    pub families: Vec<FamilyPilot>,
}

/// Build the deterministic pilot fixture: 240 bars on the 10 s grid
/// (40 minutes), 5 quotes per bar, 2 trades per bar.
///
/// The mid is a random walk with an injected decaying signal: after a
/// bar whose OFI is positive, the next quotes step up with
/// probability 0.5 + 0.25 * 0.5^(events_since_close / 2), mirrored
/// after a negative-OFI bar, so the OFI-sign rule's accuracy starts
/// above chance at short horizons and decays with horizon. Quotes
/// carry a constant 0.10 spread and unit sizes, so the bar OFI is
/// twice the signed step count of its quotes and the OFI sign is the
/// majority step direction of the bar. Every quote moves the mid, so
/// on this fixture the mid-change and quote-count families coincide
/// by construction. All randomness comes from one fixed seed.
pub fn pilot_fixture() -> (Vec<Quote>, Vec<Trade>) {
    let mut rng = SeededRng::new(P7_PILOT_SEED);
    let bar_ms = P7_BAR_MS;
    let mut quotes: Vec<Quote> = Vec::new();
    let mut trades: Vec<Trade> = Vec::new();
    let mut mid = 100.0f64;
    // OFI sign of the last completed bar (+1 / -1); the first bar
    // has no predecessor, so its quotes are an unbiased walk.
    let mut last_ofi_sign = 0.0f64;
    let mut events_since_close = 0usize;
    for b in 0..P7_PILOT_BARS {
        let bar_start = b as i64 * bar_ms;
        let mut bar_steps = 0i64;
        for k in 0..P7_PILOT_QUOTES_PER_BAR {
            let t = bar_start + (k as i64 + 1) * (bar_ms / P7_PILOT_QUOTES_PER_BAR as i64);
            let decay = 0.5f64.powf(events_since_close as f64 / 2.0);
            let p_up = 0.5 + 0.25 * last_ofi_sign * decay;
            let up = rng.range(0.0, 1.0) < p_up;
            mid += if up { 0.01 } else { -0.01 };
            bar_steps += if up { 1 } else { -1 };
            events_since_close += 1;
            quotes.push(Quote {
                segment: 0,
                time_ms: t,
                bid_px: mid - 0.05,
                bid_sz: 1.0,
                ask_px: mid + 0.05,
                ask_sz: 1.0,
            });
        }
        last_ofi_sign = if bar_steps > 0 {
            1.0
        } else if bar_steps < 0 {
            -1.0
        } else {
            0.0
        };
        events_since_close = 0;
        // Two trades per bar, after the bar's quotes, at the bar's
        // last mid.
        for k in 0..P7_PILOT_TRADES_PER_BAR {
            trades.push(Trade {
                time_ms: bar_start + bar_ms - 1_000 + (k as i64 * 500),
                price: mid,
                qty: P7_PILOT_TRADE_QTY_BTC,
                is_buyer_maker: k % 2 == 0,
            });
        }
    }
    (quotes, trades)
}

/// Run the deterministic pilot: build the fixture, build the rows,
/// split chronologically, score the full grid on held-out rows, and
/// read off each family's half-life with its bootstrap interval.
pub fn run_pilot() -> PilotReport {
    let (quotes, trades) = pilot_fixture();
    let rows = build_event_time_rows(&quotes, &trades, P7_BAR_MS)
        .expect("pilot fixture must build event-time rows");
    let (train, heldout) = train_heldout_split(&rows);
    let mut families = Vec::with_capacity(HORIZON_FAMILIES.len());
    for &family in &HORIZON_FAMILIES {
        let curve = score_family_curve(heldout, family);
        let half_life = estimate_half_life(&curve);
        let ci = bootstrap_half_life_ci(heldout, family, P7_BOOTSTRAP_RESAMPLES, P7_BOOTSTRAP_SEED);
        families.push(FamilyPilot {
            family,
            curve,
            half_life,
            ci,
        });
    }
    PilotReport {
        n_rows: rows.len(),
        n_train: train.len(),
        n_heldout: heldout.len(),
        families,
    }
}

fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else {
        format!("{v:.6}")
    }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) => fmt_f64(x),
        None => "none".to_string(),
    }
}

/// The checked-in pilot manifest: the exact text of
/// `experiments/p7/manifest.txt`. The test
/// `p7_manifest_file_matches_library` pins the file against this
/// function, so a change in the pilot numbers fails the suite
/// instead of failing silently.
pub fn p7_manifest() -> String {
    let report = run_pilot();
    let mut out = String::new();
    out.push_str("toxicflow P7 part 1 event-time pilot manifest v1\n");
    out.push_str(&format!(
        "grid bar_ms={} clock_bars={} mid_events={} quote_events={} volume_btc={} train_fraction={:.4} block_rows={} bootstrap_resamples={} bootstrap_seed=0x{:016X}\n",
        P7_BAR_MS,
        P7_CLOCK_HORIZONS_BARS
            .iter()
            .map(|h| h.to_string())
            .collect::<Vec<_>>()
            .join(","),
        P7_MID_EVENT_HORIZONS
            .iter()
            .map(|h| h.to_string())
            .collect::<Vec<_>>()
            .join(","),
        P7_QUOTE_EVENT_HORIZONS
            .iter()
            .map(|h| h.to_string())
            .collect::<Vec<_>>()
            .join(","),
        P7_VOLUME_HORIZONS_BTC
            .iter()
            .map(|h| format!("{h:.1}"))
            .collect::<Vec<_>>()
            .join(","),
        P7_TRAIN_FRACTION,
        P7_BLOCK_ROWS,
        P7_BOOTSTRAP_RESAMPLES,
        P7_BOOTSTRAP_SEED,
    ));
    out.push_str(&format!(
        "fixture bars={} quotes_per_bar={} trades_per_bar={} trade_qty_btc={:.1} seed={}\n",
        P7_PILOT_BARS,
        P7_PILOT_QUOTES_PER_BAR,
        P7_PILOT_TRADES_PER_BAR,
        P7_PILOT_TRADE_QTY_BTC,
        P7_PILOT_SEED,
    ));
    out.push_str(&format!(
        "rows total={} train={} held_out={}\n",
        report.n_rows, report.n_train, report.n_heldout
    ));
    for fam in &report.families {
        let c = &fam.curve;
        let acc: Vec<String> = c.accuracy.iter().map(|&a| fmt_f64(a)).collect();
        let ch: Vec<String> = c.chance.iter().map(|&a| fmt_f64(a)).collect();
        let n: Vec<String> = c.n.iter().map(|v| v.to_string()).collect();
        let cens: Vec<String> = c.censored.iter().map(|v| v.to_string()).collect();
        out.push_str(&format!(
            "{} horizons={} accuracy={} chance={} n={} censored={} half_life={} peak_excess={} peak_horizon={} ci=[{}, {}] defined={}/{}\n",
            fam.family.name(),
            c.horizons
                .iter()
                .map(|h| format!("{h:.1}"))
                .collect::<Vec<_>>()
                .join(","),
            acc.join(","),
            ch.join(","),
            n.join(","),
            cens.join(","),
            fmt_opt_f64(fam.half_life.map(|h| h.horizon)),
            fmt_opt_f64(fam.half_life.map(|h| h.peak_excess)),
            fmt_opt_f64(fam.half_life.map(|h| h.peak_horizon)),
            fmt_opt_f64(fam.ci.lo),
            fmt_opt_f64(fam.ci.hi),
            fam.ci.defined,
            fam.ci.resamples,
        ));
    }
    out.push_str("null: no predictive-performance claim is supported by this fixture pilot; the pilot runs on a deterministic synthetic fixture with an injected decaying signal, not real sessions; on this fixture every quote moves the mid, so the mid-change and quote-count families coincide by construction; whether the event-time framing beats clock time on real sessions is part 2 on independent sessions\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Quote;

    fn q(t: i64, mid: f64) -> Quote {
        Quote {
            segment: 0,
            time_ms: t,
            bid_px: mid - 0.05,
            bid_sz: 1.0,
            ask_px: mid + 0.05,
            ask_sz: 1.0,
        }
    }

    fn t(t: i64, qty: f64) -> Trade {
        Trade {
            time_ms: t,
            price: 100.0,
            qty,
            is_buyer_maker: false,
        }
    }

    #[test]
    fn clock_labels_hand_computed() {
        // 6 bars of 10 s, mid 100, 101, 102, 101, 103, 104.
        // One quote per bar at the bar start + 5 s keeps every bar
        // observed; the bar mid is the last quote's mid.
        let mut quotes = Vec::new();
        let mids = [100.0, 101.0, 102.0, 101.0, 103.0, 104.0];
        for (i, &m) in mids.iter().enumerate() {
            quotes.push(q(i as i64 * 10_000 + 5_000, m));
        }
        // First quote must set the grid: put a quote at t=0 too so
        // bar 0 starts at 0 with mid 100.
        quotes.insert(0, q(0, 100.0));
        let rows = build_event_time_rows(&quotes, &[], P7_BAR_MS).expect("valid fixture");
        assert_eq!(rows.len(), 6);
        // Row 0: clock 1 bar ahead -> 101 > 100 = 1, elapsed 10 s.
        assert_eq!(rows[0].clock[0].value, Some(1));
        assert_eq!(rows[0].clock[0].elapsed_ms, Some(10_000));
        // Row 0: clock 3 bars ahead -> 101 > 100 = 1.
        assert_eq!(rows[0].clock[1].value, Some(1));
        // Row 0: clock 6 bars ahead -> past the data.
        assert_eq!(rows[0].clock[2].censored, Some(CensorReason::Incomplete));
        // Row 2 (mid 102): 1 bar ahead -> 101 > 102 = 0.
        assert_eq!(rows[2].clock[0].value, Some(0));
        // Row 3 (mid 101): 1 bar ahead -> 103 > 101 = 1.
        assert_eq!(rows[3].clock[0].value, Some(1));
        // Row 4: 1 bar ahead -> 104 > 103 = 1; 3 bars ahead -> past data.
        assert_eq!(rows[4].clock[0].value, Some(1));
        assert_eq!(rows[4].clock[1].censored, Some(CensorReason::Incomplete));
    }

    #[test]
    fn event_labels_count_mid_changes_not_quotes() {
        // Quotes every 2 s for 30 s; the mid moves only at 6 s, 14 s
        // and 26 s. Decision bar 0 closes at 10 s.
        let quotes = vec![
            q(0, 100.0),
            q(2_000, 100.0),
            q(4_000, 100.0),
            q(6_000, 100.01),
            q(8_000, 100.01),
            q(10_000, 100.01),
            q(12_000, 100.01),
            q(14_000, 100.02),
            q(16_000, 100.02),
            q(18_000, 100.02),
            q(20_000, 100.01),
            q(22_000, 100.01),
            q(24_000, 100.01),
            q(26_000, 100.03),
            q(28_000, 100.03),
        ];
        let rows = build_event_time_rows(&quotes, &[], P7_BAR_MS).expect("valid fixture");
        assert_eq!(rows.len(), 3);
        // Row 0 closes at 10 s. Mid-change events after it: 14 s
        // (100.02), 20 s (100.01), 26 s (100.03).
        assert_eq!(rows[0].mid_event[0].value, Some(1)); // 100.02 > 100.01
        assert_eq!(rows[0].mid_event[0].elapsed_ms, Some(4_000));
        // 3rd mid-change event after 10 s is at 26 s (100.03 > 100.01).
        assert_eq!(rows[0].mid_event[1].value, Some(1));
        assert_eq!(rows[0].mid_event[1].elapsed_ms, Some(16_000));
        // Quote events: 10th quote after 10 s is at 28 s (100.03).
        assert_eq!(rows[0].quote_event[0].value, Some(1));
        assert_eq!(rows[0].quote_event[0].elapsed_ms, Some(18_000));
    }

    #[test]
    fn non_monotonic_quotes_are_an_error() {
        let quotes = vec![q(0, 100.0), q(5_000, 100.0), q(4_000, 100.0)];
        let err = build_event_time_rows(&quotes, &[], P7_BAR_MS).unwrap_err();
        assert_eq!(
            err,
            EventTimeError::NonMonotonicQuotes {
                index: 2,
                previous: 5_000,
                current: 4_000,
            }
        );
    }

    #[test]
    fn non_monotonic_trades_are_an_error() {
        let quotes = vec![q(0, 100.0), q(10_000, 100.0), q(20_000, 100.0)];
        let trades = vec![t(1_000, 1.0), t(500, 1.0)];
        let err = build_event_time_rows(&quotes, &trades, P7_BAR_MS).unwrap_err();
        assert_eq!(
            err,
            EventTimeError::NonMonotonicTrades {
                index: 1,
                previous: 1_000,
                current: 500,
            }
        );
    }

    #[test]
    fn gap_window_is_censored_not_crossed() {
        // Quotes at 0 s and 40 s only: bars 1 and 2 are unobserved.
        let quotes = vec![q(0, 100.0), q(40_000, 105.0)];
        let rows = build_event_time_rows(&quotes, &[], P7_BAR_MS).expect("valid fixture");
        // Bar 0 is a decision row; its 1-bar clock label crosses the
        // gap (bar 1 unobserved) and must be censored Gap, not read
        // from the 40 s quote.
        assert_eq!(rows[0].clock[0].censored, Some(CensorReason::Gap));
        assert_eq!(rows[0].clock[0].value, None);
        // The 3-bar clock label reaches bar 3 (unobserved too).
        assert_eq!(rows[0].clock[1].censored, Some(CensorReason::Gap));
    }

    #[test]
    fn half_life_known_answer() {
        // Excess 0.2, 0.2, 0.1, 0.0 over chance at horizons 1, 3, 6,
        // 10: peak 0.2 at horizon 1, half target 0.1, reached exactly
        // at horizon 6.
        let curve = HorizonCurve {
            family: HorizonFamily::Clock,
            horizons: vec![1.0, 3.0, 6.0, 10.0],
            accuracy: vec![0.7, 0.7, 0.6, 0.5],
            chance: vec![0.5, 0.5, 0.5, 0.5],
            n: vec![100, 100, 100, 100],
            censored: vec![0, 0, 0, 0],
        };
        let hl = estimate_half_life(&curve).expect("half-life must exist");
        assert!((hl.horizon - 6.0).abs() < 1e-12);
        assert!((hl.peak_excess - 0.2).abs() < 1e-12);
        assert!((hl.peak_horizon - 1.0).abs() < 1e-12);
        // Interpolated case: excess 0.2 at 1, 0.0 at 3: half target
        // 0.1 is halfway between, so half-life 2.0.
        let curve2 = HorizonCurve {
            family: HorizonFamily::Clock,
            horizons: vec![1.0, 3.0, 6.0],
            accuracy: vec![0.7, 0.5, 0.5],
            chance: vec![0.5, 0.5, 0.5],
            n: vec![100, 100, 100],
            censored: vec![0, 0, 0],
        };
        let hl2 = estimate_half_life(&curve2).expect("half-life must exist");
        assert!((hl2.horizon - 2.0).abs() < 1e-12);
        // No signal above chance: no half-life.
        let flat = HorizonCurve {
            family: HorizonFamily::Clock,
            horizons: vec![1.0, 3.0, 6.0],
            accuracy: vec![0.5, 0.5, 0.5],
            chance: vec![0.5, 0.5, 0.5],
            n: vec![100, 100, 100],
            censored: vec![0, 0, 0],
        };
        assert!(estimate_half_life(&flat).is_none());
        // Never falls to half inside the grid: no half-life, no
        // extrapolation.
        let rising = HorizonCurve {
            family: HorizonFamily::Clock,
            horizons: vec![1.0, 3.0, 6.0],
            accuracy: vec![0.6, 0.7, 0.8],
            chance: vec![0.5, 0.5, 0.5],
            n: vec![100, 100, 100],
            censored: vec![0, 0, 0],
        };
        assert!(estimate_half_life(&rising).is_none());
    }

    #[test]
    fn censor_reason_names_are_stable() {
        assert_eq!(CensorReason::Incomplete.as_str(), "incomplete");
        assert_eq!(CensorReason::Gap.as_str(), "gap");
    }

    #[test]
    fn pilot_is_deterministic_and_complete() {
        let first = run_pilot();
        let second = run_pilot();
        assert_eq!(first.n_rows, second.n_rows);
        assert_eq!(first.n_heldout, second.n_heldout);
        for (a, b) in first.families.iter().zip(second.families.iter()) {
            assert_eq!(a.curve.accuracy, b.curve.accuracy);
            assert_eq!(a.half_life, b.half_life);
            assert_eq!(a.ci, b.ci);
        }
        // The full grid is retained: every family scores every one
        // of its horizons, and the pilot reports all four families.
        assert_eq!(first.families.len(), 4);
        for fam in &first.families {
            assert_eq!(fam.curve.horizons.len(), fam.family.horizons().len());
            assert_eq!(fam.curve.accuracy.len(), fam.family.horizons().len());
        }
        // The injected signal is real: the short-horizon accuracy
        // sits above chance on at least one family.
        let any_above = first.families.iter().any(|fam| {
            fam.curve
                .accuracy
                .iter()
                .zip(fam.curve.chance.iter())
                .any(|(&a, &c)| !a.is_nan() && !c.is_nan() && a > c)
        });
        assert!(any_above, "pilot fixture must carry signal above chance");
    }
}
