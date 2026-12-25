//! Toxicity-gated market-making DEMO.
//!
//! This is a toy, not a strategy. The fill model is naive on purpose:
//! each second we post `size` on both sides at the touch, and we assume we
//! get filled by incoming market orders up to our size. There is no queue
//! position, no latency, no fees. Its only purpose is to show the
//! *direction* of the effect: standing down when VPIN is high avoids
//! trading into informed flow in the simulator.
//!
//! The simulation is causal: the bucket volume is frozen from a leading
//! calibration window (never from whole-session volume), and no second
//! inside the calibration window is ever scored, so no scored decision
//! can depend on a calibration trade that had not happened yet. The
//! quote posted for second `i` is the last quote observed strictly
//! before second `i` starts, and the gate for second `i` uses only VPIN
//! completed strictly before second `i` starts. Every scored decision
//! is emitted with its decision timestamp, the last observed quote
//! timestamp, and the VPIN completion timestamp. Appending future
//! trades cannot change earlier bucket thresholds, posted quotes, gate
//! decisions or PnL.
//!
//! Do not trade this.

use std::collections::BTreeMap;

use crate::metrics::{volume_buckets_sized, vpin, Quote, Trade};

pub struct MmConfig {
    /// quote size in base units per side per second
    pub size: f64,
    /// stand down when trailing VPIN exceeds this
    pub vpin_threshold: f64,
    pub vpin_buckets: usize,
    pub vpin_window: usize,
    /// leading seconds used to size volume buckets; frozen afterwards
    pub calibration_secs: usize,
}

impl Default for MmConfig {
    fn default() -> Self {
        Self {
            size: 0.002,
            vpin_threshold: 0.7,
            vpin_buckets: 50,
            vpin_window: 20,
            calibration_secs: 300,
        }
    }
}

#[derive(Debug)]
pub struct MmReport {
    pub seconds: usize,
    pub seconds_gated: usize,
    pub pnl_open: f64,
    pub pnl_gated: f64,
    pub turnover: f64,
    pub inventory_end: f64,
    /// scored seconds (decisions emitted); calibration seconds are not
    /// scored, so this is <= `seconds`
    pub seconds_scored: usize,
    /// one record per scored second, in second order
    pub decisions: Vec<MmDecision>,
}

/// One scored quoting decision. Every timestamped input is strictly
/// before the decision second: `quote_time_ms` is the last real quote
/// observed before the second starts, and `vpin_time_ms` is the
/// completion time of the VPIN value read (None when no VPIN bucket
/// had completed yet, in which case `vpin` is 0.0).
#[derive(Debug, Clone)]
pub struct MmDecision {
    pub second: usize,
    pub time_ms: i64,
    pub quote_time_ms: i64,
    pub vpin: f64,
    pub vpin_time_ms: Option<i64>,
    pub gated: bool,
    /// gated-leg fills (zero when gated); the ungated leg always fills
    pub fill_b: f64,
    pub fill_a: f64,
}

/// Run the quoting simulation. Returns marked-to-mid PnL with the gate on
/// and off, in quote currency.
///
/// Causal discipline: the volume-bucket size is frozen from the leading
/// `calibration_secs` (later trades cannot move earlier bucket thresholds)
/// and seconds inside the calibration window are never scored, so the
/// first scored decision only ever uses calibration information that is
/// already observed; second `i` is quoted at the last quote observed
/// strictly before second `i` starts (second 0 is never quoted); the
/// gate for second `i` reads only VPIN completed strictly before second
/// `i` starts. Each scored decision is recorded with its decision
/// timestamp, latest observed quote timestamp, and VPIN completion time.
pub fn run_mm(quotes: &[Quote], trades: &[Trade], cfg: &MmConfig) -> Option<MmReport> {
    if quotes.is_empty() || trades.is_empty() {
        return None;
    }
    // per-second bars: last touch + signed trade volume
    let t0 = quotes[0].time_ms / 1000 * 1000;
    let t1 = quotes.last().map(|q| q.time_ms).unwrap_or(t0);
    let n = ((t1 - t0) / 1000 + 1).max(1) as usize;
    if n < 30 {
        return None;
    }
    let mut sec_bid = vec![f64::NAN; n];
    let mut sec_ask = vec![f64::NAN; n];
    let mut sec_quote_time = vec![0i64; n];
    let mut has_quote = vec![false; n];
    let mut buy_v = vec![0.0; n];
    let mut sell_v = vec![0.0; n];
    for q in quotes {
        let i = ((q.time_ms - t0) / 1000) as usize;
        if i < n {
            sec_bid[i] = q.bid_px;
            sec_ask[i] = q.ask_px;
            sec_quote_time[i] = q.time_ms;
            has_quote[i] = true;
        }
    }
    for t in trades {
        let i = ((t.time_ms - t0) / 1000) as usize;
        if i < n {
            if t.is_buyer_maker {
                sell_v[i] += t.qty;
            } else {
                buy_v[i] += t.qty;
            }
        }
    }
    // forward-fill missing quote seconds, tracking the last real quote
    // time at or before each second (the latest observed input)
    let mut lb = f64::NAN;
    let mut la = f64::NAN;
    let mut lq: Option<i64> = None;
    let mut last_quote_time: Vec<Option<i64>> = vec![None; n];
    for i in 0..n {
        if sec_bid[i].is_nan() {
            sec_bid[i] = lb;
            sec_ask[i] = la;
        } else {
            lb = sec_bid[i];
            la = sec_ask[i];
            if has_quote[i] {
                lq = Some(sec_quote_time[i]);
            }
        }
        last_quote_time[i] = lq;
    }
    // Bucket size from the calibration window only, frozen before the
    // first scored decision (scored seconds start at calibration_secs),
    // so later trades cannot move earlier bucket thresholds.
    let calib_end = t0 + cfg.calibration_secs as i64 * 1000;
    let calib_vol: f64 = trades
        .iter()
        .filter(|t| t.time_ms < calib_end)
        .map(|t| t.qty)
        .sum();
    if calib_vol <= 0.0 {
        return None;
    }
    let buckets = volume_buckets_sized(trades, calib_vol / cfg.vpin_buckets as f64);
    // trailing VPIN sampled per second; a bucket completed at time t is
    // visible to the gate only for seconds starting strictly after t.
    let vp = vpin(&buckets, cfg.vpin_window);
    let mut vpin_by_sec = BTreeMap::new();
    for (t, v) in &vp {
        vpin_by_sec.insert(t / 1000, *v);
    }
    let vpin_at = |sec: usize| -> (f64, Option<i64>) {
        let key = t0 / 1000 + sec as i64;
        vpin_by_sec
            .range(..key)
            .next_back()
            .map(|(k, v)| (*v, Some(*k * 1000)))
            .unwrap_or((0.0, None))
    };

    let mut cash_open = 0.0;
    let mut cash_gated = 0.0;
    let mut inv_open = 0.0;
    let mut inv_gated = 0.0;
    let mut turnover = 0.0;
    let mut gated_secs = 0usize;
    let mut decisions: Vec<MmDecision> = Vec::new();
    for i in 0..n {
        // E1: calibration seconds are never scored. The volume threshold
        // is frozen from trades strictly before calib_end, so the first
        // scored decision (at second calibration_secs) only ever uses
        // calibration information that is already observed. Decisions
        // during calibration would depend on later calibration trades.
        if i < cfg.calibration_secs {
            continue;
        }
        // decision delay: second i quotes at the last quote seen strictly
        // before second i starts; second 0 has no prior quote and is skipped.
        if i == 0 || sec_bid[i - 1].is_nan() {
            continue;
        }
        let (bid, ask) = (sec_bid[i - 1], sec_ask[i - 1]);
        let quote_time = last_quote_time[i - 1].expect("prior quote exists");
        let (vpin_now, vpin_time) = vpin_at(i);
        let fill_b = cfg.size.min(sell_v[i]); // we buy: pay the bid
        let fill_a = cfg.size.min(buy_v[i]); // we sell: earn the ask
        cash_open -= fill_b * bid;
        cash_open += fill_a * ask;
        inv_open += fill_b - fill_a;
        // gated leg stands down in toxic regimes
        let gated = vpin_now > cfg.vpin_threshold;
        if gated {
            gated_secs += 1;
        } else {
            cash_gated -= fill_b * bid;
            cash_gated += fill_a * ask;
            inv_gated += fill_b - fill_a;
            turnover += (fill_b + fill_a) * (bid + ask) / 2.0;
        }
        decisions.push(MmDecision {
            second: i,
            time_ms: t0 + i as i64 * 1000,
            quote_time_ms: quote_time,
            vpin: vpin_now,
            vpin_time_ms: vpin_time,
            gated,
            fill_b: if gated { 0.0 } else { fill_b },
            fill_a: if gated { 0.0 } else { fill_a },
        });
    }
    let last_mid = (sec_bid[n - 1] + sec_ask[n - 1]) / 2.0;
    Some(MmReport {
        seconds: n,
        seconds_gated: gated_secs,
        pnl_open: cash_open + inv_open * last_mid,
        pnl_gated: cash_gated + inv_gated * last_mid,
        turnover,
        inventory_end: inv_gated,
        seconds_scored: decisions.len(),
        decisions,
    })
}

// P4 (Stage 3): adverse-selection markout laboratory.
//
// Phase A is observable only: for each real aggressive trade, the
// markout is the signed mid move from the last quote known at the
// trade time to the first quote at or after the horizon. Phase B
// bounds a hypothetical passive quote conservatively: every quoting
// opportunity is classified as no fill, possible fill, impossible
// fill, or uncertain queue, and the worst-case fill is zero whenever
// the bound straddles, so queue uncertainty is never converted into
// a deterministic fill.
//
// Nothing here is a fill model to trade on: synthetic fills are not
// validation, no real-world maker strategy is observed, and no
// exchange orders are placed. The laboratory reports what the
// observed flow would have marked against a passive counterparty,
// and whether that report survives worst-case fill assumptions.
//
// Inputs are assumed time-ordered, as the storage layer guarantees
// for recorded sessions (parquet reads reject non-monotonic
// timestamps); the quote lookups below are binary searches on that
// ordering.

/// Which side aggressed the trade: buyer-initiated (`!is_buyer_maker`)
/// or seller-initiated (`is_buyer_maker`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggressorSide {
    Buy,
    Sell,
}

/// One observed post-trade markout. Every timestamp is carried so the
/// alignment can be checked by hand: the prior quote is the last quote
/// known at the trade time, and the later quote is the first quote at
/// or after trade time plus the horizon.
#[derive(Debug, Clone, Copy)]
pub struct MarkoutRow {
    pub trade_time_ms: i64,
    pub side: AggressorSide,
    pub prior_quote_time_ms: i64,
    pub prior_mid: f64,
    pub prior_spread: f64,
    pub later_quote_time_ms: i64,
    pub later_mid: f64,
    pub horizon_ms: i64,
    /// Signed price move in the aggressive trade's direction: buy
    /// trades use later minus prior mid, sell trades use prior minus
    /// later mid. Positive means the price kept moving the way the
    /// aggressor traded, which is the loss a passive counterparty
    /// marks against having taken the other side.
    pub markout: f64,
    /// The same move in basis points of the prior mid.
    pub markout_bps: f64,
}

/// Per-side summary of the observed markouts. The interval is a
/// normal-approximation 95% interval on the mean (mean +/- 1.96 * SE);
/// it is `None` when fewer than two covered trades exist on the side.
#[derive(Debug, Clone, Copy, Default)]
pub struct MarkoutSideSummary {
    /// Trades on this side that had a prior quote (the candidates).
    pub n_candidates: usize,
    /// Trades on this side with no prior quote; excluded, counted.
    pub n_no_prior: usize,
    /// Candidates with a later quote at or after the horizon.
    pub n_covered: usize,
    /// `n_covered / n_candidates`, 0 when there are no candidates.
    pub coverage: f64,
    pub mean_markout: Option<f64>,
    pub ci_lo: Option<f64>,
    pub ci_hi: Option<f64>,
    pub mean_markout_bps: Option<f64>,
    pub ci_lo_bps: Option<f64>,
    pub ci_hi_bps: Option<f64>,
    /// Mean spread at the prior quote over the covered rows.
    pub mean_spread: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MarkoutReport {
    pub horizon_ms: i64,
    pub buy: MarkoutSideSummary,
    pub sell: MarkoutSideSummary,
    pub n_trades: usize,
    pub n_no_prior: usize,
    pub n_covered: usize,
    /// `n_covered / (n_trades - n_no_prior)`, 0 with no candidates.
    pub coverage: f64,
    /// One row per covered trade, in trade order.
    pub rows: Vec<MarkoutRow>,
}

/// Mean and normal-approximation 95% interval of a sample. Returns
/// `None`s with no observations, and a mean with no interval for a
/// single observation.
fn mean_ci(xs: &[f64]) -> (Option<f64>, Option<f64>, Option<f64>) {
    if xs.is_empty() {
        return (None, None, None);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (Some(mean), None, None);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let half = 1.96 * (var / n).sqrt();
    (Some(mean), Some(mean - half), Some(mean + half))
}

fn summarize_side(rows: &[MarkoutRow], side: AggressorSide) -> MarkoutSideSummary {
    let side_rows: Vec<&MarkoutRow> = rows.iter().filter(|r| r.side == side).collect();
    let (mean, lo, hi) = mean_ci(&side_rows.iter().map(|r| r.markout).collect::<Vec<_>>());
    let (mean_bps, lo_bps, hi_bps) =
        mean_ci(&side_rows.iter().map(|r| r.markout_bps).collect::<Vec<_>>());
    let mean_spread = if side_rows.is_empty() {
        None
    } else {
        Some(side_rows.iter().map(|r| r.prior_spread).sum::<f64>() / side_rows.len() as f64)
    };
    MarkoutSideSummary {
        n_candidates: 0,
        n_no_prior: 0,
        n_covered: side_rows.len(),
        coverage: 0.0,
        mean_markout: mean,
        ci_lo: lo,
        ci_hi: hi,
        mean_markout_bps: mean_bps,
        ci_lo_bps: lo_bps,
        ci_hi_bps: hi_bps,
        mean_spread,
    }
}

/// The markout of one trade, or `None` when it has no prior quote or
/// no quote at or after the horizon. Both gaps are censoring, never
/// imputation: the trade simply contributes no row.
fn markout_for_trade(quotes: &[Quote], trade: &Trade, horizon_ms: i64) -> Option<MarkoutRow> {
    let prior_idx = quotes.partition_point(|q| q.time_ms <= trade.time_ms);
    if prior_idx == 0 {
        return None;
    }
    let prior = quotes[prior_idx - 1];
    let target = trade.time_ms.checked_add(horizon_ms)?;
    let later_idx = quotes.partition_point(|q| q.time_ms < target);
    if later_idx >= quotes.len() {
        return None;
    }
    let later = quotes[later_idx];
    let side = if trade.is_buyer_maker {
        AggressorSide::Sell
    } else {
        AggressorSide::Buy
    };
    let prior_mid = prior.mid();
    let markout = match side {
        AggressorSide::Buy => later.mid() - prior_mid,
        AggressorSide::Sell => prior_mid - later.mid(),
    };
    let markout_bps = if prior_mid != 0.0 {
        markout / prior_mid * 1e4
    } else {
        0.0
    };
    Some(MarkoutRow {
        trade_time_ms: trade.time_ms,
        side,
        prior_quote_time_ms: prior.time_ms,
        prior_mid,
        prior_spread: prior.spread(),
        later_quote_time_ms: later.time_ms,
        later_mid: later.mid(),
        horizon_ms,
        markout,
        markout_bps,
    })
}

/// Phase A: observable post-trade markout conditional on the real
/// aggressive trade side, at a fixed horizon. Returns `None` for
/// empty input or a non-positive horizon.
pub fn post_trade_markout(
    quotes: &[Quote],
    trades: &[Trade],
    horizon_ms: i64,
) -> Option<MarkoutReport> {
    if quotes.is_empty() || trades.is_empty() || horizon_ms <= 0 {
        return None;
    }
    let mut rows = Vec::new();
    let mut n_no_prior = 0usize;
    let mut buy_candidates = 0usize;
    let mut sell_candidates = 0usize;
    let mut buy_no_prior = 0usize;
    let mut sell_no_prior = 0usize;
    for t in trades {
        let side = if t.is_buyer_maker {
            AggressorSide::Sell
        } else {
            AggressorSide::Buy
        };
        let has_prior = quotes.partition_point(|q| q.time_ms <= t.time_ms) > 0;
        if !has_prior {
            n_no_prior += 1;
            match side {
                AggressorSide::Buy => buy_no_prior += 1,
                AggressorSide::Sell => sell_no_prior += 1,
            }
            continue;
        }
        match side {
            AggressorSide::Buy => buy_candidates += 1,
            AggressorSide::Sell => sell_candidates += 1,
        }
        if let Some(row) = markout_for_trade(quotes, t, horizon_ms) {
            rows.push(row);
        }
    }
    let mut buy = summarize_side(&rows, AggressorSide::Buy);
    buy.n_candidates = buy_candidates;
    buy.n_no_prior = buy_no_prior;
    buy.coverage = if buy_candidates > 0 {
        buy.n_covered as f64 / buy_candidates as f64
    } else {
        0.0
    };
    let mut sell = summarize_side(&rows, AggressorSide::Sell);
    sell.n_candidates = sell_candidates;
    sell.n_no_prior = sell_no_prior;
    sell.coverage = if sell_candidates > 0 {
        sell.n_covered as f64 / sell_candidates as f64
    } else {
        0.0
    };
    let n_candidates = buy_candidates + sell_candidates;
    let n_covered = rows.len();
    Some(MarkoutReport {
        horizon_ms,
        buy,
        sell,
        n_trades: trades.len(),
        n_no_prior,
        n_covered,
        coverage: if n_candidates > 0 {
            n_covered as f64 / n_candidates as f64
        } else {
            0.0
        },
        rows,
    })
}

/// Phase B: what a hypothetical passive quote could have filled,
/// stated as a bound, never as a fill.
///
/// The queue ahead is the touch size at the posted quote; the
/// aggressive volume is the opposite-side volume in the second.
/// Queue order inside the second is unobserved (aggregated trades
/// hide it, and the touch can move), so every outcome whose bound
/// straddles zero reports a worst-case fill of zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillOutcome {
    /// No opposite-side aggressive volume in the second.
    NoFill,
    /// Opposite-side volume exists but does not clear the size ahead
    /// in the queue, so the quote cannot have been reached.
    ImpossibleFill,
    /// Volume clears the queue ahead but not the whole quote: the
    /// fill, if any, is a partial one of unknown size.
    UncertainQueue,
    /// Volume clears the queue ahead and the whole quote: a full fill
    /// is possible, but still not certain.
    PossibleFill,
}

#[derive(Debug, Clone, Copy)]
pub struct FillBound {
    pub outcome: FillOutcome,
    /// Worst-case fill under queue uncertainty. Always 0.0: even a
    /// possible fill is not certain, because the touch can move and
    /// the order of trades inside the second is unobserved.
    pub worst_case_fill: f64,
    /// Best-case fill: the most the quote could have filled if every
    /// unit of aggressive volume past the queue ahead reached it.
    pub best_case_fill: f64,
}

/// Classify one side of one quoting opportunity. Negative inputs are
/// clamped to zero; they are not valid quantities.
pub fn fill_bound(queue_ahead: f64, quote_size: f64, aggressive_vol: f64) -> FillBound {
    let queue_ahead = queue_ahead.max(0.0);
    let quote_size = quote_size.max(0.0);
    let aggressive_vol = aggressive_vol.max(0.0);
    if aggressive_vol <= 0.0 {
        FillBound {
            outcome: FillOutcome::NoFill,
            worst_case_fill: 0.0,
            best_case_fill: 0.0,
        }
    } else if aggressive_vol <= queue_ahead {
        FillBound {
            outcome: FillOutcome::ImpossibleFill,
            worst_case_fill: 0.0,
            best_case_fill: 0.0,
        }
    } else if aggressive_vol < queue_ahead + quote_size {
        FillBound {
            outcome: FillOutcome::UncertainQueue,
            worst_case_fill: 0.0,
            best_case_fill: aggressive_vol - queue_ahead,
        }
    } else {
        FillBound {
            outcome: FillOutcome::PossibleFill,
            worst_case_fill: 0.0,
            best_case_fill: quote_size,
        }
    }
}

/// The fill bounds on both sides of one scored second.
#[derive(Debug, Clone, Copy)]
pub struct SecondFillBounds {
    pub second: usize,
    pub time_ms: i64,
    /// Our bid is hit by aggressive selling.
    pub bid: FillBound,
    /// Our ask is hit by aggressive buying.
    pub ask: FillBound,
}

#[derive(Debug, Clone)]
pub struct FillBoundsReport {
    /// Scored seconds, the same scored set `run_mm` uses (seconds at
    /// or after `calibration_secs` with a prior quote).
    pub seconds_scored: usize,
    pub seconds_classified: usize,
    /// `seconds_classified / seconds_scored`, 0 with no scored seconds.
    pub coverage: f64,
    /// Counts are per side-second (bid and ask counted separately).
    pub n_no_fill: usize,
    pub n_impossible: usize,
    pub n_uncertain: usize,
    pub n_possible: usize,
    /// Always 0.0 by construction; see `FillBound`.
    pub worst_case_fill: f64,
    pub best_case_fill: f64,
    /// True only when the worst- and best-case fills agree (both
    /// zero). A positive best-case fill with a zero worst case means
    /// a fill-based PnL claim is NOT supported by the bounds.
    pub fill_claim_supported: bool,
    pub per_second: Vec<SecondFillBounds>,
}

/// Per-second touch and signed-volume frame, aggregated the same way
/// `run_mm` aggregates them: the last touch in each second, missing
/// seconds forward-filled, trade volume split by aggressor side.
struct SecondFrame {
    t0: i64,
    n: usize,
    bid: Vec<f64>,
    bid_sz: Vec<f64>,
    ask_sz: Vec<f64>,
    buy_v: Vec<f64>,
    sell_v: Vec<f64>,
}

fn second_frame(quotes: &[Quote], trades: &[Trade]) -> Option<SecondFrame> {
    if quotes.is_empty() || trades.is_empty() {
        return None;
    }
    let t0 = quotes[0].time_ms / 1000 * 1000;
    let t1 = quotes.last().map(|q| q.time_ms).unwrap_or(t0);
    let n = ((t1 - t0) / 1000 + 1).max(1) as usize;
    if n < 30 {
        return None;
    }
    let mut sec_bid = vec![f64::NAN; n];
    let mut sec_bid_sz = vec![f64::NAN; n];
    let mut sec_ask_sz = vec![f64::NAN; n];
    let mut buy_v = vec![0.0; n];
    let mut sell_v = vec![0.0; n];
    for q in quotes {
        let i = ((q.time_ms - t0) / 1000) as usize;
        if i < n {
            sec_bid[i] = q.bid_px;
            sec_bid_sz[i] = q.bid_sz;
            sec_ask_sz[i] = q.ask_sz;
        }
    }
    for t in trades {
        let i = ((t.time_ms - t0) / 1000) as usize;
        if i < n {
            if t.is_buyer_maker {
                sell_v[i] += t.qty;
            } else {
                buy_v[i] += t.qty;
            }
        }
    }
    let mut lb = f64::NAN;
    let mut lb_sz = f64::NAN;
    let mut la_sz = f64::NAN;
    for i in 0..n {
        if sec_bid[i].is_nan() {
            sec_bid[i] = lb;
            sec_bid_sz[i] = lb_sz;
            sec_ask_sz[i] = la_sz;
        } else {
            lb = sec_bid[i];
            lb_sz = sec_bid_sz[i];
            la_sz = sec_ask_sz[i];
        }
    }
    Some(SecondFrame {
        t0,
        n,
        bid: sec_bid,
        bid_sz: sec_bid_sz,
        ask_sz: sec_ask_sz,
        buy_v,
        sell_v,
    })
}

/// Scored seconds of a frame: seconds at or after `calibration_secs`
/// with a prior quote, in second order.
fn scored_seconds(frame: &SecondFrame, calibration_secs: usize) -> Vec<usize> {
    (0..frame.n)
        .filter(|&i| i >= calibration_secs && i > 0 && !frame.bid[i - 1].is_nan())
        .collect()
}

/// Phase B over a session: conservative fill bounds for every scored
/// second, on the same scored set `run_mm` uses. Returns `None` for
/// empty input or a session too short to score.
pub fn execution_bounds(
    quotes: &[Quote],
    trades: &[Trade],
    cfg: &MmConfig,
) -> Option<FillBoundsReport> {
    let frame = second_frame(quotes, trades)?;
    let scored = scored_seconds(&frame, cfg.calibration_secs);
    let mut per_second = Vec::with_capacity(scored.len());
    let (mut n_no_fill, mut n_impossible, mut n_uncertain, mut n_possible) = (0, 0, 0, 0);
    let mut best_case_fill = 0.0;
    for &i in &scored {
        let bid = fill_bound(frame.bid_sz[i - 1], cfg.size, frame.sell_v[i]);
        let ask = fill_bound(frame.ask_sz[i - 1], cfg.size, frame.buy_v[i]);
        for b in [bid, ask] {
            match b.outcome {
                FillOutcome::NoFill => n_no_fill += 1,
                FillOutcome::ImpossibleFill => n_impossible += 1,
                FillOutcome::UncertainQueue => n_uncertain += 1,
                FillOutcome::PossibleFill => n_possible += 1,
            }
            best_case_fill += b.best_case_fill;
        }
        per_second.push(SecondFillBounds {
            second: i,
            time_ms: frame.t0 + i as i64 * 1000,
            bid,
            ask,
        });
    }
    let seconds_scored = scored.len();
    Some(FillBoundsReport {
        seconds_scored,
        seconds_classified: per_second.len(),
        coverage: if seconds_scored > 0 {
            per_second.len() as f64 / seconds_scored as f64
        } else {
            0.0
        },
        n_no_fill,
        n_impossible,
        n_uncertain,
        n_possible,
        worst_case_fill: 0.0,
        best_case_fill,
        fill_claim_supported: best_case_fill == 0.0,
        per_second,
    })
}

/// What one quoting filter did on the shared scored set.
#[derive(Debug, Clone, Copy)]
pub struct FilterOutcome {
    pub name: &'static str,
    pub seconds_active: usize,
    pub seconds_gated: usize,
    /// Best-case fill over active seconds; the worst case is 0.0 for
    /// every filter (see `FillBound`), so it is not repeated per
    /// filter.
    pub best_case_fill: f64,
    pub worst_case_fill: f64,
    /// Covered aggressive trades that landed in an active second.
    pub n_markout_trades: usize,
    /// Mean adverse markout (bps, in the aggressor's direction) over
    /// those trades; `None` when no covered trade landed active.
    pub mean_adverse_markout_bps: Option<f64>,
}

/// The three filters on one shared scored set, so quoting
/// opportunity is equal across them: selective (the VPIN gate),
/// always-active, and activity-only (gated when the previous
/// second's total trade volume exceeds the threshold).
#[derive(Debug, Clone, Copy)]
pub struct FilterComparison {
    pub seconds_scored: usize,
    pub always_active: FilterOutcome,
    pub activity_only: FilterOutcome,
    pub selective: FilterOutcome,
}

fn median(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = xs.len() / 2;
    if xs.len() % 2 == 1 {
        xs[mid]
    } else {
        (xs[mid - 1] + xs[mid]) / 2.0
    }
}

/// Compare the selective risk score (the VPIN gate) with an
/// always-active filter and an activity-only filter at equal quoting
/// opportunity: all three are scored on the same seconds. The
/// activity threshold is the median per-second trade volume over the
/// calibration seconds when `activity_threshold` is not positive.
/// Returns `None` for empty input, a session too short to score, no
/// scored seconds, or a non-positive calibration volume.
pub fn compare_quoting_filters(
    quotes: &[Quote],
    trades: &[Trade],
    cfg: &MmConfig,
    horizon_ms: i64,
    activity_threshold: f64,
) -> Option<FilterComparison> {
    if horizon_ms <= 0 {
        return None;
    }
    let frame = second_frame(quotes, trades)?;
    let scored = scored_seconds(&frame, cfg.calibration_secs);
    if scored.is_empty() {
        return None;
    }
    // Trailing VPIN sampled per second, exactly as `run_mm` samples
    // it: a bucket completed at time t is visible only to seconds
    // starting strictly after t.
    let calib_end = frame.t0 + cfg.calibration_secs as i64 * 1000;
    let calib_vol: f64 = trades
        .iter()
        .filter(|t| t.time_ms < calib_end)
        .map(|t| t.qty)
        .sum();
    if calib_vol <= 0.0 {
        return None;
    }
    let buckets = volume_buckets_sized(trades, calib_vol / cfg.vpin_buckets as f64);
    let vp = vpin(&buckets, cfg.vpin_window);
    let mut vpin_by_sec = BTreeMap::new();
    for (t, v) in &vp {
        vpin_by_sec.insert(t / 1000, *v);
    }
    let vpin_at = |sec: usize| -> f64 {
        let key = frame.t0 / 1000 + sec as i64;
        vpin_by_sec
            .range(..key)
            .next_back()
            .map(|(_, v)| *v)
            .unwrap_or(0.0)
    };
    let threshold = if activity_threshold > 0.0 {
        activity_threshold
    } else {
        median(
            (0..cfg.calibration_secs.min(frame.n))
                .map(|i| frame.buy_v[i] + frame.sell_v[i])
                .collect(),
        )
    };
    // Markout (bps) per trade, indexed by trade position, so each
    // filter's active seconds collect exactly the covered trades
    // that landed in them.
    let markout_bps: Vec<Option<f64>> = trades
        .iter()
        .map(|t| markout_for_trade(quotes, t, horizon_ms).map(|r| r.markout_bps))
        .collect();
    // Trade positions per second.
    let mut trades_by_sec: Vec<Vec<usize>> = vec![Vec::new(); frame.n];
    for (idx, t) in trades.iter().enumerate() {
        let i = ((t.time_ms - frame.t0) / 1000) as usize;
        if i < frame.n {
            trades_by_sec[i].push(idx);
        }
    }
    let outcome = |name: &'static str, gated: &dyn Fn(usize) -> bool| -> FilterOutcome {
        let mut seconds_active = 0usize;
        let mut seconds_gated = 0usize;
        let mut best_case_fill = 0.0;
        let mut bps: Vec<f64> = Vec::new();
        for &i in &scored {
            if gated(i) {
                seconds_gated += 1;
                continue;
            }
            seconds_active += 1;
            let bid = fill_bound(frame.bid_sz[i - 1], cfg.size, frame.sell_v[i]);
            let ask = fill_bound(frame.ask_sz[i - 1], cfg.size, frame.buy_v[i]);
            best_case_fill += bid.best_case_fill + ask.best_case_fill;
            for &idx in &trades_by_sec[i] {
                if let Some(b) = markout_bps[idx] {
                    bps.push(b);
                }
            }
        }
        let (mean_bps, _, _) = mean_ci(&bps);
        FilterOutcome {
            name,
            seconds_active,
            seconds_gated,
            best_case_fill,
            worst_case_fill: 0.0,
            n_markout_trades: bps.len(),
            mean_adverse_markout_bps: mean_bps,
        }
    };
    let always_active = outcome("always-active", &|_| false);
    let activity_only = outcome("activity-only", &|i| {
        frame.buy_v[i - 1] + frame.sell_v[i - 1] > threshold
    });
    let selective = outcome("selective", &|i| vpin_at(i) > cfg.vpin_threshold);
    Some(FilterComparison {
        seconds_scored: scored.len(),
        always_active,
        activity_only,
        selective,
    })
}

/// The full laboratory: Phase A markouts, Phase B fill bounds, and
/// the three-filter comparison, all on one session. Returns `None`
/// when any phase has insufficient data.
#[derive(Debug, Clone)]
pub struct MarkoutLabReport {
    pub markout: MarkoutReport,
    pub fill_bounds: FillBoundsReport,
    pub filters: FilterComparison,
}

pub fn markout_lab(
    quotes: &[Quote],
    trades: &[Trade],
    cfg: &MmConfig,
    horizon_ms: i64,
    activity_threshold: f64,
) -> Option<MarkoutLabReport> {
    let markout = post_trade_markout(quotes, trades, horizon_ms)?;
    let fill_bounds = execution_bounds(quotes, trades, cfg)?;
    let filters = compare_quoting_filters(quotes, trades, cfg, horizon_ms, activity_threshold)?;
    Some(MarkoutLabReport {
        markout,
        fill_bounds,
        filters,
    })
}

// TF5 (Stage 3): conservative queue and latency simulation.
//
// The market-making demo in `run_mm` fills at the touch: it assumes
// incoming market orders fill our posted size, with no queue position,
// no latency, and no fees. Touch-based fills cannot support
// execution-quality claims, and top-of-book data cannot identify true
// queue position. This module adds a conservative execution simulator
// that makes those unknowns explicit instead of hiding them:
//
// - Two queue bounds. Every order carries an optimistic and a
//   pessimistic quantity ahead of it in the queue. The optimistic
//   bound (usually zero ahead) is the best case the tape allows; the
//   pessimistic bound is the worst case. Results must be reported
//   under both bounds, and pessimistic filled quantity never exceeds
//   optimistic filled quantity.
// - Configurable decision latency and entry latency. An order decided
//   at `decision_ms` reaches the book at
//   `decision_ms + decision_latency_ms + entry_latency_ms`. Events
//   before arrival never fill it, and an event exactly at arrival
//   does fill it. A cancel at or before arrival means the order never
//   fills; a cancel after arrival stops later fills but keeps earlier
//   partial fills.
// - Partial fills. An opposing event first consumes the quantity
//   ahead of the order in the queue, then fills what is left of the
//   event, up to the order's remaining quantity. A fill can be
//   smaller than the order and smaller than the event.
// - Maker/taker fees. Limit fills pay the maker fee on notional;
//   market fills pay the taker fee on notional. Fees are charged on
//   every fill and are part of cash, so the accounting identity
//   includes them.
// - Inventory limits. A buy fill is capped so inventory never
//   exceeds `max_inventory`; a sell fill is capped so inventory
//   never goes below `-max_inventory`. `f64::INFINITY` means no cap.
// - Markouts. `pnl_marked(mark_price)` is cash plus inventory
//   marked at `mark_price`, and `markouts(mark_price)` breaks that
//   PnL into one number per fill; the per-fill markouts sum to the
//   marked PnL exactly (up to floating-point rounding) when the
//   simulation starts flat.
//
// Replay limitations (kept visible, not buried):
//
// - The event stream is historical and exogenous. The simulator
//   cannot see the price impact of our own orders: a fill never
//   moves the tape, and the tape never reacts to us.
// - Queue position is a bound, not a measurement. Top-of-book data
//   cannot identify true queue position, so the optimistic and
//   pessimistic bounds are the honest statement of what is known.
// - A market order fills at most once, against the first opposing
//   event at or after arrival, at that event's price. That is a
//   replay simplification: the historical event's quantity stands in
//   for the liquidity that would have been available.
// - Orders are simulated against the same tape in order-index order
//   within each event, so an event's volume is consumed at most once
//   across all orders (queue consumption plus fills never exceed the
//   event's quantity). Queue ahead is per order, so two orders at the
//   same price each carry their own queue.
// - This is a measurement tool for execution quality, not a strategy.
//   Do not trade on it.

/// Which side of the book an order sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecSide {
    Buy,
    Sell,
}

/// The queue bound a simulation is run under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueBound {
    Optimistic,
    Pessimistic,
}

/// One order submitted to the simulator.
#[derive(Debug, Clone)]
pub struct ExecOrder {
    pub side: ExecSide,
    /// quantity in base units
    pub qty: f64,
    /// limit price; ignored for market orders (they fill at the event price)
    pub limit_price: f64,
    /// true: a market order (taker fee, single fill at the first
    /// opposing event at or after arrival). false: a limit order
    /// (maker fee, queue-aware partial fills).
    pub is_market: bool,
    /// when the decision to place the order was made, in ms
    pub decision_ms: i64,
    /// when the order is cancelled, in ms; `None` means never.
    /// A cancel at or before arrival means the order never fills.
    pub cancel_ms: Option<i64>,
}

/// One historical market event (a trade on the tape).
#[derive(Debug, Clone, Copy)]
pub struct ExecEvent {
    pub time_ms: i64,
    pub qty: f64,
    pub price: f64,
    /// true when the aggressor bought (took the ask); false when the
    /// aggressor sold (hit the bid). A buy limit order is filled by
    /// seller-aggressor events (`is_buy == false`); a sell limit order
    /// by buyer-aggressor events (`is_buy == true`).
    pub is_buy: bool,
}

/// Configuration for the conservative execution simulator.
#[derive(Debug, Clone)]
pub struct ExecConfig {
    /// delay between the decision and the order being sent, in ms
    pub decision_latency_ms: i64,
    /// additional delay between sending and the order reaching the book, in ms
    pub entry_latency_ms: i64,
    /// maker fee in basis points of notional, charged on limit fills
    pub maker_fee_bps: f64,
    /// taker fee in basis points of notional, charged on market fills
    pub taker_fee_bps: f64,
    /// absolute inventory cap; `f64::INFINITY` means no cap
    pub max_inventory: f64,
    /// quantity ahead of the order in the optimistic bound
    pub queue_ahead_optimistic: f64,
    /// quantity ahead of the order in the pessimistic bound
    pub queue_ahead_pessimistic: f64,
}

impl Default for ExecConfig {
    fn default() -> Self {
        Self {
            decision_latency_ms: 0,
            entry_latency_ms: 0,
            maker_fee_bps: 0.0,
            taker_fee_bps: 0.0,
            max_inventory: f64::INFINITY,
            queue_ahead_optimistic: 0.0,
            queue_ahead_pessimistic: 0.0,
        }
    }
}

impl ExecConfig {
    /// The queue ahead under the given bound.
    pub fn queue_ahead(&self, bound: QueueBound) -> f64 {
        match bound {
            QueueBound::Optimistic => self.queue_ahead_optimistic,
            QueueBound::Pessimistic => self.queue_ahead_pessimistic,
        }
    }
}

/// One fill produced by the simulator.
#[derive(Debug, Clone)]
pub struct ExecFill {
    pub order_index: usize,
    pub side: ExecSide,
    pub qty: f64,
    pub price: f64,
    /// fee charged on this fill, in quote currency
    pub fee: f64,
    /// true for a limit (maker) fill, false for a market (taker) fill
    pub maker: bool,
    pub time_ms: i64,
}

/// The replay limitations that apply to every simulation. Kept as a
/// named constant so callers and reports carry it verbatim.
pub const REPLAY_LIMITATIONS: &str = "Replay is against an exogenous historical event stream: fills never move the tape, queue position is a bound (not a measurement) because top-of-book data cannot identify it, and a market order fills at most once against the first opposing event at or after arrival.";

#[derive(Debug, Clone)]
pub struct ExecReport {
    pub fills: Vec<ExecFill>,
    /// total filled quantity across all orders
    pub filled_qty: f64,
    /// cash in quote currency, net of fees (starts at 0)
    pub cash: f64,
    /// inventory in base units (starts at 0; buys add, sells subtract)
    pub inventory: f64,
    /// total fees paid, in quote currency
    pub fees_paid: f64,
    /// queue ahead consumed by opposing events, in base units
    pub queue_ahead_consumed: f64,
    /// quantity ahead of the orders under the bound this run used
    pub queue_ahead: f64,
    /// opposing event volume seen while at least one order was active
    pub opposing_volume: f64,
    /// orders cancelled at or before their arrival time
    pub cancelled_before_arrival: usize,
    /// total quantity ordered but never filled
    pub unfilled_qty: f64,
    /// the replay limitations, carried verbatim
    pub limitations: &'static str,
}

impl ExecReport {
    /// Recompute cash from the fills and return the difference from the
    /// reported cash. Buys pay `qty * price + fee`, sells receive
    /// `qty * price - fee`. Must be at most 1e-10 in magnitude on any
    /// correct run; the acceptance fixtures assert exactly that.
    pub fn accounting_residual(&self) -> f64 {
        let mut expected = 0.0;
        for f in &self.fills {
            match f.side {
                ExecSide::Buy => expected -= f.qty * f.price + f.fee,
                ExecSide::Sell => expected += f.qty * f.price - f.fee,
            }
        }
        (self.cash - expected).abs()
    }

    /// Marked-to-market PnL at `mark_price`: cash plus inventory
    /// marked at that price. Fees are already inside cash.
    pub fn pnl_marked(&self, mark_price: f64) -> f64 {
        self.cash + self.inventory * mark_price
    }

    /// Per-fill markout at `mark_price`: for a buy,
    /// `(mark_price - fill_price) * qty - fee`; for a sell,
    /// `(fill_price - mark_price) * qty - fee`. The markouts sum to
    /// `pnl_marked(mark_price)` when the simulation starts flat.
    pub fn markouts(&self, mark_price: f64) -> Vec<f64> {
        self.fills
            .iter()
            .map(|f| match f.side {
                ExecSide::Buy => (mark_price - f.price) * f.qty - f.fee,
                ExecSide::Sell => (f.price - mark_price) * f.qty - f.fee,
            })
            .collect()
    }

    /// Sum of the per-fill markouts at `mark_price`.
    pub fn total_markout(&self, mark_price: f64) -> f64 {
        self.markouts(mark_price).iter().sum()
    }

    /// Queue conservation: the volume consumed from the queue ahead
    /// plus the volume filled never exceeds the opposing volume seen,
    /// and the queue consumed never exceeds the queue ahead.
    pub fn queue_conserved(&self) -> bool {
        self.queue_ahead_consumed + self.filled_qty <= self.opposing_volume + 1e-9
            && self.queue_ahead_consumed <= self.queue_ahead + 1e-9
    }
}

fn opposing(event: &ExecEvent, side: ExecSide) -> bool {
    match side {
        ExecSide::Buy => !event.is_buy,
        ExecSide::Sell => event.is_buy,
    }
}

/// Run the conservative execution simulation.
///
/// Orders are simulated against the historical event stream in
/// time order. An order reaches the book at
/// `decision_ms + decision_latency_ms + entry_latency_ms`; a cancel
/// at or before arrival means it never fills. Within one event, the
/// event's quantity is consumed at most once across all active
/// opposing orders (in order-index order): first the quantity ahead
/// of each order in the queue, then that order's fill, capped by its
/// remaining quantity and by the inventory limit.
pub fn simulate_executions(
    orders: &[ExecOrder],
    events: &[ExecEvent],
    cfg: &ExecConfig,
    bound: QueueBound,
) -> ExecReport {
    let queue_ahead = cfg.queue_ahead(bound);
    let mut sorted: Vec<ExecEvent> = events.to_vec();
    sorted.sort_by_key(|e| e.time_ms);

    struct State {
        arrival_ms: i64,
        remaining: f64,
        queue_remaining: f64,
        cancelled_before_arrival: bool,
        market_done: bool,
    }
    let mut states: Vec<State> = orders
        .iter()
        .map(|o| {
            let arrival_ms = o.decision_ms + cfg.decision_latency_ms + cfg.entry_latency_ms;
            let cancelled_before_arrival = o.cancel_ms.is_some_and(|c| c <= arrival_ms);
            State {
                arrival_ms,
                remaining: o.qty,
                queue_remaining: queue_ahead,
                cancelled_before_arrival,
                market_done: false,
            }
        })
        .collect();

    let mut fills: Vec<ExecFill> = Vec::new();
    let mut cash = 0.0;
    let mut inventory = 0.0;
    let mut fees_paid = 0.0;
    let mut filled_qty = 0.0;
    let mut queue_ahead_consumed = 0.0;
    let mut opposing_volume = 0.0;

    for event in &sorted {
        // Active opposing orders for this event, in order-index order.
        let active: Vec<usize> = orders
            .iter()
            .enumerate()
            .filter(|(i, o)| {
                let s = &states[*i];
                !s.cancelled_before_arrival
                    && !s.market_done
                    && s.remaining > 0.0
                    && event.time_ms >= s.arrival_ms
                    && o.cancel_ms.is_none_or(|c| event.time_ms < c)
                    && opposing(event, o.side)
            })
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            continue;
        }
        opposing_volume += event.qty;
        let mut avail = event.qty;
        for i in active {
            if avail <= 0.0 {
                break;
            }
            let order = &orders[i];
            let state = &mut states[i];
            if order.is_market {
                // Market order: a single fill at the first opposing
                // event at or after arrival, at the event price,
                // paying the taker fee.
                let headroom = match order.side {
                    ExecSide::Buy => cfg.max_inventory - inventory,
                    ExecSide::Sell => cfg.max_inventory + inventory,
                };
                let mut fill = state.remaining.min(avail);
                if headroom <= 0.0 {
                    fill = 0.0;
                } else {
                    fill = fill.min(headroom);
                }
                if fill > 0.0 {
                    let fee = fill * event.price * cfg.taker_fee_bps / 10_000.0;
                    match order.side {
                        ExecSide::Buy => {
                            cash -= fill * event.price + fee;
                            inventory += fill;
                        }
                        ExecSide::Sell => {
                            cash += fill * event.price - fee;
                            inventory -= fill;
                        }
                    }
                    fees_paid += fee;
                    filled_qty += fill;
                    fills.push(ExecFill {
                        order_index: i,
                        side: order.side,
                        qty: fill,
                        price: event.price,
                        fee,
                        maker: false,
                        time_ms: event.time_ms,
                    });
                    state.remaining -= fill;
                    avail -= fill;
                }
                state.market_done = true;
            } else {
                // Limit order: the event first consumes the quantity
                // ahead of the order in the queue, then fills what is
                // left, capped by remaining quantity and inventory.
                let from_queue = state.queue_remaining.min(avail);
                state.queue_remaining -= from_queue;
                queue_ahead_consumed += from_queue;
                avail -= from_queue;
                if avail <= 0.0 {
                    continue;
                }
                let headroom = match order.side {
                    ExecSide::Buy => cfg.max_inventory - inventory,
                    ExecSide::Sell => cfg.max_inventory + inventory,
                };
                let mut fill = state.remaining.min(avail);
                if headroom <= 0.0 {
                    fill = 0.0;
                } else {
                    fill = fill.min(headroom);
                }
                if fill > 0.0 {
                    let fee = fill * order.limit_price * cfg.maker_fee_bps / 10_000.0;
                    match order.side {
                        ExecSide::Buy => {
                            cash -= fill * order.limit_price + fee;
                            inventory += fill;
                        }
                        ExecSide::Sell => {
                            cash += fill * order.limit_price - fee;
                            inventory -= fill;
                        }
                    }
                    fees_paid += fee;
                    filled_qty += fill;
                    fills.push(ExecFill {
                        order_index: i,
                        side: order.side,
                        qty: fill,
                        price: order.limit_price,
                        fee,
                        maker: true,
                        time_ms: event.time_ms,
                    });
                    state.remaining -= fill;
                    avail -= fill;
                }
            }
        }
    }

    ExecReport {
        fills,
        filled_qty,
        cash,
        inventory,
        fees_paid,
        queue_ahead_consumed,
        queue_ahead,
        opposing_volume,
        cancelled_before_arrival: states.iter().filter(|s| s.cancelled_before_arrival).count(),
        unfilled_qty: states.iter().map(|s| s.remaining).sum(),
        limitations: REPLAY_LIMITATIONS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(n: usize, toxic_half: bool) -> (Vec<Quote>, Vec<Trade>) {
        let mut quotes = Vec::new();
        let mut trades = Vec::new();
        let mut mid = 100.0;
        let mut s: u64 = 7;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as f64) / (u64::MAX as f64)
        };
        for i in 0..n {
            let t = i as i64 * 1000;
            // second half: one-sided informed buying pushes price up
            let informed = toxic_half && i > n / 2;
            let dir = if informed { 1.0 } else { 0.0 };
            quotes.push(Quote {
                segment: 0,
                time_ms: t,
                bid_px: mid - 0.05,
                bid_sz: 5.0,
                ask_px: mid + 0.05,
                ask_sz: 5.0,
            });
            for k in 0..4 {
                let buy = rnd() < 0.5 + 0.45 * dir;
                trades.push(Trade {
                    time_ms: t + k * 200,
                    price: mid,
                    qty: 0.05,
                    is_buyer_maker: !buy,
                });
            }
            mid += dir * 0.05 + (rnd() - 0.5) * 0.02;
        }
        (quotes, trades)
    }

    #[test]
    fn gate_avoids_toxic_half() {
        let (q, t) = synth(600, true);
        let cfg = MmConfig {
            vpin_threshold: 0.55,
            ..MmConfig::default()
        };
        let r = run_mm(&q, &t, &cfg).expect("sim failed");
        assert!(r.seconds_gated > 0, "gate never triggered");
        // informed buying lifts price: quoting into it loses vs standing down
        assert!(
            r.pnl_gated > r.pnl_open,
            "gated {:.4} should beat open {:.4}",
            r.pnl_gated,
            r.pnl_open
        );
    }

    #[test]
    fn no_gate_triggers_on_clean_flow() {
        let (q, t) = synth(600, false);
        let cfg = MmConfig {
            vpin_threshold: 0.95,
            ..MmConfig::default()
        };
        let r = run_mm(&q, &t, &cfg).expect("sim failed");
        assert_eq!(r.seconds_gated, 0);
        assert!((r.pnl_gated - r.pnl_open).abs() < 1e-9);
    }

    fn quote_at(t: i64, bid: f64, ask: f64) -> Quote {
        Quote {
            segment: 0,
            time_ms: t,
            bid_px: bid,
            bid_sz: 5.0,
            ask_px: ask,
            ask_sz: 5.0,
        }
    }

    #[test]
    fn hand_computed_two_trade_fixture() {
        // Decision delay, hand-computed: second 0 is never quoted (no prior
        // quote); second 1 fills at second 0's quote (bid 99 / ask 101),
        // not at the quote printed inside second 1 (bid 199 / ask 201).
        // Trade A (second 0) is never filled; trade B (second 1, buyer
        // takes) sells 0.01 at 101. Mark at the last mid, 110.
        // E1: calibration seconds are never scored, so this fixture uses
        // calibration_secs 1 (was 30): with 30 the second-1 fill would fall
        // inside calibration and never fill. With 1, second 0 stays
        // unscored and the decision-delay assertion is unchanged.
        let quotes = vec![
            quote_at(0, 99.0, 101.0),
            quote_at(1_200, 199.0, 201.0),
            quote_at(60_000, 109.0, 111.0),
        ];
        let trades = vec![
            Trade {
                time_ms: 500,
                price: 100.0,
                qty: 0.01,
                is_buyer_maker: true,
            },
            Trade {
                time_ms: 1_500,
                price: 100.0,
                qty: 0.01,
                is_buyer_maker: false,
            },
        ];
        let cfg = MmConfig {
            size: 0.01,
            vpin_threshold: 2.0,
            calibration_secs: 1,
            ..MmConfig::default()
        };
        let r = run_mm(&quotes, &trades, &cfg).expect("sim failed");
        assert_eq!(r.seconds, 61);
        assert_eq!(r.seconds_gated, 0);
        assert!(
            (r.inventory_end + 0.01).abs() < 1e-9,
            "inv {}",
            r.inventory_end
        );
        assert!((r.turnover - 1.0).abs() < 1e-9, "turnover {}", r.turnover);
        // cash +1.01 from the fill, marked short 0.01 at 110
        assert!((r.pnl_open + 0.09).abs() < 1e-9, "pnl_open {}", r.pnl_open);
        assert!(
            (r.pnl_gated + 0.09).abs() < 1e-9,
            "pnl_gated {}",
            r.pnl_gated
        );
    }

    #[test]
    fn appended_future_trades_do_not_change_history() {
        // Trades appended after the last quote extend no simulated second
        // and sit outside the calibration window: bucket thresholds,
        // posted quotes, gate decisions and PnL must be bit-identical.
        let (q, t) = synth(600, true);
        let mut t2 = t.clone();
        for i in 0..2400 {
            t2.push(Trade {
                time_ms: 600_000 + i as i64 * 250,
                price: 120.0,
                qty: 0.05,
                is_buyer_maker: i % 2 == 0,
            });
        }
        let cfg = MmConfig {
            vpin_threshold: 0.55,
            ..MmConfig::default()
        };
        let r1 = run_mm(&q, &t, &cfg).expect("sim failed");
        let r2 = run_mm(&q, &t2, &cfg).expect("sim failed");
        assert_eq!(r1.seconds, r2.seconds);
        assert_eq!(r1.seconds_gated, r2.seconds_gated);
        assert!(
            (r1.pnl_open - r2.pnl_open).abs() < 1e-12,
            "{} vs {}",
            r1.pnl_open,
            r2.pnl_open
        );
        assert!(
            (r1.pnl_gated - r2.pnl_gated).abs() < 1e-12,
            "{} vs {}",
            r1.pnl_gated,
            r2.pnl_gated
        );
        assert!((r1.turnover - r2.turnover).abs() < 1e-12);
        assert!((r1.inventory_end - r2.inventory_end).abs() < 1e-12);
    }

    // E1 (Stage 3): calibration seconds are never scored. The old code
    // ran the trading loop from second 1 while calib_vol covered the
    // whole [0, 300) window, so a decision at second 5 depended on
    // trades up to second 300. These tests fail on that code and pass
    // once scored decisions start at calibration_secs.
    fn e1_session() -> (Vec<Quote>, Vec<Trade>) {
        let mut quotes = Vec::new();
        for i in 0..=60 {
            quotes.push(quote_at(i * 1000, 99.0, 101.0));
        }
        let trades = vec![
            Trade {
                time_ms: 5_000,
                price: 100.0,
                qty: 0.01,
                is_buyer_maker: true,
            },
            Trade {
                time_ms: 40_000,
                price: 100.0,
                qty: 0.01,
                is_buyer_maker: false,
            },
        ];
        (quotes, trades)
    }

    #[test]
    fn stage3_toxicflow_1_no_scored_decision_before_calibration_end() {
        let (q, t) = e1_session();
        let cfg = MmConfig {
            size: 0.01,
            vpin_threshold: 2.0,
            calibration_secs: 30,
            ..MmConfig::default()
        };
        let r = run_mm(&q, &t, &cfg).expect("sim failed");
        assert!(
            r.decisions.iter().all(|d| d.second >= 30),
            "scored decision inside calibration: {:?}",
            r.decisions.iter().map(|d| d.second).collect::<Vec<_>>()
        );
        assert_eq!(r.seconds_scored, r.decisions.len());
        // the second-5 fill opportunity sits inside calibration and must
        // not fill; only the second-40 sale fills (at the 99/101 quote)
        assert!(
            (r.inventory_end + 0.01).abs() < 1e-9,
            "inv {}",
            r.inventory_end
        );
    }

    #[test]
    fn stage3_toxicflow_1_within_calibration_edit_cannot_change_made_decisions() {
        // Edit trades at seconds 10..29 (inside calibration, after the
        // second-5 decision point). Any decision already made before
        // second 10 must be identical; on the old code the second-5
        // decision moved because calib_vol covered the edited window.
        let (q, t) = e1_session();
        let mut t2 = t.clone();
        for s in 10..30 {
            t2.push(Trade {
                time_ms: s * 1000,
                price: 100.0,
                qty: 0.05,
                is_buyer_maker: false,
            });
        }
        let cfg = MmConfig {
            size: 0.01,
            vpin_threshold: 2.0,
            calibration_secs: 30,
            ..MmConfig::default()
        };
        let r1 = run_mm(&q, &t, &cfg).expect("sim failed");
        let r2 = run_mm(&q, &t2, &cfg).expect("sim failed");
        let d1: Vec<_> = r1.decisions.iter().filter(|d| d.second < 10).collect();
        let d2: Vec<_> = r2.decisions.iter().filter(|d| d.second < 10).collect();
        assert_eq!(d1.len(), d2.len(), "prefix decision count changed");
        for (a, b) in d1.iter().zip(d2.iter()) {
            assert_eq!(a.second, b.second);
            assert_eq!(a.gated, b.gated);
            assert!((a.fill_b - b.fill_b).abs() < 1e-12);
            assert!((a.fill_a - b.fill_a).abs() < 1e-12);
            assert!(
                (a.vpin - b.vpin).abs() < 1e-12,
                "vpin moved at second {}",
                a.second
            );
        }
    }

    #[test]
    fn stage3_toxicflow_1_future_suffix_cannot_change_scored_decisions() {
        let (q, t) = synth(600, true);
        let mut t2 = t.clone();
        for i in 0..2400 {
            t2.push(Trade {
                time_ms: 600_000 + i as i64 * 250,
                price: 120.0,
                qty: 0.05,
                is_buyer_maker: i % 2 == 0,
            });
        }
        let cfg = MmConfig {
            vpin_threshold: 0.55,
            ..MmConfig::default()
        };
        let r1 = run_mm(&q, &t, &cfg).expect("sim failed");
        let r2 = run_mm(&q, &t2, &cfg).expect("sim failed");
        assert_eq!(r1.decisions.len(), r2.decisions.len());
        for (a, b) in r1.decisions.iter().zip(r2.decisions.iter()) {
            assert_eq!(a.second, b.second);
            assert_eq!(a.time_ms, b.time_ms);
            // every decision is stamped with inputs strictly before it
            assert!(
                a.quote_time_ms < a.time_ms,
                "quote not strictly before decision"
            );
            if let Some(vt) = a.vpin_time_ms {
                assert!(vt < a.time_ms, "vpin not strictly before decision");
            }
            assert_eq!(a.gated, b.gated);
            assert!((a.fill_b - b.fill_b).abs() < 1e-12);
            assert!((a.fill_a - b.fill_a).abs() < 1e-12);
            assert!((a.vpin - b.vpin).abs() < 1e-12);
        }
    }

    #[test]
    fn stage3_toxicflow_1_hand_computed_scored_after_calibration() {
        // Hand-computed E1 fixture: calibration 30s. The second-5 trade
        // sits inside calibration and must never fill. The second-31
        // sale fills at the second-30 quote (bid 109 / ask 111), not at
        // any quote inside second 31. Mark at the last mid, 110.
        let quotes = vec![
            quote_at(0, 99.0, 101.0),
            quote_at(30_000, 109.0, 111.0),
            quote_at(60_000, 109.0, 111.0),
        ];
        let trades = vec![
            Trade {
                time_ms: 5_000,
                price: 100.0,
                qty: 0.01,
                is_buyer_maker: true,
            },
            Trade {
                time_ms: 31_000,
                price: 110.0,
                qty: 0.01,
                is_buyer_maker: false,
            },
        ];
        let cfg = MmConfig {
            size: 0.01,
            vpin_threshold: 2.0,
            calibration_secs: 30,
            ..MmConfig::default()
        };
        let r = run_mm(&quotes, &trades, &cfg).expect("sim failed");
        assert_eq!(r.seconds, 61);
        assert!(r.decisions.iter().all(|d| d.second >= 30));
        let d31 = r
            .decisions
            .iter()
            .find(|d| d.second == 31)
            .expect("no second-31 decision");
        assert_eq!(d31.time_ms, 31_000);
        assert_eq!(d31.quote_time_ms, 30_000);
        assert!(!d31.gated);
        assert!((d31.fill_a - 0.01).abs() < 1e-12);
        assert!((d31.fill_b).abs() < 1e-12);
        // sell 0.01 at 111 = +1.11 cash, short 0.01 marked at 110 = -1.10
        assert!(
            (r.inventory_end + 0.01).abs() < 1e-9,
            "inv {}",
            r.inventory_end
        );
        assert!((r.turnover - 1.10).abs() < 1e-9, "turnover {}", r.turnover);
        assert!((r.pnl_open - 0.01).abs() < 1e-9, "pnl_open {}", r.pnl_open);
        assert!(
            (r.pnl_gated - 0.01).abs() < 1e-9,
            "pnl_gated {}",
            r.pnl_gated
        );
        assert_eq!(r.seconds_gated, 0);
    }
}
