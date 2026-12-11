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
