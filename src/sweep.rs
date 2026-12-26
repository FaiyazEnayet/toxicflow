//! Reusable intermediates for parameter sweeps.
//!
//! A sweep over bucket counts, VPIN windows, bar lengths and lambda
//! windows used to rebuild the same expensive intermediates for every
//! grid point: per-event OFI over every quote, equal-volume buckets
//! over every trade, and flow bars over both. `SweepIntermediates`
//! builds each intermediate once and reuses it across the grid:
//!
//! - per-event OFI is computed once from the quotes (segment resets
//!   included, exactly as `metrics::ofi_events` defines them);
//! - volume buckets are cached per bucket count and shared by every
//!   VPIN window swept over that count;
//! - OFI bars and flow bars are cached per bar length and shared by
//!   every lambda window swept over that length.
//!
//! Every cached result is produced by the same public functions a
//! direct caller would use, so sweep values are identical to direct
//! computation, not approximations of it. The cache is keyed to a
//! fingerprint of the exact trades and quotes it was built from:
//! `refresh` rebuilds and drops every cached intermediate when the
//! input changes, so a resync segment arriving in new quotes can
//! never be priced from a stale cache.

use std::collections::HashMap;

use crate::metrics::{
    kyle_lambda, ofi_bars, ofi_events, volume_buckets, vpin, BarError, Bucket, FlowBar, OfiBar,
    Quote, Trade,
};
use crate::robustness::flow_bars;

/// FNV-1a fingerprint over the exact input records. Two inputs with
/// the same fingerprint are treated as the same session; any changed
/// trade, quote, timestamp or segment id changes the fingerprint
/// with overwhelming probability and forces a rebuild.
fn fingerprint(trades: &[Trade], quotes: &[Quote]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for b in bytes {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&(trades.len() as u64).to_le_bytes());
    for t in trades {
        mix(&t.time_ms.to_le_bytes());
        mix(&t.price.to_bits().to_le_bytes());
        mix(&t.qty.to_bits().to_le_bytes());
        mix(&[u8::from(t.is_buyer_maker)]);
    }
    mix(&(quotes.len() as u64).to_le_bytes());
    for q in quotes {
        mix(&q.time_ms.to_le_bytes());
        mix(&q.bid_px.to_bits().to_le_bytes());
        mix(&q.bid_sz.to_bits().to_le_bytes());
        mix(&q.ask_px.to_bits().to_le_bytes());
        mix(&q.ask_sz.to_bits().to_le_bytes());
        mix(&q.segment.to_le_bytes());
    }
    hash
}

/// Cached intermediates for one recorded session, built once and
/// reused across a parameter sweep.
pub struct SweepIntermediates {
    trades: Vec<Trade>,
    quotes: Vec<Quote>,
    fingerprint: u64,
    ofi: Vec<f64>,
    buckets: HashMap<usize, Vec<Bucket>>,
    ofi_bars: HashMap<i64, Result<Vec<OfiBar>, BarError>>,
    flow_bars: HashMap<i64, Vec<FlowBar>>,
}

impl SweepIntermediates {
    /// Build intermediates from one session's trades and quotes.
    /// Per-event OFI is computed here, once.
    pub fn build(trades: &[Trade], quotes: &[Quote]) -> Self {
        SweepIntermediates {
            fingerprint: fingerprint(trades, quotes),
            ofi: ofi_events(quotes),
            trades: trades.to_vec(),
            quotes: quotes.to_vec(),
            buckets: HashMap::new(),
            ofi_bars: HashMap::new(),
            flow_bars: HashMap::new(),
        }
    }

    /// Replace the session when the input changed. Returns true when
    /// a rebuild happened (every cached intermediate dropped); an
    /// identical input keeps the cache and returns false.
    pub fn refresh(&mut self, trades: &[Trade], quotes: &[Quote]) -> bool {
        if fingerprint(trades, quotes) == self.fingerprint {
            return false;
        }
        *self = SweepIntermediates::build(trades, quotes);
        true
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn trade_count(&self) -> usize {
        self.trades.len()
    }

    pub fn quote_count(&self) -> usize {
        self.quotes.len()
    }

    /// Acquisition segments present in the quotes. A count above
    /// one means a reconnect or resync boundary sits inside the
    /// session; OFI and bar intermediates already reset there.
    pub fn segment_count(&self) -> usize {
        let mut segments: Vec<u32> = self.quotes.iter().map(|q| q.segment).collect();
        segments.sort_unstable();
        segments.dedup();
        segments.len()
    }

    /// Per-event OFI, computed once at build time.
    pub fn ofi_events(&self) -> &[f64] {
        &self.ofi
    }

    /// Equal-volume buckets for `n_buckets`, built on first use and
    /// shared by every later window over the same count.
    pub fn buckets(&mut self, n_buckets: usize) -> &[Bucket] {
        let trades = &self.trades;
        self.buckets
            .entry(n_buckets)
            .or_insert_with(|| volume_buckets(trades, n_buckets))
    }

    /// VPIN series for one bucket count and window, from the cached
    /// buckets. Identical to `vpin(&volume_buckets(trades, n), w)`.
    pub fn vpin(&mut self, n_buckets: usize, window: usize) -> Vec<(i64, f64)> {
        vpin(self.buckets(n_buckets), window)
    }

    /// OFI bars for one bar length, from the cached per-event OFI.
    /// Identical to `ofi_bars(quotes, &ofi_events(quotes), bar_ms)`.
    pub fn ofi_bars(&mut self, bar_ms: i64) -> &Result<Vec<OfiBar>, BarError> {
        let quotes = &self.quotes;
        let ofi = &self.ofi;
        self.ofi_bars
            .entry(bar_ms)
            .or_insert_with(|| ofi_bars(quotes, ofi, bar_ms))
    }

    /// Flow bars for one bar length, cached and shared by every
    /// lambda window over that length.
    pub fn flow_bars(&mut self, bar_ms: i64) -> &[FlowBar] {
        let trades = &self.trades;
        let quotes = &self.quotes;
        self.flow_bars
            .entry(bar_ms)
            .or_insert_with(|| flow_bars(trades, quotes, bar_ms))
    }

    /// Kyle lambda series for one bar length and window, from the
    /// cached flow bars. Identical to
    /// `kyle_lambda(&flow_bars(trades, quotes, bar_ms), window)`.
    pub fn kyle_lambda(&mut self, bar_ms: i64, window: usize) -> Vec<Option<(f64, f64)>> {
        kyle_lambda(self.flow_bars(bar_ms), window)
    }

    /// How many bucket counts, OFI bar lengths and flow bar lengths
    /// are currently cached. A sweep that reuses intermediates
    /// keeps these at the number of distinct grid values, not the
    /// number of grid points.
    pub fn cached_counts(&self) -> (usize, usize, usize) {
        (
            self.buckets.len(),
            self.ofi_bars.len(),
            self.flow_bars.len(),
        )
    }
}

/// One parameter-sweep grid: every combination is evaluated, with
/// intermediates shared across the combinations that reuse them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweepGrid {
    pub bucket_counts: Vec<usize>,
    pub vpin_windows: Vec<usize>,
    pub bar_ms: Vec<i64>,
    pub lambda_windows: Vec<usize>,
}

impl SweepGrid {
    /// Grid points evaluated: bucket/window pairs plus bar/lambda
    /// pairs.
    pub fn points(&self) -> usize {
        self.bucket_counts.len() * self.vpin_windows.len()
            + self.bar_ms.len() * self.lambda_windows.len()
    }
}

/// Summary of one evaluated grid point.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepRow {
    pub kind: &'static str,
    pub bucket_count: Option<usize>,
    pub vpin_window: Option<usize>,
    pub bar_ms: Option<i64>,
    pub lambda_window: Option<usize>,
    pub observations: usize,
    pub mean: f64,
    pub last: f64,
}

fn summarize(values: &[f64]) -> (usize, f64, f64) {
    if values.is_empty() {
        return (0, 0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values.len(), mean, *values.last().unwrap())
}

/// Evaluate a whole grid against cached intermediates. Rows come
/// back in grid order: VPIN rows first (bucket count outer, window
/// inner), then lambda rows (bar length outer, window inner).
pub fn run_sweep(cache: &mut SweepIntermediates, grid: &SweepGrid) -> Vec<SweepRow> {
    let mut rows = Vec::with_capacity(grid.points());
    for &n_buckets in &grid.bucket_counts {
        for &window in &grid.vpin_windows {
            let series: Vec<f64> = cache
                .vpin(n_buckets, window)
                .iter()
                .map(|(_, v)| *v)
                .collect();
            let (observations, mean, last) = summarize(&series);
            rows.push(SweepRow {
                kind: "vpin",
                bucket_count: Some(n_buckets),
                vpin_window: Some(window),
                bar_ms: None,
                lambda_window: None,
                observations,
                mean,
                last,
            });
        }
    }
    for &bar_ms in &grid.bar_ms {
        for &window in &grid.lambda_windows {
            let series: Vec<f64> = cache
                .kyle_lambda(bar_ms, window)
                .iter()
                .filter_map(|point| point.map(|(lambda, _)| lambda))
                .collect();
            let (observations, mean, last) = summarize(&series);
            rows.push(SweepRow {
                kind: "kyle_lambda",
                bucket_count: None,
                vpin_window: None,
                bar_ms: Some(bar_ms),
                lambda_window: Some(window),
                observations,
                mean,
                last,
            });
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<Trade>, Vec<Quote>) {
        let mut trades = Vec::new();
        let mut quotes = Vec::new();
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut mid = 100.0;
        for i in 0..2_000i64 {
            mid += (next() - 0.5) * 0.04;
            // A resync halfway: segment flips, book jumps.
            let segment = if i < 1_000 { 0 } else { 1 };
            let jump = if i == 1_000 { 0.50 } else { 0.0 };
            quotes.push(Quote {
                time_ms: i * 100,
                bid_px: mid + jump - 0.01,
                bid_sz: 1.0 + next() * 4.0,
                ask_px: mid + jump + 0.01,
                ask_sz: 1.0 + next() * 4.0,
                segment,
            });
            trades.push(Trade {
                time_ms: i * 100 + 50,
                price: mid,
                qty: 0.1 + next(),
                is_buyer_maker: next() < 0.5,
            });
        }
        (trades, quotes)
    }

    #[test]
    fn sweep_matches_direct_computation_exactly() {
        let (trades, quotes) = fixture();
        let mut cache = SweepIntermediates::build(&trades, &quotes);
        assert_eq!(cache.ofi_events(), ofi_events(&quotes).as_slice());
        for n in [25usize, 50, 100] {
            for w in [10usize, 50] {
                assert_eq!(
                    cache.vpin(n, w),
                    vpin(&volume_buckets(&trades, n), w),
                    "vpin parity n={n} w={w}"
                );
            }
        }
        for bar_ms in [1_000i64, 5_000, 10_000] {
            assert_eq!(
                cache.ofi_bars(bar_ms).as_ref().unwrap(),
                &ofi_bars(&quotes, &ofi_events(&quotes), bar_ms).unwrap()
            );
            for w in [20usize, 60] {
                assert_eq!(
                    cache.kyle_lambda(bar_ms, w),
                    kyle_lambda(&flow_bars(&trades, &quotes, bar_ms), w),
                    "lambda parity bar={bar_ms} w={w}"
                );
            }
        }
    }

    #[test]
    fn intermediates_built_once_per_distinct_grid_value() {
        let (trades, quotes) = fixture();
        let mut cache = SweepIntermediates::build(&trades, &quotes);
        let grid = SweepGrid {
            bucket_counts: vec![25, 50, 100],
            vpin_windows: vec![10, 25, 50],
            bar_ms: vec![1_000, 5_000],
            lambda_windows: vec![20, 60],
        };
        let rows = run_sweep(&mut cache, &grid);
        assert_eq!(rows.len(), grid.points());
        // 13 grid points, but only 3 bucket builds and 2 bar builds.
        assert_eq!(cache.cached_counts(), (3, 0, 2));
        assert!(rows.iter().all(|r| r.observations > 0));
    }

    #[test]
    fn segment_boundary_resets_ofi_and_is_counted() {
        let (trades, quotes) = fixture();
        let cache = SweepIntermediates::build(&trades, &quotes);
        assert_eq!(cache.segment_count(), 2);
        // First quote of the resync segment contributes no OFI: the
        // 0.50 book jump is never booked as order flow.
        assert_eq!(cache.ofi_events()[1_000], 0.0);
    }

    #[test]
    fn refresh_rebuilds_only_when_input_changes() {
        let (trades, quotes) = fixture();
        let mut cache = SweepIntermediates::build(&trades, &quotes);
        let _ = cache.vpin(50, 50);
        assert_eq!(cache.cached_counts().0, 1);
        assert!(!cache.refresh(&trades, &quotes));
        assert_eq!(cache.cached_counts().0, 1, "identical input keeps cache");

        let mut changed = quotes.clone();
        changed[1_500].segment = 2;
        assert!(cache.refresh(&trades, &changed));
        assert_eq!(cache.cached_counts(), (0, 0, 0), "stale cache dropped");
        assert_eq!(cache.segment_count(), 3);
        assert_eq!(cache.ofi_events()[1_500], 0.0);
    }
}
