//! Parameter-sweep benchmark: direct recomputation against reusable
//! intermediates, on a deterministic synthetic session.
//!
//! Usage: `cargo run --release --locked --example sweep_bench -- [records]`
//!
//! The grid sweeps 3 bucket counts x 8 VPIN windows and 3 bar
//! lengths x 8 lambda windows. The direct arm rebuilds buckets, OFI
//! events and flow bars at every grid point, the way a sweep loop
//! written against the plain metric functions does. The cached arm
//! builds `SweepIntermediates` once and reuses each intermediate
//! across the grid points that share it. Both arms must produce
//! identical row summaries; the example asserts that before
//! reporting times, so the speedup is never bought with different
//! numbers. The session is synthetic and labeled as such: it ranks
//! the two sweep strategies, it is not a market finding.

use std::time::Instant;

use toxicflow::metrics::{kyle_lambda, ofi_events, volume_buckets, vpin, Quote, Trade};
use toxicflow::robustness::flow_bars;
use toxicflow::sweep::{run_sweep, SweepGrid, SweepIntermediates};

fn session(records: usize) -> (Vec<Trade>, Vec<Quote>) {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    let mut trades = Vec::with_capacity(records);
    let mut quotes = Vec::with_capacity(records);
    let mut mid = 100.0;
    for i in 0..records as i64 {
        mid += (next() - 0.5) * 0.04;
        quotes.push(Quote {
            time_ms: i * 100,
            bid_px: mid - 0.01,
            bid_sz: 1.0 + next() * 4.0,
            ask_px: mid + 0.01,
            ask_sz: 1.0 + next() * 4.0,
            segment: 0,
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

fn main() {
    let records: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let (trades, quotes) = session(records);
    let grid = SweepGrid {
        bucket_counts: vec![25, 50, 100],
        vpin_windows: vec![5, 10, 15, 25, 35, 50, 75, 100],
        bar_ms: vec![1_000, 5_000, 10_000],
        lambda_windows: vec![10, 20, 30, 45, 60, 90, 120, 180],
    };
    println!(
        "synthetic session: {} trades, {} quotes; grid: {} points",
        trades.len(),
        quotes.len(),
        grid.points()
    );

    // Direct arm: rebuild every intermediate at every grid point.
    let t0 = Instant::now();
    let mut direct = Vec::new();
    for &n in &grid.bucket_counts {
        for &w in &grid.vpin_windows {
            let series = vpin(&volume_buckets(&trades, n), w);
            direct.push(series.iter().map(|(_, v)| *v).sum::<f64>());
        }
    }
    for &bar_ms in &grid.bar_ms {
        for &w in &grid.lambda_windows {
            let _ = ofi_events(&quotes);
            let series = kyle_lambda(&flow_bars(&trades, &quotes, bar_ms), w);
            direct.push(
                series
                    .iter()
                    .filter_map(|p| p.map(|(lambda, _)| lambda))
                    .sum::<f64>(),
            );
        }
    }
    let direct_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Cached arm: build intermediates once, reuse across the grid.
    let t0 = Instant::now();
    let mut cache = SweepIntermediates::build(&trades, &quotes);
    let rows = run_sweep(&mut cache, &grid);
    let cached_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cached: Vec<f64> = rows
        .iter()
        .map(|r| r.mean * r.observations as f64)
        .collect();
    assert_eq!(direct.len(), cached.len());
    for (d, c) in direct.iter().zip(&cached) {
        assert!(
            (d - c).abs() <= 1e-9 * d.abs().max(1.0),
            "parity: {d} vs {c}"
        );
    }
    let (buckets, ofi_bars, flow) = cache.cached_counts();
    println!(
        "parity: identical row summaries on all {} points",
        rows.len()
    );
    println!(
        "intermediates built: {buckets} bucket sets, {ofi_bars} OFI bar sets, {flow} flow bar sets"
    );
    println!("direct recomputation: {direct_ms:.1} ms");
    println!("reusable intermediates: {cached_ms:.1} ms");
    if cached_ms > 0.0 {
        println!("speedup: {:.2}x", direct_ms / cached_ms);
    }
}
