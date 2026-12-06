//! P9 release benchmark: the same captured real event replay, before
//! and after the incremental-performance work.
//!
//! Usage: `cargo run --release --locked --example p9_bench --
//!   <session-dir> [repetitions]`
//!
//! The session directory holds `trades.parquet` and `quotes.parquet`
//! as written by `record` (the 3.25 h BTCUSDT capture is the reference
//! replay). Each stage is timed over `repetitions` runs and the best
//! (minimum) time is reported, which is stable against one-off noise
//! on a shared machine. The printed digests (bucket count, VPIN last,
//! lambda mean) are the agreement check: they must match between the
//! before and after runs up to the tolerances stated in the P9 issue.
//!
//! Peak RSS is read from `/proc/self/status` (VmHWM) at the end, so
//! the number covers the whole load-plus-metrics replay.

use std::time::Instant;

use toxicflow::metrics::{kyle_lambda, volume_buckets, vpin};
use toxicflow::robustness::flow_bars;
use toxicflow::storage::{read_quotes, read_trades, write_quotes, write_trades};

fn peak_rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            return v
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

fn bench<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).map(|s| s.as_str()).unwrap_or("");
    if dir.is_empty() {
        eprintln!("usage: p9_bench <session-dir> [repetitions]");
        std::process::exit(2);
    }
    let reps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);

    let t0 = Instant::now();
    let trades = read_trades(&format!("{dir}/trades.parquet")).expect("read trades");
    let quotes = read_quotes(&format!("{dir}/quotes.parquet")).expect("read quotes");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("session: {} trades, {} quotes", trades.len(), quotes.len());
    println!("load parquet: {load_ms:.1} ms");

    // VPIN: 50 equal-volume buckets, window 50, as in `analyze`.
    let buckets_ms = bench(reps, || {
        let _ = volume_buckets(&trades, 50);
    });
    let buckets = volume_buckets(&trades, 50);
    let vpin_ms = bench(reps, || {
        let _ = vpin(&buckets, 50);
    });
    let vp = vpin(&buckets, 50);

    // Kyle's lambda on 10 s bars, 60-bar window, as in `analyze`.
    let bars = flow_bars(&trades, &quotes, 10_000);
    let lambda_ms = bench(reps, || {
        let _ = kyle_lambda(&bars, 60);
    });
    let lam = kyle_lambda(&bars, 60);

    // Chunked write round-trip in a scratch directory.
    let scratch = std::env::temp_dir().join(format!("toxicflow_p9_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let write_ms = bench(reps, || {
        write_trades(scratch.join("trades.parquet").to_str().unwrap(), &trades).unwrap();
        write_quotes(scratch.join("quotes.parquet").to_str().unwrap(), &quotes).unwrap();
    });
    let _ = std::fs::remove_dir_all(&scratch);

    let lams: Vec<f64> = lam.iter().filter_map(|x| x.map(|(l, _)| l)).collect();
    let lam_mean = lams.iter().sum::<f64>() / lams.len().max(1) as f64;
    println!(
        "buckets: {} ({} ms best of {reps})",
        buckets.len(),
        buckets_ms
    );
    println!(
        "vpin: last {:.12} ({} ms best of {reps})",
        vp.last().map(|(_, v)| *v).unwrap_or(f64::NAN),
        vpin_ms
    );
    println!(
        "kyle: {} bars, {} windows, mean lambda {:.12} ({} ms best of {reps})",
        bars.len(),
        lams.len(),
        lam_mean,
        lambda_ms
    );
    println!("write trades+quotes: {write_ms:.1} ms best of {reps}");
    println!("peak RSS: {} KiB", peak_rss_kb());
}
