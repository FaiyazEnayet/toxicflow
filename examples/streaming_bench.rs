//! Streaming engine benchmark: incremental finalized intermediates
//! against recomputing the batch session on every display tick, on
//! a deterministic synthetic session.
//!
//! Usage: `cargo run --release --locked --example streaming_bench -- [records]`
//!
//! The recompute arm is what a live dashboard written against the
//! plain batch functions does: every tick it rebuilds OFI events,
//! OFI bars, flow bars, Kyle lambda, volume buckets and VPIN over
//! the whole session so far. The streaming arm pushes each event
//! once and collects finalized bars and buckets. Both arms end at
//! the same readings: the example runs `verify_parity` over the
//! full session and asserts agreement before reporting times, so
//! the speedup is never bought with different numbers. The session
//! is synthetic and labeled as such: it ranks the two strategies,
//! it is not a market finding.

use std::time::Instant;

use toxicflow::metrics::{
    kyle_lambda, ofi_bars, ofi_events, volume_buckets_sized, vpin, Quote, Trade,
};
use toxicflow::robustness::flow_bars;
use toxicflow::streaming::{
    verify_parity, StreamEvent, StreamOutput, StreamingConfig, StreamingEngine,
};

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
    let cfg = StreamingConfig::new(1_000, 5.0, 50, 60).expect("valid config");

    // Parity first: identical numbers or no timing claim.
    let report = verify_parity(&trades, &quotes, cfg).expect("parity run");
    assert!(report.ok(), "parity mismatch: {:?}", report.first_mismatch);
    println!(
        "parity ok: {} bars, {} buckets, max diffs ofi {:.3e} lambda {:.3e} vpin {:.3e}",
        report.bars,
        report.buckets,
        report.max_ofi_diff,
        report.max_lambda_diff,
        report.max_vpin_diff
    );

    // Recompute arm: full batch rebuild every 1,000 records.
    let tick = 1_000usize;
    let start = Instant::now();
    let mut sink = 0.0f64;
    let mut end = tick;
    while end <= records {
        let events = ofi_events(&quotes[..end]);
        let bars = ofi_bars(&quotes[..end], &events, cfg.bar_ms).expect("bars");
        sink += bars.last().map(|b| b.1).unwrap_or(0.0);
        let flow = flow_bars(&trades[..end], &quotes[..end], cfg.bar_ms);
        let lambda = kyle_lambda(&flow, cfg.lambda_window);
        sink += lambda
            .iter()
            .rev()
            .find_map(|p| p.map(|(l, _)| l))
            .unwrap_or(0.0);
        let buckets = volume_buckets_sized(&trades[..end], cfg.bucket_vol);
        let series = vpin(&buckets, cfg.vpin_window);
        sink += series.last().map(|(_, v)| *v).unwrap_or(0.0);
        end += tick;
    }
    let recompute = start.elapsed();

    // Streaming arm: push each event once, collect intermediates.
    // Repeated and averaged, because one pass is short enough that
    // timer and scheduler noise would dominate a single reading.
    let repeats = 20u32;
    let start = Instant::now();
    let (mut bars, mut buckets) = (0u64, 0u64);
    let mut last_lambda = 0.0f64;
    let mut retained = (0usize, 0usize, 0usize, 0usize);
    for _ in 0..repeats {
        let mut engine = StreamingEngine::new(cfg).expect("engine");
        let (mut run_bars, mut run_buckets) = (0u64, 0u64);
        let collect =
            |outs: Vec<StreamOutput>, bars: &mut u64, buckets: &mut u64, last_lambda: &mut f64| {
                for out in outs {
                    match out {
                        StreamOutput::Bar(b) => {
                            *bars += 1;
                            if let Some((l, _)) = b.lambda {
                                *last_lambda = l;
                            }
                        }
                        StreamOutput::Bucket(_) => *buckets += 1,
                    }
                }
            };
        for i in 0..records {
            collect(
                engine.push(StreamEvent::Quote(quotes[i])).expect("quote"),
                &mut run_bars,
                &mut run_buckets,
                &mut last_lambda,
            );
            collect(
                engine.push(StreamEvent::Trade(trades[i])).expect("trade"),
                &mut run_bars,
                &mut run_buckets,
                &mut last_lambda,
            );
        }
        collect(
            engine.finish().expect("finish"),
            &mut run_bars,
            &mut run_buckets,
            &mut last_lambda,
        );
        bars = run_bars;
        buckets = run_buckets;
        retained = engine.retained_counts();
    }
    let streaming = start.elapsed() / repeats;
    sink += last_lambda;

    println!(
        "records {records}, tick {tick}: recompute {:.1} ms, streaming {:.1} ms, speedup {:.2}x",
        recompute.as_secs_f64() * 1e3,
        streaming.as_secs_f64() * 1e3,
        recompute.as_secs_f64() / streaming.as_secs_f64()
    );
    println!(
        "streamed {bars} bars and {buckets} buckets per pass, retained {retained:?}, sink {sink:.6}"
    );
}
