use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use toxicflow::metrics::{kyle_lambda, ofi_events, volume_buckets, vpin, Quote, Trade};
use toxicflow::robustness::flow_bars;
use toxicflow::streaming::{StreamEvent, StreamingConfig, StreamingEngine};
use toxicflow::sweep::{run_sweep, SweepGrid, SweepIntermediates};

fn deterministic_session(n_events: usize) -> (Vec<Trade>, Vec<Quote>) {
    let mut trades = Vec::with_capacity(n_events);
    let mut quotes = Vec::with_capacity(n_events);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    let mut mid = 100.0;
    let half = n_events / 2;
    for i in 0..n_events {
        mid += (next() - 0.5) * 0.04;
        let segment = u32::from(i >= half);
        let jump = if i == half { 0.50 } else { 0.0 };
        quotes.push(Quote {
            time_ms: i as i64 * 100,
            bid_px: mid + jump - 0.01,
            bid_sz: 1.0 + next() * 4.0,
            ask_px: mid + jump + 0.01,
            ask_sz: 1.0 + next() * 4.0,
            segment,
        });
        trades.push(Trade {
            time_ms: i as i64 * 100 + 50,
            price: mid,
            qty: 0.1 + next(),
            is_buyer_maker: next() < 0.5,
        });
    }
    (trades, quotes)
}

fn bench_bucket_split(c: &mut Criterion) {
    let cfg = StreamingConfig::new(1_000, 1.0, 50, 50).expect("valid config");
    let mut group = c.benchmark_group("bucket_split");

    let single = Trade {
        time_ms: 1_000,
        price: 100.0,
        qty: 0.4,
        is_buyer_maker: false,
    };
    group.bench_function("single_partial", |b| {
        b.iter(|| {
            let mut engine = StreamingEngine::new(cfg).expect("engine");
            black_box(engine.push(StreamEvent::Trade(black_box(single))))
        })
    });

    for mult in [2usize, 10, 50] {
        let straddle = Trade {
            time_ms: 1_000,
            price: 100.0,
            qty: mult as f64 + 0.25,
            is_buyer_maker: true,
        };
        group.bench_with_input(
            BenchmarkId::new("straddle_buckets", mult),
            &straddle,
            |b, t| {
                b.iter(|| {
                    let mut engine = StreamingEngine::new(cfg).expect("engine");
                    black_box(engine.push(StreamEvent::Trade(black_box(*t))))
                })
            },
        );
    }
    group.finish();
}

fn bench_ofi_updates(c: &mut Criterion) {
    let (_, quotes) = deterministic_session(2_000);
    let mut group = c.benchmark_group("ofi");

    let pair = [quotes[0], quotes[1]];
    group.bench_function("ofi_pair", |b| {
        b.iter(|| ofi_events(black_box(&pair)))
    });

    group.bench_function("ofi_events_2000", |b| {
        b.iter(|| ofi_events(black_box(&quotes)))
    });
    group.finish();
}

fn bench_streaming_engine(c: &mut Criterion) {
    let (trades, quotes) = deterministic_session(1_000);
    let mut events = Vec::with_capacity(trades.len() + quotes.len());
    for (q, t) in quotes.iter().zip(trades.iter()) {
        events.push(StreamEvent::Quote(*q));
        events.push(StreamEvent::Trade(*t));
    }
    let cfg = StreamingConfig::new(1_000, 2.5, 50, 60).expect("valid config");

    c.bench_function("streaming_push_2000_events", |b| {
        b.iter(|| {
            let mut engine = StreamingEngine::new(cfg).expect("engine");
            let outs = engine.push_batch(black_box(&events)).expect("push_batch");
            let fin = engine.finish().expect("finish");
            black_box((outs.len(), fin.len(), engine.bars_finalized()))
        })
    });
}

fn bench_sweep_paths(c: &mut Criterion) {
    let (trades, quotes) = deterministic_session(2_000);
    let grid = SweepGrid {
        bucket_counts: vec![25, 50, 100],
        vpin_windows: vec![10, 25, 50],
        bar_ms: vec![1_000, 5_000],
        lambda_windows: vec![20, 60],
    };
    let mut group = c.benchmark_group("sweep");

    group.bench_function("sweep_intermediates_build_2000", |b| {
        b.iter(|| SweepIntermediates::build(black_box(&trades), black_box(&quotes)))
    });

    group.bench_function("run_sweep_cached_13_points", |b| {
        b.iter(|| {
            let mut cache = SweepIntermediates::build(black_box(&trades), black_box(&quotes));
            black_box(run_sweep(&mut cache, black_box(&grid)))
        })
    });

    group.bench_function("run_sweep_direct_13_points", |b| {
        b.iter(|| {
            let mut total = 0usize;
            for &n in &grid.bucket_counts {
                for &w in &grid.vpin_windows {
                    let buckets = volume_buckets(black_box(&trades), n);
                    total += vpin(&buckets, w).len();
                }
            }
            for &bar in &grid.bar_ms {
                for &w in &grid.lambda_windows {
                    let bars = flow_bars(black_box(&trades), black_box(&quotes), bar);
                    total += kyle_lambda(&bars, w).len();
                }
            }
            black_box(total)
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_bucket_split,
    bench_ofi_updates,
    bench_streaming_engine,
    bench_sweep_paths
);
criterion_main!(benches);
