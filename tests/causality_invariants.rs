//! Causality, gap-recovery isolation, volume conservation, and
//! deterministic sweep-cache invariance tests.

use std::collections::BTreeMap;

use toxicflow::metrics::{ofi_events, Quote, Trade};
use toxicflow::streaming::{StreamEvent, StreamOutput, StreamingConfig, StreamingEngine};
use toxicflow::sweep::{run_sweep, SweepGrid, SweepIntermediates};

fn build_events(n: usize, shock_after: Option<usize>) -> (Vec<Trade>, Vec<Quote>) {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    let mut trades = Vec::with_capacity(n);
    let mut quotes = Vec::with_capacity(n);
    let mut mid = 100.0;
    for i in 0..n {
        let shock = match shock_after {
            Some(cut) if i >= cut => 50.0 * ((i as f64) * 0.7).sin(),
            _ => 0.0,
        };
        mid += (next() - 0.5) * 0.04;
        let q_mid = mid + shock;
        quotes.push(Quote {
            time_ms: (i as i64) * 100,
            bid_px: q_mid - 0.01,
            bid_sz: 1.0 + next() * 4.0,
            ask_px: q_mid + 0.01,
            ask_sz: 1.0 + next() * 4.0,
            segment: 0,
        });
        let qty = if matches!(shock_after, Some(cut) if i >= cut) {
            10.0 + next() * 25.0
        } else {
            0.1 + next()
        };
        trades.push(Trade {
            time_ms: (i as i64) * 100 + 50,
            price: q_mid,
            qty,
            is_buyer_maker: next() < 0.5,
        });
    }
    (trades, quotes)
}

#[test]
fn streaming_prefix_outputs_are_strictly_causal() {
    let cutoff = 250;
    let total = 500;
    let (trades_clean, quotes_clean) = build_events(total, None);
    let (trades_shock, quotes_shock) = build_events(total, Some(cutoff));

    let cfg = StreamingConfig::new(1_000, 2.0, 10, 20).unwrap();
    let mut eng_clean = StreamingEngine::new(cfg).unwrap();
    let mut eng_shock = StreamingEngine::new(cfg).unwrap();

    for i in 0..cutoff {
        let q_out_a = eng_clean.push(StreamEvent::Quote(quotes_clean[i])).unwrap();
        let q_out_b = eng_shock.push(StreamEvent::Quote(quotes_shock[i])).unwrap();
        assert_eq!(q_out_a, q_out_b, "quote prefix divergence at {i}");

        let t_out_a = eng_clean.push(StreamEvent::Trade(trades_clean[i])).unwrap();
        let t_out_b = eng_shock.push(StreamEvent::Trade(trades_shock[i])).unwrap();
        assert_eq!(t_out_a, t_out_b, "trade prefix divergence at {i}");
    }

    let prefix_digest_clean = eng_clean.state_digest();
    let prefix_digest_shock = eng_shock.state_digest();
    assert_eq!(prefix_digest_clean, prefix_digest_shock);

    // Push arbitrarily violent future shocks only into `eng_shock` while pushing
    // normal continuation into `eng_clean`. Any prefix bar/bucket already emitted
    // must remain identical; only future timestamps diverge.
    for i in cutoff..total {
        let out_clean = eng_clean.push(StreamEvent::Quote(quotes_clean[i])).unwrap();
        let out_shock = eng_shock.push(StreamEvent::Quote(quotes_shock[i])).unwrap();
        for o in out_clean.iter().chain(out_shock.iter()) {
            if let StreamOutput::Bar(b) = o {
                assert!(
                    b.time_ms >= ((cutoff as i64) * 100 / 1_000) * 1_000 - 1_000,
                    "retroactive finalized bar detected at {}",
                    b.time_ms
                );
            }
        }
        eng_clean.push(StreamEvent::Trade(trades_clean[i])).unwrap();
        eng_shock.push(StreamEvent::Trade(trades_shock[i])).unwrap();
    }
}

#[test]
fn segment_resync_isolates_post_gap_ofi_from_pre_gap_history() {
    let mut quotes_a = Vec::new();
    let mut quotes_b = Vec::new();
    for i in 0..20 {
        let seg = if i < 10 { 0 } else { 1 };
        let base_a = if i < 10 {
            100.0 + (i as f64) * 0.05
        } else {
            120.0 + ((i - 10) as f64) * 0.03
        };
        let base_b = if i < 10 {
            50.0 + (i as f64) * 1.5
        } else {
            120.0 + ((i - 10) as f64) * 0.03
        };
        quotes_a.push(Quote {
            time_ms: i * 100,
            bid_px: base_a - 0.01,
            bid_sz: 2.0 + (i % 3) as f64,
            ask_px: base_a + 0.01,
            ask_sz: 3.0 + (i % 2) as f64,
            segment: seg,
        });
        quotes_b.push(Quote {
            time_ms: i * 100,
            bid_px: base_b - 0.01,
            bid_sz: if i < 10 { 8.0 } else { 2.0 + (i % 3) as f64 },
            ask_px: base_b + 0.01,
            ask_sz: if i < 10 { 1.0 } else { 3.0 + (i % 2) as f64 },
            segment: seg,
        });
    }
    let ofi_a = ofi_events(&quotes_a);
    let ofi_b = ofi_events(&quotes_b);

    assert_eq!(ofi_a[10].to_bits(), 0.0_f64.to_bits());
    assert_eq!(ofi_b[10].to_bits(), 0.0_f64.to_bits());
    for i in 10..20 {
        assert_eq!(
            ofi_a[i].to_bits(),
            ofi_b[i].to_bits(),
            "post-gap OFI leaked pre-gap state at index {i}"
        );
    }
}

#[test]
fn volume_is_conserved_across_multi_bucket_splits() {
    let bucket_vol = 1.75;
    let cfg = StreamingConfig::new(1_000, bucket_vol, 5, 10).unwrap();
    let mut eng = StreamingEngine::new(cfg).unwrap();

    let qtys = [0.3, 4.1, 0.9, 6.25, 0.15, 2.8, 3.33, 0.07];
    let mut total_in = 0.0;
    let mut completed = 0u64;
    for (i, &qty) in qtys.iter().enumerate() {
        total_in += qty;
        let outs = eng
            .push(StreamEvent::Trade(Trade {
                time_ms: 1_000 + (i as i64) * 100,
                price: 100.0 + (i as f64) * 0.01,
                qty,
                is_buyer_maker: i % 2 == 0,
            }))
            .unwrap();
        for o in outs {
            if matches!(o, StreamOutput::Bucket(_)) {
                completed += 1;
            }
        }
    }

    assert_eq!(completed, eng.buckets_completed());
    let total_accounted = (completed as f64) * bucket_vol + eng.partial_bucket_fill();
    assert!(
        (total_in - total_accounted).abs() < 1e-12,
        "volume conservation violated: in={total_in} vs accounted={total_accounted}"
    );
}

#[test]
fn sweep_intermediates_are_order_independent_and_cache_bounded() {
    let (trades, quotes) = build_events(1_200, None);
    let grid_fwd = SweepGrid {
        bucket_counts: vec![10, 20],
        vpin_windows: vec![4, 8],
        bar_ms: vec![1_000, 2_000],
        lambda_windows: vec![5, 10],
    };
    let grid_rev = SweepGrid {
        bucket_counts: vec![20, 10],
        vpin_windows: vec![8, 4],
        bar_ms: vec![2_000, 1_000],
        lambda_windows: vec![10, 5],
    };

    let mut cache_fwd = SweepIntermediates::build(&trades, &quotes);
    let mut cache_rev = SweepIntermediates::build(&trades, &quotes);
    let rows_fwd = run_sweep(&mut cache_fwd, &grid_fwd);
    let rows_rev = run_sweep(&mut cache_rev, &grid_rev);

    assert_eq!(rows_fwd.len(), grid_fwd.points());
    assert_eq!(rows_rev.len(), grid_rev.points());
    assert_eq!(cache_fwd.cached_counts(), (2, 0, 2));
    assert_eq!(cache_rev.cached_counts(), (2, 0, 2));

    let to_map = |rows: &[toxicflow::sweep::SweepRow]| {
        rows.iter()
            .map(|r| {
                (
                    (
                        r.kind,
                        r.bucket_count,
                        r.vpin_window,
                        r.bar_ms,
                        r.lambda_window,
                    ),
                    (r.observations, r.mean.to_bits(), r.last.to_bits()),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };

    assert_eq!(to_map(&rows_fwd), to_map(&rows_rev));
}
