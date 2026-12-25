//! Stage 3 toxicflow P9: integrity-preserving incremental Rust
//! performance.
//!
//! The audit proposal, in order: a bounded event buffer with explicit
//! resync on overflow; chunked Parquet streaming with an atomic
//! publish step; no repeated complete sort when the data is verified
//! ordered; rolling sufficient statistics for the repeated O(window)
//! OLS scans, only where a benchmark justifies it.
//!
//! Every optimized path is checked against an independent direct
//! reference implementation kept in this file (the pre-optimization
//! algorithm, written out in full): bucket volumes and VPIN agree
//! exactly or to 1e-12, lambda and R^2 to 1e-9. Chunked Parquet
//! writes read back row-for-row identical to the input. A buffer
//! overflow is recorded and forces an explicit refetch, never a
//! silent gap.

use std::path::PathBuf;

use toxicflow::booksync::{BookSync, DepthEvent, MergeOutcome, SnapshotData, MAX_BUFFERED_EVENTS};
use toxicflow::metrics::{
    kyle_lambda, volume_buckets, volume_buckets_sized, vpin, Bucket, FlowBar, LiveVpin, Quote,
    Trade,
};
use toxicflow::robustness::kyle_lambda_robust;
use toxicflow::storage::{
    read_quotes, read_trades, write_quotes, write_quotes_chunked, write_trades,
    write_trades_chunked,
};

/// Deterministic xorshift64; no randomness at test time.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as f64) / (u64::MAX as f64)
    }
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("toxicflow_p9_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// 2000 trades, nondecreasing times, mixed sides, straddling
/// quantities: the same shape as the recorded replay, at small scale.
fn fixture_trades() -> Vec<Trade> {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    (0..2000)
        .map(|i| Trade {
            time_ms: i as i64 * 37,
            price: 100.0 + 0.5 * rng.next(),
            qty: 0.01 + 0.49 * rng.next(),
            is_buyer_maker: rng.next() < 0.5,
        })
        .collect()
}

/// The pre-optimization bucket algorithm: sort unconditionally, then
/// split. Kept verbatim as the independent reference.
fn ref_volume_buckets_sized(trades: &[Trade], bucket_vol: f64) -> Vec<Bucket> {
    if trades.is_empty() || bucket_vol <= 0.0 {
        return Vec::new();
    }
    let mut sorted: Vec<&Trade> = trades.iter().collect();
    sorted.sort_by_key(|t| t.time_ms);
    let v = bucket_vol;
    let mut out = Vec::new();
    let (mut buy, mut sell, mut filled) = (0.0, 0.0, 0.0);
    let mut end_time = 0i64;
    for t in sorted {
        let (mut rb, mut rs) = if t.is_buyer_maker {
            (0.0, t.qty)
        } else {
            (t.qty, 0.0)
        };
        while rb + rs > 1e-12 {
            let take = (v - filled).min(rb + rs);
            let frac = take / (rb + rs);
            buy += rb * frac;
            sell += rs * frac;
            filled += take;
            rb *= 1.0 - frac;
            rs *= 1.0 - frac;
            end_time = end_time.max(t.time_ms);
            if filled >= v - 1e-9 {
                out.push(Bucket {
                    time_ms: end_time,
                    buy_vol: buy,
                    sell_vol: sell,
                    imbalance: (buy - sell).abs() / v,
                });
                buy = 0.0;
                sell = 0.0;
                filled = 0.0;
            }
        }
    }
    out
}

/// The pre-optimization VPIN: a fresh scan of the window per bucket.
fn ref_vpin(buckets: &[Bucket], window: usize) -> Vec<(i64, f64)> {
    let w = window.max(1);
    buckets
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let start = i.saturating_sub(w - 1);
            let n = (i - start + 1) as f64;
            let sum: f64 = buckets[start..=i].iter().map(|x| x.imbalance).sum();
            (b.time_ms, sum / n)
        })
        .collect()
}

/// The pre-optimization Kyle's lambda: per-bar window vectors and a
/// direct centered OLS over the window.
fn ref_kyle_lambda(bars: &[FlowBar], window: usize) -> Vec<Option<(f64, f64)>> {
    let mut seg_start = vec![0usize; bars.len()];
    let mut cur = 0usize;
    for (i, b) in bars.iter().enumerate() {
        if b.gap_before {
            cur = i + 1;
        }
        seg_start[i] = cur;
    }
    bars.iter()
        .enumerate()
        .map(|(i, _)| {
            let start = (i + 1).saturating_sub(window).max(seg_start[i]);
            let xs: Vec<f64> = bars[start..=i].iter().map(|b| b.signed_vol).collect();
            let ys: Vec<f64> = bars[start..=i].iter().map(|b| b.dmid).collect();
            let n = xs.len();
            if n < 10 {
                return None;
            }
            let mx = xs.iter().sum::<f64>() / n as f64;
            let my = ys.iter().sum::<f64>() / n as f64;
            let mut sxx = 0.0;
            let mut sxy = 0.0;
            let mut syy = 0.0;
            for k in 0..n {
                let dx = xs[k] - mx;
                let dy = ys[k] - my;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
            }
            if sxx <= 0.0 || syy <= 0.0 {
                return None;
            }
            Some((sxy / sxx, (sxy * sxy) / (sxx * syy)))
        })
        .collect()
}

/// 20,000 flow bars: a real slope plus noise, with a feed gap every
/// ~997 bars so windows restart mid-series.
fn fixture_bars() -> Vec<FlowBar> {
    let mut rng = Rng(0xD1B54A32D192ED03);
    let mut bars = Vec::with_capacity(20_000);
    for i in 0..20_000 {
        let x = (rng.next() - 0.5) * 4.0;
        let gap = i > 0 && i % 997 == 0;
        bars.push(FlowBar {
            time_ms: i as i64 * 10_000,
            signed_vol: x,
            dmid: 2.0 * x + (rng.next() - 0.5) * 0.2,
            gap_before: gap,
        });
    }
    bars
}

fn max_lambda_diff(a: &[Option<(f64, f64)>], b: &[Option<(f64, f64)>]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "lambda series lengths differ");
    let mut dl = 0.0f64;
    let mut dr = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (None, None) => {}
            (Some((l1, r1)), Some((l2, r2))) => {
                dl = dl.max((l1 - l2).abs());
                dr = dr.max((r1 - r2).abs());
            }
            _ => panic!("None pattern differs between implementations: {x:?} vs {y:?}"),
        }
    }
    (dl, dr)
}

#[test]
fn stage3_toxicflow_9_buckets_ordered_match_reference_exactly() {
    // Ordered input is the recorded-replay case: the sort is skipped
    // and the buckets must be bit-identical to the reference.
    let trades = fixture_trades();
    let got = volume_buckets_sized(&trades, 1.0);
    let want = ref_volume_buckets_sized(&trades, 1.0);
    assert_eq!(got, want);
    assert!(!got.is_empty());
}

#[test]
fn stage3_toxicflow_9_buckets_shuffled_match_reference_exactly() {
    // Unordered input still takes the sorting path and must agree
    // exactly with the reference on the same input.
    let mut trades = fixture_trades();
    let mut rng = Rng(0xA0761D6478BD642F);
    for i in (1..trades.len()).rev() {
        let j = (rng.next() * (i + 1) as f64) as usize;
        trades.swap(i, j);
    }
    assert!(trades.windows(2).any(|w| w[0].time_ms > w[1].time_ms));
    let got = volume_buckets_sized(&trades, 1.0);
    let want = ref_volume_buckets_sized(&trades, 1.0);
    assert_eq!(got, want);
}

#[test]
fn stage3_toxicflow_9_buckets_duplicate_timestamps_match_reference() {
    // Equal timestamps: the stable sort order is part of the result.
    let trades: Vec<Trade> = (0..500)
        .map(|i| Trade {
            time_ms: (i / 3) as i64 * 10,
            price: 100.0,
            qty: 0.3,
            is_buyer_maker: i % 2 == 0,
        })
        .collect();
    assert_eq!(
        volume_buckets_sized(&trades, 1.0),
        ref_volume_buckets_sized(&trades, 1.0)
    );
}

#[test]
fn stage3_toxicflow_9_live_vpin_unsorted_slice_matches_sorted_feed() {
    // A feed call with an unsorted slice sorts internally and lands
    // on the same buckets as feeding the same trades in order.
    let trades = fixture_trades();
    let mut shuffled = trades.clone();
    let mut rng = Rng(0xC2B2AE3D27D4EB4F);
    for i in (1..shuffled.len()).rev() {
        let j = (rng.next() * (i + 1) as f64) as usize;
        shuffled.swap(i, j);
    }
    let mut ordered = LiveVpin::new(1.0, 20);
    ordered.feed(&trades);
    let mut shuffled_feed = LiveVpin::new(1.0, 20);
    shuffled_feed.feed(&shuffled);
    assert_eq!(ordered.buckets(), shuffled_feed.buckets());
    assert!((ordered.vpin() - shuffled_feed.vpin()).abs() < 1e-12);
}

#[test]
fn stage3_toxicflow_9_vpin_matches_reference() {
    let buckets = volume_buckets(&fixture_trades(), 50);
    assert!(!buckets.is_empty());
    for window in [1usize, 7, 20, 50, 200] {
        let got = vpin(&buckets, window);
        let want = ref_vpin(&buckets, window);
        assert_eq!(got.len(), want.len());
        for ((_, g), (_, w)) in got.iter().zip(want.iter()) {
            assert!(
                (g - w).abs() <= 1e-12,
                "VPIN differs by {} at window {window}",
                (g - w).abs()
            );
        }
    }
}

#[test]
fn stage3_toxicflow_9_kyle_matches_reference_on_long_series() {
    // 20,000 bars with segment restarts: the rolling sums must agree
    // with the direct per-window OLS to 1e-9 on lambda and R^2, with
    // the same None pattern throughout.
    let bars = fixture_bars();
    let got = kyle_lambda(&bars, 60);
    let want = ref_kyle_lambda(&bars, 60);
    let (dl, dr) = max_lambda_diff(&got, &want);
    assert!(dl <= 1e-9, "max lambda diff {dl}");
    assert!(dr <= 1e-9, "max R^2 diff {dr}");
    assert!(got.iter().filter(|x| x.is_some()).count() > 19_000);
}

#[test]
fn stage3_toxicflow_9_kyle_known_answers_and_segment_restart() {
    // Pre-gap slope 2, a flagged boundary bar, post-gap slope 5.
    let mut bars: Vec<FlowBar> = Vec::new();
    for i in 0..15 {
        let x = i as f64 + 1.0;
        bars.push(FlowBar {
            time_ms: i as i64 * 10_000,
            signed_vol: x,
            dmid: 2.0 * x,
            gap_before: false,
        });
    }
    bars.push(FlowBar {
        time_ms: 150_000,
        signed_vol: 1.0,
        dmid: 999.0,
        gap_before: true,
    });
    for i in 0..15 {
        let x = i as f64 + 1.0;
        bars.push(FlowBar {
            time_ms: 160_000 + i as i64 * 10_000,
            signed_vol: x,
            dmid: 5.0 * x,
            gap_before: false,
        });
    }
    let lam = kyle_lambda(&bars, 60);
    let (l_pre, _) = lam[14].unwrap();
    assert!((l_pre - 2.0).abs() < 1e-9, "pre-gap lambda {l_pre}");
    assert!(lam[15].is_none(), "boundary bar opens a new segment");
    let (l_post, _) = lam[25].unwrap();
    assert!((l_post - 5.0).abs() < 1e-9, "post-gap lambda {l_post}");
}

#[test]
fn stage3_toxicflow_9_kyle_window_zero_and_short_series() {
    let bars = fixture_bars();
    assert!(kyle_lambda(&bars, 0).iter().all(|x| x.is_none()));
    assert!(kyle_lambda(&bars[..9], 60).iter().all(|x| x.is_none()));
    assert!(kyle_lambda(&[], 60).is_empty());
}

#[test]
fn stage3_toxicflow_9_robust_lambda_matches_plain_lambda() {
    // The robust variant now shares the rolling implementation, so
    // its raw fits must equal the plain lambda series to 1e-9.
    let bars = fixture_bars();
    let plain = kyle_lambda(&bars, 60);
    let robust = kyle_lambda_robust(&bars, 60);
    assert_eq!(plain.len(), robust.len());
    let (mut dl, mut dr) = (0.0f64, 0.0f64);
    for (p, r) in plain.iter().zip(robust.iter()) {
        match (p, r.lambda, r.r2) {
            (None, None, None) => {}
            (Some((l1, r1)), Some(l2), Some(r2)) => {
                dl = dl.max((l1 - l2).abs());
                dr = dr.max((r1 - r2).abs());
            }
            _ => panic!("None pattern differs: {p:?} vs {:?}", (r.lambda, r.r2)),
        }
    }
    assert!(dl <= 1e-9, "max lambda diff {dl}");
    assert!(dr <= 1e-9, "max R^2 diff {dr}");
}

fn fixture_quote_rows(n: usize) -> Vec<Quote> {
    let mut rng = Rng(0xF00DCAFE12345678);
    (0..n)
        .map(|i| {
            let mid = 100.0 + (rng.next() - 0.5) * 0.4;
            Quote {
                segment: 0,
                time_ms: i as i64 * 100,
                bid_px: mid - 0.05,
                bid_sz: 1.0 + 9.0 * rng.next(),
                ask_px: mid + 0.05,
                ask_sz: 1.0 + 9.0 * rng.next(),
            }
        })
        .collect()
}

#[test]
fn stage3_toxicflow_9_chunked_writes_round_trip_exactly() {
    let dir = tmpdir("chunked");
    let trades = fixture_trades();
    let quotes = fixture_quote_rows(3000);
    for chunk_rows in [1usize, 7, 8192, 100_000] {
        let tp = dir.join(format!("trades_{chunk_rows}.parquet"));
        let qp = dir.join(format!("quotes_{chunk_rows}.parquet"));
        write_trades_chunked(tp.to_str().unwrap(), &trades, chunk_rows).unwrap();
        write_quotes_chunked(qp.to_str().unwrap(), &quotes, chunk_rows).unwrap();
        // No temp file is left behind after the publish step.
        assert!(!dir
            .join(format!("trades_{chunk_rows}.parquet.tmp"))
            .exists());
        assert!(!dir
            .join(format!("quotes_{chunk_rows}.parquet.tmp"))
            .exists());
        // Reading back gives exactly the input rows, in order.
        assert_eq!(read_trades(tp.to_str().unwrap()).unwrap(), trades);
        assert_eq!(read_quotes(qp.to_str().unwrap()).unwrap(), quotes);
    }
    // The default writers agree row-for-row with the chunked writers.
    let tp = dir.join("trades.parquet");
    let qp = dir.join("quotes.parquet");
    write_trades(tp.to_str().unwrap(), &trades).unwrap();
    write_quotes(qp.to_str().unwrap(), &quotes).unwrap();
    assert_eq!(read_trades(tp.to_str().unwrap()).unwrap(), trades);
    assert_eq!(read_quotes(qp.to_str().unwrap()).unwrap(), quotes);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stage3_toxicflow_9_chunked_writes_empty_session() {
    let dir = tmpdir("empty");
    let tp = dir.join("trades.parquet");
    let qp = dir.join("quotes.parquet");
    write_trades_chunked(tp.to_str().unwrap(), &[], 7).unwrap();
    write_quotes_chunked(qp.to_str().unwrap(), &[], 7).unwrap();
    assert!(read_trades(tp.to_str().unwrap()).unwrap().is_empty());
    assert!(read_quotes(qp.to_str().unwrap()).unwrap().is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn stage3_toxicflow_9_chunked_write_failure_writes_nothing() {
    // The parent directory does not exist: the write fails and no
    // partial file appears at the target path.
    let dir = tmpdir("fail");
    let missing = dir.join("no-such-dir").join("trades.parquet");
    assert!(write_trades_chunked(missing.to_str().unwrap(), &fixture_trades(), 7).is_err());
    assert!(!missing.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn depth_event(u: i64) -> serde_json::Value {
    serde_json::json!({
        "e": "depthUpdate",
        "E": u,
        "U": u,
        "u": u,
        "b": [],
        "a": [],
    })
}

#[test]
fn stage3_toxicflow_9_buffer_overflow_forces_explicit_resync() {
    // Feed 5000 events while unsynced: the buffer is bounded at
    // MAX_BUFFERED_EVENTS and the overflow is recorded, not silent.
    let mut sync = BookSync::new();
    for u in 1..=5000 {
        let ev = DepthEvent::from_json(&depth_event(u)).expect("test event is valid");
        sync.on_depth(ev);
    }
    assert_eq!(sync.buffered_len(), MAX_BUFFERED_EVENTS);
    let (gaps, last_gap) = sync.gap_diagnostics();
    assert!(gaps >= 1, "overflow must be recorded");
    assert!(
        last_gap.unwrap_or("").contains("overflow"),
        "diagnostic must name the overflow, got {last_gap:?}"
    );
    // The retained buffer starts at event 905 (5000 - 4096 + 1). A
    // snapshot that cannot continue it must force a refetch: nothing
    // commits and the buffer is kept for the next attempt.
    let snap = |id: i64| {
        SnapshotData::from_pairs(
            id,
            &[("100.0".to_string(), "5.0".to_string())],
            &[("100.1".to_string(), "4.0".to_string())],
        )
        .expect("test snapshot is valid")
    };
    let mut quotes = Vec::new();
    assert_eq!(
        sync.merge_snapshot(&snap(500), &mut quotes),
        MergeOutcome::Refetch
    );
    assert!(!sync.is_synced());
    assert_eq!(sync.buffered_len(), MAX_BUFFERED_EVENTS);
    assert!(quotes.is_empty());
    // A snapshot covering the retained head merges cleanly and the
    // buffer drains.
    assert!(matches!(
        sync.merge_snapshot(&snap(904), &mut quotes),
        MergeOutcome::Synced { .. }
    ));
    assert!(sync.is_synced());
    assert_eq!(sync.buffered_len(), 0);
    assert_eq!(sync.book().last_id, 5000);
}

#[test]
fn stage3_toxicflow_9_end_to_end_replay_agreement() {
    // A synthetic session written with the chunked writers, read
    // back, and scored: the optimized metrics agree with the direct
    // references on the same replay.
    let dir = tmpdir("e2e");
    let trades = fixture_trades();
    let quotes = fixture_quote_rows(3000);
    write_trades(dir.join("trades.parquet").to_str().unwrap(), &trades).unwrap();
    write_quotes(dir.join("quotes.parquet").to_str().unwrap(), &quotes).unwrap();
    let rt = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap();
    let rq = read_quotes(dir.join("quotes.parquet").to_str().unwrap()).unwrap();
    assert_eq!(rt, trades);
    assert_eq!(rq, quotes);

    let total: f64 = rt.iter().map(|t| t.qty).sum();
    let buckets = volume_buckets(&rt, 50);
    assert_eq!(buckets, ref_volume_buckets_sized(&rt, total / 50.0));
    let vp = vpin(&buckets, 50);
    let want_vp = ref_vpin(&buckets, 50);
    for ((_, g), (_, w)) in vp.iter().zip(want_vp.iter()) {
        assert!((g - w).abs() <= 1e-12);
    }
    let bars = toxicflow::robustness::flow_bars(&rt, &rq, 10_000);
    let (dl, dr) = max_lambda_diff(&kyle_lambda(&bars, 60), &ref_kyle_lambda(&bars, 60));
    assert!(dl <= 1e-9, "max lambda diff {dl}");
    assert!(dr <= 1e-9, "max R^2 diff {dr}");
    std::fs::remove_dir_all(&dir).unwrap();
}
