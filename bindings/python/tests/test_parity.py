import numpy as np
import pytest
import toxicflow as tf


def make_fixture(n: int = 400):
    rng = np.random.default_rng(42)
    q_t = np.arange(n, dtype=np.int64) * 100
    mid = 100.0 + np.cumsum((rng.random(n) - 0.5) * 0.04)
    segment = np.where(np.arange(n) < n // 2, 0, 1).astype(np.uint32)
    jump = np.where(np.arange(n) == n // 2, 0.50, 0.0)
    bid_px = mid + jump - 0.01
    ask_px = mid + jump + 0.01
    bid_sz = 1.0 + rng.random(n) * 4.0
    ask_sz = 1.0 + rng.random(n) * 4.0

    t_t = q_t + 50
    t_px = mid.copy()
    t_qty = 0.1 + rng.random(n)
    t_ibm = rng.random(n) < 0.5
    return (t_t, t_px, t_qty, t_ibm), (q_t, bid_px, bid_sz, ask_px, ask_sz, segment)


def test_verify_parity_within_1e_12():
    trades, quotes = make_fixture(600)
    cfg = tf.StreamingConfig(bar_ms=1000, bucket_vol=2.0, vpin_window=20, lambda_window=30)
    report = tf.verify_parity(*trades, *quotes, cfg)
    assert report.ok(), report.first_mismatch
    assert report.bars > 0
    assert report.buckets > 0
    assert report.max_ofi_diff <= 1e-12
    assert report.max_touch_diff <= 1e-12
    assert report.max_flow_diff <= 1e-12
    assert report.max_lambda_diff <= 1e-12
    assert report.max_bucket_diff <= 1e-12
    assert report.max_vpin_diff <= 1e-12


def test_streaming_engine_matches_sweep_ofi_and_purity():
    trades, quotes = make_fixture(200)
    cfg = tf.StreamingConfig(bar_ms=1000, bucket_vol=1.5, vpin_window=10, lambda_window=20)
    engine = tf.StreamingEngine(cfg)

    digest_before = engine.state_digest()
    buckets, buy, sell, filled, end_ms = engine.simulate_bucket_split(1000, 100.0, 3.25, False)
    assert len(buckets) == 2
    assert abs(filled - 0.25) <= 1e-12
    assert abs(buy - 0.25) <= 1e-12
    assert abs(sell - 0.0) <= 1e-12
    assert end_ms == 1000
    assert engine.state_digest() == digest_before

    bars = engine.push_quotes_numpy(*quotes)
    fin = engine.finish()
    all_bars = bars + [o for o in fin if isinstance(o, tf.FinalizedBar)]

    cache = tf.SweepIntermediates.from_arrays(*trades, *quotes)
    ofi_ts, ofi_vals, _, _, _ = cache.ofi_bars(1000)
    assert len(all_bars) == len(ofi_ts)
    for b, t, v in zip(all_bars, ofi_ts, ofi_vals):
        assert b.time_ms == int(t)
        assert abs(b.ofi - float(v)) <= 1e-12


def test_sweep_intermediates_caching_and_segment_reset():
    trades, quotes = make_fixture(2000)
    cache = tf.SweepIntermediates.from_arrays(*trades, *quotes)
    assert cache.trade_count() == 2000
    assert cache.quote_count() == 2000
    assert cache.segment_count() == 2

    ofi = cache.ofi_events()
    assert ofi.dtype == np.float64
    assert len(ofi) == 2000
    # First quote of resync segment resets OFI to zero.
    assert abs(ofi[1000]) <= 1e-12

    rows = cache.run_sweep([10, 20], [5, 10], [1000, 5000], [10, 20])
    assert len(rows) == 8
    assert cache.cached_counts() == (2, 0, 2)
    assert all(r["observations"] > 0 for r in rows)


def test_ofi_event_scalar():
    val = tf.ofi_event(100.0, 2.0, 100.1, 3.0, 100.0, 3.5, 100.1, 2.0)
    assert abs(val - 2.5) <= 1e-12


def test_error_handling_and_state_preservation():
    with pytest.raises(ValueError):
        tf.StreamingConfig(bar_ms=0, bucket_vol=1.0, vpin_window=10, lambda_window=10)

    cfg = tf.StreamingConfig(bar_ms=1000, bucket_vol=1.0, vpin_window=10, lambda_window=10)
    engine = tf.StreamingEngine(cfg)
    engine.push_quote(1000, 100.0, 1.0, 100.1, 1.0, 0)
    digest = engine.state_digest()

    with pytest.raises(ValueError):
        engine.push_quote(900, 100.0, 1.0, 100.1, 1.0, 0)
    assert engine.state_digest() == digest

    with pytest.raises(ValueError):
        engine.push_quote(1100, 101.0, 1.0, 100.0, 1.0, 0)
    assert engine.state_digest() == digest

    engine.finish()
    with pytest.raises(RuntimeError):
        engine.push_quote(1200, 100.0, 1.0, 100.1, 1.0, 0)

    with pytest.raises(ValueError):
        tf.SweepIntermediates.from_arrays(
            np.array([1, 2], dtype=np.int64),
            np.array([100.0], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([False, True], dtype=bool),
            np.array([1], dtype=np.int64),
            np.array([100.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            np.array([100.1], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            np.array([0], dtype=np.uint32),
        )
