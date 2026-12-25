//! Stage 3 toxicflow H4: `ofi_bars` and `build_dataset` require a valid
//! bar size, a nonzero prediction horizon, monotonic inputs, and never
//! cast an out-of-range negative trade index to `usize`.
//!
//! Invalid configuration or input returns a typed error instead of an
//! empty frame. Valid frames reproduce the archived reference values
//! below (captured from main at 15277ed77505a42f638ea00e4081c08bcf0c1dec
//! before the validation landed) within 1e-10, and prefix frames are
//! unchanged by appended input.

use toxicflow::metrics::{ofi_bars, ofi_events, BarError, Quote, Trade};
use toxicflow::predict::{build_dataset, DatasetError};

/// Deterministic 600 s session: one quote a second, mid drifting up
/// 0.01 a quote, spread alternating 0.2 / 0.1, one 0.1 trade a second
/// with alternating sides. Sixty 10 s bars, 54 dataset rows.
fn h4_quotes_trades() -> (Vec<Quote>, Vec<Trade>) {
    let mut quotes = Vec::new();
    let mut trades = Vec::new();
    for i in 0..600 {
        let t = i as i64 * 1000;
        let mid = 100.0 + 0.01 * i as f64;
        let spread = if i % 3 == 0 { 0.2 } else { 0.1 };
        let bq = 5.0 + ((i * 7) % 5) as f64;
        let aq = 4.0 + ((i * 11) % 4) as f64;
        quotes.push(Quote {
            segment: 0,
            time_ms: t,
            bid_px: mid - spread / 2.0,
            bid_sz: bq,
            ask_px: mid + spread / 2.0,
            ask_sz: aq,
        });
        trades.push(Trade {
            time_ms: t + 100,
            price: mid,
            qty: 0.1,
            is_buyer_maker: i % 2 == 0,
        });
    }
    (quotes, trades)
}

fn h4_quote(t: i64) -> Quote {
    Quote {
        segment: 0,
        time_ms: t,
        bid_px: 99.95,
        bid_sz: 6.0,
        ask_px: 100.05,
        ask_sz: 4.0,
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-10
}

#[test]
fn stage3_toxicflow_4_ofi_bars_rejects_zero_and_negative_bar_ms() {
    let qs = vec![h4_quote(0), h4_quote(10_000)];
    let e = ofi_events(&qs);
    assert_eq!(
        ofi_bars(&qs, &e, 0),
        Err(BarError::InvalidBarSize { bar_ms: 0 })
    );
    assert_eq!(
        ofi_bars(&qs, &e, -10_000),
        Err(BarError::InvalidBarSize { bar_ms: -10_000 })
    );
}

#[test]
fn stage3_toxicflow_4_ofi_bars_rejects_empty_input() {
    assert_eq!(ofi_bars(&[], &[], 10_000), Err(BarError::EmptyInput));
}

#[test]
fn stage3_toxicflow_4_ofi_bars_rejects_non_monotonic_quotes() {
    // A later quote earlier than the grid start used to make the bar
    // offset negative and cast it silently to `usize`, which wrapped
    // to a huge index and tried to allocate that many bars.
    let qs = vec![h4_quote(20_000), h4_quote(5_000)];
    let e = ofi_events(&qs);
    assert_eq!(
        ofi_bars(&qs, &e, 10_000),
        Err(BarError::NonMonotonic {
            index: 1,
            previous: 20_000,
            current: 5_000,
        })
    );
}

#[test]
fn stage3_toxicflow_4_ofi_bars_rejects_mismatched_events() {
    let qs = vec![h4_quote(0), h4_quote(10_000)];
    let e = vec![0.0];
    assert_eq!(
        ofi_bars(&qs, &e, 10_000),
        Err(BarError::MismatchedEvents {
            quotes: 2,
            events: 1,
        })
    );
}

#[test]
fn stage3_toxicflow_4_ofi_bars_valid_prefix_matches_reference() {
    let (quotes, _) = h4_quotes_trades();
    let events = ofi_events(&quotes);
    let bars = ofi_bars(&quotes, &events, 10_000).expect("valid fixture");
    assert_eq!(bars.len(), 60);
    let expected: [(i64, f64, f64, f64, f64); 3] = [
        (0, 41.0, 100.09, 0.2, 0.06666666666666667),
        (10_000, 39.0, 100.19, 0.1, 0.23076923076923078),
        (20_000, 48.0, 100.29, 0.1, 0.06666666666666667),
    ];
    for (got, want) in bars.iter().take(3).zip(expected.iter()) {
        assert_eq!(got.0, want.0);
        assert!(close(got.1, want.1), "ofi {} vs {}", got.1, want.1);
        assert!(close(got.2, want.2), "mid {} vs {}", got.2, want.2);
        assert!(close(got.3, want.3), "spread {} vs {}", got.3, want.3);
        assert!(close(got.4, want.4), "imbalance {} vs {}", got.4, want.4);
    }
    // Prefix invariance, exact: appending later quotes leaves the
    // already-emitted bars untouched.
    let prefix = ofi_bars(&quotes[..300], &events[..300], 10_000).expect("valid prefix");
    assert_eq!(prefix.len(), 30);
    assert_eq!(prefix, bars[..30].to_vec());
}

#[test]
fn stage3_toxicflow_4_build_dataset_rejects_zero_horizon() {
    let (quotes, trades) = h4_quotes_trades();
    assert_eq!(
        build_dataset(&quotes, &trades, 10_000, 0).unwrap_err(),
        DatasetError::InvalidHorizon { horizon: 0 }
    );
}

#[test]
fn stage3_toxicflow_4_build_dataset_rejects_empty_input_and_bad_bar() {
    let (quotes, trades) = h4_quotes_trades();
    assert_eq!(
        build_dataset(&[], &[], 10_000, 2).unwrap_err(),
        DatasetError::Bars(BarError::EmptyInput)
    );
    assert_eq!(
        build_dataset(&quotes, &trades, 0, 2).unwrap_err(),
        DatasetError::Bars(BarError::InvalidBarSize { bar_ms: 0 })
    );
}

#[test]
fn stage3_toxicflow_4_build_dataset_rejects_trade_before_first_bar() {
    // A trade earlier than the first bar start used to cast its
    // negative bar index silently to `usize` and vanish from the
    // frame with no trace.
    let mut quotes = Vec::new();
    for i in 0..500 {
        quotes.push(h4_quote(100_000 + i * 1000));
    }
    let trades = vec![Trade {
        time_ms: 90_000,
        price: 100.0,
        qty: 0.1,
        is_buyer_maker: false,
    }];
    assert_eq!(
        build_dataset(&quotes, &trades, 10_000, 2).unwrap_err(),
        DatasetError::TradeBeforeStart {
            index: 0,
            time_ms: 90_000,
            bar_start: 100_000,
        }
    );
}

#[test]
fn stage3_toxicflow_4_build_dataset_rejects_underflowing_trade_timestamp() {
    // time_ms - t0 underflows i64 here; checked arithmetic must
    // report it instead of wrapping.
    let mut quotes = Vec::new();
    for i in 0..500 {
        quotes.push(h4_quote(1_000_000 + i * 1000));
    }
    let trades = vec![Trade {
        time_ms: i64::MIN,
        price: 100.0,
        qty: 0.1,
        is_buyer_maker: false,
    }];
    assert_eq!(
        build_dataset(&quotes, &trades, 10_000, 2).unwrap_err(),
        DatasetError::TimestampOverflow { time_ms: i64::MIN }
    );
}

#[test]
fn stage3_toxicflow_4_build_dataset_rejects_non_monotonic_trades() {
    let (quotes, _) = h4_quotes_trades();
    let trades = vec![
        Trade {
            time_ms: 100,
            price: 100.0,
            qty: 0.1,
            is_buyer_maker: false,
        },
        Trade {
            time_ms: 50,
            price: 100.0,
            qty: 0.1,
            is_buyer_maker: false,
        },
    ];
    assert_eq!(
        build_dataset(&quotes, &trades, 10_000, 2).unwrap_err(),
        DatasetError::NonMonotonicTrades {
            index: 1,
            previous: 100,
            current: 50,
        }
    );
}

#[test]
fn stage3_toxicflow_4_build_dataset_thin_data_is_ok_empty_not_error() {
    // Thin data is not invalid input: fewer than 40 bars still
    // yields an empty frame with Ok, as before.
    let quotes = vec![h4_quote(0), h4_quote(10_000)];
    let ds = build_dataset(&quotes, &[], 10_000, 2).expect("thin data is valid");
    assert!(ds.is_empty());
}

#[test]
fn stage3_toxicflow_4_build_dataset_valid_prefix_matches_reference() {
    let (quotes, trades) = h4_quotes_trades();
    let ds = build_dataset(&quotes, &trades, 10_000, 2).expect("valid fixture");
    assert_eq!(ds.len(), 54);
    // Archived reference values (pre-change run at 15277ed), 1e-10.
    let expected: [(i64, f64, f64, f64, f64, f64, u8); 3] = [
        (
            40_000,
            35.0,
            -1.1942195516537522,
            0.06666666666666667,
            -0.8164965809110596,
            0.0,
            1,
        ),
        (
            50_000,
            52.0,
            1.6588485934905437,
            0.23076923076923078,
            -0.7071067811775476,
            0.0,
            1,
        ),
        (
            60_000,
            38.0,
            -0.6289432567831733,
            0.06666666666666667,
            1.1547005383559181,
            0.0,
            1,
        ),
    ];
    for (got, want) in ds.iter().take(3).zip(expected.iter()) {
        assert_eq!(got.time_ms, want.0);
        assert!(close(got.ofi, want.1), "ofi {} vs {}", got.ofi, want.1);
        assert!(
            close(got.ofi_z, want.2),
            "ofi_z {} vs {}",
            got.ofi_z,
            want.2
        );
        assert!(
            close(got.imbalance, want.3),
            "imbalance {} vs {}",
            got.imbalance,
            want.3
        );
        assert!(
            close(got.spread_z, want.4),
            "spread_z {} vs {}",
            got.spread_z,
            want.4
        );
        assert!(
            close(got.signed_vol, want.5),
            "signed_vol {} vs {}",
            got.signed_vol,
            want.5
        );
        assert_eq!(got.target, want.6);
    }
    // Prefix invariance, exact: the first 450 quotes (45 bars) give
    // the same first 39 rows as the full 600-quote frame. A shorter
    // prefix cannot be used here: fewer than 40 bars is thin data
    // and yields no rows at all.
    let ds_prefix = build_dataset(&quotes[..450], &trades[..450], 10_000, 2).expect("valid prefix");
    assert_eq!(ds_prefix.len(), 39);
    for (a, b) in ds_prefix.iter().zip(ds.iter()) {
        assert_eq!(a.time_ms, b.time_ms);
        assert_eq!(a.ofi, b.ofi);
        assert_eq!(a.ofi_z, b.ofi_z);
        assert_eq!(a.imbalance, b.imbalance);
        assert_eq!(a.spread_z, b.spread_z);
        assert_eq!(a.signed_vol, b.signed_vol);
        assert_eq!(a.target, b.target);
    }
}

// Stage 3 toxicflow TF4: exact decimal-to-tick conversion and book
// structures.
//
// Integer map keys used to originate from f64 parsing against a
// hard-coded 1e8 scale, so a price exact in decimal could land one
// tick off, and a value with a genuine ninth decimal place could
// pass the float-noise tolerance at high prices. The fix is a
// validated decimal-to-tick conversion that parses the price string
// exactly (integer arithmetic only, no f64), using per-symbol
// instrument metadata (tick size, lot step, minimum quantity), plus
// a bounded price ladder book compared against the BTreeMap book
// over the same journal trace. The trade path no longer substitutes
// 0.0 for an unparsable price or quantity.
//
// The legacy f64 book entry points are kept for float-built prices
// and journal compatibility; exactness for wire data requires the
// decimal entry points below.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use toxicflow::booksync::parse_level_pair_ticks;
use toxicflow::orderbook::{decimal_to_ticks, OrderBook, PriceLadder, TickError, TickFilter};
use toxicflow::replay::replay;
use toxicflow::storage::JournalRecord;

/// Counting allocator for the benchmark: counts heap allocations
/// (calls and bytes) inside the measured apply loops only. The
/// counters are reset immediately before each loop and read
/// immediately after, so the counts cover the book apply path plus
/// the small per-event vectors the driver builds.
struct CountingAllocator;

static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn reset_alloc_counters() {
    ALLOC_CALLS.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
}

fn alloc_counters() -> (u64, u64) {
    (
        ALLOC_CALLS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

#[test]
fn stage3_toxicflow_4_decimal_known_answers_exact() {
    // The two known-answer cases from issue #92.
    assert_eq!(
        decimal_to_ticks("87654321.98765432"),
        Ok(8_765_432_198_765_432)
    );
    assert_eq!(
        decimal_to_ticks("10000000.000000001"),
        Err(TickError::UnrepresentablePrice)
    );
    // Further exact values, including the finest representable tick.
    assert_eq!(decimal_to_ticks("0.01"), Ok(1_000_000));
    assert_eq!(decimal_to_ticks("100.005"), Ok(10_000_500_000));
    assert_eq!(decimal_to_ticks("0.00000001"), Ok(1));
    assert_eq!(decimal_to_ticks("67890.12"), Ok(6_789_012_000_000));
    assert_eq!(decimal_to_ticks("1.00000001"), Ok(100_000_001));
    assert_eq!(decimal_to_ticks("5."), Ok(500_000_000));
    assert_eq!(decimal_to_ticks(".5"), Ok(50_000_000));
    assert_eq!(decimal_to_ticks("+100.25"), Ok(10_025_000_000));
    assert_eq!(decimal_to_ticks("100"), Ok(10_000_000_000));
}

#[test]
fn stage3_toxicflow_4_decimal_rejects_invalid_inputs() {
    for s in [
        "NaN",
        "nan",
        "inf",
        "-inf",
        "Infinity",
        "-5",
        "-0.01",
        "0",
        "0.0",
        "0.00000000",
        "",
        "abc",
        "1e5",
        "1E-8",
        "12.34.56",
        " 100.0",
        "100.0 ",
        "--1",
        ".",
        "+",
        "-",
        "99999999999999999.0",
        "10000000.000000001",
        "1.0000000001",
    ] {
        assert!(
            decimal_to_ticks(s).is_err(),
            "{s:?} must be rejected, got {:?}",
            decimal_to_ticks(s)
        );
    }
    // The overflow case names its reason; the rest are malformed,
    // non-finite, non-positive, or unrepresentable.
    assert_eq!(
        decimal_to_ticks("99999999999999999.0"),
        Err(TickError::PriceOverflow)
    );
    assert_eq!(decimal_to_ticks("NaN"), Err(TickError::NonFinitePrice));
    assert_eq!(decimal_to_ticks("inf"), Err(TickError::NonFinitePrice));
    assert_eq!(decimal_to_ticks("-5"), Err(TickError::NonPositivePrice));
    assert_eq!(decimal_to_ticks("0"), Err(TickError::NonPositivePrice));
    assert_eq!(decimal_to_ticks("abc"), Err(TickError::MalformedPrice));
    assert_eq!(decimal_to_ticks("1e5"), Err(TickError::MalformedPrice));
}

#[test]
fn stage3_toxicflow_4_f64_route_loses_one_tick_on_known_answer() {
    // Pins the defect the decimal conversion fixes: the same decimal
    // string routed through f64 lands one tick low, while the exact
    // decimal conversion lands on the true tick.
    let s = "87654321.98765432";
    let f64_ticks = (s.parse::<f64>().unwrap() * 1e8).round() as i64;
    assert_eq!(f64_ticks, 8_765_432_198_765_431);
    assert_eq!(decimal_to_ticks(s), Ok(8_765_432_198_765_432));
    // And the f64 float-noise tolerance accepts a genuine ninth
    // decimal place at this magnitude, while exact conversion
    // rejects it.
    let s2 = "10000000.000000001";
    let scaled = s2.parse::<f64>().unwrap() * 1e8;
    assert!(
        (scaled - scaled.round()).abs() <= (scaled.abs() * 1.8e-15).max(1e-6),
        "f64 tolerance must accept the ninth decimal place (the defect)"
    );
    assert_eq!(decimal_to_ticks(s2), Err(TickError::UnrepresentablePrice));
}

#[test]
fn stage3_toxicflow_4_filter_decimal_rejects_off_tick() {
    let btc = TickFilter::btc_usdt();
    assert_eq!(btc.to_ticks_decimal("100.00"), Ok(10_000_000_000));
    assert_eq!(btc.to_ticks_decimal("67890.12"), Ok(6_789_012_000_000));
    assert_eq!(
        btc.to_ticks_decimal("100.005"),
        Err(TickError::OffTick {
            price: 100.005,
            tick_size: 0.01,
        })
    );
    assert_eq!(
        btc.to_ticks_decimal("10000000.000000001"),
        Err(TickError::UnrepresentablePrice)
    );
    // The finest filter accepts every representable price.
    assert_eq!(
        TickFilter::finest().to_ticks_decimal("100.005"),
        Ok(10_000_500_000)
    );
    // Quantity strings are validated exactly too: NaN, negative,
    // off-lot-step, below-minimum, and ninth-decimal quantities fail.
    assert!(btc.check_qty_decimal("0.001").is_ok());
    assert!(btc.check_qty_decimal("0").is_ok());
    assert_eq!(btc.check_qty_decimal("NaN"), Err(TickError::NonFiniteQty));
    assert_eq!(btc.check_qty_decimal("-0.5"), Err(TickError::NegativeQty));
    assert_eq!(
        btc.check_qty_decimal("0.0005"),
        Err(TickError::OffLotStep {
            qty: 0.0005,
            step_size: 0.001,
        })
    );
    assert_eq!(
        btc.check_qty_decimal("0.000000001"),
        Err(TickError::UnrepresentableQty)
    );
    assert_eq!(btc.check_qty_decimal("abc"), Err(TickError::MalformedQty));
}

#[test]
fn stage3_toxicflow_4_level_pair_ticks_exact() {
    let btc = TickFilter::btc_usdt();
    // Exact tick for the known-answer price, with a valid quantity.
    // The price has sub-cent precision, so it is off-tick under the
    // 0.01 BTC filter and needs the finest filter here.
    assert_eq!(
        parse_level_pair_ticks("87654321.98765432", "1.5", Some(&TickFilter::finest())),
        Ok((8_765_432_198_765_432, 1.5))
    );
    assert_eq!(
        parse_level_pair_ticks("87654321.98765432", "1.5", None),
        Ok((8_765_432_198_765_432, 1.5))
    );
    // Under the BTC filter the same price is off-tick (it is not a
    // multiple of 0.01), while an on-tick price converts.
    assert!(parse_level_pair_ticks("87654321.98765432", "1.5", Some(&btc)).is_err());
    assert_eq!(
        parse_level_pair_ticks("87654321.98", "1.5", Some(&btc)),
        Ok((8_765_432_198_000_000, 1.5))
    );
    // Unfiltered: representability at 1e-8 only, no tick rule.
    assert_eq!(
        parse_level_pair_ticks("100.005", "2.0", None),
        Ok((10_000_500_000, 2.0))
    );
    // Off-tick under the BTC filter.
    assert!(parse_level_pair_ticks("100.005", "1.0", Some(&btc)).is_err());
    // Bad quantities never become zero: NaN, negative, unparsable.
    assert!(parse_level_pair_ticks("100.0", "NaN", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("100.0", "-1.0", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("100.0", "abc", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("100.0", "0.000000001", Some(&btc)).is_err());
    // Bad prices: unparsable, non-finite, non-positive, ninth decimal.
    assert!(parse_level_pair_ticks("abc", "1.0", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("NaN", "1.0", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("-100.0", "1.0", Some(&btc)).is_err());
    assert!(parse_level_pair_ticks("10000000.000000001", "1.0", Some(&btc)).is_err());
}

/// One deterministic journal trace, expressed as decimal strings so
/// both books are driven from exact ticks: a snapshot plus depth
/// updates, all prices on the 0.01 BTC tick and inside the ladder
/// band. Seed 20270121, xorshift64star.
struct TraceEvent {
    u_first: i64,
    u_last: i64,
    bids: Vec<(String, f64)>,
    asks: Vec<(String, f64)>,
}

struct Trace {
    snapshot_bids: Vec<(String, f64)>,
    snapshot_asks: Vec<(String, f64)>,
    snapshot_id: i64,
    events: Vec<TraceEvent>,
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Format a tick count (1e-8 units) that is a multiple of the 0.01
/// tick as an exact decimal string with two places.
fn ticks_to_decimal_string(ticks: i64) -> String {
    assert_eq!(ticks % 1_000_000, 0, "trace prices stay on the 0.01 tick");
    format!("{}.{:02}", ticks / 100_000_000, (ticks / 1_000_000) % 100)
}

fn build_trace() -> Trace {
    let mut state: u64 = 20_270_121;
    let center: i64 = 6_789_012_000_000; // 67890.12 in 1e-8 ticks
    let tick: i64 = 1_000_000; // 0.01 in 1e-8 ticks
    let mut snapshot_bids = Vec::new();
    let mut snapshot_asks = Vec::new();
    for i in 1..=50 {
        let bid_ticks = center - (i as i64) * tick;
        let ask_ticks = center + (i as i64) * tick;
        let qty = 0.001 * ((xorshift(&mut state) % 5000) as f64 + 1.0);
        snapshot_bids.push((ticks_to_decimal_string(bid_ticks), qty));
        let qty = 0.001 * ((xorshift(&mut state) % 5000) as f64 + 1.0);
        snapshot_asks.push((ticks_to_decimal_string(ask_ticks), qty));
    }
    let mut events = Vec::new();
    let mut mid_ticks = center;
    for i in 0..50_000 {
        // Random walk the mid by -2..=2 ticks, clamped to +/-$50.
        let step = (xorshift(&mut state) % 5) as i64 - 2;
        mid_ticks += step * tick;
        let lo = center - 5_000 * tick;
        let hi = center + 5_000 * tick;
        mid_ticks = mid_ticks.clamp(lo, hi);
        let n_levels = 1 + (xorshift(&mut state) % 4) as usize;
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for _ in 0..n_levels {
            let side_bid = xorshift(&mut state).is_multiple_of(2);
            let offset = (xorshift(&mut state) % 40) as i64 + 1;
            let remove = xorshift(&mut state).is_multiple_of(8);
            let qty = if remove {
                0.0
            } else {
                0.001 * ((xorshift(&mut state) % 5000) as f64 + 1.0)
            };
            if side_bid {
                let p = mid_ticks - offset * tick;
                bids.push((ticks_to_decimal_string(p), qty));
            } else {
                let p = mid_ticks + offset * tick;
                asks.push((ticks_to_decimal_string(p), qty));
            }
        }
        events.push(TraceEvent {
            u_first: 101 + i,
            u_last: 101 + i,
            bids,
            asks,
        });
    }
    Trace {
        snapshot_bids,
        snapshot_asks,
        snapshot_id: 100,
        events,
    }
}

/// One touch: best bid and best ask as exact (ticks, qty) pairs.
type Touch = (Option<(i64, f64)>, Option<(i64, f64)>);

/// One book level as exact (ticks, qty).
type TickLevel = (i64, f64);

/// One pre-converted depth event: (first id, last id, bid levels, ask levels).
type TickEvent = (i64, i64, Vec<TickLevel>, Vec<TickLevel>);

/// What driving one book over the trace returns: the touch after
/// each event plus the final bid and ask levels.
type BookDrive = (Vec<Touch>, Vec<TickLevel>, Vec<TickLevel>);

/// FNV-1a digest over the touch sequence: bid ticks, bid qty bits,
/// ask ticks, ask qty bits after each applied event. Identical
/// digests mean identical touch sequences.
fn touch_digest(touches: &[Touch]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (bid, ask) in touches {
        for side in [bid, ask] {
            match side {
                Some((ticks, qty)) => {
                    for b in ticks.to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100_0000_01b3);
                    }
                    for b in qty.to_bits().to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100_0000_01b3);
                    }
                }
                None => {
                    h ^= 0xff;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    h
}

/// Drive one book over the trace through the exact tick entry
/// points, returning the touch after each event plus final levels.
fn drive_btree(trace: &Trace, filter: TickFilter) -> BookDrive {
    let mut book = OrderBook::new().with_tick_filter(filter);
    let to_ticks = |levels: &[(String, f64)]| -> Vec<(i64, f64)> {
        levels
            .iter()
            .map(|(p, q)| (filter.to_ticks_decimal(p).unwrap(), *q))
            .collect()
    };
    book.from_snapshot_ticks(
        &to_ticks(&trace.snapshot_bids),
        &to_ticks(&trace.snapshot_asks),
        trace.snapshot_id,
    );
    let mut touches = Vec::with_capacity(trace.events.len());
    for ev in &trace.events {
        let r = book.apply_diff_ticks(
            ev.u_first,
            ev.u_last,
            &to_ticks(&ev.bids),
            &to_ticks(&ev.asks),
        );
        assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
        touches.push((book.best_bid_ticks(), book.best_ask_ticks()));
    }
    (touches, book.bid_levels_ticks(), book.ask_levels_ticks())
}

fn drive_ladder(trace: &Trace, filter: TickFilter) -> (BookDrive, u64) {
    let center: i64 = 6_789_012_000_000;
    let mut ladder = PriceLadder::new(filter, center, 20_000);
    let to_ticks = |levels: &[(String, f64)]| -> Vec<(i64, f64)> {
        levels
            .iter()
            .map(|(p, q)| (filter.to_ticks_decimal(p).unwrap(), *q))
            .collect()
    };
    ladder.from_snapshot_ticks(
        &to_ticks(&trace.snapshot_bids),
        &to_ticks(&trace.snapshot_asks),
        trace.snapshot_id,
    );
    let mut touches = Vec::with_capacity(trace.events.len());
    for ev in &trace.events {
        let r = ladder.apply_diff_ticks(
            ev.u_first,
            ev.u_last,
            &to_ticks(&ev.bids),
            &to_ticks(&ev.asks),
        );
        assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
        touches.push((ladder.best_bid_ticks(), ladder.best_ask_ticks()));
    }
    (
        (
            touches,
            ladder.bid_levels_ticks(),
            ladder.ask_levels_ticks(),
        ),
        ladder.overflow_rejected(),
    )
}

#[test]
fn stage3_toxicflow_4_ladder_matches_btree_over_journal_trace() {
    let trace = build_trace();
    assert_eq!(trace.events.len(), 50_000);
    let filter = TickFilter::btc_usdt();
    let (btree_touches, btree_bids, btree_asks) = drive_btree(&trace, filter);
    let ((ladder_touches, ladder_bids, ladder_asks), overflow) = drive_ladder(&trace, filter);
    assert_eq!(overflow, 0, "trace must stay inside the ladder band");
    assert_eq!(
        touch_digest(&btree_touches),
        touch_digest(&ladder_touches),
        "touch sequences must agree over the whole trace"
    );
    assert_eq!(btree_touches, ladder_touches);
    assert_eq!(btree_bids, ladder_bids, "final bid levels must agree");
    assert_eq!(btree_asks, ladder_asks, "final ask levels must agree");
}

#[test]
fn stage3_toxicflow_4_book_tick_path_rejects_invalid_levels_never_stored() {
    let filter = TickFilter::btc_usdt();
    let mut book = OrderBook::new().with_tick_filter(filter);
    // A snapshot through the exact path: one good level, one
    // off-tick, one with a negative quantity. Only the good level
    // lands; the rejects are counted and visible.
    let good = filter.to_ticks_decimal("100.00").unwrap();
    let off_tick = decimal_to_ticks("100.005").unwrap();
    book.from_snapshot_ticks(&[(good, 5.0), (off_tick, 3.0), (good, -2.0)], &[], 1);
    assert_eq!(book.bid_levels_ticks(), vec![(good, 5.0)]);
    assert_eq!(book.invalid_rejected(), 2);
    assert!(matches!(
        book.last_rejection(),
        Some(TickError::NegativeQty)
    ));
    // A diff with a NaN quantity never stores the level.
    let r = book.apply_diff_ticks(2, 2, &[(good, f64::NAN)], &[]);
    assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
    assert_eq!(book.bid_levels_ticks(), vec![(good, 5.0)]);
    assert_eq!(book.invalid_rejected(), 3);
    // A ladder level outside its band is counted as overflow and
    // never stored.
    let mut ladder = PriceLadder::new(filter, 10_000_000_000, 20_000);
    ladder.from_snapshot_ticks(&[(good, 5.0)], &[], 1);
    let far = filter.to_ticks_decimal("99999.99").unwrap();
    let r = ladder.apply_diff_ticks(2, 2, &[(far, 1.0)], &[]);
    assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
    assert_eq!(ladder.overflow_rejected(), 1);
    assert_eq!(ladder.bid_levels_ticks(), vec![(good, 5.0)]);
}

#[test]
fn stage3_toxicflow_4_reducer_digest_unchanged() {
    // The A1 reference tape digest, pinned by H5, must be unchanged
    // by TF4: valid input behaves exactly as before.
    let tape = vec![
        JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        },
        JournalRecord::Snapshot {
            last_update_id: 100,
            bids: vec![(100.0, 5.0), (99.9, 3.0)],
            asks: vec![(100.1, 4.0), (100.2, 2.0)],
        },
        JournalRecord::Depth {
            time_ms: 1_700_000_000_000,
            u_first: 101,
            u_last: 101,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        },
        JournalRecord::Depth {
            time_ms: 1_700_000_000_100,
            u_first: 102,
            u_last: 102,
            bids: vec![(100.0, 6.0)],
            asks: vec![],
        },
        JournalRecord::SessionEnd { records: 4 },
    ];
    let out = replay(&tape);
    // Digest fold covers lineage by length plus rolling prefix hash
    // since the shared lineage log; the expanded-list fold value was
    // 17b16df5de9c6b92 for this same tape.
    assert_eq!(out.digest, "5a9a09ff2e5c9918");
}

fn percentile(sorted_ns: &[u64], p: f64) -> u64 {
    assert!(!sorted_ns.is_empty());
    let idx = ((p / 100.0) * (sorted_ns.len() as f64 - 1.0)).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)]
}

fn peak_rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse()
                .unwrap_or(0);
        }
    }
    0
}

fn cpu_model() -> String {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    for line in cpuinfo.lines() {
        if let Some(rest) = line.strip_prefix("model name") {
            return rest.trim_start_matches([':', ' ', '\t']).trim().to_string();
        }
    }
    "unknown".to_string()
}

fn rustc_version() -> String {
    std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown (rustc not on PATH in test)".to_string())
}

#[test]
fn stage3_toxicflow_4_benchmark_both_books_report() {
    let trace = build_trace();
    let filter = TickFilter::btc_usdt();
    let n_events = trace.events.len() as u64;
    let seed = 20_270_121u64;

    // Pre-convert the trace once so the timed loops measure the
    // books, not the decimal parsing.
    let to_ticks = |levels: &[(String, f64)]| -> Vec<(i64, f64)> {
        levels
            .iter()
            .map(|(p, q)| (filter.to_ticks_decimal(p).unwrap(), *q))
            .collect()
    };
    let snap_bids = to_ticks(&trace.snapshot_bids);
    let snap_asks = to_ticks(&trace.snapshot_asks);
    let events: Vec<TickEvent> = trace
        .events
        .iter()
        .map(|ev| {
            (
                ev.u_first,
                ev.u_last,
                to_ticks(&ev.bids),
                to_ticks(&ev.asks),
            )
        })
        .collect();

    let run_btree = || -> (Vec<u64>, u64, u64, u64, u64) {
        let mut book = OrderBook::new().with_tick_filter(filter);
        book.from_snapshot_ticks(&snap_bids, &snap_asks, trace.snapshot_id);
        let mut lat = Vec::with_capacity(events.len());
        reset_alloc_counters();
        let start = Instant::now();
        for (u_first, u_last, bids, asks) in &events {
            let t0 = Instant::now();
            let r = book.apply_diff_ticks(*u_first, *u_last, bids, asks);
            lat.push(t0.elapsed().as_nanos() as u64);
            assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
        }
        let total = start.elapsed();
        let (calls, bytes) = alloc_counters();
        (
            lat,
            total.as_nanos() as u64,
            book.len() as u64,
            calls,
            bytes,
        )
    };
    let run_ladder = || -> (Vec<u64>, u64, u64, u64, u64) {
        let center: i64 = 6_789_012_000_000;
        let mut ladder = PriceLadder::new(filter, center, 20_000);
        ladder.from_snapshot_ticks(&snap_bids, &snap_asks, trace.snapshot_id);
        let mut lat = Vec::with_capacity(events.len());
        reset_alloc_counters();
        let start = Instant::now();
        for (u_first, u_last, bids, asks) in &events {
            let t0 = Instant::now();
            let r = ladder.apply_diff_ticks(*u_first, *u_last, bids, asks);
            lat.push(t0.elapsed().as_nanos() as u64);
            assert_eq!(r, toxicflow::orderbook::SyncResult::Applied);
        }
        let total = start.elapsed();
        let (calls, bytes) = alloc_counters();
        (
            lat,
            total.as_nanos() as u64,
            ladder.len() as u64,
            calls,
            bytes,
        )
    };

    let rss_before = peak_rss_kb();
    let (btree_lat, btree_total_ns, btree_levels, btree_calls, btree_bytes) = run_btree();
    let rss_after_btree = peak_rss_kb();
    let (ladder_lat, ladder_total_ns, ladder_levels, ladder_calls, ladder_bytes) = run_ladder();
    let rss_after_ladder = peak_rss_kb();

    // Correctness first: the timed runs must agree on the book.
    assert_eq!(btree_levels, ladder_levels);
    let mut btree_sorted = btree_lat.clone();
    btree_sorted.sort_unstable();
    let mut ladder_sorted = ladder_lat.clone();
    ladder_sorted.sort_unstable();
    let report = |name: &str, lat: &[u64], total_ns: u64, calls: u64, bytes: u64| {
        let eps = n_events as f64 / (total_ns as f64 / 1e9);
        format!(
            "{name}: {eps:.0} events/s, per-event p50={}ns p99={}ns p99.9={}ns, \
             heap allocations during apply loop: {calls} calls / {bytes} bytes",
            percentile(lat, 50.0),
            percentile(lat, 99.0),
            percentile(lat, 99.9),
        )
    };
    println!("TF4 benchmark");
    println!("  machine: {}", cpu_model());
    println!("  compiler: {}", rustc_version());
    println!("  trace: {n_events} depth events, seed {seed}, snapshot 50+50 levels");
    println!(
        "  {}",
        report(
            "BTreeMap",
            &btree_sorted,
            btree_total_ns,
            btree_calls,
            btree_bytes
        )
    );
    println!(
        "  {}",
        report(
            "PriceLadder",
            &ladder_sorted,
            ladder_total_ns,
            ladder_calls,
            ladder_bytes
        )
    );
    println!(
        "  peak RSS (test process VmHWM): before={rss_before}kB after-btree={rss_after_btree}kB after-ladder={rss_after_ladder}kB"
    );
    println!("  final levels: btree={btree_levels} ladder={ladder_levels}");
    // The report is the deliverable; timings are not asserted (the
    // machine is shared), only that both books ran the full trace.
    assert_eq!(btree_lat.len() as u64, n_events);
    assert_eq!(ladder_lat.len() as u64, n_events);
}

// Stage 3 toxicflow P4: adverse-selection markout laboratory.
//
// Phase A reports observable post-trade markouts conditional on the
// real aggressive trade side, from the last known prior quote to the
// later actual mid quote. Phase B bounds a hypothetical passive
// quote conservatively (no fill / possible fill / impossible fill /
// uncertain queue) and never converts queue uncertainty into a
// deterministic fill. The tests below pin hand-computed markouts
// with their timestamps, the four fill outcomes, the worst-case
// verdict, and the three-filter comparison at equal quoting
// opportunity. Nothing here is a fill model to trade on.

use toxicflow::strategy::{
    compare_quoting_filters, execution_bounds, fill_bound, markout_lab, post_trade_markout,
    AggressorSide, FillOutcome, MmConfig,
};

fn close_eps(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() < eps
}

fn p4_quote(t: i64, bid: f64, ask: f64, bid_sz: f64, ask_sz: f64) -> Quote {
    Quote {
        segment: 0,
        time_ms: t,
        bid_px: bid,
        bid_sz,
        ask_px: ask,
        ask_sz,
    }
}

fn p4_trade(t: i64, is_buyer_maker: bool, qty: f64) -> Trade {
    Trade {
        time_ms: t,
        price: 100.0,
        qty,
        is_buyer_maker,
    }
}

/// Hand-computed markout fixture, horizon 30 s. Quotes: mid 100 at
/// t=0, mid 110 at t=30 s, mid 105 at t=60 s and t=90 s; spread 2
/// throughout. Buy at t=1 s: prior mid 100, later mid 105, markout
/// +5 (+500 bps). Sell at t=2 s: prior mid 100, later mid 105,
/// markout -5 (-500 bps). Buy at t=31 s: prior mid 110 (the t=30 s
/// quote), later mid 105, markout -5 (-454.545... bps).
fn p4_markout_fixture() -> (Vec<Quote>, Vec<Trade>) {
    let quotes = vec![
        p4_quote(0, 99.0, 101.0, 5.0, 4.0),
        p4_quote(30_000, 109.0, 111.0, 5.0, 4.0),
        p4_quote(60_000, 104.0, 106.0, 5.0, 4.0),
        p4_quote(90_000, 104.0, 106.0, 5.0, 4.0),
    ];
    let trades = vec![
        p4_trade(1_000, false, 0.1),
        p4_trade(2_000, true, 0.1),
        p4_trade(31_000, false, 0.1),
    ];
    (quotes, trades)
}

#[test]
fn stage3_toxicflow_4_p4_hand_computed_buy_sell_markouts() {
    let (quotes, trades) = p4_markout_fixture();
    let rep = post_trade_markout(&quotes, &trades, 30_000).expect("markout failed");
    assert_eq!(rep.horizon_ms, 30_000);
    assert_eq!(rep.n_trades, 3);
    assert_eq!(rep.n_no_prior, 0);
    assert_eq!(rep.n_covered, 3);
    assert!(close_eps(rep.coverage, 1.0, 1e-12));
    assert_eq!(rep.rows.len(), 3);
    // Timestamp proof, row by row: prior quote is the last quote
    // known at the trade time, later quote is the first at or after
    // trade time plus the horizon.
    let (r0, r1, r2) = (&rep.rows[0], &rep.rows[1], &rep.rows[2]);
    assert_eq!(r0.trade_time_ms, 1_000);
    assert_eq!(r0.side, AggressorSide::Buy);
    assert_eq!(r0.prior_quote_time_ms, 0);
    assert_eq!(r0.later_quote_time_ms, 60_000);
    assert!(close(r0.prior_mid, 100.0));
    assert!(close(r0.later_mid, 105.0));
    assert!(close(r0.markout, 5.0));
    assert!(close(r0.markout_bps, 500.0));
    assert_eq!(r1.trade_time_ms, 2_000);
    assert_eq!(r1.side, AggressorSide::Sell);
    assert_eq!(r1.prior_quote_time_ms, 0);
    assert_eq!(r1.later_quote_time_ms, 60_000);
    assert!(close(r1.markout, -5.0));
    assert!(close(r1.markout_bps, -500.0));
    assert_eq!(r2.trade_time_ms, 31_000);
    assert_eq!(r2.side, AggressorSide::Buy);
    assert_eq!(r2.prior_quote_time_ms, 30_000);
    assert_eq!(r2.later_quote_time_ms, 90_000);
    assert!(close(r2.prior_mid, 110.0));
    assert!(close(r2.markout, -5.0));
    assert!(close_eps(r2.markout_bps, -5.0 / 110.0 * 1e4, 1e-9));
    for r in &rep.rows {
        assert!(r.prior_quote_time_ms <= r.trade_time_ms);
        assert!(r.later_quote_time_ms >= r.trade_time_ms + r.horizon_ms);
    }
    // Buy side: two covered trades, mean markout 0, mean bps
    // (500 - 454.545...)/2 = 22.727..., 95% CI on the mean markout
    // is mean +/- 1.96 * 5.0 = [-9.8, 9.8] (sample sd sqrt(50),
    // SE 5.0 over n=2).
    let buy = &rep.buy;
    assert_eq!(buy.n_candidates, 2);
    assert_eq!(buy.n_covered, 2);
    assert!(close_eps(buy.coverage, 1.0, 1e-12));
    assert!(close_eps(buy.mean_markout.unwrap(), 0.0, 1e-12));
    assert!(close_eps(buy.ci_lo.unwrap(), -9.8, 1e-9));
    assert!(close_eps(buy.ci_hi.unwrap(), 9.8, 1e-9));
    assert!(close_eps(
        buy.mean_markout_bps.unwrap(),
        (500.0 - 5.0 / 110.0 * 1e4) / 2.0,
        1e-9
    ));
    assert!(close_eps(buy.mean_spread.unwrap(), 2.0, 1e-12));
    // Sell side: one covered trade, mean -5 (-500 bps), no interval
    // from a single observation.
    let sell = &rep.sell;
    assert_eq!(sell.n_candidates, 1);
    assert_eq!(sell.n_covered, 1);
    assert!(close_eps(sell.mean_markout.unwrap(), -5.0, 1e-12));
    assert!(close_eps(sell.mean_markout_bps.unwrap(), -500.0, 1e-12));
    assert!(sell.ci_lo.is_none() && sell.ci_hi.is_none());
    assert!(close_eps(sell.mean_spread.unwrap(), 2.0, 1e-12));
}

#[test]
fn stage3_toxicflow_4_p4_horizon_boundary_quote_is_the_later_quote() {
    // A quote stamped exactly at trade time plus the horizon is the
    // later quote (first quote at or after the horizon), not the
    // next one.
    let quotes = vec![
        p4_quote(0, 99.0, 101.0, 5.0, 4.0),
        p4_quote(31_000, 101.0, 103.0, 5.0, 4.0),
        p4_quote(60_000, 102.0, 104.0, 5.0, 4.0),
    ];
    let trades = vec![p4_trade(1_000, false, 0.1)];
    let rep = post_trade_markout(&quotes, &trades, 30_000).expect("markout failed");
    assert_eq!(rep.n_covered, 1);
    assert_eq!(rep.rows[0].later_quote_time_ms, 31_000);
    assert!(close(rep.rows[0].markout, 2.0));
}

#[test]
fn stage3_toxicflow_4_p4_no_prior_and_uncovered_are_censored_not_imputed() {
    let quotes = vec![
        p4_quote(10_000, 99.0, 101.0, 5.0, 4.0),
        p4_quote(20_000, 99.0, 101.0, 5.0, 4.0),
    ];
    let trades = vec![
        p4_trade(5_000, false, 0.1),  // before the first quote
        p4_trade(15_000, false, 0.1), // no quote at/after 45 s
        p4_trade(11_000, true, 0.1),  // no quote at/after 41 s
    ];
    let rep = post_trade_markout(&quotes, &trades, 30_000).expect("markout failed");
    assert_eq!(rep.n_trades, 3);
    assert_eq!(rep.n_no_prior, 1);
    assert_eq!(rep.n_covered, 0);
    assert!(close_eps(rep.coverage, 0.0, 1e-12));
    assert!(rep.rows.is_empty());
    assert_eq!(rep.buy.n_candidates, 1);
    assert_eq!(rep.buy.n_no_prior, 1);
    assert_eq!(rep.buy.n_covered, 0);
    assert!(rep.buy.mean_markout.is_none());
    assert_eq!(rep.sell.n_candidates, 1);
    assert_eq!(rep.sell.n_no_prior, 0);
    assert_eq!(rep.sell.n_covered, 0);
}

#[test]
fn stage3_toxicflow_4_p4_markout_rejects_empty_input_and_bad_horizon() {
    let (quotes, trades) = p4_markout_fixture();
    assert!(post_trade_markout(&[], &trades, 30_000).is_none());
    assert!(post_trade_markout(&quotes, &[], 30_000).is_none());
    assert!(post_trade_markout(&quotes, &trades, 0).is_none());
    assert!(post_trade_markout(&quotes, &trades, -1).is_none());
}

#[test]
fn stage3_toxicflow_4_p4_appended_future_input_does_not_change_rows() {
    let (quotes, trades) = p4_markout_fixture();
    let rep1 = post_trade_markout(&quotes, &trades, 30_000).expect("markout failed");
    let mut quotes2 = quotes.clone();
    quotes2.push(p4_quote(120_000, 104.0, 106.0, 5.0, 4.0));
    quotes2.push(p4_quote(150_000, 104.0, 106.0, 5.0, 4.0));
    let mut trades2 = trades.clone();
    trades2.push(p4_trade(100_000, false, 0.1));
    let rep2 = post_trade_markout(&quotes2, &trades2, 30_000).expect("markout failed");
    assert_eq!(rep2.rows.len(), 4);
    for (a, b) in rep1.rows.iter().zip(rep2.rows.iter()) {
        assert_eq!(a.trade_time_ms, b.trade_time_ms);
        assert_eq!(a.prior_quote_time_ms, b.prior_quote_time_ms);
        assert_eq!(a.later_quote_time_ms, b.later_quote_time_ms);
        assert!(close(a.markout, b.markout));
    }
}

#[test]
fn stage3_toxicflow_4_p4_fill_bound_four_outcomes() {
    // No opposite-side volume: no fill.
    let b = fill_bound(5.0, 1.0, 0.0);
    assert_eq!(b.outcome, FillOutcome::NoFill);
    assert_eq!(b.worst_case_fill, 0.0);
    assert_eq!(b.best_case_fill, 0.0);
    // Volume exists but does not clear the queue ahead: impossible.
    let b = fill_bound(5.0, 1.0, 3.0);
    assert_eq!(b.outcome, FillOutcome::ImpossibleFill);
    assert_eq!(b.worst_case_fill, 0.0);
    assert_eq!(b.best_case_fill, 0.0);
    // Volume clears the queue ahead but not the whole quote:
    // uncertain queue, best case is the excess only.
    let b = fill_bound(5.0, 1.0, 5.5);
    assert_eq!(b.outcome, FillOutcome::UncertainQueue);
    assert_eq!(b.worst_case_fill, 0.0);
    assert!(close(b.best_case_fill, 0.5));
    // Volume clears the queue ahead and the whole quote: a full
    // fill is possible, never certain.
    let b = fill_bound(5.0, 1.0, 10.0);
    assert_eq!(b.outcome, FillOutcome::PossibleFill);
    assert_eq!(b.worst_case_fill, 0.0);
    assert!(close(b.best_case_fill, 1.0));
    // Boundary: volume exactly equal to the queue ahead is
    // impossible (nothing reaches the quote); volume exactly equal
    // to queue plus size is a possible full fill.
    assert_eq!(
        fill_bound(5.0, 1.0, 5.0).outcome,
        FillOutcome::ImpossibleFill
    );
    assert_eq!(fill_bound(5.0, 1.0, 6.0).outcome, FillOutcome::PossibleFill);
}

/// 600-second session, flat touch (bid 99.95 / ask 100.05, sizes
/// 5.0 / 4.0), one sell and one buy trade a second with the given
/// quantities. Scored seconds are 300..599 under the default
/// calibration, so 300 scored seconds.
fn p4_bounds_fixture(sell_qty: f64, buy_qty: f64) -> (Vec<Quote>, Vec<Trade>) {
    let mut quotes = Vec::new();
    let mut trades = Vec::new();
    for i in 0..600 {
        let t = i as i64 * 1000;
        quotes.push(p4_quote(t, 99.95, 100.05, 5.0, 4.0));
        trades.push(p4_trade(t + 100, true, sell_qty));
        trades.push(p4_trade(t + 200, false, buy_qty));
    }
    (quotes, trades)
}

#[test]
fn stage3_toxicflow_4_p4_execution_bounds_possible_and_impossible() {
    let (quotes, trades) = p4_bounds_fixture(6.0, 0.01);
    let cfg = MmConfig::default();
    let rep = execution_bounds(&quotes, &trades, &cfg).expect("bounds failed");
    assert_eq!(rep.seconds_scored, 300);
    assert_eq!(rep.seconds_classified, 300);
    assert!(close_eps(rep.coverage, 1.0, 1e-12));
    // Bid side: sell volume 6.0 clears the 5.0 ahead plus the 0.002
    // quote, so every scored second is a possible fill. Ask side:
    // buy volume 0.01 never clears the 4.0 ahead, so impossible.
    assert_eq!(rep.n_possible, 300);
    assert_eq!(rep.n_impossible, 300);
    assert_eq!(rep.n_no_fill, 0);
    assert_eq!(rep.n_uncertain, 0);
    assert_eq!(rep.worst_case_fill, 0.0);
    assert!(close_eps(rep.best_case_fill, 300.0 * 0.002, 1e-12));
    // A positive best-case fill with a zero worst case is
    // unsupported: the bounds do not establish any fill.
    assert!(!rep.fill_claim_supported);
    let first = &rep.per_second[0];
    assert_eq!(first.second, 300);
    assert_eq!(first.time_ms, 300_000);
    assert_eq!(first.bid.outcome, FillOutcome::PossibleFill);
    assert_eq!(first.ask.outcome, FillOutcome::ImpossibleFill);
}

#[test]
fn stage3_toxicflow_4_p4_execution_bounds_uncertain_and_no_fill() {
    // Sell volume 5.001 clears the 5.0 ahead by 0.001: uncertain
    // queue on the bid side. No buy volume at all: no fill on the
    // ask side.
    let (quotes, trades) = p4_bounds_fixture(5.001, 0.0);
    let cfg = MmConfig::default();
    let rep = execution_bounds(&quotes, &trades, &cfg).expect("bounds failed");
    assert_eq!(rep.n_uncertain, 300);
    assert_eq!(rep.n_no_fill, 300);
    assert_eq!(rep.n_possible, 0);
    assert_eq!(rep.n_impossible, 0);
    assert!(close_eps(rep.best_case_fill, 300.0 * 0.001, 1e-9));
    assert!(!rep.fill_claim_supported);
}

#[test]
fn stage3_toxicflow_4_p4_execution_bounds_zero_fill_is_supported() {
    // Volumes too small to reach either side of the quote: no fill
    // is possible anywhere, so the zero-fill claim is supported.
    let (quotes, trades) = p4_bounds_fixture(0.01, 0.01);
    let cfg = MmConfig::default();
    let rep = execution_bounds(&quotes, &trades, &cfg).expect("bounds failed");
    assert_eq!(rep.n_impossible, 600);
    assert_eq!(rep.best_case_fill, 0.0);
    assert!(rep.fill_claim_supported);
}

/// 600-second session with one-sided informed buying in the second
/// half and per-second trade sizes that alternate, so the activity
/// filter has something to gate on. Mirrors the `run_mm` synthetic
/// session shape (600 s, 4 trades a second).
fn p4_filter_fixture() -> (Vec<Quote>, Vec<Trade>) {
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
    for i in 0..600 {
        let t = i as i64 * 1000;
        let informed = i > 300;
        let dir = if informed { 1.0 } else { 0.0 };
        quotes.push(p4_quote(t, mid - 0.05, mid + 0.05, 5.0, 4.0));
        // Alternating per-second size: 0.2 on even seconds, 0.6 on
        // odd seconds, so the median activity threshold gates the
        // odd seconds.
        let qty = if i % 2 == 0 { 0.05 } else { 0.15 };
        for k in 0..4 {
            let buy = rnd() < 0.5 + 0.45 * dir;
            trades.push(Trade {
                time_ms: t + k * 200,
                price: mid,
                qty,
                is_buyer_maker: !buy,
            });
        }
        mid += dir * 0.05 + (rnd() - 0.5) * 0.02;
    }
    (quotes, trades)
}

#[test]
fn stage3_toxicflow_4_p4_filter_comparison_at_equal_opportunity() {
    let (quotes, trades) = p4_filter_fixture();
    let cfg = MmConfig {
        vpin_threshold: 0.55,
        ..MmConfig::default()
    };
    let cmp = compare_quoting_filters(&quotes, &trades, &cfg, 30_000, 0.0)
        .expect("filter comparison failed");
    assert_eq!(cmp.seconds_scored, 300);
    // Every filter accounts for every scored second, active plus
    // gated, so opportunity is equal across filters.
    for o in [cmp.always_active, cmp.activity_only, cmp.selective] {
        assert_eq!(o.seconds_active + o.seconds_gated, cmp.seconds_scored);
        assert_eq!(o.worst_case_fill, 0.0);
    }
    assert_eq!(cmp.always_active.seconds_gated, 0);
    assert_eq!(cmp.always_active.seconds_active, 300);
    // The toxic second half gates the selective filter, and the
    // alternating sizes gate the activity-only filter.
    assert!(cmp.selective.seconds_gated > 0, "selective never gated");
    assert!(cmp.activity_only.seconds_gated > 0, "activity never gated");
    // Gating can only remove quoting opportunity, never add fill.
    assert!(cmp.selective.best_case_fill <= cmp.always_active.best_case_fill);
    assert!(cmp.activity_only.best_case_fill <= cmp.always_active.best_case_fill);
    // Markouts are reported for the always-active filter on covered
    // trades inside active seconds.
    assert!(cmp.always_active.n_markout_trades > 0);
    assert!(cmp.always_active.mean_adverse_markout_bps.is_some());
}

#[test]
fn stage3_toxicflow_4_p4_lab_end_to_end_on_hand_fixture() {
    let (quotes, trades) = p4_markout_fixture();
    let cfg = MmConfig {
        size: 0.01,
        vpin_threshold: 2.0,
        calibration_secs: 30,
        ..MmConfig::default()
    };
    let lab = markout_lab(&quotes, &trades, &cfg, 30_000, 0.0).expect("lab failed");
    assert_eq!(lab.markout.horizon_ms, 30_000);
    assert!(close_eps(lab.markout.buy.mean_markout.unwrap(), 0.0, 1e-12));
    assert!(close_eps(
        lab.markout.sell.mean_markout.unwrap(),
        -5.0,
        1e-12
    ));
    assert_eq!(lab.fill_bounds.seconds_scored, 61);
    assert!(close_eps(lab.fill_bounds.coverage, 1.0, 1e-12));
    assert_eq!(lab.filters.seconds_scored, 61);
    assert_eq!(lab.filters.always_active.seconds_gated, 0);
    assert_eq!(
        lab.filters.always_active.seconds_active + lab.filters.always_active.seconds_gated,
        lab.filters.seconds_scored
    );
}
