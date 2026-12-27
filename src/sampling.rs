//! Sampling-boundary intermediates.
//!
//! Feature computations used to rediscover where each bar starts
//! and ends by rescanning trades and quotes for every parameter
//! set. This module makes one sequential pass and persists the
//! boundaries themselves: sample id, start and end timestamps,
//! trade and quote event offsets, and segment status. Later
//! feature code consumes the boundaries without rescanning, and
//! the reconstruction helpers below prove the boundaries carry
//! exactly the information the direct bar builders use: OFI sums
//! from time boundaries match `metrics::ofi_bars`, and buckets
//! from volume boundaries match `metrics::volume_buckets_sized`.
//!
//! Segment discipline matches the rest of the engine. A sample
//! whose quotes span an acquisition-segment change is flagged
//! `segment_boundary` with `segment: None` and
//! `valid_for_features: false`: it is persisted so the grid stays
//! aligned, but no feature may treat it as one continuous book
//! observation. Empty time bars are persisted with
//! `observed: false` for the same reason.

use crate::metrics::{Bucket, Quote, Trade};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingKind {
    Time { bar_ms: i64 },
    Volume { bucket_vol_bits: u64 },
}

/// Position inside the trade stream. `consumed_qty` is how much of
/// `trades[index]` was already used by earlier volume samples, so
/// a trade straddling a boundary is split exactly, never rounded
/// to whole trades.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TradeCursor {
    pub index: usize,
    pub consumed_qty: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleBoundary {
    pub sample_id: u64,
    pub start_ms: i64,
    pub end_ms: i64,
    pub trade_start: TradeCursor,
    pub trade_end: TradeCursor,
    pub quote_start: usize,
    pub quote_end: usize,
    /// The single acquisition segment covering this sample's
    /// quotes, or `None` when it spans a segment change or has no
    /// quotes.
    pub segment: Option<u32>,
    pub segment_boundary: bool,
    pub observed: bool,
    pub valid_for_features: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingPlan {
    pub kind: SamplingKind,
    pub boundaries: Vec<SampleBoundary>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SamplingError {
    EmptyQuotes,
    InvalidBarSize { bar_ms: i64 },
    InvalidBucketVolume { bucket_vol: f64 },
    NonMonotonicTrades { index: usize },
    NonMonotonicQuotes { index: usize },
    InvalidTradeQty { index: usize, qty: f64 },
    TimestampOverflow { time_ms: i64 },
    TooManySamples,
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SamplingError::EmptyQuotes => write!(f, "no quotes supplied for sampling"),
            SamplingError::InvalidBarSize { bar_ms } => {
                write!(f, "bar size must be positive, got {bar_ms} ms")
            }
            SamplingError::InvalidBucketVolume { bucket_vol } => {
                write!(
                    f,
                    "bucket volume must be finite and above 1e-9, got {bucket_vol}"
                )
            }
            SamplingError::NonMonotonicTrades { index } => {
                write!(f, "trade timestamps are not nondecreasing at index {index}")
            }
            SamplingError::NonMonotonicQuotes { index } => {
                write!(f, "quote timestamps are not nondecreasing at index {index}")
            }
            SamplingError::InvalidTradeQty { index, qty } => {
                write!(
                    f,
                    "trade quantity at index {index} must be finite and nonnegative, got {qty}"
                )
            }
            SamplingError::TimestampOverflow { time_ms } => {
                write!(f, "sample timestamp overflows i64 near {time_ms}")
            }
            SamplingError::TooManySamples => write!(f, "sampling expansion exceeds the sample cap"),
        }
    }
}

impl std::error::Error for SamplingError {}

pub const MAX_SAMPLES: usize = 1_000_000;

fn validate(trades: &[Trade], quotes: &[Quote]) -> Result<(), SamplingError> {
    for (i, w) in trades.windows(2).enumerate() {
        if w[1].time_ms < w[0].time_ms {
            return Err(SamplingError::NonMonotonicTrades { index: i + 1 });
        }
    }
    for (i, t) in trades.iter().enumerate() {
        if !t.qty.is_finite() || t.qty < 0.0 {
            return Err(SamplingError::InvalidTradeQty {
                index: i,
                qty: t.qty,
            });
        }
    }
    for (i, w) in quotes.windows(2).enumerate() {
        if w[1].time_ms < w[0].time_ms {
            return Err(SamplingError::NonMonotonicQuotes { index: i + 1 });
        }
    }
    Ok(())
}

fn segment_of(quotes: &[Quote]) -> (Option<u32>, bool) {
    let Some(first) = quotes.first() else {
        return (None, false);
    };
    if quotes.iter().all(|q| q.segment == first.segment) {
        (Some(first.segment), false)
    } else {
        (None, true)
    }
}

/// Time-bar boundaries on the same grid `ofi_bars` uses: aligned
/// to `floor(first_quote / bar_ms) * bar_ms`, one boundary per bar
/// including empty bars, offsets from one sequential pass.
pub fn time_boundaries(
    trades: &[Trade],
    quotes: &[Quote],
    bar_ms: i64,
) -> Result<SamplingPlan, SamplingError> {
    if quotes.is_empty() {
        return Err(SamplingError::EmptyQuotes);
    }
    if bar_ms <= 0 {
        return Err(SamplingError::InvalidBarSize { bar_ms });
    }
    validate(trades, quotes)?;
    let t0 = quotes[0].time_ms.div_euclid(bar_ms) * bar_ms;
    let last_start = quotes.last().unwrap().time_ms.div_euclid(bar_ms) * bar_ms;
    let n = ((last_start - t0) / bar_ms + 1) as usize;
    if n > MAX_SAMPLES {
        return Err(SamplingError::TooManySamples);
    }
    let mut boundaries = Vec::with_capacity(n);
    let (mut qi, mut ti) = (0usize, 0usize);
    for i in 0..n {
        let start_ms = t0
            .checked_add(
                (i as i64)
                    .checked_mul(bar_ms)
                    .ok_or(SamplingError::TimestampOverflow { time_ms: t0 })?,
            )
            .ok_or(SamplingError::TimestampOverflow { time_ms: t0 })?;
        let end_ms = start_ms
            .checked_add(bar_ms)
            .ok_or(SamplingError::TimestampOverflow { time_ms: start_ms })?;
        while ti < trades.len() && trades[ti].time_ms < start_ms {
            ti += 1;
        }
        let trade_start = ti;
        while ti < trades.len() && trades[ti].time_ms < end_ms {
            ti += 1;
        }
        while qi < quotes.len() && quotes[qi].time_ms < start_ms {
            qi += 1;
        }
        let quote_start = qi;
        while qi < quotes.len() && quotes[qi].time_ms < end_ms {
            qi += 1;
        }
        let (segment, segment_boundary) = segment_of(&quotes[quote_start..qi]);
        let observed = qi > quote_start;
        boundaries.push(SampleBoundary {
            sample_id: i as u64,
            start_ms,
            end_ms,
            trade_start: TradeCursor {
                index: trade_start,
                consumed_qty: 0.0,
            },
            trade_end: TradeCursor {
                index: ti,
                consumed_qty: 0.0,
            },
            quote_start,
            quote_end: qi,
            segment,
            segment_boundary,
            observed,
            valid_for_features: observed && !segment_boundary,
        });
        // Next bar rescans from this bar's end offsets only: the
        // pass stays sequential because offsets never move back.
        ti = boundaries.last().unwrap().trade_end.index;
        qi = boundaries.last().unwrap().quote_end;
    }
    Ok(SamplingPlan {
        kind: SamplingKind::Time { bar_ms },
        boundaries,
    })
}

/// Volume-bar boundaries: one sequential pass accumulating trade
/// quantity, closing a sample each time `bucket_vol` fills. A
/// straddling trade is split by cursor, exactly as
/// `volume_buckets_sized` splits it. A trailing partial sample is
/// dropped, matching the bucket builder. Quote offsets cover the
/// quotes inside the sample's time span; a sample spanning a
/// segment change is flagged invalid for features.
pub fn volume_boundaries(
    trades: &[Trade],
    quotes: &[Quote],
    bucket_vol: f64,
) -> Result<SamplingPlan, SamplingError> {
    if !bucket_vol.is_finite() || bucket_vol <= 1e-9 {
        return Err(SamplingError::InvalidBucketVolume { bucket_vol });
    }
    validate(trades, quotes)?;
    let mut boundaries = Vec::new();
    let mut start = TradeCursor {
        index: 0,
        consumed_qty: 0.0,
    };
    let mut filled = 0.0f64;
    let mut i = 0usize;
    let mut consumed = 0.0f64;
    while i < trades.len() {
        let available = trades[i].qty - consumed;
        if available <= 1e-12 {
            i += 1;
            consumed = 0.0;
            continue;
        }
        let take = (bucket_vol - filled).min(available);
        if take <= 0.0 || (available - take >= available && take < available) {
            return Err(SamplingError::TooManySamples);
        }
        filled += take;
        consumed += take;
        if filled >= bucket_vol - 1e-9 {
            let end = TradeCursor {
                index: i,
                consumed_qty: consumed,
            };
            let start_ms = trades[start.index].time_ms;
            let end_ms = trades[i].time_ms;
            let quote_start = quotes.partition_point(|q| q.time_ms < start_ms);
            let quote_end = quotes.partition_point(|q| q.time_ms <= end_ms);
            let (segment, segment_boundary) = segment_of(&quotes[quote_start..quote_end]);
            boundaries.push(SampleBoundary {
                sample_id: boundaries.len() as u64,
                start_ms,
                end_ms,
                trade_start: start,
                trade_end: end,
                quote_start,
                quote_end,
                segment,
                segment_boundary,
                observed: quote_end > quote_start,
                valid_for_features: !segment_boundary,
            });
            if boundaries.len() > MAX_SAMPLES {
                return Err(SamplingError::TooManySamples);
            }
            filled = 0.0;
            start = end;
            if consumed >= trades[i].qty - 1e-12 {
                i += 1;
                consumed = 0.0;
                start = TradeCursor {
                    index: i,
                    consumed_qty: 0.0,
                };
            }
        } else {
            i += 1;
            consumed = 0.0;
        }
    }
    Ok(SamplingPlan {
        kind: SamplingKind::Volume {
            bucket_vol_bits: bucket_vol.to_bits(),
        },
        boundaries,
    })
}

/// Reconstruct one volume bucket from its boundary alone. Matches
/// `volume_buckets_sized` on ordered trades.
pub fn bucket_from_boundary(trades: &[Trade], b: &SampleBoundary, bucket_vol: f64) -> Bucket {
    let (mut buy, mut sell) = (0.0, 0.0);
    let mut i = b.trade_start.index;
    while i <= b.trade_end.index && i < trades.len() {
        let from = if i == b.trade_start.index {
            b.trade_start.consumed_qty
        } else {
            0.0
        };
        let to = if i == b.trade_end.index {
            b.trade_end.consumed_qty
        } else {
            trades[i].qty
        };
        let qty = (to - from).max(0.0);
        if trades[i].is_buyer_maker {
            sell += qty;
        } else {
            buy += qty;
        }
        i += 1;
    }
    Bucket {
        time_ms: b.end_ms,
        buy_vol: buy,
        sell_vol: sell,
        imbalance: (buy - sell).abs() / bucket_vol,
    }
}

/// OFI sum per time boundary, matching the OFI column of
/// `ofi_bars` including outage and segment resets, computed from
/// offsets without rescanning the grid.
pub fn ofi_sums_from_boundaries(quotes: &[Quote], events: &[f64], plan: &SamplingPlan) -> Vec<f64> {
    let mut out = Vec::with_capacity(plan.boundaries.len());
    let mut prev_nonempty: Option<usize> = None;
    for (bi, b) in plan.boundaries.iter().enumerate() {
        let mut sum = 0.0;
        for qi in b.quote_start..b.quote_end {
            let reset = qi > 0
                && (quotes[qi].segment != quotes[qi - 1].segment
                    || (qi == b.quote_start && prev_nonempty.is_some_and(|p| bi > p + 1)));
            if !reset {
                sum += events.get(qi).copied().unwrap_or(0.0);
            }
        }
        if b.quote_end > b.quote_start {
            prev_nonempty = Some(bi);
        }
        out.push(sum);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{ofi_bars, ofi_events, touch_bars, volume_buckets_sized};
    use crate::robustness::flow_bars;

    fn fixture() -> (Vec<Trade>, Vec<Quote>) {
        let mut trades = Vec::new();
        let mut quotes = Vec::new();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut mid = 100.0;
        for i in 0..3_000i64 {
            // Outage: skip quotes for 2.5 seconds at i in [1500,1525).
            mid += (next() - 0.5) * 0.04;
            if !(1500..1525).contains(&i) {
                let segment = if i < 2005 { 0 } else { 1 };
                quotes.push(Quote {
                    time_ms: i * 100,
                    bid_px: mid - 0.01,
                    bid_sz: 1.0 + next() * 4.0,
                    ask_px: mid + 0.01,
                    ask_sz: 1.0 + next() * 4.0,
                    segment,
                });
            }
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
    fn time_boundaries_match_ofi_bars_exactly() {
        let (trades, quotes) = fixture();
        let events = ofi_events(&quotes);
        for bar_ms in [1_000i64, 5_000, 10_000] {
            let plan = time_boundaries(&trades, &quotes, bar_ms).unwrap();
            let bars = ofi_bars(&quotes, &events, bar_ms).unwrap();
            assert_eq!(plan.boundaries.len(), bars.len());
            let sums = ofi_sums_from_boundaries(&quotes, &events, &plan);
            for (b, (bar, sum)) in plan.boundaries.iter().zip(bars.iter().zip(&sums)) {
                assert_eq!(b.start_ms, bar.0);
                assert!((sum - bar.1).abs() < 1e-9, "bar {bar_ms} at {}", b.start_ms);
                // Offsets partition the quote stream in order.
                assert!(b.quote_start <= b.quote_end);
            }
            let covered: usize = plan
                .boundaries
                .iter()
                .map(|b| b.quote_end - b.quote_start)
                .sum();
            assert_eq!(covered, quotes.len());
            if bar_ms == 1_000 {
                assert!(
                    plan.boundaries.iter().any(|b| !b.observed),
                    "outage bar persisted"
                );
            }
            assert!(plan.boundaries.iter().any(|b| b.segment_boundary));
            assert!(plan
                .boundaries
                .iter()
                .filter(|b| b.segment_boundary)
                .all(|b| !b.valid_for_features && b.segment.is_none()));
        }
    }

    #[test]
    fn volume_boundaries_match_buckets_exactly() {
        let (trades, quotes) = fixture();
        for bucket_vol in [5.0f64, 25.0, 100.0] {
            let plan = volume_boundaries(&trades, &quotes, bucket_vol).unwrap();
            let direct = volume_buckets_sized(&trades, bucket_vol);
            assert_eq!(plan.boundaries.len(), direct.len());
            for (b, want) in plan.boundaries.iter().zip(&direct) {
                let got = bucket_from_boundary(&trades, b, bucket_vol);
                assert_eq!(got.time_ms, want.time_ms);
                assert!((got.buy_vol - want.buy_vol).abs() < 1e-9);
                assert!((got.sell_vol - want.sell_vol).abs() < 1e-9);
                assert!((got.imbalance - want.imbalance).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn audit_nonmonotonic_frames_refused_not_wrapped() {
        let (trades, mut quotes) = fixture();
        quotes.swap(100, 101);
        quotes[100].time_ms = quotes[101].time_ms + 1;
        assert!(touch_bars(&quotes, 1_000).is_empty());
        assert!(flow_bars(&trades, &quotes, 1_000).is_empty());
    }

    #[test]
    fn validation_is_loud() {
        let (mut trades, quotes) = fixture();
        assert!(matches!(
            time_boundaries(&trades, &quotes, 0),
            Err(SamplingError::InvalidBarSize { .. })
        ));
        assert!(matches!(
            volume_boundaries(&trades, &quotes, f64::NAN),
            Err(SamplingError::InvalidBucketVolume { .. })
        ));
        trades[10].qty = -1.0;
        assert!(matches!(
            volume_boundaries(&trades, &quotes, 5.0),
            Err(SamplingError::InvalidTradeQty { index: 10, .. })
        ));
        let (mut trades, quotes) = fixture();
        trades.swap(5, 6);
        trades[5].time_ms = trades[6].time_ms + 1;
        assert!(matches!(
            time_boundaries(&trades, &quotes, 1_000),
            Err(SamplingError::NonMonotonicTrades { .. })
        ));
    }
}
