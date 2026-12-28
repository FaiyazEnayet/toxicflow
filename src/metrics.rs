//! Toxicity metrics as pure functions.
//!
//! VPIN: Easley, Lopez de Prado, O'Hara. Trades are grouped into
//! equal-volume buckets; each bucket's imbalance is |buy - sell| / V; VPIN
//! is the rolling mean over a window of buckets. Direction comes from the
//! exchange's own aggressor flag, so no tick rule is needed.
//!
//! Kyle's lambda: rolling OLS slope of midprice changes on signed order
//! flow (Glosten-Harris/Hasbrouck style price impact).
//!
//! OFI: Cont, Kukanov, Stoikov (2014). From L2 quote changes at the touch:
//!   e = 1(bid up)*bid_sz - 1(bid down)*prev_bid_sz
//!       - 1(ask down)*ask_sz + 1(ask up)*prev_ask_sz

/// One aggregated trade.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trade {
    pub time_ms: i64,
    pub price: f64,
    pub qty: f64,
    /// true = the buyer was the maker, i.e. seller-initiated
    pub is_buyer_maker: bool,
}

impl Trade {
    pub fn price(&self) -> f64 {
        self.price
    }
    /// +qty for buyer-initiated, -qty for seller-initiated.
    pub fn signed_qty(&self) -> f64 {
        if self.is_buyer_maker {
            -self.qty
        } else {
            self.qty
        }
    }
}

/// One touch quote (best bid/ask with sizes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quote {
    pub time_ms: i64,
    pub bid_px: f64,
    pub bid_sz: f64,
    pub ask_px: f64,
    pub ask_sz: f64,
    /// Acquisition segment id. Segment 0 is the original continuous
    /// session; a reconnect or resync that starts a fresh book
    /// observation increments it. The first quote of a new segment
    /// has no predecessor inside its segment, so no flow is ever
    /// measured across a segment change: `ofi_events` and `ofi_bars`
    /// reset that quote's contribution to zero, and `bar_status`
    /// flags its bar as a segment boundary. Quotes from a single
    /// continuous session all carry segment 0 and behave exactly as
    /// before this field existed.
    pub segment: u32,
}

impl Quote {
    pub fn mid(&self) -> f64 {
        (self.bid_px + self.ask_px) / 2.0
    }
    pub fn spread(&self) -> f64 {
        self.ask_px - self.bid_px
    }
    pub fn imbalance(&self) -> f64 {
        let tot = self.bid_sz + self.ask_sz;
        if tot == 0.0 {
            0.0
        } else {
            (self.bid_sz - self.ask_sz) / tot
        }
    }
}

/// One equal-volume bucket of trade flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bucket {
    pub time_ms: i64,
    pub buy_vol: f64,
    pub sell_vol: f64,
    pub imbalance: f64,
}

/// Largest number of buckets one splitting call (or one trade fed to
/// `LiveVpin`) may expand into. An expansion past this is not a
/// plausible VPIN input; it is an unrepresentable ratio of trade
/// quantity to bucket volume (for example a quantity of 1e17 against
/// a bucket of 1.0), and materializing it would allocate without
/// bound. Such an expansion is rejected whole instead of truncated:
/// `volume_buckets_sized` returns no buckets, and `LiveVpin` skips
/// the offending trade with its state unchanged. A truncated bucket
/// list would silently report a VPIN over the wrong volume.
pub const MAX_BUCKETS_PER_EXPANSION: usize = 1_000_000;

/// Largest number of bars one bar-grid computation may materialize.
/// A quote span that implies more bars than this at the requested
/// bar size (for example two quotes a year apart on a 1 ms grid)
/// is refused instead of allocating without bound: `ofi_bars`
/// returns `BarError::TooManyBars`, and the `Vec`-returning bar
/// builders return no bars. Real sessions sit orders of magnitude
/// below the cap (a 4 h session on 1 s bars is 14,400 bars).
pub const MAX_BARS: usize = 1_000_000;

/// True when a bucket volume is large enough for the splitter's
/// completion test to mean anything. Completion is
/// `filled >= bucket_vol - 1e-9`, so a bucket at or below 1e-9 would
/// complete on any positive fill, including a partial one, and a
/// bucket far below the trade quantity makes the proportional split
/// lose the take to rounding (`1.0 - frac` rounds back to 1.0), so
/// the remaining quantity never shrinks. Both are rejected as
/// unrepresentable rather than looped on.
fn bucket_scale_ok(bucket_vol: f64) -> bool {
    bucket_vol.is_finite() && bucket_vol > 1e-9
}

/// Split signed trade flow into buckets of exactly `bucket_vol` base units.
/// A trade straddling a boundary is split proportionally. A trailing
/// partially-filled bucket is dropped.
///
/// Returns no buckets when the expansion is unrepresentable: a
/// bucket volume at or below 1e-9, a split step that makes no
/// floating-point progress, or more than
/// `MAX_BUCKETS_PER_EXPANSION` completed buckets. Ordinary inputs
/// split exactly as before; the guards only fire where the old loop
/// would not terminate or would allocate without bound.
///
/// The input is sorted only when it is not already in time order:
/// recorded trades arrive verified ordered (parquet reads reject
/// non-monotonic timestamps), so the common path skips the sort
/// entirely. Unordered input is still sorted exactly as before, so
/// the output is identical either way.
pub fn volume_buckets_sized(trades: &[Trade], bucket_vol: f64) -> Vec<Bucket> {
    if trades.is_empty() || !bucket_vol.is_finite() || bucket_vol <= 0.0 {
        return Vec::new();
    }
    if trades.windows(2).all(|w| w[0].time_ms <= w[1].time_ms) {
        buckets_from_ordered(trades.iter(), bucket_vol)
    } else {
        let mut sorted: Vec<&Trade> = trades.iter().collect();
        sorted.sort_by_key(|t| t.time_ms);
        buckets_from_ordered(sorted.into_iter(), bucket_vol)
    }
}

/// Bucket an already time-ordered trade stream. The caller guarantees
/// nondecreasing `time_ms`; the split rule is the one
/// `volume_buckets_sized` has always used.
fn buckets_from_ordered<'a>(
    trades: impl Iterator<Item = &'a Trade>,
    bucket_vol: f64,
) -> Vec<Bucket> {
    let v = bucket_vol;
    if !bucket_scale_ok(v) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let (mut buy, mut sell, mut filled) = (0.0, 0.0, 0.0);
    let mut end_time = 0i64;
    for t in trades {
        let (mut rb, mut rs) = if t.is_buyer_maker {
            (0.0, t.qty)
        } else {
            (t.qty, 0.0)
        };
        while rb + rs > 1e-12 {
            let remaining_before = rb + rs;
            let take = (v - filled).min(rb + rs);
            let frac = take / (rb + rs);
            buy += rb * frac;
            sell += rs * frac;
            filled += take;
            rb *= 1.0 - frac;
            rs *= 1.0 - frac;
            if rb + rs >= remaining_before {
                // The take was lost to rounding (quantity 1e17
                // against a bucket of 1.0 gives frac 1e-17, and
                // 1.0 - frac is exactly 1.0), so this loop would
                // never shrink the remainder. Reject the whole
                // expansion instead of spinning or truncating.
                return Vec::new();
            }
            end_time = end_time.max(t.time_ms);
            if filled >= v - 1e-9 {
                out.push(Bucket {
                    time_ms: end_time,
                    buy_vol: buy,
                    sell_vol: sell,
                    imbalance: (buy - sell).abs() / v,
                });
                if out.len() > MAX_BUCKETS_PER_EXPANSION {
                    return Vec::new();
                }
                buy = 0.0;
                sell = 0.0;
                filled = 0.0;
            }
        }
    }
    out
}

/// Split signed trade flow into `n_buckets` equal-volume buckets.
/// A trade straddling a boundary is split proportionally. A trailing
/// partially-filled bucket is dropped.
pub fn volume_buckets(trades: &[Trade], n_buckets: usize) -> Vec<Bucket> {
    if trades.is_empty() || n_buckets == 0 {
        return Vec::new();
    }
    let total: f64 = trades.iter().map(|t| t.qty).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    volume_buckets_sized(trades, total / n_buckets as f64)
}

/// VPIN: rolling mean of bucket imbalance over `window` buckets.
/// Returns (bucket end time, vpin).
///
/// One rolling sum instead of a fresh scan of the window per bucket:
/// the mean covers exactly the same buckets as before (the trailing
/// `window` completed buckets, fewer while the window is filling),
/// with only the summation order changed, so values agree to
/// floating-point rounding.
pub fn vpin(buckets: &[Bucket], window: usize) -> Vec<(i64, f64)> {
    let w = window.max(1);
    let mut out = Vec::with_capacity(buckets.len());
    let mut sum = 0.0;
    for (i, b) in buckets.iter().enumerate() {
        sum += b.imbalance;
        if i >= w {
            sum -= buckets[i - w].imbalance;
        }
        let n = (i + 1).min(w) as f64;
        out.push((b.time_ms, sum / n));
    }
    out
}

/// Persistent frozen-volume online VPIN estimator for the live dashboard.
///
/// The recorded-session estimator rebuilds equal-volume buckets from the
/// whole trade list each time. The live dashboard used to do the same over
/// only the trades since the last two-second display tick and then cleared
/// the list, so each printed VPIN covered one tick in isolation and no
/// bucket ever survived a tick boundary. This estimator keeps the bucket
/// state across ticks instead: the bucket volume is frozen at
/// construction, a trade straddling a boundary is split exactly as in
/// `volume_buckets_sized`, and only completed buckets enter the rolling
/// window. Feeding the same trades in any tick-sized chunks therefore
/// produces the same bucket sequence and the same VPIN as feeding them
/// all at once (prefix stability), and a partially filled bucket carries
/// over the tick boundary (bucket continuity). Callers must feed trades
/// in nondecreasing time order across calls; each call sorts its own
/// slice. The estimator holds only completed buckets, so memory grows by
/// one small record per completed bucket for the life of the session.
pub struct LiveVpin {
    bucket_vol: f64,
    window: usize,
    buy: f64,
    sell: f64,
    filled: f64,
    end_time: i64,
    buckets: Vec<Bucket>,
}

impl LiveVpin {
    /// `bucket_vol` is the frozen base volume of one bucket; `window`
    /// is the number of completed buckets in the rolling VPIN mean.
    /// Panics on a non-positive or non-finite bucket volume: a bucket
    /// of zero volume can never fill and would stall the estimator.
    /// A positive bucket volume at or below 1e-9 is accepted here but
    /// every feed is rejected as unrepresentable (see
    /// `bucket_scale_ok`), leaving the estimator empty.
    pub fn new(bucket_vol: f64, window: usize) -> Self {
        assert!(
            bucket_vol > 0.0 && bucket_vol.is_finite(),
            "LiveVpin needs a positive finite bucket volume, got {bucket_vol}"
        );
        Self {
            bucket_vol,
            window: window.max(1),
            buy: 0.0,
            sell: 0.0,
            filled: 0.0,
            end_time: 0,
            buckets: Vec::new(),
        }
    }

    /// Feed trades in time order. Trades straddling a bucket boundary
    /// are split proportionally, exactly as `volume_buckets_sized`
    /// splits them; the trailing partial bucket is kept for the next
    /// call instead of being dropped.
    ///
    /// The slice is sorted only when it is not already in time order,
    /// as in `volume_buckets_sized`: callers feed in time order, so
    /// the common path skips the sort.
    pub fn feed(&mut self, trades: &[Trade]) {
        if trades.windows(2).all(|w| w[0].time_ms <= w[1].time_ms) {
            self.feed_ordered(trades.iter());
            return;
        }
        let mut sorted: Vec<&Trade> = trades.iter().collect();
        sorted.sort_by_key(|t| t.time_ms);
        self.feed_ordered(sorted.into_iter());
    }

    /// Feed an already time-ordered trade stream.
    ///
    /// A trade whose expansion is unrepresentable (bucket volume at
    /// or below 1e-9, a split step that makes no floating-point
    /// progress, or more than `MAX_BUCKETS_PER_EXPANSION` buckets
    /// from this one trade) is skipped whole: the estimator state is
    /// restored to exactly what it was before the trade, and later
    /// trades in the same call still feed normally. This mirrors
    /// `volume_buckets_sized` returning no buckets for the same
    /// input, adapted to a stateful estimator that cannot unreport
    /// buckets it already completed.
    fn feed_ordered<'a>(&mut self, trades: impl Iterator<Item = &'a Trade>) {
        let v = self.bucket_vol;
        if !bucket_scale_ok(v) {
            return;
        }
        for t in trades {
            // Snapshot the open-bucket state so an unrepresentable
            // trade can be rolled back whole, including any buckets
            // it completed before the guard fired.
            let saved = (
                self.buy,
                self.sell,
                self.filled,
                self.end_time,
                self.buckets.len(),
            );
            let (mut rb, mut rs) = if t.is_buyer_maker {
                (0.0, t.qty)
            } else {
                (t.qty, 0.0)
            };
            let mut rejected = false;
            while rb + rs > 1e-12 {
                let remaining_before = rb + rs;
                let take = (v - self.filled).min(rb + rs);
                let frac = take / (rb + rs);
                self.buy += rb * frac;
                self.sell += rs * frac;
                self.filled += take;
                rb *= 1.0 - frac;
                rs *= 1.0 - frac;
                if rb + rs >= remaining_before {
                    rejected = true;
                    break;
                }
                self.end_time = self.end_time.max(t.time_ms);
                if self.filled >= v - 1e-9 {
                    self.buckets.push(Bucket {
                        time_ms: self.end_time,
                        buy_vol: self.buy,
                        sell_vol: self.sell,
                        imbalance: (self.buy - self.sell).abs() / v,
                    });
                    if self.buckets.len() - saved.4 > MAX_BUCKETS_PER_EXPANSION {
                        rejected = true;
                        break;
                    }
                    self.buy = 0.0;
                    self.sell = 0.0;
                    self.filled = 0.0;
                }
            }
            if rejected {
                self.buy = saved.0;
                self.sell = saved.1;
                self.filled = saved.2;
                self.end_time = saved.3;
                self.buckets.truncate(saved.4);
            }
        }
    }

    /// Rolling mean of bucket imbalance over the last `window`
    /// completed buckets (fewer while the window is still filling).
    /// NaN until the first bucket completes.
    pub fn vpin(&self) -> f64 {
        let n = self.buckets.len().min(self.window);
        if n == 0 {
            return f64::NAN;
        }
        let start = self.buckets.len() - n;
        self.buckets[start..]
            .iter()
            .map(|b| b.imbalance)
            .sum::<f64>()
            / n as f64
    }

    /// Completed buckets, in order. Once a bucket is completed it is
    /// never changed by later feeds.
    pub fn buckets(&self) -> &[Bucket] {
        &self.buckets
    }

    /// Number of completed buckets.
    pub fn completed(&self) -> usize {
        self.buckets.len()
    }

    /// Base volume currently in the open, not yet completed bucket.
    pub fn partial_fill(&self) -> f64 {
        self.filled
    }
}

/// One bar of signed flow and the resulting midprice change.
#[derive(Debug, Clone, Copy)]
pub struct FlowBar {
    pub time_ms: i64,
    pub signed_vol: f64,
    pub dmid: f64,
    /// True when this bar is not a fresh observation in an unbroken
    /// run: either the bar itself had no observed quote (its mid is
    /// carried forward) or the preceding bar was unobserved, so this
    /// bar's `dmid` spans a feed gap. Segment-aware consumers (Kyle's
    /// lambda) treat it as the boundary of a new segment.
    pub gap_before: bool,
}

/// Per-bar observation status on the fixed bar grid used by
/// `ofi_bars` (same `t0` alignment and bar count).
#[derive(Debug, Clone, Copy)]
pub struct BarStatus {
    pub time_ms: i64,
    /// True only when this bar was fully observed within a single
    /// acquisition segment: at least one quote fell inside it and no
    /// segment boundary did. Carried-forward bars are `false`: a
    /// missing quote is never promoted to an observed one. A bar
    /// containing the first quote of a new segment is also `false`,
    /// even though quotes were seen in it, because the part of the
    /// bar before the boundary belongs to the previous segment (or
    /// to an outage), so the bar as a whole was not observed under
    /// one continuous book. Window consumers that require every bar
    /// in a window to be `observed` therefore never admit a window
    /// crossing a segment boundary; the first fully observed bar of
    /// the new segment is the next bar that contains quotes from
    /// that segment alone. This mirrors the boundary-bar exclusion
    /// in `kyle_lambda`.
    pub observed: bool,
    /// True when this bar contains the first quote of a segment
    /// other than the segment of the preceding quote. Distinguishes
    /// a boundary bar (quotes present, `observed` still `false`)
    /// from a merely empty bar (no quotes, `observed` `false`).
    pub segment_boundary: bool,
    /// Milliseconds from the end of this bar back to the most recent
    /// observed quote. Small for fresh bars; grows across an outage.
    pub quote_age_ms: i64,
}

/// Observation status for every bar on the `ofi_bars` grid. See
/// `BarStatus::observed` for the segment-boundary rule; on
/// single-segment input every status is exactly as before segments
/// existed.
pub fn bar_status(quotes: &[Quote], bar_ms: i64) -> Vec<BarStatus> {
    if quotes.is_empty() || bar_ms <= 0 {
        return Vec::new();
    }
    // Audit fix: non-monotonic quotes silently produced a grid
    // sized by the last quote alone, dropping later bars and
    // misreporting ages. Refuse the whole frame, as the other bar
    // builders do. Alignment is Euclidean, matching ofi_bars and
    // touch_bars on negative timestamps.
    if quotes.windows(2).any(|w| w[1].time_ms < w[0].time_ms) {
        return Vec::new();
    }
    let t0 = quotes[0].time_ms.div_euclid(bar_ms) * bar_ms;
    let span = (quotes.last().unwrap().time_ms as i128 - t0 as i128) / bar_ms as i128 + 1;
    if span > MAX_BARS as i128 {
        return Vec::new();
    }
    let n = span.max(1) as usize;
    let mut observed = vec![false; n];
    for q in quotes {
        let idx = ((q.time_ms - t0) / bar_ms) as usize;
        if idx < n {
            observed[idx] = true;
        }
    }
    let mut boundary = vec![false; n];
    for w in quotes.windows(2) {
        if w[1].segment != w[0].segment && w[1].time_ms >= t0 {
            let idx = ((w[1].time_ms - t0) / bar_ms) as usize;
            if idx < n {
                boundary[idx] = true;
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut last_q = quotes[0].time_ms;
    let mut qi = 0usize;
    for (i, &obs) in observed.iter().enumerate() {
        let bar_end = t0 + (i as i64 + 1) * bar_ms;
        while qi < quotes.len() && quotes[qi].time_ms < bar_end {
            last_q = quotes[qi].time_ms;
            qi += 1;
        }
        out.push(BarStatus {
            time_ms: t0 + i as i64 * bar_ms,
            observed: obs && !boundary[i],
            segment_boundary: boundary[i],
            quote_age_ms: bar_end - last_q,
        });
    }
    out
}

/// Rolling OLS slope of dmid on signed_vol: lambda and R^2 per bar.
/// `None` where the window is too short or flow variance is zero.
///
/// Windows restart at segment boundaries (N2): a window never spans a
/// feed gap. The regression points for bar `i` are the bars after the
/// most recent `gap_before` bar at or before `i` (the boundary bar
/// itself is excluded, since its `dmid` spans the gap), clipped to the
/// trailing `window` bars.
///
/// The fit is computed from rolling sufficient statistics (counts and
/// raw sums of x, y, x^2, xy, y^2) instead of rescanning the window
/// and allocating two vectors per bar: adding the new bar and dropping
/// the bar that slides out of the window is O(1), and a new segment
/// rebuilds its sums once from the segment start. The centered sums
/// are recovered as Sxx = sum(x^2) - sum(x)^2/n and likewise, so the
/// values agree with the direct per-window computation to
/// floating-point rounding (1e-9 on lambda and R^2, verified against
/// an independent direct implementation on the same replay).
pub fn kyle_lambda(bars: &[FlowBar], window: usize) -> Vec<Option<(f64, f64)>> {
    if window == 0 {
        // A zero window holds no regression points for any bar.
        return vec![None; bars.len()];
    }
    // seg_start[i] = index of the first regression point of bar i's
    // segment: one past the latest boundary bar, or 0.
    let mut seg_start = vec![0usize; bars.len()];
    let mut cur = 0usize;
    for (i, b) in bars.iter().enumerate() {
        if b.gap_before {
            cur = i + 1;
        }
        seg_start[i] = cur;
    }
    let mut out = Vec::with_capacity(bars.len());
    // Rolling sums over the current window [win_start, i].
    let mut n = 0usize;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    let mut win_start = 0usize;
    let mut seg = 0usize;
    for i in 0..bars.len() {
        let start = (i + 1).saturating_sub(window).max(seg_start[i]);
        if i == 0 || seg_start[i] != seg {
            // New segment (or first bar): rebuild from the segment
            // start; the window never carries sums across a gap.
            seg = seg_start[i];
            n = 0;
            sx = 0.0;
            sy = 0.0;
            sxx = 0.0;
            sxy = 0.0;
            syy = 0.0;
            win_start = start;
            for b in &bars[start..i + 1] {
                add_bar(&mut n, &mut sx, &mut sy, &mut sxx, &mut sxy, &mut syy, b);
            }
        } else {
            // Slide by one bar: drop the bar leaving the window, if
            // any, and add the new bar.
            if start > win_start {
                drop_bar(
                    &mut n,
                    &mut sx,
                    &mut sy,
                    &mut sxx,
                    &mut sxy,
                    &mut syy,
                    &bars[win_start],
                );
                win_start = start;
            }
            add_bar(
                &mut n, &mut sx, &mut sy, &mut sxx, &mut sxy, &mut syy, &bars[i],
            );
        }
        out.push(ols_from_sums(n, sx, sy, sxx, sxy, syy));
    }
    out
}

/// Add one bar to the rolling OLS sums.
fn add_bar(
    n: &mut usize,
    sx: &mut f64,
    sy: &mut f64,
    sxx: &mut f64,
    sxy: &mut f64,
    syy: &mut f64,
    b: &FlowBar,
) {
    *n += 1;
    *sx += b.signed_vol;
    *sy += b.dmid;
    *sxx += b.signed_vol * b.signed_vol;
    *sxy += b.signed_vol * b.dmid;
    *syy += b.dmid * b.dmid;
}

/// Remove one bar from the rolling OLS sums.
fn drop_bar(
    n: &mut usize,
    sx: &mut f64,
    sy: &mut f64,
    sxx: &mut f64,
    sxy: &mut f64,
    syy: &mut f64,
    b: &FlowBar,
) {
    *n -= 1;
    *sx -= b.signed_vol;
    *sy -= b.dmid;
    *sxx -= b.signed_vol * b.signed_vol;
    *sxy -= b.signed_vol * b.dmid;
    *syy -= b.dmid * b.dmid;
}

/// OLS slope and R^2 from rolling sums, with the same acceptance
/// rules as the direct per-window computation: `None` below 10
/// points or when either variance is zero.
///
/// The zero-variance test is scale-aware. A flat decimal series
/// (signed_vol 0.1 and dmid 0.1 on every bar) does not center to
/// exactly zero through the raw sums: cancellation leaves a small
/// positive residue, and the old `cxx <= 0.0` test accepted it,
/// reporting a lambda fitted to rounding noise. The centered sum
/// must now exceed 1e-12 of the raw second-moment scale of its own
/// series, which is the level below which the raw-sum cancellation
/// error (a few ulps of that scale, accumulated over the rolling
/// window) can account for the whole centered sum. In relative
/// terms a series whose standard deviation is under about 1e-6 of
/// its root-mean-square level is treated as flat, at any offset:
/// constant flow at 0.1, at 0.2, and at 1e6 all return `None`,
/// while a genuinely varying series, including one varying around
/// a large offset, clears the guard by orders of magnitude.
pub(crate) fn ols_from_sums(
    n: usize,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
) -> Option<(f64, f64)> {
    if n < 10 {
        return None;
    }
    let nf = n as f64;
    let cxx = sxx - sx * sx / nf;
    let cxy = sxy - sx * sy / nf;
    let cyy = syy - sy * sy / nf;
    let x_scale = sxx.abs().max(sx * sx / nf);
    let y_scale = syy.abs().max(sy * sy / nf);
    if !cxx.is_finite() || !cyy.is_finite() || cxx <= 1e-12 * x_scale || cyy <= 1e-12 * y_scale {
        return None;
    }
    let lambda = cxy / cxx;
    let r2 = (cxy * cxy) / (cxx * cyy);
    Some((lambda, r2))
}

/// Per-event OFI contribution, Cont-Kukanov-Stoikov (2014).
/// First event contributes 0 (no previous quote). The first quote
/// of a new acquisition segment also contributes 0: it has no
/// predecessor inside its segment, and comparing it against the
/// last quote of the previous segment would book the whole
/// resync book change as order flow. Within one segment events are
/// raw consecutive-quote comparisons, so the first event after a
/// feed outage that was not marked with a new segment still spans
/// the gap; `ofi_bars` resets that contribution when aggregating
/// onto a bar grid.
pub fn ofi_events(quotes: &[Quote]) -> Vec<f64> {
    let mut out = Vec::with_capacity(quotes.len());
    for (i, q) in quotes.iter().enumerate() {
        if i == 0 {
            out.push(0.0);
            continue;
        }
        let p = &quotes[i - 1];
        if q.segment != p.segment {
            out.push(0.0);
            continue;
        }
        out.push(ofi_event(p, q));
    }
    out
}

/// Cont-Kukanov-Stoikov OFI contribution of one quote against its
/// predecessor inside the same segment. Shared by the batch
/// `ofi_events` and the streaming engine so both paths book
/// identical flow for identical quotes.
pub(crate) fn ofi_event(p: &Quote, q: &Quote) -> f64 {
    let mut e = 0.0;
    if q.bid_px > p.bid_px {
        e += q.bid_sz;
    } else if q.bid_px < p.bid_px {
        e -= p.bid_sz;
    } else {
        e += q.bid_sz - p.bid_sz;
    }
    if q.ask_px < p.ask_px {
        e -= q.ask_sz;
    } else if q.ask_px > p.ask_px {
        e += p.ask_sz;
    } else {
        e -= q.ask_sz - p.ask_sz;
    }
    e
}

/// One OFI bar: (bar start ms, OFI sum, last mid, last spread, last
/// imbalance).
pub type OfiBar = (i64, f64, f64, f64, f64);

/// What went wrong while building fixed-length OFI bars. Invalid
/// configuration or input is a typed error, never a silently empty
/// frame: an empty frame and a failed frame used to be
/// indistinguishable, so callers could not tell thin data from a
/// bad bar size or a broken quote stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BarError {
    /// No quotes were supplied, so no bar grid exists.
    EmptyInput,
    /// The bar size must be positive; zero or negative sizes cannot
    /// partition time.
    InvalidBarSize { bar_ms: i64 },
    /// One OFI event per quote is required; a shorter or longer
    /// event slice cannot be aligned to the quotes.
    MismatchedEvents { quotes: usize, events: usize },
    /// Quote timestamps must be nondecreasing. A later quote earlier
    /// than its predecessor puts its bar offset before the grid
    /// start, which previously cast silently to `usize`.
    NonMonotonic {
        index: usize,
        previous: i64,
        current: i64,
    },
    /// A bar timestamp could not be computed without overflowing or
    /// underflowing i64.
    TimestampOverflow { time_ms: i64 },
    /// The quote span implies more bars than `MAX_BARS` at this bar
    /// size; materializing the grid would allocate without bound.
    TooManyBars { bars: u64 },
}

impl std::fmt::Display for BarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BarError::EmptyInput => write!(f, "no quotes supplied for OFI bars"),
            BarError::InvalidBarSize { bar_ms } => {
                write!(f, "bar size must be positive, got {bar_ms} ms")
            }
            BarError::MismatchedEvents { quotes, events } => write!(
                f,
                "OFI event count {events} does not match quote count {quotes}"
            ),
            BarError::NonMonotonic {
                index,
                previous,
                current,
            } => write!(
                f,
                "quote timestamps are not nondecreasing at index {index}: {previous} then {current}"
            ),
            BarError::TimestampOverflow { time_ms } => {
                write!(f, "bar timestamp overflows i64 near {time_ms}")
            }
            BarError::TooManyBars { bars } => {
                write!(f, "bar grid of {bars} bars exceeds the cap")
            }
        }
    }
}

impl std::error::Error for BarError {}

/// Aggregate per-event OFI into fixed-length bars (bar_ms milliseconds).
/// Returns (bar start ms, ofi sum, last mid, last spread, last imbalance).
///
/// Bars with no quotes carry forward the most recently *observed* quote's
/// mid, spread and imbalance with zero OFI. The incoming quote is never
/// used to backfill bars it arrived after, so prefix bars are unaffected
/// by quotes appended later.
///
/// The first quote after one or more unobserved bars opens a new
/// segment: its event compares against the last pre-outage quote, so
/// it would attribute the whole outage liquidity change to the
/// recovery bar. That contribution is reset to zero, mirroring the
/// boundary-bar exclusion in `kyle_lambda`; later quotes in the same
/// bar count normally. Without the reset, the cross-gap event would
/// enter the first rolling window that gap censoring admits, since
/// the recovery bar itself counts as observed (issue #120).
///
/// The same reset applies when the quote's acquisition segment
/// differs from the previous quote's, even when no bar was empty:
/// a resync can recover inside the same bar, or in the very next
/// bar, and the book change across the boundary is still not order
/// flow. The reset is applied here as well as in `ofi_events`, so
/// an event slice computed without segment knowledge cannot leak a
/// cross-boundary contribution into a bar. Later quotes of the new
/// segment count normally, including later quotes in the recovery
/// bar itself.
///
/// Returns `Err` on empty input, a non-positive bar size, an event
/// slice whose length differs from the quotes, non-monotonic quote
/// timestamps, or a bar timestamp that would overflow i64.
pub fn ofi_bars(quotes: &[Quote], events: &[f64], bar_ms: i64) -> Result<Vec<OfiBar>, BarError> {
    if quotes.is_empty() {
        return Err(BarError::EmptyInput);
    }
    if bar_ms <= 0 {
        return Err(BarError::InvalidBarSize { bar_ms });
    }
    if events.len() != quotes.len() {
        return Err(BarError::MismatchedEvents {
            quotes: quotes.len(),
            events: events.len(),
        });
    }
    for (i, w) in quotes.windows(2).enumerate() {
        if w[1].time_ms < w[0].time_ms {
            return Err(BarError::NonMonotonic {
                index: i + 1,
                previous: w[0].time_ms,
                current: w[1].time_ms,
            });
        }
    }
    // Euclidean alignment: truncation toward zero put negative
    // timestamps on a different grid than touch_bars, flow_bars
    // and the sampling boundaries, so series that claim to share
    // the ofi_bars grid disagreed before the epoch. Positive
    // timestamps, including every recorded session, are unchanged.
    let t0 = quotes[0].time_ms.div_euclid(bar_ms) * bar_ms;
    let mut bars: Vec<OfiBar> = Vec::new();
    let mut prev = &quotes[0];
    let mut prev_idx: Option<usize> = None;
    for (q, e) in quotes.iter().zip(events.iter()) {
        let bar_start = q.time_ms.div_euclid(bar_ms) * bar_ms;
        let offset = bar_start
            .checked_sub(t0)
            .ok_or(BarError::TimestampOverflow { time_ms: q.time_ms })?;
        if offset < 0 {
            return Err(BarError::TimestampOverflow { time_ms: q.time_ms });
        }
        let idx = (offset / bar_ms) as usize;
        if idx >= MAX_BARS {
            return Err(BarError::TooManyBars {
                bars: idx as u64 + 1,
            });
        }
        while bars.len() <= idx {
            let bar_time = t0
                .checked_add(
                    (bars.len() as i64)
                        .checked_mul(bar_ms)
                        .ok_or(BarError::TimestampOverflow { time_ms: q.time_ms })?,
                )
                .ok_or(BarError::TimestampOverflow { time_ms: q.time_ms })?;
            bars.push((bar_time, 0.0, prev.mid(), prev.spread(), prev.imbalance()));
        }
        // Segment reset: an empty bar between the previous quote's
        // bar and this one means this quote is the first observation
        // after an outage, and its event spans the gap. A change of
        // acquisition segment resets for the same reason even with
        // no empty bar: the previous quote belongs to a different
        // book observation, so the event compares across a resync.
        // `prev` is the previous quote here (it is only reassigned
        // below), and on the first quote `prev_idx` is `None`.
        let contribution = match prev_idx {
            Some(p) if idx > p + 1 || q.segment != prev.segment => 0.0,
            _ => *e,
        };
        let row = &mut bars[idx];
        row.1 += contribution;
        row.2 = q.mid();
        row.3 = q.spread();
        row.4 = q.imbalance();
        prev = q;
        prev_idx = Some(idx);
    }
    Ok(bars)
}

/// Per-bar touch statistics on the `ofi_bars` grid (same `t0`
/// alignment and bar count).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchBar {
    pub time_ms: i64,
    /// Mean touch depth over the quotes observed in this bar: the
    /// mean of (bid_sz + ask_sz) / 2. Empty bars carry the last
    /// observed value, exactly as `ofi_bars` carries the last
    /// observed mid, spread and imbalance.
    pub depth_mean: f64,
    /// Microprice displacement of the bar's last quote:
    /// (microprice - mid) / spread, where the microprice weights
    /// each side's price by the opposite side's size. Zero when the
    /// spread or the touch depth is zero. Empty bars carry the last
    /// observed value.
    pub micro_disp: f64,
    /// Quotes observed inside this bar (0 for empty bars).
    pub n_quotes: usize,
}

/// Touch depth, microprice displacement and quote counts per bar.
/// Only touch-accessible fields are used, so the series is
/// computable from archived quote data. Prefix-invariant: appending
/// a later quote never changes an already-emitted bar.
pub fn touch_bars(quotes: &[Quote], bar_ms: i64) -> Vec<TouchBar> {
    if quotes.is_empty() || bar_ms <= 0 {
        return Vec::new();
    }
    // Audit fix: non-monotonic quotes used to cast a negative bar
    // offset to a huge usize index and allocate without bound.
    // Refuse the whole frame, matching ofi_bars' typed refusal.
    if quotes.windows(2).any(|w| w[1].time_ms < w[0].time_ms) {
        return Vec::new();
    }
    let t0 = quotes[0].time_ms.div_euclid(bar_ms) * bar_ms;
    let mut bars: Vec<TouchBar> = Vec::new();
    let mut prev = &quotes[0];
    for q in quotes {
        let b = q.time_ms.div_euclid(bar_ms) * bar_ms - t0;
        let idx = b as usize / bar_ms as usize;
        if idx >= MAX_BARS {
            return Vec::new();
        }
        while bars.len() <= idx {
            bars.push(TouchBar {
                time_ms: t0 + bars.len() as i64 * bar_ms,
                depth_mean: (prev.bid_sz + prev.ask_sz) / 2.0,
                micro_disp: micro_disp(prev),
                n_quotes: 0,
            });
        }
        let row = &mut bars[idx];
        // Running mean of the bar's quote depths.
        let depth = (q.bid_sz + q.ask_sz) / 2.0;
        let n = row.n_quotes as f64;
        row.depth_mean = (row.depth_mean * n + depth) / (n + 1.0);
        row.micro_disp = micro_disp(q);
        row.n_quotes += 1;
        prev = q;
    }
    bars
}

/// (microprice - mid) / spread for one quote; 0 when the spread or
/// the touch depth is zero, so a crossed or empty book never yields
/// a garbage ratio.
pub(crate) fn micro_disp(q: &Quote) -> f64 {
    let tot = q.bid_sz + q.ask_sz;
    let spread = q.spread();
    if tot == 0.0 || spread == 0.0 {
        return 0.0;
    }
    let micro = (q.ask_px * q.bid_sz + q.bid_px * q.ask_sz) / tot;
    (micro - q.mid()) / spread
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_sided(n: usize) -> Vec<Trade> {
        (0..n)
            .map(|i| Trade {
                time_ms: i as i64,
                price: 0.0,
                qty: 1.0,
                is_buyer_maker: false,
            })
            .collect()
    }

    fn balanced(n: usize) -> Vec<Trade> {
        (0..n)
            .map(|i| Trade {
                time_ms: i as i64,
                price: 0.0,
                qty: 1.0,
                is_buyer_maker: i % 2 == 0,
            })
            .collect()
    }

    #[test]
    fn vpin_high_on_toxic_flow() {
        let toxic = vpin(&volume_buckets(&one_sided(1000), 50), 50);
        let clean = vpin(&volume_buckets(&balanced(1000), 50), 50);
        let vt = toxic.last().unwrap().1;
        let vc = clean.last().unwrap().1;
        assert!(
            (vt - 1.0).abs() < 1e-9,
            "one-sided flow must give VPIN 1, got {vt}"
        );
        assert!(vc < 0.3, "balanced flow must give low VPIN, got {vc}");
        assert!(vt > vc);
    }

    #[test]
    fn vpin_partial_window() {
        let b = volume_buckets(&one_sided(100), 10);
        let v = vpin(&b, 50);
        assert_eq!(v.len(), 10);
        assert!((v[0].1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn volume_buckets_sized_rejects_non_finite_bucket_vol() {
        let trades = one_sided(100);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            assert!(
                volume_buckets_sized(&trades, bad).is_empty(),
                "bucket_vol {bad} must yield no buckets"
            );
        }
        assert!(!volume_buckets_sized(&trades, 10.0).is_empty());
    }

    #[test]
    fn vpin_empty() {
        assert!(volume_buckets(&[], 50).is_empty());
        assert!(vpin(&[], 50).is_empty());
    }

    #[test]
    fn bucket_boundary_split() {
        // 3 trades of qty 1, 2 buckets of V=1.5: first bucket gets 1.5
        let t: Vec<Trade> = (0..3)
            .map(|i| Trade {
                time_ms: i,
                price: 0.0,
                qty: 1.0,
                is_buyer_maker: false,
            })
            .collect();
        let b = volume_buckets(&t, 2);
        assert_eq!(b.len(), 2);
        assert!((b[0].buy_vol - 1.5).abs() < 1e-9);
        assert!((b[1].buy_vol - 1.5).abs() < 1e-9);
    }

    #[test]
    fn kyle_lambda_sign_and_scale() {
        // dmid = 2 * signed_vol exactly
        let bars: Vec<FlowBar> = (0..60)
            .map(|i| {
                let x = (i as f64 - 30.0) / 10.0;
                FlowBar {
                    time_ms: i,
                    signed_vol: x,
                    dmid: 2.0 * x,
                    gap_before: false,
                }
            })
            .collect();
        let lam = kyle_lambda(&bars, 60);
        let (l, r2) = lam.last().unwrap().unwrap();
        assert!((l - 2.0).abs() < 1e-9, "got {l}");
        assert!((r2 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn kyle_lambda_none_on_flat_flow() {
        let bars: Vec<FlowBar> = (0..60)
            .map(|i| FlowBar {
                time_ms: i,
                signed_vol: 1.0,
                dmid: i as f64 * 0.01,
                gap_before: false,
            })
            .collect();
        assert!(kyle_lambda(&bars, 60).last().unwrap().is_none());
    }

    #[test]
    fn n2_bar_status_counts_unobserved_bars() {
        // Quotes every 10 s, then a 920.1 s hole, then every 10 s again.
        // The hole spans exactly 91 empty 10 s bars (grid bars 11..=101).
        let mut quotes = Vec::new();
        for k in 0..=10 {
            quotes.push(q(k * 10_000, 100.0, 1.0, 100.1, 1.0));
        }
        for k in 0..=10 {
            quotes.push(q(1_020_100 + k * 10_000, 100.0, 1.0, 100.1, 1.0));
        }
        let st = bar_status(&quotes, 10_000);
        assert_eq!(st.len(), 113);
        assert_eq!(st.iter().filter(|s| !s.observed).count(), 91);
        assert!(st[10].observed && !st[11].observed);
        assert!(!st[101].observed && st[102].observed);
        // Quote age grows across the hole and resets at the first
        // post-gap bar.
        assert!(st[101].quote_age_ms > st[11].quote_age_ms);
        assert!(st[102].quote_age_ms < 10_000);
    }

    #[test]
    fn n2_kyle_window_restarts_at_segment_boundary() {
        // Pre-gap slope 2, a flagged boundary bar, post-gap slope 5.
        // The rolling OLS must never mix the two segments.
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
        assert!(lam[24].is_none(), "only 9 post-gap bars so far");
        let (l_post, _) = lam[25].unwrap();
        assert!((l_post - 5.0).abs() < 1e-9, "post-gap lambda {l_post}");
    }

    fn q(t: i64, bp: f64, bq: f64, ap: f64, aq: f64) -> Quote {
        qs(t, 0, bp, bq, ap, aq)
    }

    fn qs(t: i64, segment: u32, bp: f64, bq: f64, ap: f64, aq: f64) -> Quote {
        Quote {
            time_ms: t,
            bid_px: bp,
            bid_sz: bq,
            ask_px: ap,
            ask_sz: aq,
            segment,
        }
    }

    #[test]
    fn ofi_known_sequence() {
        let qs = vec![
            q(0, 100.0, 5.0, 100.1, 4.0),
            q(1, 100.1, 3.0, 100.1, 4.0), // bid up -> +3.0
            q(2, 100.1, 3.0, 100.0, 6.0), // ask down -> -6.0
            q(3, 100.1, 4.0, 100.0, 6.0), // bid same -> +1.0
        ];
        let e = ofi_events(&qs);
        assert_eq!(e[0], 0.0);
        assert!((e[1] - 3.0).abs() < 1e-9);
        assert!((e[2] + 6.0).abs() < 1e-9);
        assert!((e[3] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn ofi_bars_aggregate() {
        let qs: Vec<Quote> = (0..100)
            .map(|i| q(i * 1000, 100.0, 5.0, 100.1, 4.0))
            .collect();
        let e = ofi_events(&qs);
        let bars = ofi_bars(&qs, &e, 10_000).expect("valid fixture");
        assert_eq!(bars.len(), 10);
        assert!(bars.iter().all(|b| b.1.abs() < 1e-9));
    }

    #[test]
    fn ofi_bars_gap_carries_last_observed_quote() {
        // Quotes at 0s (mid 100) and 30s (mid 110): the empty 10s and 20s
        // bars must carry the 0s quote, never the future 30s quote.
        let qs = vec![
            q(0, 99.95, 6.0, 100.05, 4.0),
            q(30_000, 109.9, 3.0, 110.1, 7.0),
        ];
        let e = ofi_events(&qs);
        let bars = ofi_bars(&qs, &e, 10_000).expect("valid fixture");
        assert_eq!(bars.len(), 4);
        for b in &bars[1..3] {
            assert!(
                (b.2 - 100.0).abs() < 1e-9,
                "empty bar mid must come from the 0s quote, got {}",
                b.2
            );
            assert!(
                (b.3 - 0.1).abs() < 1e-9,
                "empty bar spread must come from the 0s quote"
            );
            assert!(
                (b.4 - 0.2).abs() < 1e-9,
                "empty bar imbalance must come from the 0s quote"
            );
            assert!(b.1.abs() < 1e-9, "empty bar OFI must be zero");
        }
        assert!((bars[3].2 - 110.0).abs() < 1e-9);
        assert!(e[1].abs() > 1e-9, "fixture event must be nonzero");
        assert!(
            bars[3].1.abs() < 1e-9,
            "the 30s quote opens a new segment, so its cross-gap event is reset"
        );
        assert!(bars[0].1.abs() < 1e-9);
    }

    #[test]
    fn ofi_bars_prefix_invariant_to_appended_quote() {
        // Appending a later quote must not change any already-emitted bar.
        // With quotes at 0s and 30s, a third quote at 60s must leave the
        // first four bars exactly as they were.
        let qs = vec![
            q(0, 99.95, 6.0, 100.05, 4.0),
            q(30_000, 109.9, 3.0, 110.1, 7.0),
            q(60_000, 119.95, 2.0, 120.05, 8.0),
        ];
        let e = ofi_events(&qs);
        let before = ofi_bars(&qs[..2], &e[..2], 10_000).expect("valid fixture");
        let after = ofi_bars(&qs, &e, 10_000).expect("valid fixture");
        assert_eq!(before.len(), 4);
        assert_eq!(before, after[..4]);
    }

    #[test]
    fn ofi_bars_mid_session_gap() {
        // Gap between the 10s and 40s quotes: the 20s/30s bars carry the
        // 10s quote; the 40s event lands in the 40s bar only.
        let qs = vec![
            q(0, 99.95, 6.0, 100.05, 4.0),
            q(10_000, 100.95, 6.0, 101.05, 4.0),
            q(40_000, 104.95, 2.0, 105.05, 8.0),
        ];
        let e = ofi_events(&qs);
        let bars = ofi_bars(&qs, &e, 10_000).expect("valid fixture");
        assert_eq!(bars.len(), 5);
        for b in &bars[2..4] {
            assert!(
                (b.2 - 101.0).abs() < 1e-9,
                "gap bar mid must come from the 10s quote, got {}",
                b.2
            );
            assert!(b.1.abs() < 1e-9);
        }
        assert!((bars[4].2 - 105.0).abs() < 1e-9);
        assert!(e[2].abs() > 1e-9, "fixture event must be nonzero");
        assert!(
            bars[4].1.abs() < 1e-9,
            "the 40s quote opens a new segment, so its cross-gap event is reset"
        );
        assert!((bars[1].1 - e[1]).abs() < 1e-9);
    }

    #[test]
    fn ofi_bars_recovery_segment_resets_cross_gap_event() {
        // Issue #120: a synthetic outage. Ten observed 10s bars, two
        // unobserved bars, then a recovery quote whose book differs
        // sharply from the last pre-outage quote, followed by thirty
        // observed bars. The recovery bar counts as observed, so the
        // first 30-bar window gap censoring admits is recovery..+29;
        // the cross-gap event must not enter it. A second quote in
        // the recovery bar counts normally.
        let mut qs: Vec<Quote> = (0..10)
            .map(|i| q(i * 10_000, 100.0, 5.0, 100.1, 5.0))
            .collect();
        // Recovery bar at 120s: bid up and ask up against the
        // pre-outage quote, a large positive raw event.
        qs.push(q(120_000, 101.0, 50.0, 101.1, 5.0));
        // Second quote in the recovery bar: bid size grows by 2.
        qs.push(q(125_000, 101.0, 52.0, 101.1, 5.0));
        for i in 13..42 {
            qs.push(q(i * 10_000, 101.0, 52.0, 101.1, 5.0));
        }
        let e = ofi_events(&qs);
        assert!(e[10] > 40.0, "cross-gap raw event is large: {}", e[10]);
        let bars = ofi_bars(&qs, &e, 10_000).expect("valid fixture");
        assert_eq!(bars.len(), 42);
        assert!(
            (bars[12].1 - 2.0).abs() < 1e-9,
            "recovery bar keeps only the within-segment event, got {}",
            bars[12].1
        );
        // First eligible 30-bar window after the gap: bars 12..=41.
        let window_sum: f64 = bars[12..=41].iter().map(|b| b.1).sum();
        assert!(
            (window_sum - 2.0).abs() < 1e-9,
            "cross-gap OFI leaked into the first eligible window: {window_sum}"
        );
    }

    #[test]
    fn audit_segment_recovery_bar_ofi_is_zero() {
        // Audit fixture: quote at 900 ms (bid 100 x 1, ask 103),
        // then the first quote of segment 1 at 1050 ms (bid 101 x 20,
        // ask 103), on a 1 s bar grid. Read as one continuous book
        // the bid step up would book +20 of OFI into the recovery
        // bar; across a segment boundary it must book zero.
        let quotes = vec![
            qs(900, 0, 100.0, 1.0, 103.0, 1.0),
            qs(1_050, 1, 101.0, 20.0, 103.0, 1.0),
        ];
        let events = ofi_events(&quotes);
        assert_eq!(events, vec![0.0, 0.0]);
        let bars = ofi_bars(&quotes, &events, 1_000).expect("valid fixture");
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[1].0, 1_000);
        assert_eq!(bars[1].1, 0.0, "recovery bar OFI must be 0, not +20");
        // The reset also holds for an event slice computed without
        // segment knowledge: ofi_bars applies it itself.
        let naive = ofi_bars(&quotes, &[0.0, 20.0], 1_000).expect("valid fixture");
        assert_eq!(naive[1].1, 0.0);
        // The recovery bar is a segment boundary, not fully observed,
        // so no window requiring observed bars crosses into it.
        let status = bar_status(&quotes, 1_000);
        assert!(status[0].observed && !status[0].segment_boundary);
        assert!(!status[1].observed && status[1].segment_boundary);
    }

    #[test]
    fn audit_segment_same_bar_recovery_ofi_is_zero() {
        // Recovery inside the same 1 s bar as the pre-outage quote,
        // then a second quote of the new segment in that bar. The
        // cross-boundary contribution is zero; the within-segment
        // bid size growth of 2 counts normally.
        let quotes = vec![
            qs(100, 0, 100.0, 1.0, 103.0, 1.0),
            qs(900, 1, 101.0, 20.0, 103.0, 1.0),
            qs(950, 1, 101.0, 22.0, 103.0, 1.0),
        ];
        let events = ofi_events(&quotes);
        assert_eq!(events, vec![0.0, 0.0, 2.0]);
        let bars = ofi_bars(&quotes, &events, 1_000).expect("valid fixture");
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].1, 2.0);
        let status = bar_status(&quotes, 1_000);
        assert_eq!(status.len(), 1);
        assert!(!status[0].observed && status[0].segment_boundary);
    }

    #[test]
    fn audit_segment_separated_bar_recovery_ofi_is_zero() {
        // Recovery two bars later, with an empty bar between: both
        // the empty-bar rule and the segment rule reset the event,
        // and bar_status tells the empty bar apart from the
        // boundary bar.
        let quotes = vec![
            qs(900, 0, 100.0, 1.0, 103.0, 1.0),
            qs(2_500, 1, 101.0, 20.0, 103.0, 1.0),
            qs(3_500, 1, 101.0, 20.0, 103.0, 1.0),
        ];
        let events = ofi_events(&quotes);
        assert_eq!(events, vec![0.0, 0.0, 0.0]);
        let bars = ofi_bars(&quotes, &events, 1_000).expect("valid fixture");
        assert_eq!(bars.len(), 4);
        assert_eq!(bars[2].1, 0.0, "recovery bar OFI must be 0, not +20");
        let status = bar_status(&quotes, 1_000);
        assert!(status[0].observed && !status[0].segment_boundary);
        assert!(!status[1].observed && !status[1].segment_boundary);
        assert!(!status[2].observed && status[2].segment_boundary);
        // The next bar of the new segment is fully observed again.
        assert!(status[3].observed && !status[3].segment_boundary);
    }

    #[test]
    fn audit_segment_continuous_control_keeps_ofi() {
        // The audit fixture with both quotes in segment 0: the same
        // book change is genuine flow and keeps its +20, so the
        // segment reset changes nothing on continuous data.
        let quotes = vec![
            qs(900, 0, 100.0, 1.0, 103.0, 1.0),
            qs(1_050, 0, 101.0, 20.0, 103.0, 1.0),
        ];
        let events = ofi_events(&quotes);
        assert_eq!(events, vec![0.0, 20.0]);
        let bars = ofi_bars(&quotes, &events, 1_000).expect("valid fixture");
        assert_eq!(bars[1].1, 20.0);
        let status = bar_status(&quotes, 1_000);
        assert!(status.iter().all(|s| s.observed && !s.segment_boundary));
    }

    #[test]
    fn audit_segment_pre_recovery_book_does_not_change_post_flow() {
        // Changing the pre-recovery book entirely must leave every
        // post-recovery event and bar unchanged: nothing measured
        // after the boundary may depend on the old segment.
        let post = [
            qs(1_050, 1, 101.0, 20.0, 103.0, 1.0),
            qs(1_100, 1, 101.0, 25.0, 103.0, 1.0),
        ];
        let mut a = vec![qs(900, 0, 100.0, 1.0, 103.0, 1.0)];
        a.extend_from_slice(&post);
        let mut b = vec![qs(900, 0, 50.0, 999.0, 51.0, 888.0)];
        b.extend_from_slice(&post);
        let ea = ofi_events(&a);
        let eb = ofi_events(&b);
        assert_eq!(ea[1..], eb[1..]);
        assert_eq!(ea[1..], [0.0, 5.0]);
        let bars_a = ofi_bars(&a, &ea, 1_000).expect("valid fixture");
        let bars_b = ofi_bars(&b, &eb, 1_000).expect("valid fixture");
        assert_eq!(bars_a[1], bars_b[1]);
        assert_eq!(bars_a[1].1, 5.0);
    }

    #[test]
    fn audit_bucket_splitter_unrepresentable_expansion_terminates() {
        // Quantity 1e17 against a bucket of 1.0, and quantity 1
        // against a bucket of 1e-17: both used to loop without
        // progress. Both are now rejected whole, with no buckets
        // and no unbounded allocation.
        let huge = [Trade {
            time_ms: 0,
            price: 100.0,
            qty: 1e17,
            is_buyer_maker: false,
        }];
        assert!(volume_buckets_sized(&huge, 1.0).is_empty());
        let unit = [Trade {
            time_ms: 0,
            price: 100.0,
            qty: 1.0,
            is_buyer_maker: false,
        }];
        assert!(volume_buckets_sized(&unit, 1e-17).is_empty());
        // A finite expansion past the cap is also rejected whole
        // rather than truncated to the cap.
        let over_cap = [Trade {
            time_ms: 0,
            price: 100.0,
            qty: (MAX_BUCKETS_PER_EXPANSION + 1) as f64,
            is_buyer_maker: false,
        }];
        assert!(volume_buckets_sized(&over_cap, 1.0).is_empty());
        // Ordinary splits are unchanged: 100 unit buys in buckets
        // of 10 give 10 buckets of pure buy imbalance.
        let ordinary = volume_buckets_sized(&one_sided(100), 10.0);
        assert_eq!(ordinary.len(), 10);
        assert!(ordinary
            .iter()
            .all(|b| b.buy_vol == 10.0 && b.sell_vol == 0.0 && b.imbalance == 1.0));
    }

    #[test]
    fn audit_live_vpin_unrepresentable_trade_is_skipped_whole() {
        // The same two fixtures through the live estimator: the
        // offending trade is skipped with state unchanged, and a
        // later ordinary trade still feeds normally.
        let mut est = LiveVpin::new(1.0, 20);
        est.feed(&[Trade {
            time_ms: 0,
            price: 100.0,
            qty: 1e17,
            is_buyer_maker: false,
        }]);
        assert_eq!(est.completed(), 0);
        assert_eq!(est.partial_fill(), 0.0);
        assert!(est.vpin().is_nan());
        est.feed(&[Trade {
            time_ms: 1,
            price: 100.0,
            qty: 1.0,
            is_buyer_maker: false,
        }]);
        assert_eq!(est.completed(), 1);
        assert_eq!(est.vpin(), 1.0);

        let mut tiny = LiveVpin::new(1e-17, 20);
        tiny.feed(&[Trade {
            time_ms: 0,
            price: 100.0,
            qty: 1.0,
            is_buyer_maker: false,
        }]);
        assert_eq!(tiny.completed(), 0);
        assert_eq!(tiny.partial_fill(), 0.0);
        assert!(tiny.vpin().is_nan());
    }

    #[test]
    fn audit_kyle_flat_decimal_flow_is_none() {
        // Flat decimal flow: the centered sums are pure cancellation
        // residue, not variance, at 0.1, at 0.2, and at a large
        // offset. All must return None.
        for level in [0.1, 0.2, 1_000_000.1] {
            let bars: Vec<FlowBar> = (0..10)
                .map(|i| FlowBar {
                    time_ms: i,
                    signed_vol: level,
                    dmid: level,
                    gap_before: false,
                })
                .collect();
            assert!(
                kyle_lambda(&bars, 10).last().unwrap().is_none(),
                "flat flow at {level} must give no lambda"
            );
        }
        // Near-constant around a large offset: alternating
        // 1e6 - 0.1 and 1e6 + 0.1 against a genuinely varying dmid
        // is still flat at the scale of its own level.
        let bars: Vec<FlowBar> = (0..10)
            .map(|i| FlowBar {
                time_ms: i,
                signed_vol: 1_000_000.0 + if i % 2 == 0 { -0.1 } else { 0.1 },
                dmid: i as f64 * 0.01,
                gap_before: false,
            })
            .collect();
        assert!(kyle_lambda(&bars, 10).last().unwrap().is_none());
    }

    #[test]
    fn audit_kyle_genuinely_varying_flow_still_some() {
        // Genuine variation around a large offset clears the
        // scale-aware guard: signed_vol steps of 1000 around 1e6
        // with dmid twice the step count gives lambda 0.002.
        let bars: Vec<FlowBar> = (0..10)
            .map(|i| FlowBar {
                time_ms: i,
                signed_vol: 1_000_000.0 + i as f64 * 1_000.0,
                dmid: 2.0 * i as f64,
                gap_before: false,
            })
            .collect();
        let (lambda, r2) = kyle_lambda(&bars, 10).last().unwrap().unwrap();
        assert!((lambda - 0.002).abs() < 1e-9, "got {lambda}");
        assert!((r2 - 1.0).abs() < 1e-9, "got {r2}");
        // Genuine small-decimal variation also clears it.
        let bars: Vec<FlowBar> = (0..10)
            .map(|i| FlowBar {
                time_ms: i,
                signed_vol: 0.1 * (i as f64 + 1.0),
                dmid: 0.2 * (i as f64 + 1.0),
                gap_before: false,
            })
            .collect();
        let (lambda, _) = kyle_lambda(&bars, 10).last().unwrap().unwrap();
        assert!((lambda - 2.0).abs() < 1e-9, "got {lambda}");
    }

    /// H1 fixture helpers: a deterministic trade stream with
    /// increasing times, mixed sides and straddling quantities.
    fn h1_trades() -> Vec<Trade> {
        // Fixed-seed xorshift; no randomness at test time.
        let mut s: u64 = 0x9E3779B97F4A7C15;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as f64) / (u64::MAX as f64)
        };
        (0..500)
            .map(|i| Trade {
                time_ms: i as i64 * 37,
                price: 100.0,
                qty: 0.01 + 0.49 * rnd(),
                is_buyer_maker: rnd() < 0.5,
            })
            .collect()
    }

    fn h1_offline(trades: &[Trade], bucket_vol: f64, window: usize) -> (Vec<Bucket>, f64) {
        let buckets = volume_buckets_sized(trades, bucket_vol);
        let v = vpin(&buckets, window)
            .last()
            .map(|(_, x)| *x)
            .unwrap_or(f64::NAN);
        (buckets, v)
    }

    fn assert_buckets_close(a: &[Bucket], b: &[Bucket]) {
        assert_eq!(a.len(), b.len(), "bucket counts differ");
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x.buy_vol - y.buy_vol).abs() < 1e-12);
            assert!((x.sell_vol - y.sell_vol).abs() < 1e-12);
            assert!((x.imbalance - y.imbalance).abs() < 1e-12);
            assert_eq!(x.time_ms, y.time_ms);
        }
    }

    #[test]
    fn stage3_toxicflow_1_live_vpin_known_answer() {
        // Bucket volume 1.0, window 20. Hand-computed:
        // buy 0.5 + buy 0.5 -> bucket 1, imbalance 1.0, VPIN 1.0.
        let mut est = LiveVpin::new(1.0, 20);
        assert!(est.vpin().is_nan());
        assert_eq!(est.completed(), 0);
        est.feed(&[
            Trade {
                time_ms: 0,
                price: 100.0,
                qty: 0.5,
                is_buyer_maker: false,
            },
            Trade {
                time_ms: 1,
                price: 100.0,
                qty: 0.5,
                is_buyer_maker: false,
            },
        ]);
        assert_eq!(est.completed(), 1);
        assert!((est.vpin() - 1.0).abs() < 1e-12);
        // Sell 0.4, buy 0.4, sell 0.2 -> bucket 2: buy 0.4, sell 0.6,
        // imbalance 0.2; VPIN (1.0 + 0.2) / 2 = 0.6.
        est.feed(&[
            Trade {
                time_ms: 2,
                price: 100.0,
                qty: 0.4,
                is_buyer_maker: true,
            },
            Trade {
                time_ms: 3,
                price: 100.0,
                qty: 0.4,
                is_buyer_maker: false,
            },
            Trade {
                time_ms: 4,
                price: 100.0,
                qty: 0.2,
                is_buyer_maker: true,
            },
        ]);
        assert_eq!(est.completed(), 2);
        assert!((est.vpin() - 0.6).abs() < 1e-12);
        // Buy 1.5 straddles: bucket 3 is buy 1.0 (imbalance 1.0) and
        // 0.5 buy stays partial; sell 0.5 then closes bucket 4 at
        // buy 0.5 / sell 0.5, imbalance 0.0.
        // VPIN (1.0 + 0.2 + 1.0 + 0.0) / 4 = 0.55.
        assert!((est.partial_fill() - 0.0).abs() < 1e-12);
        est.feed(&[Trade {
            time_ms: 5,
            price: 100.0,
            qty: 1.5,
            is_buyer_maker: false,
        }]);
        assert_eq!(est.completed(), 3);
        assert!((est.partial_fill() - 0.5).abs() < 1e-12);
        est.feed(&[Trade {
            time_ms: 6,
            price: 100.0,
            qty: 0.5,
            is_buyer_maker: true,
        }]);
        assert_eq!(est.completed(), 4);
        assert!((est.vpin() - 0.55).abs() < 1e-12);
        let imbs: Vec<f64> = est.buckets().iter().map(|b| b.imbalance).collect();
        for (got, want) in imbs.iter().zip([1.0, 0.2, 1.0, 0.0]) {
            assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        }
    }

    #[test]
    fn stage3_toxicflow_1_live_vpin_prefix_stability() {
        // Feeding the same trades in one call, one trade at a time,
        // or in arbitrary chunks must give the same completed buckets
        // and the same VPIN as the offline estimator on each prefix,
        // and already-completed buckets must never change.
        let trades = h1_trades();
        let (offline, offline_vpin) = h1_offline(&trades, 1.0, 20);

        let mut whole = LiveVpin::new(1.0, 20);
        whole.feed(&trades);
        assert_buckets_close(whole.buckets(), &offline);
        assert!((whole.vpin() - offline_vpin).abs() < 1e-12);

        let mut one_by_one = LiveVpin::new(1.0, 20);
        let mut seen: Vec<Bucket> = Vec::new();
        for (i, t) in trades.iter().enumerate() {
            one_by_one.feed(std::slice::from_ref(t));
            // Completed buckets are frozen: the prefix so far matches
            // the offline buckets for that prefix exactly.
            let prefix = &trades[..=i];
            let (off_prefix, off_vpin) = h1_offline(prefix, 1.0, 20);
            assert_buckets_close(one_by_one.buckets(), &off_prefix);
            if off_prefix.is_empty() {
                assert!(one_by_one.vpin().is_nan());
            } else {
                assert!((one_by_one.vpin() - off_vpin).abs() < 1e-12);
            }
            // Nothing already completed may change when more trades
            // arrive: the earlier buckets are a prefix of the new ones.
            assert!(one_by_one.buckets().starts_with(&seen));
            seen = one_by_one.buckets().to_vec();
        }
        assert_buckets_close(one_by_one.buckets(), &offline);
        assert!((one_by_one.vpin() - offline_vpin).abs() < 1e-12);

        // Arbitrary chunk sizes (7, 13, 200, remainder) agree too.
        let mut chunked = LiveVpin::new(1.0, 20);
        let mut at = 0;
        for size in [7usize, 13, 200] {
            chunked.feed(&trades[at..at + size]);
            at += size;
        }
        chunked.feed(&trades[at..]);
        assert_buckets_close(chunked.buckets(), &offline);
        assert!((chunked.vpin() - offline_vpin).abs() < 1e-12);
    }

    #[test]
    fn stage3_toxicflow_1_live_vpin_bucket_continuity_over_ticks() {
        // Simulate the live dashboard's two-second display ticks: the
        // trades of each tick are fed together, and a bucket that is
        // only partly filled at the end of a tick must continue into
        // the next tick instead of being dropped or restarted.
        let trades = h1_trades();
        let (offline, offline_vpin) = h1_offline(&trades, 1.0, 20);
        let mut est = LiveVpin::new(1.0, 20);
        let mut saw_partial_carry = false;
        let mut tick_end = 0i64;
        // Run one tick past the last trade so the tail after the final
        // whole two-second boundary is fed as a last partial tick.
        while tick_end < trades.last().unwrap().time_ms + 2000 {
            let tick: Vec<Trade> = trades
                .iter()
                .filter(|t| t.time_ms > tick_end - 2000 && t.time_ms <= tick_end)
                .copied()
                .collect();
            est.feed(&tick);
            // A tick that ends mid-bucket leaves a partial fill: that
            // bucket is open across the tick boundary and the next
            // tick must keep building on it (proved by the per-tick
            // offline comparison below).
            if (1e-12..1.0 - 1e-12).contains(&est.partial_fill()) {
                saw_partial_carry = true;
            }
            // VPIN after each tick matches the offline VPIN on the
            // trades seen so far (completed buckets only).
            let seen: Vec<Trade> = trades
                .iter()
                .filter(|t| t.time_ms <= tick_end)
                .copied()
                .collect();
            let (off_seen, off_vpin) = h1_offline(&seen, 1.0, 20);
            assert_buckets_close(est.buckets(), &off_seen);
            if off_seen.is_empty() {
                assert!(est.vpin().is_nan());
            } else {
                assert!((est.vpin() - off_vpin).abs() < 1e-12);
            }
            tick_end += 2000;
        }
        assert_buckets_close(est.buckets(), &offline);
        assert!((est.vpin() - offline_vpin).abs() < 1e-12);
        assert!(
            saw_partial_carry,
            "fixture must exercise a bucket spanning a tick boundary"
        );
    }

    // ---- Stage 3 P2: touch-bar statistics -------------------------

    #[test]
    fn stage3_toxicflow_2_touch_bars_known_answer() {
        // Bar 0: two quotes, depths (4+6)/2 = 5 and (8+2)/2 = 5,
        // mean depth 5. Last quote microprice
        // (100.1*8 + 100.0*2)/10 = 100.08 against mid 100.05 and
        // spread 0.1, so displacement +0.3.
        // Bar 1: one quote, depth 10, microprice equals mid, 0.
        // Bar 2: zero sizes, depth 0 and displacement 0 by definition.
        let qs = vec![
            q(0, 100.0, 4.0, 100.1, 6.0),
            q(5_000, 100.0, 8.0, 100.1, 2.0),
            q(10_000, 100.0, 10.0, 100.2, 10.0),
            q(20_000, 100.0, 0.0, 100.1, 0.0),
        ];
        let bars = touch_bars(&qs, 10_000);
        assert_eq!(bars.len(), 3);
        assert!((bars[0].depth_mean - 5.0).abs() < 1e-12);
        assert!((bars[0].micro_disp - 0.3).abs() < 1e-12);
        assert_eq!(bars[0].n_quotes, 2);
        assert!((bars[1].depth_mean - 10.0).abs() < 1e-12);
        assert!(bars[1].micro_disp.abs() < 1e-12);
        assert_eq!(bars[1].n_quotes, 1);
        assert!(bars[2].depth_mean.abs() < 1e-12);
        assert!(bars[2].micro_disp.abs() < 1e-12);
        assert_eq!(bars[2].n_quotes, 1);
    }

    #[test]
    fn stage3_toxicflow_2_touch_bars_gap_carries_last_observed() {
        // Quotes at 0 s and 30 s: the empty 10 s and 20 s bars carry
        // the 0 s quote's depth and displacement with zero quotes.
        let qs = vec![
            q(0, 99.95, 6.0, 100.05, 4.0),
            q(30_000, 109.9, 3.0, 110.1, 7.0),
        ];
        let bars = touch_bars(&qs, 10_000);
        assert_eq!(bars.len(), 4);
        // Bar 0: depth (6+4)/2 = 5; microprice
        // (100.05*6 + 99.95*4)/10 = 100.01 against mid 100.00 and
        // spread 0.1, so displacement +0.1.
        assert!((bars[0].depth_mean - 5.0).abs() < 1e-12);
        assert!((bars[0].micro_disp - 0.1).abs() < 1e-12);
        assert_eq!(bars[0].n_quotes, 1);
        for b in &bars[1..3] {
            assert!((b.depth_mean - 5.0).abs() < 1e-12);
            assert!((b.micro_disp - 0.1).abs() < 1e-12);
            assert_eq!(b.n_quotes, 0);
        }
        // Bar 3: depth (3+7)/2 = 5; microprice
        // (110.1*3 + 109.9*7)/10 = 109.96 against mid 110.00 and
        // spread 0.2, so displacement -0.2.
        assert!((bars[3].depth_mean - 5.0).abs() < 1e-12);
        assert!((bars[3].micro_disp + 0.2).abs() < 1e-12);
        assert_eq!(bars[3].n_quotes, 1);
    }

    #[test]
    fn stage3_toxicflow_2_touch_bars_prefix_invariant_to_appended_quote() {
        // Appending a later quote must not change any already-emitted
        // bar: same bar count alignment as `ofi_bars`.
        let qs = vec![
            q(0, 99.95, 6.0, 100.05, 4.0),
            q(30_000, 109.9, 3.0, 110.1, 7.0),
            q(60_000, 119.95, 2.0, 120.05, 8.0),
        ];
        let before = touch_bars(&qs[..2], 10_000);
        let after = touch_bars(&qs, 10_000);
        assert_eq!(before.len(), 4);
        assert_eq!(before, after[..4]);
    }
}
