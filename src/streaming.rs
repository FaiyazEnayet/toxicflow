//! Streaming incremental microstructure engine with batch parity.
//!
//! The batch metric functions answer questions about a recorded
//! session after the fact. A live consumer (or a second engine
//! consuming the same feed, such as a joint Spectra integration)
//! needs the same numbers as events arrive, without rescanning the
//! session on every tick and without retaining it. This engine is
//! that path: quotes and trades are pushed one event at a time, in
//! nondecreasing time order, and finalized intermediates come out:
//!
//! - one [`FinalizedBar`] per time bar, carrying the OFI sum, touch
//!   statistics, observation and segment status, signed flow,
//!   midprice change and the rolling Kyle lambda reading, aligned on
//!   the exact grid `metrics::ofi_bars` uses;
//! - one [`BucketOutput`] per completed equal-volume bucket, with
//!   the rolling VPIN reading over the trailing window.
//!
//! Parity is the contract, not an aspiration. Every finalized value
//! equals the batch computation over the same events:
//! `ofi_bars`, `touch_bars`, `bar_status`, `robustness::flow_bars`,
//! `kyle_lambda`, `volume_buckets_sized` and `vpin`. That includes
//! the awkward cases: empty bars carry the last observed quote
//! forward, the first quote after an outage or a segment change
//! contributes no OFI, a segment-boundary bar is excluded from the
//! lambda window, trades straddling a bucket boundary split
//! proportionally, trades before the grid anchor or after the last
//! quote bar contribute to VPIN but not to signed flow, and the
//! trailing partial bucket stays open. [`verify_parity`] runs both
//! paths over a session and reports the largest disagreement, so
//! any consumer can check the contract on its own data.
//!
//! Memory is bounded by the configured windows, not by the session
//! length: VPIN keeps only the trailing window of bucket
//! imbalances, lambda keeps only its regression window, and bars
//! are emitted and forgotten. Rolling sums are rebuilt exactly from
//! their ring buffers once per window of pushes, so subtractive
//! cancellation cannot accumulate drift over a long stream.
//!
//! Bars finalize when a quote in a later bar arrives, when the
//! caller advances the watermark past the bar end with
//! [`StreamingEngine::advance_watermark`], or at
//! [`StreamingEngine::finish`], which finalizes through the last
//! quote bar exactly as the batch grid ends there. Trades alone do
//! not advance the quote grid; a trade ahead of the quotes is held
//! as a per-bar signed-flow accumulator and folded in when its bar
//! opens, so interleaved feeds in any chunking produce identical
//! output. Invalid input is a typed error and leaves the engine
//! state exactly as it was before the event: out-of-order events,
//! non-finite or crossed quotes, negative quantities, and bucket
//! expansions that cannot be represented are all refused whole.
//! [`StreamingEngine::state_digest`] fingerprints the full engine
//! state, so two engines fed the same events in different chunkings
//! can prove they agree, and a rejected event can prove it changed
//! nothing.
//!
//! This is measurement only. The engine holds no order, strategy or
//! execution state and cannot place trades.

use std::collections::{BTreeMap, VecDeque};

use crate::metrics::{
    bar_status, kyle_lambda, micro_disp, ofi_bars, ofi_event, ofi_events, touch_bars,
    volume_buckets_sized, vpin, Bucket, Quote, Trade, MAX_BARS, MAX_BUCKETS_PER_EXPANSION,
};
use crate::robustness::flow_bars;

/// Largest rolling window (VPIN buckets or lambda bars) one engine
/// may retain. The cap is what makes the memory bound a contract
/// instead of a hope: retained state is O(window), never O(session).
pub const MAX_STREAM_WINDOW: usize = 1_000_000;

/// Engine configuration. The bar grid, bucket volume and windows
/// are frozen at construction, exactly as a batch caller freezes
/// them per computation, so streaming and batch readings over the
/// same session are readings of the same estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingConfig {
    pub bar_ms: i64,
    pub bucket_vol: f64,
    pub vpin_window: usize,
    pub lambda_window: usize,
}

impl StreamingConfig {
    pub fn new(
        bar_ms: i64,
        bucket_vol: f64,
        vpin_window: usize,
        lambda_window: usize,
    ) -> Result<Self, StreamError> {
        let cfg = Self {
            bar_ms,
            bucket_vol,
            vpin_window,
            lambda_window,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), StreamError> {
        if self.bar_ms <= 0 {
            return Err(StreamError::InvalidConfig(format!(
                "bar_ms must be positive, got {}",
                self.bar_ms
            )));
        }
        if !self.bucket_vol.is_finite() || self.bucket_vol <= 1e-9 {
            return Err(StreamError::InvalidConfig(format!(
                "bucket_vol must be finite and above 1e-9, got {}",
                self.bucket_vol
            )));
        }
        for (name, w) in [
            ("vpin_window", self.vpin_window),
            ("lambda_window", self.lambda_window),
        ] {
            if w == 0 || w > MAX_STREAM_WINDOW {
                return Err(StreamError::InvalidConfig(format!(
                    "{name} must be in 1..={MAX_STREAM_WINDOW}, got {w}"
                )));
            }
        }
        Ok(())
    }
}

/// One input event. Events must arrive in nondecreasing `time_ms`
/// order across both kinds; equal timestamps are fine in any order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamEvent {
    Quote(Quote),
    Trade(Trade),
}

impl StreamEvent {
    pub fn time_ms(&self) -> i64 {
        match self {
            StreamEvent::Quote(q) => q.time_ms,
            StreamEvent::Trade(t) => t.time_ms,
        }
    }
}

/// One finalized time bar: every batch series for that bar, aligned
/// in a single reusable intermediate row. `dmid`, `gap_before` and
/// `lambda` follow `robustness::flow_bars` and `kyle_lambda`:
/// the first bar has no predecessor, so its `dmid` and `lambda`
/// are `None`; later bars always carry a `dmid` (carried midprices
/// included) and a `gap_before` flag that restarts the lambda
/// window at outages and segment boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FinalizedBar {
    pub bar_index: u64,
    pub time_ms: i64,
    pub ofi: f64,
    pub mid: f64,
    pub spread: f64,
    pub imbalance: f64,
    pub depth_mean: f64,
    pub micro_disp: f64,
    pub n_quotes: usize,
    /// Fully observed within one segment, as `BarStatus::observed`.
    pub observed: bool,
    pub segment_boundary: bool,
    pub quote_age_ms: i64,
    pub signed_vol: f64,
    pub trade_vol: f64,
    pub n_trades: usize,
    pub dmid: Option<f64>,
    pub gap_before: bool,
    /// Rolling Kyle lambda and R^2 ending at this bar, when the
    /// window holds at least ten usable bars in one segment.
    pub lambda: Option<(f64, f64)>,
    /// VPIN over the trailing completed buckets at bar close, or
    /// `None` before the first bucket completes.
    pub vpin: Option<f64>,
}

/// One completed equal-volume bucket and the VPIN reading over the
/// trailing window ending at it, matching `vpin` over
/// `volume_buckets_sized` at the same bucket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BucketOutput {
    pub bucket_index: u64,
    pub bucket: Bucket,
    pub vpin: f64,
}

/// One finalized intermediate from the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamOutput {
    Bar(FinalizedBar),
    Bucket(BucketOutput),
}

/// Why an event, watermark or configuration was refused. Every
/// refusal leaves the engine state unchanged.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamError {
    InvalidConfig(String),
    /// Event time went backwards. A streaming engine cannot
    /// reorder into bars it may already have finalized, so the
    /// event is refused instead of silently misfiled.
    OutOfOrder {
        last_ms: i64,
        event_ms: i64,
    },
    /// The event belongs to a bar the watermark already finalized.
    LateEvent {
        bar_time_ms: i64,
        event_ms: i64,
    },
    InvalidQuote(String),
    InvalidTrade(String),
    /// One trade would expand into more buckets than can be
    /// represented, or its split makes no floating-point progress.
    UnrepresentableTrade {
        qty: f64,
        bucket_vol: f64,
    },
    /// Finalizing up to this event or watermark would emit more
    /// bars than the batch grid cap allows in one advance.
    TooManyBars {
        bars: u64,
    },
    TimestampOverflow {
        time_ms: i64,
    },
    /// Events pushed after `finish`.
    Finished,
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StreamError::InvalidConfig(m) => write!(f, "invalid streaming config: {m}"),
            StreamError::OutOfOrder { last_ms, event_ms } => write!(
                f,
                "event at {event_ms} ms arrived after an event at {last_ms} ms"
            ),
            StreamError::LateEvent {
                bar_time_ms,
                event_ms,
            } => write!(
                f,
                "event at {event_ms} ms belongs to finalized bar {bar_time_ms}"
            ),
            StreamError::InvalidQuote(m) => write!(f, "invalid quote: {m}"),
            StreamError::InvalidTrade(m) => write!(f, "invalid trade: {m}"),
            StreamError::UnrepresentableTrade { qty, bucket_vol } => write!(
                f,
                "trade quantity {qty} against bucket volume {bucket_vol} is unrepresentable"
            ),
            StreamError::TooManyBars { bars } => {
                write!(f, "advance would finalize {bars} bars, above the cap")
            }
            StreamError::TimestampOverflow { time_ms } => {
                write!(f, "bar timestamp overflows i64 near {time_ms}")
            }
            StreamError::Finished => write!(f, "engine already finished"),
        }
    }
}

impl std::error::Error for StreamError {}

#[derive(Debug, Clone, Copy)]
struct BarAcc {
    index: usize,
    time_ms: i64,
    ofi: f64,
    mid: f64,
    spread: f64,
    imbalance: f64,
    depth_mean: f64,
    micro_disp: f64,
    n_quotes: usize,
    segment_boundary: bool,
    last_quote_ms: Option<i64>,
    signed_vol: f64,
    trade_vol: f64,
    n_trades: usize,
}

impl BarAcc {
    fn carried(index: usize, time_ms: i64, prev: &Quote) -> Self {
        Self {
            index,
            time_ms,
            ofi: 0.0,
            mid: prev.mid(),
            spread: prev.spread(),
            imbalance: prev.imbalance(),
            depth_mean: (prev.bid_sz + prev.ask_sz) / 2.0,
            micro_disp: micro_disp(prev),
            n_quotes: 0,
            segment_boundary: false,
            last_quote_ms: None,
            signed_vol: 0.0,
            trade_vol: 0.0,
            n_trades: 0,
        }
    }
}

/// The streaming engine. See the module docs for the parity
/// contract and the memory bound.
pub struct StreamingEngine {
    cfg: StreamingConfig,
    finished: bool,
    last_event_ms: Option<i64>,
    anchor_ms: Option<i64>,
    open: Option<BarAcc>,
    last_quote_bar: Option<usize>,
    prev_quote: Option<Quote>,
    prev_quote_bar: Option<usize>,
    prev_bar_mid: Option<f64>,
    prev_bar_raw_observed: bool,
    /// Signed flow for bars ahead of the quote watermark.
    future_flow: BTreeMap<usize, (f64, f64, usize)>,
    /// Trades seen before the first quote anchors the grid:
    /// (time_ms, signed_qty, qty). Folded into the first bar when
    /// they fall inside it, ignored for signed flow when they fall
    /// before it, exactly as `flow_bars` treats them. They always
    /// count toward VPIN buckets.
    pre_anchor: Vec<(i64, f64, f64)>,
    // VPIN bucket state.
    bucket_buy: f64,
    bucket_sell: f64,
    bucket_filled: f64,
    bucket_end_ms: i64,
    buckets_completed: u64,
    vpin_ring: VecDeque<f64>,
    vpin_sum: f64,
    vpin_since_rebuild: usize,
    // Kyle lambda rolling OLS state over (signed_vol, dmid).
    lambda_ring: VecDeque<(f64, f64)>,
    lam_n: usize,
    lam_sx: f64,
    lam_sy: f64,
    lam_sxx: f64,
    lam_sxy: f64,
    lam_syy: f64,
    lambda_since_rebuild: usize,
    bars_finalized: u64,
    quotes_seen: u64,
    trades_seen: u64,
}

impl StreamingEngine {
    pub fn new(cfg: StreamingConfig) -> Result<Self, StreamError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            finished: false,
            last_event_ms: None,
            anchor_ms: None,
            open: None,
            last_quote_bar: None,
            prev_quote: None,
            prev_quote_bar: None,
            prev_bar_mid: None,
            prev_bar_raw_observed: false,
            future_flow: BTreeMap::new(),
            pre_anchor: Vec::new(),
            bucket_buy: 0.0,
            bucket_sell: 0.0,
            bucket_filled: 0.0,
            bucket_end_ms: 0,
            buckets_completed: 0,
            vpin_ring: VecDeque::new(),
            vpin_sum: 0.0,
            vpin_since_rebuild: 0,
            lambda_ring: VecDeque::new(),
            lam_n: 0,
            lam_sx: 0.0,
            lam_sy: 0.0,
            lam_sxx: 0.0,
            lam_sxy: 0.0,
            lam_syy: 0.0,
            lambda_since_rebuild: 0,
            bars_finalized: 0,
            quotes_seen: 0,
            trades_seen: 0,
        })
    }

    pub fn config(&self) -> StreamingConfig {
        self.cfg
    }

    pub fn bars_finalized(&self) -> u64 {
        self.bars_finalized
    }

    pub fn buckets_completed(&self) -> u64 {
        self.buckets_completed
    }

    /// Current VPIN over the trailing completed buckets, or `None`
    /// before the first bucket completes.
    pub fn vpin(&self) -> Option<f64> {
        if self.vpin_ring.is_empty() {
            None
        } else {
            Some(self.vpin_sum / self.vpin_ring.len() as f64)
        }
    }

    /// Base volume in the open, not yet completed bucket.
    pub fn partial_bucket_fill(&self) -> f64 {
        self.bucket_filled
    }

    /// Retained-state sizes: (VPIN ring, lambda ring, future flow
    /// bars, pre-anchor trades). The first two never exceed their
    /// configured windows, however long the stream runs.
    pub fn retained_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.vpin_ring.len(),
            self.lambda_ring.len(),
            self.future_flow.len(),
            self.pre_anchor.len(),
        )
    }

    fn bar_start(&self, time_ms: i64) -> Result<i64, StreamError> {
        time_ms
            .div_euclid(self.cfg.bar_ms)
            .checked_mul(self.cfg.bar_ms)
            .ok_or(StreamError::TimestampOverflow { time_ms })
    }

    fn bar_index(&self, time_ms: i64) -> Result<usize, StreamError> {
        let anchor = self.anchor_ms.expect("anchor set before bar_index");
        let start = self.bar_start(time_ms)?;
        let offset = (start as i128 - anchor as i128) / self.cfg.bar_ms as i128;
        if offset < 0 {
            return Err(StreamError::LateEvent {
                bar_time_ms: start,
                event_ms: time_ms,
            });
        }
        usize::try_from(offset).map_err(|_| StreamError::TooManyBars {
            bars: u64::try_from(offset).unwrap_or(u64::MAX),
        })
    }

    fn bar_time(&self, index: usize) -> Result<i64, StreamError> {
        let anchor = self.anchor_ms.expect("anchor set before bar_time");
        (index as i128 * self.cfg.bar_ms as i128 + anchor as i128)
            .try_into()
            .map_err(|_| StreamError::TimestampOverflow { time_ms: anchor })
    }

    fn check_event_order(&self, time_ms: i64) -> Result<(), StreamError> {
        if self.finished {
            return Err(StreamError::Finished);
        }
        if let Some(last) = self.last_event_ms {
            if time_ms < last {
                return Err(StreamError::OutOfOrder {
                    last_ms: last,
                    event_ms: time_ms,
                });
            }
        }
        Ok(())
    }

    /// Push one event, returning every intermediate it finalizes.
    /// On error the engine state is unchanged.
    pub fn push(&mut self, event: StreamEvent) -> Result<Vec<StreamOutput>, StreamError> {
        match event {
            StreamEvent::Quote(q) => self.push_quote(q),
            StreamEvent::Trade(t) => self.push_trade(t),
        }
    }

    /// Push a slice of events in order. Chunking never changes the
    /// output sequence: pushing one by one, in slices, or all at
    /// once finalizes identical intermediates. Stops at the first
    /// refused event; earlier events in the slice stay applied and
    /// their outputs are lost to the caller, so callers that need
    /// per-event outputs should push one at a time.
    pub fn push_batch(&mut self, events: &[StreamEvent]) -> Result<Vec<StreamOutput>, StreamError> {
        let mut out = Vec::new();
        for &event in events {
            out.extend(self.push(event)?);
        }
        Ok(out)
    }

    fn validate_quote(q: &Quote) -> Result<(), StreamError> {
        for (name, v) in [
            ("bid_px", q.bid_px),
            ("bid_sz", q.bid_sz),
            ("ask_px", q.ask_px),
            ("ask_sz", q.ask_sz),
        ] {
            if !v.is_finite() {
                return Err(StreamError::InvalidQuote(format!("{name} is {v}")));
            }
        }
        if q.bid_px <= 0.0 || q.ask_px <= 0.0 {
            return Err(StreamError::InvalidQuote(format!(
                "prices must be positive, got bid {} ask {}",
                q.bid_px, q.ask_px
            )));
        }
        if q.bid_sz < 0.0 || q.ask_sz < 0.0 {
            return Err(StreamError::InvalidQuote(format!(
                "sizes must be nonnegative, got bid {} ask {}",
                q.bid_sz, q.ask_sz
            )));
        }
        if q.bid_px > q.ask_px {
            return Err(StreamError::InvalidQuote(format!(
                "crossed book: bid {} above ask {}",
                q.bid_px, q.ask_px
            )));
        }
        Ok(())
    }

    fn push_quote(&mut self, q: Quote) -> Result<Vec<StreamOutput>, StreamError> {
        self.check_event_order(q.time_ms)?;
        Self::validate_quote(&q)?;
        let mut out = Vec::new();
        if self.anchor_ms.is_none() {
            // First quote anchors the grid, as in ofi_bars.
            let anchor = self.bar_start(q.time_ms)?;
            self.anchor_ms = Some(anchor);
            let mut acc = BarAcc::carried(0, anchor, &q);
            // Fold pre-anchor trades that fall inside the first bar.
            let bar_end = anchor.saturating_add(self.cfg.bar_ms);
            for (t, signed, qty) in self.pre_anchor.drain(..) {
                if t >= anchor && t < bar_end {
                    acc.signed_vol += signed;
                    acc.trade_vol += qty;
                    acc.n_trades += 1;
                }
            }
            self.open = Some(acc);
        }
        let idx = self.bar_index(q.time_ms)?;
        let open_idx = self.open.expect("open bar after anchor").index;
        if idx < open_idx {
            return Err(StreamError::LateEvent {
                bar_time_ms: self.bar_time(idx)?,
                event_ms: q.time_ms,
            });
        }
        if idx - open_idx > MAX_BARS {
            return Err(StreamError::TooManyBars {
                bars: (idx - open_idx) as u64,
            });
        }
        // Finalize every bar before this quote's bar. Empty bars in
        // between carry the last observed quote forward.
        while self.open.expect("open bar").index < idx {
            out.push(StreamOutput::Bar(self.finalize_open()?));
            let next = self.bars_finalized as usize;
            let prev = self.prev_quote.expect("quote seen before gap bars");
            let mut acc = BarAcc::carried(next, self.bar_time(next)?, &prev);
            self.fold_future_flow(&mut acc);
            self.open = Some(acc);
        }
        // Apply the quote to its bar.
        let contribution = match (self.prev_quote, self.prev_quote_bar) {
            (Some(prev), Some(prev_bar)) if q.segment == prev.segment && idx <= prev_bar + 1 => {
                ofi_event(&prev, &q)
            }
            _ => 0.0,
        };
        let boundary = self
            .prev_quote
            .is_some_and(|prev| q.segment != prev.segment);
        let acc = self.open.as_mut().expect("open bar");
        acc.ofi += contribution;
        let depth = (q.bid_sz + q.ask_sz) / 2.0;
        if acc.n_quotes == 0 {
            acc.depth_mean = depth;
        } else {
            let n = acc.n_quotes as f64;
            acc.depth_mean = (acc.depth_mean * n + depth) / (n + 1.0);
        }
        acc.mid = q.mid();
        acc.spread = q.spread();
        acc.imbalance = q.imbalance();
        acc.micro_disp = micro_disp(&q);
        acc.n_quotes += 1;
        acc.segment_boundary |= boundary;
        acc.last_quote_ms = Some(q.time_ms);
        self.prev_quote = Some(q);
        self.prev_quote_bar = Some(idx);
        self.last_quote_bar = Some(idx);
        self.last_event_ms = Some(q.time_ms);
        self.quotes_seen += 1;
        Ok(out)
    }

    fn fold_future_flow(&mut self, acc: &mut BarAcc) {
        if let Some((signed, vol, n)) = self.future_flow.remove(&acc.index) {
            acc.signed_vol += signed;
            acc.trade_vol += vol;
            acc.n_trades += n;
        }
    }

    fn validate_trade(t: &Trade) -> Result<(), StreamError> {
        if !t.qty.is_finite() || t.qty < 0.0 {
            return Err(StreamError::InvalidTrade(format!(
                "qty must be finite and nonnegative, got {}",
                t.qty
            )));
        }
        if !t.price.is_finite() || t.price < 0.0 {
            return Err(StreamError::InvalidTrade(format!(
                "price must be finite and nonnegative, got {}",
                t.price
            )));
        }
        Ok(())
    }

    /// Simulate splitting one trade into buckets on scalar copies.
    /// Returns the completed buckets and the new open-bucket state,
    /// or refuses the trade whole. Nothing is mutated here, so a
    /// refused trade leaves the engine untouched.
    fn simulate_bucket_split(
        &self,
        t: &Trade,
    ) -> Result<(Vec<Bucket>, f64, f64, f64, i64), StreamError> {
        let v = self.cfg.bucket_vol;
        let (mut buy, mut sell, mut filled, mut end_ms) = (
            self.bucket_buy,
            self.bucket_sell,
            self.bucket_filled,
            self.bucket_end_ms,
        );
        let (mut rb, mut rs) = if t.is_buyer_maker {
            (0.0, t.qty)
        } else {
            (t.qty, 0.0)
        };
        let mut done = Vec::new();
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
                return Err(StreamError::UnrepresentableTrade {
                    qty: t.qty,
                    bucket_vol: v,
                });
            }
            end_ms = end_ms.max(t.time_ms);
            if filled >= v - 1e-9 {
                if done.len() >= MAX_BUCKETS_PER_EXPANSION {
                    return Err(StreamError::UnrepresentableTrade {
                        qty: t.qty,
                        bucket_vol: v,
                    });
                }
                done.push(Bucket {
                    time_ms: end_ms,
                    buy_vol: buy,
                    sell_vol: sell,
                    imbalance: (buy - sell).abs() / v,
                });
                buy = 0.0;
                sell = 0.0;
                filled = 0.0;
            }
        }
        Ok((done, buy, sell, filled, end_ms))
    }

    fn push_trade(&mut self, t: Trade) -> Result<Vec<StreamOutput>, StreamError> {
        self.check_event_order(t.time_ms)?;
        Self::validate_trade(&t)?;
        // Refuse before mutating: bucket split and bar placement
        // are both checked up front.
        let (done, buy, sell, filled, end_ms) = self.simulate_bucket_split(&t)?;
        let placement = if self.anchor_ms.is_some() {
            let idx = self.bar_index(t.time_ms)?;
            let open_idx = self.open.expect("open bar after anchor").index;
            if idx < open_idx {
                return Err(StreamError::LateEvent {
                    bar_time_ms: self.bar_time(idx)?,
                    event_ms: t.time_ms,
                });
            }
            if idx > open_idx
                && !self.future_flow.contains_key(&idx)
                && self.future_flow.len() >= MAX_BARS
            {
                return Err(StreamError::TooManyBars {
                    bars: self.future_flow.len() as u64,
                });
            }
            Some(idx)
        } else {
            if self.pre_anchor.len() >= MAX_BARS {
                return Err(StreamError::TooManyBars {
                    bars: self.pre_anchor.len() as u64,
                });
            }
            None
        };
        // Commit bucket state and emit completed buckets.
        self.bucket_buy = buy;
        self.bucket_sell = sell;
        self.bucket_filled = filled;
        self.bucket_end_ms = end_ms;
        let mut out = Vec::with_capacity(done.len());
        for bucket in done {
            self.vpin_ring.push_back(bucket.imbalance);
            self.vpin_sum += bucket.imbalance;
            if self.vpin_ring.len() > self.cfg.vpin_window {
                self.vpin_sum -= self.vpin_ring.pop_front().expect("ring nonempty");
            }
            self.vpin_since_rebuild += 1;
            if self.vpin_since_rebuild >= self.cfg.vpin_window {
                self.vpin_sum = self.vpin_ring.iter().sum();
                self.vpin_since_rebuild = 0;
            }
            let reading = self.vpin_sum / self.vpin_ring.len() as f64;
            out.push(StreamOutput::Bucket(BucketOutput {
                bucket_index: self.buckets_completed,
                bucket,
                vpin: reading,
            }));
            self.buckets_completed += 1;
        }
        // Commit signed flow placement.
        match placement {
            None => self.pre_anchor.push((t.time_ms, t.signed_qty(), t.qty)),
            Some(idx) => {
                let open_idx = self.open.expect("open bar").index;
                if idx == open_idx {
                    let acc = self.open.as_mut().expect("open bar");
                    acc.signed_vol += t.signed_qty();
                    acc.trade_vol += t.qty;
                    acc.n_trades += 1;
                } else {
                    let entry = self.future_flow.entry(idx).or_insert((0.0, 0.0, 0));
                    entry.0 += t.signed_qty();
                    entry.1 += t.qty;
                    entry.2 += 1;
                }
            }
        }
        self.last_event_ms = Some(t.time_ms);
        self.trades_seen += 1;
        Ok(out)
    }

    /// Finalize every bar whose end is at or before `watermark_ms`,
    /// including empty bars past the last quote. This is the live
    /// path: bars close on the clock even when the feed goes quiet.
    /// An event that later arrives inside a finalized bar is
    /// refused as late. The watermark may not move backwards past
    /// the last event.
    pub fn advance_watermark(
        &mut self,
        watermark_ms: i64,
    ) -> Result<Vec<StreamOutput>, StreamError> {
        if self.finished {
            return Err(StreamError::Finished);
        }
        if let Some(last) = self.last_event_ms {
            if watermark_ms < last {
                return Err(StreamError::OutOfOrder {
                    last_ms: last,
                    event_ms: watermark_ms,
                });
            }
        }
        let mut out = Vec::new();
        if self.anchor_ms.is_none() {
            self.last_event_ms = Some(watermark_ms);
            return Ok(out);
        }
        // Last bar index whose end is at or before the watermark.
        let anchor = self.anchor_ms.expect("anchor");
        let span = (watermark_ms as i128 - anchor as i128) / self.cfg.bar_ms as i128;
        if span <= 0 {
            self.last_event_ms = Some(watermark_ms);
            return Ok(out);
        }
        let target = usize::try_from(span).unwrap_or(usize::MAX);
        let open_idx = self.open.expect("open bar").index;
        if target > open_idx && target - open_idx > MAX_BARS {
            return Err(StreamError::TooManyBars {
                bars: (target - open_idx) as u64,
            });
        }
        while self.open.expect("open bar").index < target {
            out.push(StreamOutput::Bar(self.finalize_open()?));
            let next = self.bars_finalized as usize;
            let prev = self.prev_quote.expect("quote seen before watermark bars");
            let mut acc = BarAcc::carried(next, self.bar_time(next)?, &prev);
            self.fold_future_flow(&mut acc);
            self.open = Some(acc);
        }
        self.last_event_ms = Some(watermark_ms);
        Ok(out)
    }

    /// Finalize through the last quote bar, exactly where the batch
    /// grid ends, and close the engine. Signed flow held for bars
    /// after the last quote is discarded, matching `flow_bars`;
    /// buckets it completed were already emitted, matching
    /// `volume_buckets_sized`. A second call returns no output.
    pub fn finish(&mut self) -> Result<Vec<StreamOutput>, StreamError> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let mut out = Vec::new();
        if let (Some(open), Some(last_quote_bar)) = (self.open, self.last_quote_bar) {
            if open.index <= last_quote_bar {
                out.push(StreamOutput::Bar(self.finalize_open()?));
            }
        }
        self.open = None;
        self.future_flow.clear();
        self.pre_anchor.clear();
        Ok(out)
    }

    fn finalize_open(&mut self) -> Result<FinalizedBar, StreamError> {
        let acc = self.open.take().expect("open bar to finalize");
        let raw_observed = acc.n_quotes > 0;
        let (dmid, gap_before, lambda) = match self.prev_bar_mid {
            None => (None, false, None),
            Some(prev_mid) => {
                let gap = !raw_observed || !self.prev_bar_raw_observed || acc.segment_boundary;
                let dmid = acc.mid - prev_mid;
                let lambda = self.push_lambda(acc.signed_vol, dmid, gap);
                (Some(dmid), gap, lambda)
            }
        };
        let bar_end =
            acc.time_ms
                .checked_add(self.cfg.bar_ms)
                .ok_or(StreamError::TimestampOverflow {
                    time_ms: acc.time_ms,
                })?;
        let last_quote_ms = acc
            .last_quote_ms
            .or_else(|| self.prev_quote.map(|q| q.time_ms))
            .unwrap_or(acc.time_ms);
        let bar = FinalizedBar {
            bar_index: acc.index as u64,
            time_ms: acc.time_ms,
            ofi: acc.ofi,
            mid: acc.mid,
            spread: acc.spread,
            imbalance: acc.imbalance,
            depth_mean: acc.depth_mean,
            micro_disp: acc.micro_disp,
            n_quotes: acc.n_quotes,
            observed: raw_observed && !acc.segment_boundary,
            segment_boundary: acc.segment_boundary,
            quote_age_ms: bar_end - last_quote_ms,
            signed_vol: acc.signed_vol,
            trade_vol: acc.trade_vol,
            n_trades: acc.n_trades,
            dmid,
            gap_before,
            lambda,
            vpin: self.vpin(),
        };
        self.prev_bar_mid = Some(acc.mid);
        self.prev_bar_raw_observed = raw_observed;
        self.bars_finalized += 1;
        Ok(bar)
    }

    /// Feed one flow bar into the rolling lambda window. A gap bar
    /// clears the window and is itself excluded, exactly as
    /// `kyle_lambda` restarts after a boundary bar.
    fn push_lambda(&mut self, x: f64, y: f64, gap: bool) -> Option<(f64, f64)> {
        if gap {
            self.lambda_ring.clear();
            self.lam_n = 0;
            self.lam_sx = 0.0;
            self.lam_sy = 0.0;
            self.lam_sxx = 0.0;
            self.lam_sxy = 0.0;
            self.lam_syy = 0.0;
            self.lambda_since_rebuild = 0;
            return None;
        }
        self.lambda_ring.push_back((x, y));
        self.lam_n += 1;
        self.lam_sx += x;
        self.lam_sy += y;
        self.lam_sxx += x * x;
        self.lam_sxy += x * y;
        self.lam_syy += y * y;
        if self.lambda_ring.len() > self.cfg.lambda_window {
            let (ox, oy) = self.lambda_ring.pop_front().expect("ring nonempty");
            self.lam_n -= 1;
            self.lam_sx -= ox;
            self.lam_sy -= oy;
            self.lam_sxx -= ox * ox;
            self.lam_sxy -= ox * oy;
            self.lam_syy -= oy * oy;
        }
        self.lambda_since_rebuild += 1;
        if self.lambda_since_rebuild >= self.cfg.lambda_window {
            // Exact rebuild from the ring bounds subtractive drift
            // to one window of pushes, however long the stream runs.
            self.lam_n = self.lambda_ring.len();
            self.lam_sx = self.lambda_ring.iter().map(|p| p.0).sum();
            self.lam_sy = self.lambda_ring.iter().map(|p| p.1).sum();
            self.lam_sxx = self.lambda_ring.iter().map(|p| p.0 * p.0).sum();
            self.lam_sxy = self.lambda_ring.iter().map(|p| p.0 * p.1).sum();
            self.lam_syy = self.lambda_ring.iter().map(|p| p.1 * p.1).sum();
            self.lambda_since_rebuild = 0;
        }
        crate::metrics::ols_from_sums(
            self.lam_n,
            self.lam_sx,
            self.lam_sy,
            self.lam_sxx,
            self.lam_sxy,
            self.lam_syy,
        )
    }

    /// FNV-1a fingerprint of the full engine state: configuration,
    /// counters, open bar, previous quote, bucket state, both ring
    /// buffers and held future flow. Equal digests mean the engines
    /// will finalize identical intermediates from here; a refused
    /// event provably leaves the digest unchanged.
    pub fn state_digest(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for b in bytes {
                hash ^= u64::from(*b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&self.cfg.bar_ms.to_le_bytes());
        mix(&self.cfg.bucket_vol.to_bits().to_le_bytes());
        mix(&(self.cfg.vpin_window as u64).to_le_bytes());
        mix(&(self.cfg.lambda_window as u64).to_le_bytes());
        mix(&[u8::from(self.finished)]);
        mix(&self.last_event_ms.unwrap_or(i64::MIN).to_le_bytes());
        mix(&self.anchor_ms.unwrap_or(i64::MIN).to_le_bytes());
        mix(&self.bars_finalized.to_le_bytes());
        mix(&self.buckets_completed.to_le_bytes());
        mix(&self.quotes_seen.to_le_bytes());
        mix(&self.trades_seen.to_le_bytes());
        mix(&(self.last_quote_bar.unwrap_or(usize::MAX) as u64).to_le_bytes());
        mix(&(self.prev_quote_bar.unwrap_or(usize::MAX) as u64).to_le_bytes());
        mix(&self
            .prev_bar_mid
            .unwrap_or(f64::NAN)
            .to_bits()
            .to_le_bytes());
        mix(&[u8::from(self.prev_bar_raw_observed)]);
        mix(&self.vpin_sum.to_bits().to_le_bytes());
        mix(&(self.vpin_since_rebuild as u64).to_le_bytes());
        mix(&(self.lambda_since_rebuild as u64).to_le_bytes());
        for v in [
            self.lam_sx,
            self.lam_sy,
            self.lam_sxx,
            self.lam_sxy,
            self.lam_syy,
        ] {
            mix(&v.to_bits().to_le_bytes());
        }
        if let Some(acc) = &self.open {
            mix(&(acc.index as u64).to_le_bytes());
            mix(&acc.time_ms.to_le_bytes());
            for v in [
                acc.ofi,
                acc.mid,
                acc.spread,
                acc.imbalance,
                acc.depth_mean,
                acc.micro_disp,
                acc.signed_vol,
                acc.trade_vol,
            ] {
                mix(&v.to_bits().to_le_bytes());
            }
            mix(&(acc.n_quotes as u64).to_le_bytes());
            mix(&(acc.n_trades as u64).to_le_bytes());
            mix(&[u8::from(acc.segment_boundary)]);
        }
        if let Some(q) = &self.prev_quote {
            mix(&q.time_ms.to_le_bytes());
            for v in [q.bid_px, q.bid_sz, q.ask_px, q.ask_sz] {
                mix(&v.to_bits().to_le_bytes());
            }
            mix(&q.segment.to_le_bytes());
        }
        for v in [self.bucket_buy, self.bucket_sell, self.bucket_filled] {
            mix(&v.to_bits().to_le_bytes());
        }
        mix(&self.bucket_end_ms.to_le_bytes());
        for v in &self.vpin_ring {
            mix(&v.to_bits().to_le_bytes());
        }
        for (x, y) in &self.lambda_ring {
            mix(&x.to_bits().to_le_bytes());
            mix(&y.to_bits().to_le_bytes());
        }
        for (idx, (signed, vol, n)) in &self.future_flow {
            mix(&(*idx as u64).to_le_bytes());
            mix(&signed.to_bits().to_le_bytes());
            mix(&vol.to_bits().to_le_bytes());
            mix(&(*n as u64).to_le_bytes());
        }
        for (t, signed, qty) in &self.pre_anchor {
            mix(&t.to_le_bytes());
            mix(&signed.to_bits().to_le_bytes());
            mix(&qty.to_bits().to_le_bytes());
        }
        hash
    }
}

/// Result of running the batch and streaming paths over one
/// session and comparing every finalized intermediate.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    pub bars: usize,
    pub buckets: usize,
    pub max_ofi_diff: f64,
    pub max_touch_diff: f64,
    pub max_flow_diff: f64,
    pub max_lambda_diff: f64,
    pub max_bucket_diff: f64,
    pub max_vpin_diff: f64,
    /// First disagreement beyond tolerance, described, if any.
    pub first_mismatch: Option<String>,
}

impl ParityReport {
    pub fn ok(&self) -> bool {
        self.first_mismatch.is_none()
    }
}

fn diff(
    report: &mut ParityReport,
    slot: fn(&mut ParityReport) -> &mut f64,
    a: f64,
    b: f64,
    what: String,
) {
    let d = (a - b).abs();
    let s = slot(report);
    if d > *s {
        *s = d;
    }
    if d > 1e-9 + 1e-9 * b.abs() && report.first_mismatch.is_none() {
        report.first_mismatch = Some(format!("{what}: streaming {a} vs batch {b}"));
    }
}

/// Run both paths over one session and compare every intermediate.
/// Quotes must be in nondecreasing time order, as recorded sessions
/// are; trades are merged by timestamp. The comparison covers OFI
/// bars, touch bars, bar status, flow bars, Kyle lambda, volume
/// buckets and VPIN.
pub fn verify_parity(
    trades: &[Trade],
    quotes: &[Quote],
    cfg: StreamingConfig,
) -> Result<ParityReport, StreamError> {
    cfg.validate()?;
    // Batch path.
    let events = ofi_events(quotes);
    let batch_ofi = if quotes.is_empty() {
        Vec::new()
    } else {
        ofi_bars(quotes, &events, cfg.bar_ms)
            .map_err(|e| StreamError::InvalidQuote(e.to_string()))?
    };
    let batch_touch = touch_bars(quotes, cfg.bar_ms);
    let batch_status = bar_status(quotes, cfg.bar_ms);
    let batch_flow = flow_bars(trades, quotes, cfg.bar_ms);
    let batch_lambda = kyle_lambda(&batch_flow, cfg.lambda_window);
    let batch_buckets = volume_buckets_sized(trades, cfg.bucket_vol);
    let batch_vpin = vpin(&batch_buckets, cfg.vpin_window);
    // Streaming path over the merged event order.
    let mut merged: Vec<StreamEvent> = Vec::with_capacity(trades.len() + quotes.len());
    let (mut ti, mut qi) = (0usize, 0usize);
    let mut sorted_trades: Vec<Trade> = trades.to_vec();
    sorted_trades.sort_by_key(|t| t.time_ms);
    while ti < sorted_trades.len() || qi < quotes.len() {
        let take_quote = match (sorted_trades.get(ti), quotes.get(qi)) {
            (Some(t), Some(q)) => q.time_ms <= t.time_ms,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (None, None) => break,
        };
        if take_quote {
            merged.push(StreamEvent::Quote(quotes[qi]));
            qi += 1;
        } else {
            merged.push(StreamEvent::Trade(sorted_trades[ti]));
            ti += 1;
        }
    }
    let mut engine = StreamingEngine::new(cfg)?;
    let mut bars: Vec<FinalizedBar> = Vec::new();
    let mut buckets: Vec<BucketOutput> = Vec::new();
    let mut collect = |outs: Vec<StreamOutput>| {
        for out in outs {
            match out {
                StreamOutput::Bar(b) => bars.push(b),
                StreamOutput::Bucket(b) => buckets.push(b),
            }
        }
    };
    for event in merged {
        collect(engine.push(event)?);
    }
    collect(engine.finish()?);
    // Compare.
    let mut report = ParityReport {
        bars: bars.len(),
        buckets: buckets.len(),
        max_ofi_diff: 0.0,
        max_touch_diff: 0.0,
        max_flow_diff: 0.0,
        max_lambda_diff: 0.0,
        max_bucket_diff: 0.0,
        max_vpin_diff: 0.0,
        first_mismatch: None,
    };
    if bars.len() != batch_ofi.len() {
        report.first_mismatch = Some(format!(
            "bar count: streaming {} vs batch {}",
            bars.len(),
            batch_ofi.len()
        ));
    }
    for (i, bar) in bars.iter().enumerate() {
        if let Some(b) = batch_ofi.get(i) {
            if bar.time_ms != b.0 && report.first_mismatch.is_none() {
                report.first_mismatch = Some(format!(
                    "bar {i} time: streaming {} vs batch {}",
                    bar.time_ms, b.0
                ));
            }
            diff(
                &mut report,
                |r| &mut r.max_ofi_diff,
                bar.ofi,
                b.1,
                format!("bar {i} ofi"),
            );
            diff(
                &mut report,
                |r| &mut r.max_touch_diff,
                bar.mid,
                b.2,
                format!("bar {i} mid"),
            );
            diff(
                &mut report,
                |r| &mut r.max_touch_diff,
                bar.spread,
                b.3,
                format!("bar {i} spread"),
            );
            diff(
                &mut report,
                |r| &mut r.max_touch_diff,
                bar.imbalance,
                b.4,
                format!("bar {i} imbalance"),
            );
        }
        if let Some(t) = batch_touch.get(i) {
            diff(
                &mut report,
                |r| &mut r.max_touch_diff,
                bar.depth_mean,
                t.depth_mean,
                format!("bar {i} depth_mean"),
            );
            diff(
                &mut report,
                |r| &mut r.max_touch_diff,
                bar.micro_disp,
                t.micro_disp,
                format!("bar {i} micro_disp"),
            );
            if bar.n_quotes != t.n_quotes && report.first_mismatch.is_none() {
                report.first_mismatch = Some(format!(
                    "bar {i} n_quotes: streaming {} vs batch {}",
                    bar.n_quotes, t.n_quotes
                ));
            }
        }
        if let Some(s) = batch_status.get(i) {
            if (bar.observed != s.observed
                || bar.segment_boundary != s.segment_boundary
                || bar.quote_age_ms != s.quote_age_ms)
                && report.first_mismatch.is_none()
            {
                report.first_mismatch =
                    Some(format!(
                    "bar {i} status: streaming observed {} boundary {} age {} vs batch {} {} {}",
                    bar.observed, bar.segment_boundary, bar.quote_age_ms,
                    s.observed, s.segment_boundary, s.quote_age_ms
                ));
            }
        }
        // Flow bars start at grid bar 1.
        if i >= 1 {
            if let Some(f) = batch_flow.get(i - 1) {
                diff(
                    &mut report,
                    |r| &mut r.max_flow_diff,
                    bar.signed_vol,
                    f.signed_vol,
                    format!("bar {i} signed_vol"),
                );
                diff(
                    &mut report,
                    |r| &mut r.max_flow_diff,
                    bar.dmid.unwrap_or(f64::NAN),
                    f.dmid,
                    format!("bar {i} dmid"),
                );
                if bar.gap_before != f.gap_before && report.first_mismatch.is_none() {
                    report.first_mismatch = Some(format!(
                        "bar {i} gap_before: streaming {} vs batch {}",
                        bar.gap_before, f.gap_before
                    ));
                }
            }
            match (bar.lambda, batch_lambda.get(i - 1).copied().flatten()) {
                (Some(a), Some(b)) => {
                    diff(
                        &mut report,
                        |r| &mut r.max_lambda_diff,
                        a.0,
                        b.0,
                        format!("bar {i} lambda"),
                    );
                    diff(
                        &mut report,
                        |r| &mut r.max_lambda_diff,
                        a.1,
                        b.1,
                        format!("bar {i} lambda r2"),
                    );
                }
                (None, None) => {}
                (a, b) => {
                    if report.first_mismatch.is_none() {
                        report.first_mismatch = Some(format!(
                            "bar {i} lambda presence: streaming {a:?} vs batch {b:?}"
                        ));
                    }
                }
            }
        }
    }
    if buckets.len() != batch_buckets.len() && report.first_mismatch.is_none() {
        report.first_mismatch = Some(format!(
            "bucket count: streaming {} vs batch {}",
            buckets.len(),
            batch_buckets.len()
        ));
    }
    for (i, out) in buckets.iter().enumerate() {
        if let Some(b) = batch_buckets.get(i) {
            if out.bucket.time_ms != b.time_ms && report.first_mismatch.is_none() {
                report.first_mismatch = Some(format!(
                    "bucket {i} time: streaming {} vs batch {}",
                    out.bucket.time_ms, b.time_ms
                ));
            }
            diff(
                &mut report,
                |r| &mut r.max_bucket_diff,
                out.bucket.buy_vol,
                b.buy_vol,
                format!("bucket {i} buy_vol"),
            );
            diff(
                &mut report,
                |r| &mut r.max_bucket_diff,
                out.bucket.sell_vol,
                b.sell_vol,
                format!("bucket {i} sell_vol"),
            );
            diff(
                &mut report,
                |r| &mut r.max_bucket_diff,
                out.bucket.imbalance,
                b.imbalance,
                format!("bucket {i} imbalance"),
            );
        }
        if let Some((_, v)) = batch_vpin.get(i) {
            diff(
                &mut report,
                |r| &mut r.max_vpin_diff,
                out.vpin,
                *v,
                format!("bucket {i} vpin"),
            );
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> StreamingConfig {
        StreamingConfig::new(1_000, 2.0, 5, 20).unwrap()
    }

    /// Deterministic session with an outage, a segment resync with
    /// a book jump, straddling trades, and trades before the first
    /// quote and after the last one.
    fn fixture() -> (Vec<Trade>, Vec<Quote>) {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut quotes = Vec::new();
        let mut trades = Vec::new();
        let mut mid = 100.0;
        // Pre-anchor trades: one before the grid, one inside bar 0.
        trades.push(Trade {
            time_ms: -5_000,
            price: 100.0,
            qty: 0.7,
            is_buyer_maker: false,
        });
        trades.push(Trade {
            time_ms: 100,
            price: 100.0,
            qty: 0.4,
            is_buyer_maker: true,
        });
        for i in 0..300i64 {
            // Outage: bars 100..=109 have no quotes.
            if (100..=109).contains(&i) {
                continue;
            }
            let segment = if i < 200 { 0 } else { 1 };
            if i == 200 {
                mid += 0.50; // resync book jump, never order flow
            }
            for k in 0..3i64 {
                mid += (next() - 0.5) * 0.02;
                quotes.push(Quote {
                    time_ms: i * 1_000 + k * 300,
                    bid_px: mid - 0.01,
                    bid_sz: 0.5 + next() * 4.0,
                    ask_px: mid + 0.01,
                    ask_sz: 0.5 + next() * 4.0,
                    segment,
                });
            }
            for k in 0..2i64 {
                trades.push(Trade {
                    time_ms: i * 1_000 + 150 + k * 400,
                    price: mid,
                    qty: 0.3 + next() * 2.5,
                    is_buyer_maker: next() < 0.5,
                });
            }
        }
        // Trailing trades after the last quote bar.
        trades.push(Trade {
            time_ms: 400_000,
            price: mid,
            qty: 3.0,
            is_buyer_maker: false,
        });
        trades.push(Trade {
            time_ms: 401_000,
            price: mid,
            qty: 3.0,
            is_buyer_maker: true,
        });
        (trades, quotes)
    }

    fn merged_events(trades: &[Trade], quotes: &[Quote]) -> Vec<StreamEvent> {
        let mut events: Vec<StreamEvent> = quotes
            .iter()
            .map(|q| StreamEvent::Quote(*q))
            .chain(trades.iter().map(|t| StreamEvent::Trade(*t)))
            .collect();
        events.sort_by_key(|e| e.time_ms());
        events
    }

    #[test]
    fn parity_with_batch_on_gap_segment_and_straddle_fixture() {
        let (trades, quotes) = fixture();
        let report = verify_parity(&trades, &quotes, cfg()).unwrap();
        assert!(report.ok(), "mismatch: {:?}", report.first_mismatch);
        assert_eq!(report.bars, 300);
        assert!(report.buckets > 100, "buckets {}", report.buckets);
        assert!(report.max_ofi_diff < 1e-9, "ofi {}", report.max_ofi_diff);
        assert!(
            report.max_lambda_diff < 1e-9,
            "lambda {}",
            report.max_lambda_diff
        );
        assert!(report.max_vpin_diff < 1e-9, "vpin {}", report.max_vpin_diff);
    }

    #[test]
    fn chunking_never_changes_output_or_digest() {
        let (trades, quotes) = fixture();
        let events = merged_events(&trades, &quotes);
        let mut one_by_one = StreamingEngine::new(cfg()).unwrap();
        let mut out_a = Vec::new();
        for &e in &events {
            out_a.extend(one_by_one.push(e).unwrap());
        }
        out_a.extend(one_by_one.finish().unwrap());
        let mut chunked = StreamingEngine::new(cfg()).unwrap();
        let mut out_b = Vec::new();
        for chunk in events.chunks(37) {
            out_b.extend(chunked.push_batch(chunk).unwrap());
        }
        out_b.extend(chunked.finish().unwrap());
        assert_eq!(out_a, out_b);
        assert_eq!(one_by_one.state_digest(), chunked.state_digest());
    }

    #[test]
    fn rejected_events_leave_state_unchanged() {
        let (trades, quotes) = fixture();
        let events = merged_events(&trades, &quotes);
        let mut engine = StreamingEngine::new(cfg()).unwrap();
        for &e in &events[..200] {
            engine.push(e).unwrap();
        }
        let digest = engine.state_digest();
        let last = events[199].time_ms();
        // Out of order.
        assert!(matches!(
            engine.push(StreamEvent::Quote(Quote {
                time_ms: last - 1,
                bid_px: 100.0,
                bid_sz: 1.0,
                ask_px: 100.1,
                ask_sz: 1.0,
                segment: 0,
            })),
            Err(StreamError::OutOfOrder { .. })
        ));
        // Crossed book.
        assert!(matches!(
            engine.push(StreamEvent::Quote(Quote {
                time_ms: last,
                bid_px: 101.0,
                bid_sz: 1.0,
                ask_px: 100.1,
                ask_sz: 1.0,
                segment: 0,
            })),
            Err(StreamError::InvalidQuote(_))
        ));
        // Negative quantity and unrepresentable expansion.
        assert!(matches!(
            engine.push(StreamEvent::Trade(Trade {
                time_ms: last,
                price: 100.0,
                qty: -1.0,
                is_buyer_maker: false,
            })),
            Err(StreamError::InvalidTrade(_))
        ));
        assert!(matches!(
            engine.push(StreamEvent::Trade(Trade {
                time_ms: last,
                price: 100.0,
                qty: 1e17,
                is_buyer_maker: false,
            })),
            Err(StreamError::UnrepresentableTrade { .. })
        ));
        assert_eq!(engine.state_digest(), digest);
    }

    #[test]
    fn watermark_finalizes_quiet_bars_and_refuses_late_events() {
        let mut engine = StreamingEngine::new(cfg()).unwrap();
        let q = |t: i64| Quote {
            time_ms: t,
            bid_px: 100.0,
            bid_sz: 2.0,
            ask_px: 100.1,
            ask_sz: 3.0,
            segment: 0,
        };
        engine.push(StreamEvent::Quote(q(0))).unwrap();
        let out = engine.advance_watermark(3_500).unwrap();
        let bars: Vec<&FinalizedBar> = out
            .iter()
            .filter_map(|o| match o {
                StreamOutput::Bar(b) => Some(b),
                _ => None,
            })
            .collect();
        assert_eq!(bars.len(), 3);
        assert!(bars[0].observed);
        assert!(!bars[1].observed && !bars[2].observed);
        assert_eq!(bars[1].ofi, 0.0);
        assert!(bars[1].gap_before && bars[2].gap_before);
        assert_eq!(bars[2].quote_age_ms, 3_000);
        // A quote inside a finalized bar is late, state unchanged.
        let digest = engine.state_digest();
        assert!(matches!(
            engine.push(StreamEvent::Quote(q(1_500))),
            Err(StreamError::OutOfOrder { .. }) | Err(StreamError::LateEvent { .. })
        ));
        assert_eq!(engine.state_digest(), digest);
        // Recovery quote: its OFI contribution resets across the gap.
        let out = engine
            .push(StreamEvent::Quote(Quote {
                time_ms: 4_000,
                bid_px: 101.0,
                bid_sz: 9.0,
                ask_px: 101.1,
                ask_sz: 9.0,
                segment: 0,
            }))
            .unwrap();
        let bar3 = out.iter().find_map(|o| match o {
            StreamOutput::Bar(b) if b.bar_index == 3 => Some(*b),
            _ => None,
        });
        assert!(bar3.is_some(), "bar 3 finalized by recovery quote");
        let tail = engine.finish().unwrap();
        let bar4 = tail
            .iter()
            .find_map(|o| match o {
                StreamOutput::Bar(b) => Some(*b),
                _ => None,
            })
            .unwrap();
        assert_eq!(bar4.bar_index, 4);
        assert_eq!(bar4.ofi, 0.0, "cross-gap event never booked as flow");
    }

    #[test]
    fn memory_stays_bounded_by_windows() {
        let mut engine =
            StreamingEngine::new(StreamingConfig::new(1_000, 1.0, 7, 11).unwrap()).unwrap();
        for i in 0..50_000i64 {
            engine
                .push(StreamEvent::Quote(Quote {
                    time_ms: i * 1_000,
                    bid_px: 100.0 + (i % 7) as f64 * 0.01,
                    bid_sz: 1.0 + (i % 3) as f64,
                    ask_px: 100.1 + (i % 7) as f64 * 0.01,
                    ask_sz: 1.0 + (i % 5) as f64,
                    segment: 0,
                }))
                .unwrap();
            engine
                .push(StreamEvent::Trade(Trade {
                    time_ms: i * 1_000 + 10,
                    price: 100.0,
                    qty: 1.3,
                    is_buyer_maker: i % 2 == 0,
                }))
                .unwrap();
        }
        engine.finish().unwrap();
        let (vpin_ring, lambda_ring, future, pre) = engine.retained_counts();
        assert!(vpin_ring <= 7, "vpin ring {vpin_ring}");
        assert!(lambda_ring <= 11, "lambda ring {lambda_ring}");
        assert_eq!(future, 0);
        assert_eq!(pre, 0);
        assert_eq!(engine.bars_finalized(), 50_000);
        assert!(engine.buckets_completed() > 60_000);
    }

    #[test]
    fn segment_boundary_bar_excluded_from_lambda() {
        // Fifteen bars of slope 2, a resync bar with a book jump,
        // then fifteen bars of slope 5. Lambda must never mix them.
        let mut quotes = Vec::new();
        let mut trades = Vec::new();
        let mut mid = 100.0;
        for i in 0..31i64 {
            let segment = if i <= 15 { 0 } else { 1 };
            if i == 16 {
                mid += 10.0;
            } else if i > 0 {
                let x = ((i - 1) % 15 + 1) as f64;
                mid += if i <= 15 {
                    2.0 * x * 0.001
                } else {
                    5.0 * x * 0.001
                };
            }
            quotes.push(Quote {
                time_ms: i * 1_000,
                bid_px: mid - 0.01,
                bid_sz: 1.0,
                ask_px: mid + 0.01,
                ask_sz: 1.0,
                segment,
            });
            if i >= 1 {
                let x = ((i - 1) % 15 + 1) as f64;
                trades.push(Trade {
                    time_ms: i * 1_000 + 10,
                    price: mid,
                    qty: x,
                    is_buyer_maker: false,
                });
            }
        }
        let report = verify_parity(
            &trades,
            &quotes,
            StreamingConfig::new(1_000, 100.0, 5, 60).unwrap(),
        )
        .unwrap();
        assert!(report.ok(), "mismatch: {:?}", report.first_mismatch);
        // Direct check: the boundary bar is a gap bar in flow terms.
        let flow = flow_bars(&trades, &quotes, 1_000);
        assert!(flow[15].gap_before, "segment boundary bar flagged");
        assert!(!flow[16].gap_before, "first clean bar of new segment");
    }

    #[test]
    fn config_validation_is_typed() {
        assert!(StreamingConfig::new(0, 1.0, 5, 5).is_err());
        assert!(StreamingConfig::new(1_000, 0.0, 5, 5).is_err());
        assert!(StreamingConfig::new(1_000, f64::NAN, 5, 5).is_err());
        assert!(StreamingConfig::new(1_000, 1.0, 0, 5).is_err());
        assert!(StreamingConfig::new(1_000, 1.0, 5, MAX_STREAM_WINDOW + 1).is_err());
        assert!(StreamingConfig::new(1_000, 1.0, 5, 5).is_ok());
    }

    #[test]
    fn empty_and_trade_only_streams() {
        let mut engine = StreamingEngine::new(cfg()).unwrap();
        assert!(engine.finish().unwrap().is_empty());
        assert!(
            engine
                .push(StreamEvent::Trade(Trade {
                    time_ms: 0,
                    price: 1.0,
                    qty: 1.0,
                    is_buyer_maker: false,
                }))
                .is_err(),
            "push after finish refused"
        );

        let mut engine = StreamingEngine::new(cfg()).unwrap();
        let out = engine
            .push(StreamEvent::Trade(Trade {
                time_ms: 0,
                price: 100.0,
                qty: 5.0,
                is_buyer_maker: false,
            }))
            .unwrap();
        assert_eq!(out.len(), 2, "two buckets of 2.0 from qty 5.0");
        assert!(engine.finish().unwrap().is_empty(), "no quotes, no bars");
        assert_eq!(engine.partial_bucket_fill(), 1.0);
    }

    #[test]
    fn digest_distinguishes_content() {
        let (trades, quotes) = fixture();
        let events = merged_events(&trades, &quotes);
        let mut a = StreamingEngine::new(cfg()).unwrap();
        let mut b = StreamingEngine::new(cfg()).unwrap();
        for &e in &events[..300] {
            a.push(e).unwrap();
            b.push(e).unwrap();
        }
        assert_eq!(a.state_digest(), b.state_digest());
        b.push(StreamEvent::Trade(Trade {
            time_ms: events[299].time_ms(),
            price: 100.0,
            qty: 0.5,
            is_buyer_maker: false,
        }))
        .unwrap();
        assert_ne!(a.state_digest(), b.state_digest());
    }

    #[test]
    fn bucket_expansion_cap_rejects_before_overflow_push() {
        let cfg = StreamingConfig::new(1_000, 1.0, 5, 5).unwrap();
        let mut engine = StreamingEngine::new(cfg).unwrap();
        let before = engine.state_digest();
        let err = engine.push(StreamEvent::Trade(Trade {
            time_ms: 0,
            price: 100.0,
            qty: (MAX_BUCKETS_PER_EXPANSION + 1) as f64,
            is_buyer_maker: false,
        }));
        assert!(matches!(err, Err(StreamError::UnrepresentableTrade { .. })));
        assert_eq!(engine.state_digest(), before);
    }
}
