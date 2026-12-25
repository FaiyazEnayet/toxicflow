//! Local limit order book with Binance diff-depth sync.
//!
//! Follows the exchange's documented procedure: buffer diff events, take a
//! REST snapshot, discard stale diffs, verify the [U, u] continuity, then
//! apply. A gap (U > last_id + 1) forces a full resync.
//!
//! Prices are stored as integer ticks (price * 1e8) so levels can live in a
//! `BTreeMap` and best bid/ask are O(log n).
//!
//! # The 1e-8 scale is not the tick size
//!
//! The internal 1e-8 scale is representation precision only: it is the
//! finest price the book can store, chosen so that every price with up to
//! eight decimal places round-trips exactly. It says nothing about which
//! prices the exchange will actually send for a symbol.
//!
//! The exchange tick-size filter is a separate, per-symbol rule: the
//! minimum price increment the venue accepts (for example 0.01 on
//! BTCUSDT). A price can be representable at 1e-8 yet invalid for the
//! symbol: 100.005 stores exactly at the 1e-8 scale but is off-tick for
//! a 0.01 filter, and the exchange would never send it. `TickFilter`
//! carries that rule, and `OrderBook::with_tick_filter` applies it.
//!
//! Without a filter the book still validates what needs no symbol:
//! prices must be finite, positive and representable at 1e-8, and
//! quantities must be finite and nonnegative, before any conversion.
//! A level that fails validation is never inserted; rejections are
//! counted and the last one is visible through `OrderBook::validity()`.
//!
//! # Exact decimal conversion
//!
//! Prices that arrive as decimal strings must enter through
//! `decimal_to_ticks` (or `TickFilter::to_ticks_decimal`), which parses
//! the string with integer arithmetic only and never passes through
//! `f64`. Routing the same string through `f64` first can land one
//! tick off: "87654321.98765432" converts to 8765432198765431 ticks
//! through `f64` and 8765432198765432 ticks exactly, and the f64
//! float-noise tolerance accepts a genuine ninth decimal place at
//! high prices ("10000000.000000001") that exact conversion rejects.
//! The book entry points `from_snapshot_ticks` and
//! `apply_diff_ticks` carry those exact ticks end to end.
//!
//! The `f64` entry points (`from_snapshot`, `apply_diff`) are kept
//! for prices built by float arithmetic and for journal
//! compatibility, where a price is already an `f64` and no decimal
//! string exists. Their residual is documented, not hidden: an
//! `f64` price cannot name every 1e-8 tick exactly, so wire data
//! must use the decimal entry points.
//!
//! # Price ladder
//!
//! `PriceLadder` is a bounded alternative to the `BTreeMap` book:
//! one slot per tick-size increment inside a fixed price band around
//! a centre, so best bid/ask are array lookups instead of tree
//! walks. A level outside the band is counted as overflow and never
//! stored; the ladder is valid only while the market stays in band,
//! which the caller checks through `overflow_rejected()`.

use std::collections::BTreeMap;
use std::fmt;

const TICK_SCALE: f64 = 1e8;

/// Largest finite `price * 1e8` that still converts to `i64` exactly.
/// Beyond 2^53 an `f64` can no longer hold every integer, so a price
/// whose scaled value reaches it is rejected as overflow rather than
/// rounded into a neighbouring tick.
const MAX_SCALED: f64 = 9_007_199_254_740_992.0; // 2^53

fn to_ticks(price: f64) -> i64 {
    (price * TICK_SCALE).round() as i64
}

fn from_ticks(ticks: i64) -> f64 {
    ticks as f64 / TICK_SCALE
}

/// What can go wrong parsing a plain decimal string exactly.
/// Callers map these onto the price- or quantity-flavoured
/// `TickError` variants.
#[derive(Debug, Clone, Copy, PartialEq)]
enum DecimalProblem {
    /// The string names NaN or an infinity.
    NonFinite,
    /// More than eight fractional digits: unrepresentable at 1e-8.
    Unrepresentable,
    /// Not a plain decimal number: no digits, an exponent, stray
    /// characters, or surrounding whitespace.
    Malformed,
    /// The scaled value does not fit in an exact integer below 2^53.
    Overflow,
}

/// Parse a plain decimal string into its exact 1e-8 scaled integer
/// value using integer arithmetic only. No `f64` is involved, so a
/// price exact in decimal converts exactly: "87654321.98765432" is
/// 8765432198765432 ticks, where the f64 route lands one tick low,
/// and "10000000.000000001" is rejected here while the f64
/// float-noise tolerance accepts it at that magnitude.
///
/// Accepted forms: an optional `+`/`-` sign, digits, and an optional
/// `.` with fractional digits ("5.", ".5" and "+100.25" are valid).
/// Exponent notation, underscores, whitespace, and anything else is
/// malformed. The returned value keeps its sign; callers apply the
/// sign rule for their domain (prices must be positive, quantities
/// must be non-negative).
fn parse_decimal_scaled(s: &str) -> Result<i64, DecimalProblem> {
    let lower = s.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "nan" | "+nan" | "-nan" | "inf" | "+inf" | "-inf" | "infinity" | "+infinity" | "-infinity"
    ) {
        return Err(DecimalProblem::NonFinite);
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let int_start = i;
    let mut int_val: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        int_val = int_val
            .checked_mul(10)
            .and_then(|v| v.checked_add((bytes[i] - b'0') as i64))
            .ok_or(DecimalProblem::Overflow)?;
        i += 1;
    }
    let int_digits = i - int_start;
    let mut frac_val: i64 = 0;
    let mut frac_digits = 0usize;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            if frac_digits < 8 {
                frac_val = frac_val * 10 + (bytes[i] - b'0') as i64;
            }
            frac_digits += 1;
            i += 1;
        }
    }
    if i != bytes.len() {
        return Err(DecimalProblem::Malformed);
    }
    if int_digits == 0 && frac_digits == 0 {
        return Err(DecimalProblem::Malformed);
    }
    if frac_digits > 8 {
        return Err(DecimalProblem::Unrepresentable);
    }
    for _ in frac_digits..8 {
        frac_val *= 10;
    }
    let scaled_int = int_val
        .checked_mul(100_000_000)
        .ok_or(DecimalProblem::Overflow)?;
    let mut ticks = scaled_int
        .checked_add(frac_val)
        .ok_or(DecimalProblem::Overflow)?;
    if ticks >= MAX_SCALED as i64 {
        return Err(DecimalProblem::Overflow);
    }
    if negative {
        ticks = -ticks;
    }
    Ok(ticks)
}

/// Convert a decimal price string to exact internal ticks, parsing
/// the string exactly (see `parse_decimal_scaled`). This is the
/// entry point for wire data: prices that arrive as decimal strings
/// must come through here, never through `f64`, or the one-tick
/// error above returns.
pub fn decimal_to_ticks(price: &str) -> Result<i64, TickError> {
    let ticks = parse_decimal_scaled(price).map_err(|p| match p {
        DecimalProblem::NonFinite => TickError::NonFinitePrice,
        DecimalProblem::Unrepresentable => TickError::UnrepresentablePrice,
        DecimalProblem::Malformed => TickError::MalformedPrice,
        DecimalProblem::Overflow => TickError::PriceOverflow,
    })?;
    if ticks <= 0 {
        return Err(TickError::NonPositivePrice);
    }
    Ok(ticks)
}

/// Parse a decimal quantity string exactly to its 1e-8 scaled
/// integer value, validating finiteness and representability. The
/// sign is kept: callers reject a negative value. The returned
/// integer converts back to the f64 magnitude as
/// `scaled as f64 / 1e8`; quantities stay f64 magnitudes by design,
/// only prices are stored as exact ticks.
pub fn decimal_qty_to_scaled(qty: &str) -> Result<i64, TickError> {
    parse_decimal_scaled(qty).map_err(|p| match p {
        DecimalProblem::NonFinite => TickError::NonFiniteQty,
        DecimalProblem::Unrepresentable => TickError::UnrepresentableQty,
        DecimalProblem::Malformed => TickError::MalformedQty,
        DecimalProblem::Overflow => TickError::UnrepresentableQty,
    })
}

/// True when `scaled` (a price or quantity times 1e8) is within float
/// noise of an integer tick: the value is representable at the 1e-8
/// scale. The tolerance is a few ulps of the scaled value (with a
/// floor), so a price built by float arithmetic a hair off a decimal,
/// for example best ask + 0.05, still converts, while a value with a
/// genuine ninth decimal place stays a clear miss: it sits 0.1 tick
/// units from the nearest integer, far above the tolerance at any
/// realistic price.
fn near_integer_tick(scaled: f64) -> bool {
    let tol = (scaled.abs() * 1.8e-15).max(1e-6);
    (scaled - scaled.round()).abs() <= tol
}

/// Convert a filter field (tick size, lot step, minimum quantity) to
/// internal 1e-8 units. Returns `None` when the value is nonfinite,
/// nonpositive, too large to convert exactly, has more than eight
/// decimal places, or converts to less than one internal tick. The
/// last case matters: a field of 1e-15 scales to 1e-7, which sits
/// within the float-noise tolerance of zero, so it used to convert
/// to exactly 0 ticks and every later remainder or division by that
/// field would panic or divide by zero. A filter field must name at
/// least one whole internal tick; the finest expressible field is
/// 1e-8, one tick.
fn scale_to_ticks(value: f64) -> Option<i64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let scaled = value * TICK_SCALE;
    if !scaled.is_finite() || scaled.abs() >= MAX_SCALED {
        return None;
    }
    if !near_integer_tick(scaled) {
        return None;
    }
    let ticks = to_ticks(value);
    if ticks < 1 {
        return None;
    }
    Some(ticks)
}

/// Why a price or quantity was rejected before conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TickError {
    /// Price is NaN or infinite.
    NonFinitePrice,
    /// Price is zero or negative.
    NonPositivePrice,
    /// Price is so large its 1e-8 scaled value no longer fits in an
    /// exact integer (at or beyond 2^53).
    PriceOverflow,
    /// Price has more than eight decimal places and cannot be stored
    /// exactly at the internal 1e-8 scale.
    UnrepresentablePrice,
    /// Price string is not a plain decimal number (no digits, an
    /// exponent, stray characters, or surrounding whitespace).
    MalformedPrice,
    /// Price is representable at 1e-8 but is not an exact multiple of
    /// the symbol tick size.
    OffTick { price: f64, tick_size: f64 },
    /// Quantity is NaN or infinite.
    NonFiniteQty,
    /// Quantity is negative. Zero is allowed: in a diff it removes
    /// the level.
    NegativeQty,
    /// Quantity has more than eight decimal places and cannot be
    /// stored exactly at the internal 1e-8 scale.
    UnrepresentableQty,
    /// Quantity string is not a plain decimal number.
    MalformedQty,
    /// Quantity is not an exact multiple of the lot step.
    OffLotStep { qty: f64, step_size: f64 },
    /// Quantity is positive but below the minimum quantity.
    BelowMinQty { qty: f64, min_qty: f64 },
    /// The filter itself is invalid: a non-positive, nonfinite, or
    /// unrepresentable tick size, lot step, or minimum quantity.
    InvalidFilter,
}

impl fmt::Display for TickError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TickError::NonFinitePrice => write!(f, "price is not finite"),
            TickError::NonPositivePrice => write!(f, "price is not positive"),
            TickError::PriceOverflow => {
                write!(f, "price is too large to convert to ticks exactly")
            }
            TickError::UnrepresentablePrice => {
                write!(f, "price has more than eight decimal places")
            }
            TickError::MalformedPrice => {
                write!(f, "price is not a plain decimal number")
            }
            TickError::OffTick { price, tick_size } => write!(
                f,
                "price {price} is not a multiple of tick size {tick_size}"
            ),
            TickError::NonFiniteQty => write!(f, "quantity is not finite"),
            TickError::NegativeQty => write!(f, "quantity is negative"),
            TickError::UnrepresentableQty => {
                write!(f, "quantity has more than eight decimal places")
            }
            TickError::MalformedQty => {
                write!(f, "quantity is not a plain decimal number")
            }
            TickError::OffLotStep { qty, step_size } => write!(
                f,
                "quantity {qty} is not a multiple of lot step {step_size}"
            ),
            TickError::BelowMinQty { qty, min_qty } => {
                write!(f, "quantity {qty} is below minimum quantity {min_qty}")
            }
            TickError::InvalidFilter => write!(f, "tick filter is invalid"),
        }
    }
}

impl std::error::Error for TickError {}

/// Validate a price with no symbol filter: finite, positive,
/// representable at 1e-8, and small enough to convert exactly.
/// Representability means the scaled value sits within float noise of
/// an integer tick (see `near_integer_tick`); an exact round-trip is
/// too strict, because a price built by float arithmetic can sit one
/// ulp off its decimal and still name the same tick.
fn checked_ticks(price: f64) -> Result<i64, TickError> {
    if !price.is_finite() {
        return Err(TickError::NonFinitePrice);
    }
    if price <= 0.0 {
        return Err(TickError::NonPositivePrice);
    }
    let scaled = price * TICK_SCALE;
    if !scaled.is_finite() || scaled.abs() >= MAX_SCALED {
        return Err(TickError::PriceOverflow);
    }
    if !near_integer_tick(scaled) {
        return Err(TickError::UnrepresentablePrice);
    }
    Ok(to_ticks(price))
}

/// Validate a quantity with no symbol filter: finite and nonnegative.
fn check_qty_unfiltered(qty: f64) -> Result<(), TickError> {
    if !qty.is_finite() {
        return Err(TickError::NonFiniteQty);
    }
    if qty < 0.0 {
        return Err(TickError::NegativeQty);
    }
    Ok(())
}

/// Validate one (price, qty) level and convert its price to ticks,
/// applying the tick filter when one is attached. A free function so
/// `apply_diff` can validate while holding a mutable borrow of a side.
fn convert_with(filter: Option<TickFilter>, price: f64, qty: f64) -> Result<i64, TickError> {
    match filter {
        Some(f) => {
            let ticks = f.to_ticks_checked(price)?;
            f.check_qty(qty)?;
            Ok(ticks)
        }
        None => {
            let ticks = checked_ticks(price)?;
            check_qty_unfiltered(qty)?;
            Ok(ticks)
        }
    }
}

/// Validate a price only and convert it to ticks, applying the tick
/// filter when one is attached. Removals carry no quantity, so no lot
/// rule applies to them.
fn convert_price_with(filter: Option<TickFilter>, price: f64) -> Result<i64, TickError> {
    match filter {
        Some(f) => f.to_ticks_checked(price),
        None => checked_ticks(price),
    }
}

/// Exchange tick-size / lot-size filter for one symbol.
///
/// The filter is the venue rule, not the internal representation: the
/// book stores prices at a 1e-8 scale (see the module docs) while the
/// filter says which of those prices the symbol may actually trade.
/// `tick_size` is the minimum price increment, `step_size` the minimum
/// quantity increment, `min_qty` the smallest positive quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickFilter {
    pub tick_size: f64,
    pub step_size: f64,
    pub min_qty: f64,
}

impl TickFilter {
    /// Build a filter. Every field must be finite, positive,
    /// representable at the internal 1e-8 scale, and at least one
    /// whole internal tick (1e-8): a smaller field such as 1e-15
    /// would convert to zero ticks and break every remainder check
    /// that divides by it, so it is `InvalidFilter`, field by field.
    pub fn new(tick_size: f64, step_size: f64, min_qty: f64) -> Result<Self, TickError> {
        for v in [tick_size, step_size, min_qty] {
            if scale_to_ticks(v).is_none() {
                return Err(TickError::InvalidFilter);
            }
        }
        Ok(Self {
            tick_size,
            step_size,
            min_qty,
        })
    }

    /// Representative Binance-style spot filter for BTCUSDT: 0.01 tick,
    /// 0.001 lot step, 0.001 minimum quantity. A fixture for tests and
    /// examples, not live exchange data.
    pub fn btc_usdt() -> Self {
        Self {
            tick_size: 0.01,
            step_size: 0.001,
            min_qty: 0.001,
        }
    }

    /// Representative Binance-style spot filter for ETHUSDT: 0.01 tick,
    /// 0.001 lot step, 0.001 minimum quantity. A fixture for tests and
    /// examples, not live exchange data.
    pub fn eth_usdt() -> Self {
        Self {
            tick_size: 0.01,
            step_size: 0.001,
            min_qty: 0.001,
        }
    }

    /// Finest filter the 1e-8 scale can express: every representable
    /// price is on-tick. Pins the boundary between the internal scale
    /// and the exchange rule.
    pub fn finest() -> Self {
        Self {
            tick_size: 0.00000001,
            step_size: 0.00000001,
            min_qty: 0.00000001,
        }
    }

    /// Convert a price to internal ticks, enforcing the filter:
    /// finite, positive, representable at 1e-8, and an exact multiple
    /// of the tick size, in that order.
    pub fn to_ticks_checked(&self, price: f64) -> Result<i64, TickError> {
        let ticks = checked_ticks(price)?;
        let tick_ticks = scale_to_ticks(self.tick_size).expect("filter validated at construction");
        if ticks % tick_ticks != 0 {
            return Err(TickError::OffTick {
                price,
                tick_size: self.tick_size,
            });
        }
        Ok(ticks)
    }

    /// Convert a decimal price string to internal ticks exactly,
    /// enforcing the filter. The string is parsed with integer
    /// arithmetic only (see `decimal_to_ticks`), so a price exact in
    /// decimal lands on its true tick, and the off-tick check is an
    /// exact integer remainder, not a float comparison.
    pub fn to_ticks_decimal(&self, price: &str) -> Result<i64, TickError> {
        let ticks = decimal_to_ticks(price)?;
        let tick_ticks = scale_to_ticks(self.tick_size).expect("filter validated at construction");
        if ticks % tick_ticks != 0 {
            return Err(TickError::OffTick {
                price: from_ticks(ticks),
                tick_size: self.tick_size,
            });
        }
        Ok(ticks)
    }

    /// Validate a decimal quantity string against the lot rule,
    /// exactly: the string must parse as a plain decimal with at
    /// most eight fractional digits, be non-negative, an exact
    /// multiple of the step, and at least the minimum quantity when
    /// positive. Zero is allowed (in a diff it removes the level).
    pub fn check_qty_decimal(&self, qty: &str) -> Result<(), TickError> {
        let scaled = decimal_qty_to_scaled(qty)?;
        if scaled < 0 {
            return Err(TickError::NegativeQty);
        }
        if scaled == 0 {
            return Ok(());
        }
        let step_ticks = scale_to_ticks(self.step_size).expect("filter validated at construction");
        if scaled % step_ticks != 0 {
            return Err(TickError::OffLotStep {
                qty: from_ticks(scaled),
                step_size: self.step_size,
            });
        }
        let min_ticks = scale_to_ticks(self.min_qty).expect("filter validated at construction");
        if scaled < min_ticks {
            return Err(TickError::BelowMinQty {
                qty: from_ticks(scaled),
                min_qty: self.min_qty,
            });
        }
        Ok(())
    }

    /// Validate a quantity against the lot rule. Zero is allowed (in a
    /// diff it removes the level); a positive quantity must be
    /// representable, an exact multiple of the step, and at least the
    /// minimum quantity.
    pub fn check_qty(&self, qty: f64) -> Result<(), TickError> {
        check_qty_unfiltered(qty)?;
        if qty == 0.0 {
            return Ok(());
        }
        let step_ticks = scale_to_ticks(self.step_size).expect("filter validated at construction");
        let scaled = qty * TICK_SCALE;
        if !scaled.is_finite() || scaled.abs() >= MAX_SCALED || !near_integer_tick(scaled) {
            return Err(TickError::UnrepresentableQty);
        }
        let qty_ticks = scaled.round() as i64;
        if qty_ticks % step_ticks != 0 {
            return Err(TickError::OffLotStep {
                qty,
                step_size: self.step_size,
            });
        }
        if qty < self.min_qty {
            return Err(TickError::BelowMinQty {
                qty,
                min_qty: self.min_qty,
            });
        }
        Ok(())
    }

    /// Convert internal ticks back to a decimal price.
    pub fn from_ticks(ticks: i64) -> f64 {
        from_ticks(ticks)
    }
}

/// Book validity and gap coverage metrics.
///
/// `is_crossed()` answers one question; this answers the rest, so
/// callers do not have to infer book health from a single flag.
/// Counters are cumulative since the book was constructed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BookValidity {
    /// Best bid >= best ask with both sides present.
    pub crossed: bool,
    /// Best bid == best ask with both sides present.
    pub locked: bool,
    /// Exactly one side has levels.
    pub one_sided: bool,
    /// Neither side has levels.
    pub empty: bool,
    /// Number of bid levels.
    pub n_bid_levels: usize,
    /// Number of ask levels.
    pub n_ask_levels: usize,
    /// Best ask minus best bid in internal 1e-8 ticks, when both
    /// sides are present.
    pub spread_ticks: Option<i64>,
    /// Levels rejected by validation since construction.
    pub invalid_rejected: u64,
    /// Sequence gaps seen since construction.
    pub gaps_seen: u64,
    /// Stale events seen since construction.
    pub stale_seen: u64,
    /// Events applied since construction.
    pub applied_events: u64,
    /// Fraction of update ids actually applied since construction:
    /// applied / (applied + missed in gaps). 1.0 when nothing was
    /// missed. The snapshot baseline itself is not counted: coverage
    /// measures the diff stream after it.
    pub id_coverage: f64,
    /// The most recent rejection, if any.
    pub last_rejection: Option<TickError>,
}

/// Outcome of applying one depthUpdate event.
#[derive(Debug, PartialEq, Eq)]
pub enum SyncResult {
    /// Book updated normally.
    Applied,
    /// Event range was fully consumed by the book (its last id is
    /// at or behind the book's last id); ignored.
    Stale,
    /// Events were missed; caller must resync from a fresh snapshot.
    Gap,
}

#[derive(Debug, Default, Clone)]
pub struct OrderBook {
    bids: BTreeMap<i64, f64>,
    asks: BTreeMap<i64, f64>,
    pub last_id: i64,
    filter: Option<TickFilter>,
    invalid_rejected: u64,
    gaps_seen: u64,
    stale_seen: u64,
    applied_events: u64,
    ids_applied: u64,
    ids_missed: u64,
    last_rejection: Option<TickError>,
}

impl OrderBook {
    pub fn new() -> Self {
        Self {
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            last_id: -1,
            filter: None,
            invalid_rejected: 0,
            gaps_seen: 0,
            stale_seen: 0,
            applied_events: 0,
            ids_applied: 0,
            ids_missed: 0,
            last_rejection: None,
        }
    }

    /// Attach an exchange tick-size / lot-size filter. Levels that
    /// fail the filter are rejected (counted, never inserted). Without
    /// a filter the book still validates finiteness, positivity, and
    /// 1e-8 representability, which need no symbol.
    pub fn with_tick_filter(mut self, filter: TickFilter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// The attached tick filter, if any.
    pub fn tick_filter(&self) -> Option<TickFilter> {
        self.filter
    }

    /// Levels rejected by validation since construction.
    pub fn invalid_rejected(&self) -> u64 {
        self.invalid_rejected
    }

    /// The most recent rejection, if any.
    pub fn last_rejection(&self) -> Option<TickError> {
        self.last_rejection
    }

    /// Book validity and gap coverage metrics. See `BookValidity`.
    pub fn validity(&self) -> BookValidity {
        let bid_t = self.bids.keys().next_back().copied();
        let ask_t = self.asks.keys().next().copied();
        let crossed = matches!((bid_t, ask_t), (Some(b), Some(a)) if b >= a);
        let locked = matches!((bid_t, ask_t), (Some(b), Some(a)) if b == a);
        let total = self.ids_applied + self.ids_missed;
        BookValidity {
            crossed,
            locked,
            one_sided: self.bids.is_empty() != self.asks.is_empty(),
            empty: self.is_empty(),
            n_bid_levels: self.bids.len(),
            n_ask_levels: self.asks.len(),
            spread_ticks: match (bid_t, ask_t) {
                (Some(b), Some(a)) => Some(a - b),
                _ => None,
            },
            invalid_rejected: self.invalid_rejected,
            gaps_seen: self.gaps_seen,
            stale_seen: self.stale_seen,
            applied_events: self.applied_events,
            id_coverage: if total == 0 {
                1.0
            } else {
                self.ids_applied as f64 / total as f64
            },
            last_rejection: self.last_rejection,
        }
    }

    fn reject(&mut self, e: TickError) {
        self.invalid_rejected += 1;
        self.last_rejection = Some(e);
    }

    /// Validate one (price, qty) level and convert its price to ticks,
    /// applying the tick filter when one is attached.
    fn convert(&self, price: f64, qty: f64) -> Result<i64, TickError> {
        convert_with(self.filter, price, qty)
    }

    /// Validate one snapshot level and convert its price. Zero
    /// quantity drops the level silently, as before; any other failure
    /// is counted and the level is skipped.
    fn checked_level(&mut self, price: f64, qty: f64) -> Option<(i64, f64)> {
        if qty == 0.0 {
            return None;
        }
        match self.convert(price, qty) {
            Ok(ticks) => Some((ticks, qty)),
            Err(e) => {
                self.reject(e);
                None
            }
        }
    }

    /// Validate exact ticks and a quantity: ticks must be positive
    /// and, with a filter attached, an exact multiple of the tick
    /// size; the quantity follows the filter lot rule (or, without a
    /// filter, finiteness and non-negativity).
    fn validate_ticks_qty(&self, ticks: i64, qty: f64) -> Result<(), TickError> {
        if ticks <= 0 {
            return Err(TickError::NonPositivePrice);
        }
        if let Some(f) = self.filter {
            let tick_ticks = scale_to_ticks(f.tick_size).expect("filter validated at construction");
            if ticks % tick_ticks != 0 {
                return Err(TickError::OffTick {
                    price: from_ticks(ticks),
                    tick_size: f.tick_size,
                });
            }
            f.check_qty(qty)
        } else {
            check_qty_unfiltered(qty)
        }
    }

    /// Validate one exact-tick snapshot level. Zero quantity drops
    /// the level silently, as before; any other failure is counted
    /// and the level is skipped.
    fn checked_level_ticks(&mut self, ticks: i64, qty: f64) -> Option<(i64, f64)> {
        if qty == 0.0 {
            return None;
        }
        match self.validate_ticks_qty(ticks, qty) {
            Ok(()) => Some((ticks, qty)),
            Err(e) => {
                self.reject(e);
                None
            }
        }
    }

    /// Load a REST snapshot. `bids`/`asks` are (price, qty) pairs.
    /// Levels that fail validation are never inserted and are counted;
    /// see `validity()`.
    pub fn from_snapshot(&mut self, bids: &[(f64, f64)], asks: &[(f64, f64)], last_id: i64) {
        self.bids = bids
            .iter()
            .filter_map(|(p, q)| self.checked_level(*p, *q))
            .collect();
        self.asks = asks
            .iter()
            .filter_map(|(p, q)| self.checked_level(*p, *q))
            .collect();
        self.last_id = last_id;
    }

    /// Load a snapshot whose prices are already exact ticks (from
    /// `decimal_to_ticks` or `TickFilter::to_ticks_decimal`). The tick
    /// path never passes a price through `f64`, so a price exact in
    /// decimal lands on its true tick. Validation is the same as the
    /// `f64` path: invalid levels are never inserted and are counted.
    pub fn from_snapshot_ticks(&mut self, bids: &[(i64, f64)], asks: &[(i64, f64)], last_id: i64) {
        self.bids = bids
            .iter()
            .filter_map(|(t, q)| self.checked_level_ticks(*t, *q))
            .collect();
        self.asks = asks
            .iter()
            .filter_map(|(t, q)| self.checked_level_ticks(*t, *q))
            .collect();
        self.last_id = last_id;
    }

    /// Sequence check shared by the `f64` and tick diff paths:
    /// `Some(Stale)` or `Some(Gap)` (counters updated) when the event
    /// does not continue the stream, `None` when it applies. A range
    /// ending at or behind `last_id` is fully consumed and stale:
    /// it carries no new ids, so its levels never overwrite the
    /// committed book.
    fn check_ids(&mut self, u_first: i64, u_last: i64) -> Option<SyncResult> {
        if u_last <= self.last_id {
            self.stale_seen += 1;
            return Some(SyncResult::Stale);
        }
        if u_first > self.last_id + 1 {
            self.gaps_seen += 1;
            self.ids_missed += (u_first - self.last_id - 1) as u64;
            return Some(SyncResult::Gap);
        }
        None
    }

    /// Apply already-validated tick levels after the sequence check:
    /// a zero quantity removes the level, otherwise the level is
    /// inserted. Rejections counted here were found during
    /// conversion or validation; the valid remainder still applies.
    fn apply_ticks_inner(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
        rejections: Vec<TickError>,
    ) -> SyncResult {
        // Ids this event covers for the first time: its own span past
        // the previous baseline, so a redelivery counts nothing twice
        // and the first event after construction counts only its span.
        let new_ids = (u_last - self.last_id.max(u_first - 1)).max(0) as u64;
        for (book, levels) in [(&mut self.bids, bids), (&mut self.asks, asks)] {
            for (ticks, qty) in levels {
                if *qty == 0.0 {
                    book.remove(ticks);
                } else {
                    book.insert(*ticks, *qty);
                }
            }
        }
        for e in rejections {
            self.reject(e);
        }
        self.ids_applied += new_ids;
        self.applied_events += 1;
        self.last_id = u_last;
        SyncResult::Applied
    }

    /// Apply one depthUpdate. `bids`/`asks` are (price, qty) level updates;
    /// a zero quantity removes the level. Levels that fail validation
    /// are skipped and counted; the valid remainder still applies.
    pub fn apply_diff(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> SyncResult {
        if let Some(r) = self.check_ids(u_first, u_last) {
            return r;
        }
        // Convert through the free functions (the loop holds a
        // mutable borrow of each side map) and count rejections after.
        let filter = self.filter;
        let mut rejections: Vec<TickError> = Vec::new();
        let mut bids_t: Vec<(i64, f64)> = Vec::with_capacity(bids.len());
        let mut asks_t: Vec<(i64, f64)> = Vec::with_capacity(asks.len());
        for (out, levels) in [(&mut bids_t, bids), (&mut asks_t, asks)] {
            for (price, qty) in levels {
                if *qty == 0.0 {
                    // Removal: the price still has to name a level.
                    // An unconvertible price names none, so it is a
                    // counted rejection rather than a removal.
                    match convert_price_with(filter, *price) {
                        Ok(t) => out.push((t, 0.0)),
                        Err(e) => rejections.push(e),
                    }
                } else {
                    match convert_with(filter, *price, *qty) {
                        Ok(t) => out.push((t, *qty)),
                        Err(e) => rejections.push(e),
                    }
                }
            }
        }
        self.apply_ticks_inner(u_first, u_last, &bids_t, &asks_t, rejections)
    }

    /// Apply one depthUpdate whose prices are already exact ticks
    /// (from `decimal_to_ticks` or `TickFilter::to_ticks_decimal`).
    /// Same sequence and validation rules as `apply_diff`; the tick
    /// path never passes a price through `f64`.
    pub fn apply_diff_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        if let Some(r) = self.check_ids(u_first, u_last) {
            return r;
        }
        let mut rejections: Vec<TickError> = Vec::new();
        let mut bids_t: Vec<(i64, f64)> = Vec::with_capacity(bids.len());
        let mut asks_t: Vec<(i64, f64)> = Vec::with_capacity(asks.len());
        for (out, levels) in [(&mut bids_t, bids), (&mut asks_t, asks)] {
            for (ticks, qty) in levels {
                // A removal carries no quantity rule, but the ticks
                // still have to name a level; a quantity of zero
                // passes `validate_ticks_qty` either way.
                match self.validate_ticks_qty(*ticks, *qty) {
                    Ok(()) => out.push((*ticks, *qty)),
                    Err(e) => rejections.push(e),
                }
            }
        }
        self.apply_ticks_inner(u_first, u_last, &bids_t, &asks_t, rejections)
    }

    /// Apply a depth update that starts past the last applied id, taking
    /// it as the new baseline. A journal replay uses this once after a
    /// snapshot: the updates buffered across the snapshot merge are
    /// recorded only as the snapshot boundary, so the first update after
    /// it legitimately starts past the snapshot id.
    pub fn apply_diff_baseline(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> SyncResult {
        self.last_id = u_first - 1;
        self.apply_diff(u_first, u_last, bids, asks)
    }

    /// Tick-path form of `apply_diff_baseline`.
    pub fn apply_diff_baseline_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        self.last_id = u_first - 1;
        self.apply_diff_ticks(u_first, u_last, bids, asks)
    }

    pub fn best_bid(&self) -> Option<(f64, f64)> {
        self.bids
            .iter()
            .next_back()
            .map(|(t, q)| (from_ticks(*t), *q))
    }

    pub fn best_ask(&self) -> Option<(f64, f64)> {
        self.asks.iter().next().map(|(t, q)| (from_ticks(*t), *q))
    }

    /// Best bid as exact (ticks, qty). Same value as `best_bid`,
    /// without the round-trip through `f64`.
    pub fn best_bid_ticks(&self) -> Option<(i64, f64)> {
        self.bids.iter().next_back().map(|(t, q)| (*t, *q))
    }

    /// Best ask as exact (ticks, qty).
    pub fn best_ask_ticks(&self) -> Option<(i64, f64)> {
        self.asks.iter().next().map(|(t, q)| (*t, *q))
    }

    pub fn midprice(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some((b, _)), Some((a, _))) => Some((b + a) / 2.0),
            _ => None,
        }
    }

    pub fn spread(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some((b, _)), Some((a, _))) => Some(a - b),
            _ => None,
        }
    }

    /// (bid_px, bid_sz, ask_px, ask_sz) at the touch.
    pub fn touch(&self) -> Option<(f64, f64, f64, f64)> {
        match (self.best_bid(), self.best_ask()) {
            (Some((bp, bq)), Some((ap, aq))) => Some((bp, bq, ap, aq)),
            _ => None,
        }
    }

    /// (bid volume - ask volume) / (bid volume + ask volume), top `n` levels.
    pub fn imbalance(&self, n: usize) -> Option<f64> {
        let bv: f64 = self.bids.iter().rev().take(n).map(|(_, q)| q).sum();
        let av: f64 = self.asks.iter().take(n).map(|(_, q)| q).sum();
        if bv + av == 0.0 {
            None
        } else {
            Some((bv - av) / (bv + av))
        }
    }

    pub fn len(&self) -> usize {
        self.bids.len() + self.asks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bids.is_empty() && self.asks.is_empty()
    }

    /// True when the book holds both sides and best bid >= best ask.
    ///
    /// A crossed book cannot arise from a correctly synchronized exchange
    /// stream; it signals stale data, a missed update, or a bad snapshot.
    /// This is one flag only; `validity()` reports the full picture
    /// (locked, one-sided, empty, spread, rejections, gap coverage).
    pub fn is_crossed(&self) -> bool {
        match (self.best_bid(), self.best_ask()) {
            (Some((b, _)), Some((a, _))) => b >= a,
            _ => false,
        }
    }

    /// Bid levels as (price, qty), ascending by price.
    pub fn bid_levels(&self) -> Vec<(f64, f64)> {
        self.bids
            .iter()
            .map(|(t, q)| (from_ticks(*t), *q))
            .collect()
    }

    /// Ask levels as (price, qty), ascending by price.
    pub fn ask_levels(&self) -> Vec<(f64, f64)> {
        self.asks
            .iter()
            .map(|(t, q)| (from_ticks(*t), *q))
            .collect()
    }

    /// Bid levels as exact (ticks, qty), ascending by price.
    pub fn bid_levels_ticks(&self) -> Vec<(i64, f64)> {
        self.bids.iter().map(|(t, q)| (*t, *q)).collect()
    }

    /// Ask levels as exact (ticks, qty), ascending by price.
    pub fn ask_levels_ticks(&self) -> Vec<(i64, f64)> {
        self.asks.iter().map(|(t, q)| (*t, *q)).collect()
    }
}

/// A bounded price ladder: one slot per tick-size increment inside a
/// fixed price band, as an alternative to the `BTreeMap` book.
///
/// Slots are indexed by tick-size units, not by 1e-8 ticks, so the
/// band stays small: with a 0.01 tick and 20,000 slots the band is
/// $200 wide. The ladder is built from a per-symbol `TickFilter`,
/// which supplies the tick size and the lot rule, and a centre price
/// the band is centred on.
///
/// A level outside the band is counted as overflow and never stored,
/// so the ladder is only a faithful book while the market stays in
/// band; the caller must check `overflow_rejected()`. Within the
/// band the ladder and the `BTreeMap` book apply the same rules
/// (same sequence checks, same validation, same rejection counting)
/// and must agree on every touch.
#[derive(Debug, Clone)]
pub struct PriceLadder {
    filter: TickFilter,
    /// Tick size in 1e-8 units; one ladder slot per unit.
    tick_ticks: i64,
    /// Absolute slot index of `bids[0]` / `asks[0]`.
    base_slot: i64,
    bids: Vec<Option<f64>>,
    asks: Vec<Option<f64>>,
    best_bid_slot: Option<i64>,
    best_ask_slot: Option<i64>,
    pub last_id: i64,
    invalid_rejected: u64,
    overflow_rejected: u64,
    gaps_seen: u64,
    stale_seen: u64,
    applied_events: u64,
    ids_applied: u64,
    ids_missed: u64,
    last_rejection: Option<TickError>,
}

impl PriceLadder {
    /// Build an empty ladder centred on `center_ticks` with
    /// `capacity_slots` slots per side. The centre should be
    /// on-tick; an off-centre value still works (slots are computed
    /// with Euclidean division) but the band edges shift by up to
    /// one tick.
    pub fn new(filter: TickFilter, center_ticks: i64, capacity_slots: usize) -> Self {
        assert!(capacity_slots > 0, "ladder capacity must be positive");
        let tick_ticks =
            scale_to_ticks(filter.tick_size).expect("filter validated at construction");
        let center_slot = center_ticks.div_euclid(tick_ticks);
        let base_slot = center_slot - (capacity_slots / 2) as i64;
        Self {
            filter,
            tick_ticks,
            base_slot,
            bids: vec![None; capacity_slots],
            asks: vec![None; capacity_slots],
            best_bid_slot: None,
            best_ask_slot: None,
            last_id: -1,
            invalid_rejected: 0,
            overflow_rejected: 0,
            gaps_seen: 0,
            stale_seen: 0,
            applied_events: 0,
            ids_applied: 0,
            ids_missed: 0,
            last_rejection: None,
        }
    }

    /// The attached tick filter (tick size, lot step, minimum
    /// quantity).
    pub fn tick_filter(&self) -> TickFilter {
        self.filter
    }

    /// Levels rejected by validation since construction.
    pub fn invalid_rejected(&self) -> u64 {
        self.invalid_rejected
    }

    /// Levels outside the band since construction, never stored.
    pub fn overflow_rejected(&self) -> u64 {
        self.overflow_rejected
    }

    /// The most recent validation rejection, if any.
    pub fn last_rejection(&self) -> Option<TickError> {
        self.last_rejection
    }

    /// Sequence gaps seen since construction.
    pub fn gaps_seen(&self) -> u64 {
        self.gaps_seen
    }

    /// Stale events seen since construction.
    pub fn stale_seen(&self) -> u64 {
        self.stale_seen
    }

    /// Events applied since construction.
    pub fn applied_events(&self) -> u64 {
        self.applied_events
    }

    fn reject(&mut self, e: TickError) {
        self.invalid_rejected += 1;
        self.last_rejection = Some(e);
    }

    /// Slot index for exact ticks, or `None` when the price is
    /// outside the band.
    fn slot_of(&self, ticks: i64) -> Option<usize> {
        let slot = ticks.div_euclid(self.tick_ticks);
        let idx = slot - self.base_slot;
        if idx < 0 || idx as usize >= self.bids.len() {
            None
        } else {
            Some(idx as usize)
        }
    }

    /// Validate exact ticks and a quantity under the filter. Ticks
    /// must be positive and an exact multiple of the tick size; the
    /// quantity follows the lot rule.
    fn validate(&self, ticks: i64, qty: f64) -> Result<(), TickError> {
        if ticks <= 0 {
            return Err(TickError::NonPositivePrice);
        }
        if ticks % self.tick_ticks != 0 {
            return Err(TickError::OffTick {
                price: from_ticks(ticks),
                tick_size: self.filter.tick_size,
            });
        }
        self.filter.check_qty(qty)
    }

    /// Insert or remove one validated level. A zero quantity removes
    /// the level; anything else sets it. Returns false when the price
    /// is outside the band (counted by the caller as overflow).
    fn put(&mut self, side_bids: bool, ticks: i64, qty: f64) -> bool {
        let Some(idx) = self.slot_of(ticks) else {
            return false;
        };
        let slot = ticks.div_euclid(self.tick_ticks);
        let removed_best = if qty == 0.0 {
            let slots = if side_bids {
                &mut self.bids
            } else {
                &mut self.asks
            };
            slots[idx] = None;
            let best = if side_bids {
                self.best_bid_slot
            } else {
                self.best_ask_slot
            };
            best == Some(slot)
        } else {
            let slots = if side_bids {
                &mut self.bids
            } else {
                &mut self.asks
            };
            slots[idx] = Some(qty);
            let best = if side_bids {
                &mut self.best_bid_slot
            } else {
                &mut self.best_ask_slot
            };
            *best = Some(match *best {
                None => slot,
                Some(b) if side_bids => b.max(slot),
                Some(b) => b.min(slot),
            });
            false
        };
        if removed_best {
            let next = self.rescan(side_bids);
            if side_bids {
                self.best_bid_slot = next;
            } else {
                self.best_ask_slot = next;
            }
        }
        true
    }

    /// Find the next occupied slot after removing the best: scan down
    /// for bids (best is the highest slot), up for asks. Returns the
    /// absolute slot index. A rescan only follows a removal of the
    /// best level, and the vector is small (capacity slots).
    fn rescan(&self, side_bids: bool) -> Option<i64> {
        let slots = if side_bids { &self.bids } else { &self.asks };
        let pos = if side_bids {
            slots.iter().rposition(|s| s.is_some())
        } else {
            slots.iter().position(|s| s.is_some())
        };
        pos.map(|i| self.slot_at(i))
    }

    /// Absolute slot index of the vector position `i`.
    fn slot_at(&self, i: usize) -> i64 {
        self.base_slot + i as i64
    }

    /// Load a snapshot whose prices are already exact ticks. Same
    /// rules as `OrderBook::from_snapshot_ticks`: zero quantity drops
    /// the level silently, other failures are counted, and levels
    /// outside the band are counted as overflow and never stored.
    pub fn from_snapshot_ticks(&mut self, bids: &[(i64, f64)], asks: &[(i64, f64)], last_id: i64) {
        self.bids.fill(None);
        self.asks.fill(None);
        self.best_bid_slot = None;
        self.best_ask_slot = None;
        for (side_bids, levels) in [(true, bids), (false, asks)] {
            for (ticks, qty) in levels {
                if *qty == 0.0 {
                    continue;
                }
                match self.validate(*ticks, *qty) {
                    Ok(()) => {
                        if !self.put(side_bids, *ticks, *qty) {
                            self.overflow_rejected += 1;
                        }
                    }
                    Err(e) => self.reject(e),
                }
            }
        }
        self.last_id = last_id;
    }

    /// Sequence check: `Some(Stale)` or `Some(Gap)` (counters
    /// updated) when the event does not continue the stream, `None`
    /// when it applies. Same rule as `OrderBook`: a range ending at
    /// or behind `last_id` is fully consumed and stale.
    fn check_ids(&mut self, u_first: i64, u_last: i64) -> Option<SyncResult> {
        if u_last <= self.last_id {
            self.stale_seen += 1;
            return Some(SyncResult::Stale);
        }
        if u_first > self.last_id + 1 {
            self.gaps_seen += 1;
            self.ids_missed += (u_first - self.last_id - 1) as u64;
            return Some(SyncResult::Gap);
        }
        None
    }

    /// Apply one depthUpdate whose prices are already exact ticks.
    /// Same sequence and validation rules as
    /// `OrderBook::apply_diff_ticks`; levels outside the band are
    /// counted as overflow and never stored.
    pub fn apply_diff_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        if let Some(r) = self.check_ids(u_first, u_last) {
            return r;
        }
        let new_ids = (u_last - self.last_id.max(u_first - 1)).max(0) as u64;
        for (side_bids, levels) in [(true, bids), (false, asks)] {
            for (ticks, qty) in levels {
                // A removal carries no quantity rule, but the ticks
                // still have to name a level; zero passes `validate`
                // either way.
                match self.validate(*ticks, *qty) {
                    Ok(()) => {
                        if !self.put(side_bids, *ticks, *qty) {
                            self.overflow_rejected += 1;
                        }
                    }
                    Err(e) => self.reject(e),
                }
            }
        }
        self.ids_applied += new_ids;
        self.applied_events += 1;
        self.last_id = u_last;
        SyncResult::Applied
    }

    /// Tick-path form of the baseline apply: the update starts past
    /// the last applied id and is taken as the new baseline.
    pub fn apply_diff_baseline_ticks(
        &mut self,
        u_first: i64,
        u_last: i64,
        bids: &[(i64, f64)],
        asks: &[(i64, f64)],
    ) -> SyncResult {
        self.last_id = u_first - 1;
        self.apply_diff_ticks(u_first, u_last, bids, asks)
    }

    /// Best bid as exact (ticks, qty).
    pub fn best_bid_ticks(&self) -> Option<(i64, f64)> {
        let slot = self.best_bid_slot?;
        let idx = (slot - self.base_slot) as usize;
        self.bids[idx].map(|q| (slot * self.tick_ticks, q))
    }

    /// Best ask as exact (ticks, qty).
    pub fn best_ask_ticks(&self) -> Option<(i64, f64)> {
        let slot = self.best_ask_slot?;
        let idx = (slot - self.base_slot) as usize;
        self.asks[idx].map(|q| (slot * self.tick_ticks, q))
    }

    /// Best bid as (price, qty).
    pub fn best_bid(&self) -> Option<(f64, f64)> {
        self.best_bid_ticks().map(|(t, q)| (from_ticks(t), q))
    }

    /// Best ask as (price, qty).
    pub fn best_ask(&self) -> Option<(f64, f64)> {
        self.best_ask_ticks().map(|(t, q)| (from_ticks(t), q))
    }

    /// (bid_px, bid_sz, ask_px, ask_sz) at the touch.
    pub fn touch(&self) -> Option<(f64, f64, f64, f64)> {
        match (self.best_bid(), self.best_ask()) {
            (Some((bp, bq)), Some((ap, aq))) => Some((bp, bq, ap, aq)),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        self.bids.iter().filter(|s| s.is_some()).count()
            + self.asks.iter().filter(|s| s.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.best_bid_slot.is_none() && self.best_ask_slot.is_none()
    }

    /// Bid levels as exact (ticks, qty), ascending by price.
    pub fn bid_levels_ticks(&self) -> Vec<(i64, f64)> {
        self.bids
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|q| (self.slot_at(i) * self.tick_ticks, q)))
            .collect()
    }

    /// Ask levels as exact (ticks, qty), ascending by price.
    pub fn ask_levels_ticks(&self) -> Vec<(i64, f64)> {
        self.asks
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|q| (self.slot_at(i) * self.tick_ticks, q)))
            .collect()
    }

    /// Bid levels as (price, qty), ascending by price.
    pub fn bid_levels(&self) -> Vec<(f64, f64)> {
        self.bid_levels_ticks()
            .into_iter()
            .map(|(t, q)| (from_ticks(t), q))
            .collect()
    }

    /// Ask levels as (price, qty), ascending by price.
    pub fn ask_levels(&self) -> Vec<(f64, f64)> {
        self.ask_levels_ticks()
            .into_iter()
            .map(|(t, q)| (from_ticks(t), q))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book() -> OrderBook {
        let mut b = OrderBook::new();
        b.from_snapshot(
            &[(100.0, 5.0), (99.9, 3.0)],
            &[(100.1, 4.0), (100.2, 2.0)],
            10,
        );
        b
    }

    #[test]
    fn best_quotes_and_mid() {
        let b = book();
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
        assert_eq!(b.best_ask(), Some((100.1, 4.0)));
        assert!((b.midprice().unwrap() - 100.05).abs() < 1e-9);
        assert!((b.spread().unwrap() - 0.1).abs() < 1e-9);
    }

    #[test]
    fn apply_diff_updates_and_removes() {
        let mut b = book();
        // update 100.0 qty, remove 99.9, add 99.8
        let r = b.apply_diff(11, 11, &[(100.0, 7.0), (99.9, 0.0), (99.8, 1.0)], &[]);
        assert_eq!(r, SyncResult::Applied);
        assert_eq!(b.best_bid(), Some((100.0, 7.0)));
        assert_eq!(b.bids.len(), 2);
        assert_eq!(b.last_id, 11);
    }

    #[test]
    fn stale_event_ignored() {
        let mut b = book();
        let r = b.apply_diff(5, 9, &[(100.0, 99.0)], &[]);
        assert_eq!(r, SyncResult::Stale);
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    }

    #[test]
    fn gap_detected() {
        let mut b = book();
        let r = b.apply_diff(12, 13, &[(100.0, 99.0)], &[]);
        assert_eq!(r, SyncResult::Gap);
        // book untouched
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    }

    #[test]
    fn imbalance_sign() {
        let b = book();
        // bids 5+3=8, asks 4+2=6 -> (8-6)/14
        let imb = b.imbalance(5).unwrap();
        assert!((imb - 2.0 / 14.0).abs() < 1e-9);
    }

    #[test]
    fn empty_book_quotes_none() {
        let b = OrderBook::new();
        assert_eq!(b.midprice(), None);
        assert_eq!(b.touch(), None);
        assert_eq!(b.imbalance(5), None);
    }

    #[test]
    fn exact_next_update_applies() {
        let mut b = book();
        let r = b.apply_diff(11, 11, &[(100.0, 8.0)], &[]);
        assert_eq!(r, SyncResult::Applied);
        assert_eq!(b.last_id, 11);
        assert_eq!(b.best_bid(), Some((100.0, 8.0)));
    }

    #[test]
    fn overlapping_redelivery_is_stale() {
        let mut b = book();
        // fully consumed range: stale, state must not change
        let r = b.apply_diff(9, 10, &[(100.0, 5.0)], &[(100.1, 4.0)]);
        assert_eq!(r, SyncResult::Stale);
        assert_eq!(b.last_id, 10);
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
        assert_eq!(b.best_ask(), Some((100.1, 4.0)));
    }

    #[test]
    fn partially_overlapping_event_applies() {
        let mut b = book();
        // U <= last_id < u: newer tail must be honored
        let r = b.apply_diff(10, 12, &[(100.0, 9.0)], &[]);
        assert_eq!(r, SyncResult::Applied);
        assert_eq!(b.last_id, 12);
        assert_eq!(b.best_bid(), Some((100.0, 9.0)));
    }

    #[test]
    fn duplicate_update_id_is_stale() {
        let mut b = book();
        // range ending exactly at last_id carries no new ids
        let r = b.apply_diff(10, 10, &[(100.0, 5.0)], &[]);
        assert_eq!(r, SyncResult::Stale);
        assert_eq!(b.last_id, 10);
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    }

    #[test]
    fn one_past_boundary_is_gap() {
        let mut b = book();
        // U == last_id + 2 misses exactly one update
        let r = b.apply_diff(12, 12, &[], &[]);
        assert_eq!(r, SyncResult::Gap);
        assert_eq!(b.last_id, 10);
    }

    #[test]
    fn fully_stale_range_ignored() {
        let mut b = book();
        // u <= last_id: entirely consumed by the book
        let r = b.apply_diff(7, 9, &[(100.0, 1.0)], &[(100.1, 1.0)]);
        assert_eq!(r, SyncResult::Stale);
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
        assert_eq!(b.best_ask(), Some((100.1, 4.0)));
    }

    #[test]
    fn snapshot_replaces_book_entirely() {
        let mut b = book();
        b.from_snapshot(&[(200.0, 1.0)], &[(200.5, 1.0)], 500);
        assert_eq!(b.best_bid(), Some((200.0, 1.0)));
        assert_eq!(b.best_ask(), Some((200.5, 1.0)));
        assert_eq!(b.last_id, 500);
        assert_eq!(b.len(), 2);
        // old levels are gone
        assert_eq!(b.bid_levels(), vec![(200.0, 1.0)]);
    }

    #[test]
    fn snapshot_drops_zero_and_negative_qty() {
        let mut b = OrderBook::new();
        b.from_snapshot(
            &[(100.0, 5.0), (99.9, 0.0), (99.8, -2.0)],
            &[(100.1, 0.0)],
            1,
        );
        assert_eq!(b.bid_levels(), vec![(100.0, 5.0)]);
        assert_eq!(b.ask_levels(), Vec::<(f64, f64)>::new());
    }

    #[test]
    fn crossed_book_detected() {
        let mut b = OrderBook::new();
        // bid above ask: crossed
        b.from_snapshot(&[(100.2, 5.0)], &[(100.1, 4.0)], 1);
        assert!(b.is_crossed());
        // a diff that uncrosses clears the flag
        b.apply_diff(2, 2, &[(100.2, 0.0), (99.9, 5.0)], &[]);
        assert!(!b.is_crossed());
    }

    #[test]
    fn crossed_book_edge_cases() {
        let b = OrderBook::new();
        assert!(!b.is_crossed()); // empty: not crossed, just empty
        let mut one_sided = OrderBook::new();
        one_sided.from_snapshot(&[(100.0, 5.0)], &[], 1);
        assert!(!one_sided.is_crossed());
        // locked market (bid == ask) counts as crossed
        let mut locked = OrderBook::new();
        locked.from_snapshot(&[(100.0, 5.0)], &[(100.0, 4.0)], 1);
        assert!(locked.is_crossed());
    }

    #[test]
    fn level_accessors_cover_whole_book() {
        let b = book();
        assert_eq!(b.bid_levels(), vec![(99.9, 3.0), (100.0, 5.0)]);
        assert_eq!(b.ask_levels(), vec![(100.1, 4.0), (100.2, 2.0)]);
    }

    #[test]
    fn removing_absent_level_is_noop() {
        let mut b = book();
        let before = b.bid_levels();
        let r = b.apply_diff(11, 11, &[(77.7, 0.0)], &[(88.8, 0.0)]);
        assert_eq!(r, SyncResult::Applied);
        assert_eq!(b.bid_levels(), before);
    }

    #[test]
    fn book_emptied_by_diffs_stays_usable() {
        let mut b = book();
        b.apply_diff(
            11,
            11,
            &[(100.0, 0.0), (99.9, 0.0)],
            &[(100.1, 0.0), (100.2, 0.0)],
        );
        assert!(b.is_empty());
        assert_eq!(b.best_bid(), None);
        assert_eq!(b.midprice(), None);
        assert!(!b.is_crossed());
        // and can be repopulated
        let r = b.apply_diff(12, 12, &[(100.0, 5.0)], &[(100.1, 4.0)]);
        assert_eq!(r, SyncResult::Applied);
        assert_eq!(b.best_bid(), Some((100.0, 5.0)));
    }

    #[test]
    fn audit_tick_filter_field_below_one_tick_is_invalid() {
        // Each field independently: 1e-15 scales to 1e-7 internal
        // units, within float-noise tolerance of zero, and used to
        // convert to exactly 0 ticks. Every position must error.
        assert_eq!(
            TickFilter::new(1e-15, 0.001, 0.001),
            Err(TickError::InvalidFilter)
        );
        assert_eq!(
            TickFilter::new(0.01, 1e-15, 0.001),
            Err(TickError::InvalidFilter)
        );
        assert_eq!(
            TickFilter::new(0.01, 0.001, 1e-15),
            Err(TickError::InvalidFilter)
        );
        // The boundary itself is valid: one whole internal tick in
        // every field is the finest expressible filter.
        assert!(TickFilter::new(0.00000001, 0.00000001, 0.00000001).is_ok());
        assert!(TickFilter::new(0.01, 0.001, 0.001).is_ok());
    }
}
