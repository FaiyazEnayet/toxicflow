//! Multi-session study contract, manifest validation, and baseline
//! capture (P5 part 1).
//!
//! The original recorded session is about 3.26 hours long. That is too
//! narrow to establish whether short-horizon order-flow signals persist
//! across days and market conditions, so the follow-up study runs on
//! independently captured sessions. Part 1 settles the input contract
//! before any model result is computed on those sessions:
//!
//! * Provenance. Every session is one independent capture of BTCUSDT
//!   from the public market-data endpoints the recorder already uses
//!   (`wss://data-stream.binance.vision` for the aggregate-trade and
//!   100 ms depth streams, `https://data-api.binance.vision` for the
//!   depth snapshot). No account or API key is involved. Raw captures
//!   stay local; the repository records only per-file SHA-256 checksums,
//!   byte counts, session metadata, and derived summary statistics.
//! * Partition. Sessions are ordered chronologically and partitioned by
//!   whole session, never split inside a session. The final
//!   [`P5_CONFIRMATION_SESSIONS`] sessions form one confirmation set.
//!   Part 1 records their provenance and time coverage only; it does
//!   not compute baseline statistics or any model result on them, so
//!   they stay untouched until candidate selection freezes in part 2.
//! * Baseline capture. For development sessions only, part 1 measures
//!   the regimes the study must survive: trade rate, quoted spread,
//!   mid-price volatility, signed volume imbalance, quote gaps, and
//!   resync accounting, plus heterogeneity of those quantities across
//!   sessions.
//!
//! Nothing here promotes a performance claim. Whether any signal
//! transfers across sessions is the part 2 question, answered on the
//! development sessions first and on the confirmation set once.

use serde_json::{json, Value};

use crate::metrics::{Quote, Trade};

/// Schema identifier for the committed P5 session manifest.
pub const P5_MANIFEST_SCHEMA: &str = "toxicflow.p5-session-manifest/v1";
/// Schema identifier for the committed P5 baseline capture.
pub const P5_BASELINE_SCHEMA: &str = "toxicflow.p5-baseline/v1";
/// The study uses BTCUSDT only first. A second symbol needs its own
/// separately declared contract.
pub const P5_SYMBOL: &str = "BTCUSDT";
/// Number of final chronological sessions held as the untouched
/// confirmation set, frozen here before any per-session model result.
pub const P5_CONFIRMATION_SESSIONS: usize = 6;
/// Nominal depth-update cadence of the capture stream, in milliseconds.
pub const P5_QUOTE_CADENCE_MS: f64 = 100.0;

/// Which side of the predeclared chronological partition a session is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partition {
    /// Sessions part 1 may measure and part 2 may select candidates on.
    Development,
    /// Final sessions, untouched until candidate selection freezes.
    Confirmation,
}

impl Partition {
    /// Stable string form used in the committed artifacts.
    pub fn as_str(&self) -> &'static str {
        match self {
            Partition::Development => "development",
            Partition::Confirmation => "confirmation",
        }
    }
}

/// One independently captured session and its exact provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRecord {
    /// Capture directory name, unique across the study.
    pub id: String,
    /// Traded symbol; the contract admits [`P5_SYMBOL`] only.
    pub symbol: String,
    /// First recorded event time, epoch milliseconds UTC.
    pub t0_ms: i64,
    /// Last recorded event time, epoch milliseconds UTC.
    pub t1_ms: i64,
    /// Trades recorded in the session.
    pub n_trades: usize,
    /// Touch quotes recorded in the session.
    pub n_quotes: usize,
    /// Book resyncs during capture; 1 is the initial snapshot merge.
    pub resyncs: u32,
    /// SHA-256 of the local `trades.parquet`, lowercase hex.
    pub trades_sha256: String,
    /// Byte length of the local `trades.parquet`.
    pub trades_bytes: u64,
    /// SHA-256 of the local `quotes.parquet`, lowercase hex.
    pub quotes_sha256: String,
    /// Byte length of the local `quotes.parquet`.
    pub quotes_bytes: u64,
    /// SHA-256 of the local `meta.json`, lowercase hex.
    pub meta_sha256: String,
    /// Byte length of the local `meta.json`.
    pub meta_bytes: u64,
    /// Predeclared partition assignment.
    pub partition: Partition,
}

impl SessionRecord {
    /// Session span in seconds, from first to last recorded event.
    pub fn duration_s(&self) -> f64 {
        (self.t1_ms - self.t0_ms) as f64 / 1000.0
    }

    /// UTC hour of the first recorded event, 0 to 23.
    pub fn utc_hour(&self) -> u32 {
        utc_hour(self.t0_ms)
    }

    /// Weekday of the first recorded event, 0 = Sunday to 6 = Saturday.
    pub fn weekday(&self) -> u32 {
        weekday(self.t0_ms)
    }
}

/// UTC hour of an epoch-millisecond timestamp.
pub fn utc_hour(ms: i64) -> u32 {
    (ms.div_euclid(3_600_000).rem_euclid(24)) as u32
}

/// Weekday of an epoch-millisecond timestamp, 0 = Sunday.
/// 1970-01-01 was a Thursday, hence the +4 offset.
pub fn weekday(ms: i64) -> u32 {
    (ms.div_euclid(86_400_000).rem_euclid(7) + 4).rem_euclid(7) as u32
}

/// Weekday name for 0 = Sunday to 6 = Saturday.
pub fn weekday_name(day: u32) -> &'static str {
    match day {
        0 => "Sunday",
        1 => "Monday",
        2 => "Tuesday",
        3 => "Wednesday",
        4 => "Thursday",
        5 => "Friday",
        6 => "Saturday",
        _ => "unknown",
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Assign the predeclared partition to chronologically ordered records:
/// the final `confirmation_sessions` are confirmation, the rest are
/// development. The assignment is a suffix rule, so confirmation can
/// never interleave with development.
pub fn assign_partitions(records: &mut [SessionRecord], confirmation_sessions: usize) {
    let split = records.len().saturating_sub(confirmation_sessions);
    for (i, record) in records.iter_mut().enumerate() {
        record.partition = if i < split {
            Partition::Development
        } else {
            Partition::Confirmation
        };
    }
}

/// Measured time and activity coverage of a set of sessions.
#[derive(Debug, Clone, PartialEq)]
pub struct RegimeCoverage {
    /// Number of sessions.
    pub sessions: usize,
    /// Total recorded trades across the sessions.
    pub total_trades: usize,
    /// Total recorded quotes across the sessions.
    pub total_quotes: usize,
    /// Sorted distinct UTC start hours.
    pub utc_hours: Vec<u32>,
    /// Sorted distinct weekday names of session starts.
    pub weekdays: Vec<&'static str>,
    /// Sessions starting on a Saturday or Sunday.
    pub weekend_sessions: usize,
    /// Calendar span from first session start to last session end, days.
    pub span_days: f64,
    /// Smallest inter-session gap, seconds. Positive by validation.
    pub min_gap_s: f64,
    /// Largest inter-session gap, seconds.
    pub max_gap_s: f64,
}

/// Coverage summary for one partition (or the whole manifest).
pub fn regime_coverage(records: &[SessionRecord]) -> RegimeCoverage {
    let mut utc_hours: Vec<u32> = records.iter().map(|r| r.utc_hour()).collect();
    utc_hours.sort_unstable();
    utc_hours.dedup();
    let mut days: Vec<u32> = records.iter().map(|r| r.weekday()).collect();
    days.sort_unstable();
    days.dedup();
    let gaps: Vec<f64> = records
        .windows(2)
        .map(|w| (w[1].t0_ms - w[0].t1_ms) as f64 / 1000.0)
        .collect();
    RegimeCoverage {
        sessions: records.len(),
        total_trades: records.iter().map(|r| r.n_trades).sum(),
        total_quotes: records.iter().map(|r| r.n_quotes).sum(),
        utc_hours,
        weekdays: days.iter().map(|d| weekday_name(*d)).collect(),
        weekend_sessions: records
            .iter()
            .filter(|r| matches!(r.weekday(), 0 | 6))
            .count(),
        span_days: match (records.first(), records.last()) {
            (Some(first), Some(last)) => (last.t1_ms - first.t0_ms) as f64 / 86_400_000.0,
            _ => 0.0,
        },
        min_gap_s: gaps.iter().copied().fold(f64::INFINITY, f64::min),
        max_gap_s: gaps.iter().copied().fold(0.0, f64::max),
    }
}

/// Validate a session manifest against the source contract.
///
/// Checks, in order: non-empty; every session is the contract symbol
/// with a positive span and positive counts; checksums are SHA-256 hex
/// and byte counts positive; session ids and trade-file checksums are
/// unique, so no session is relabelled or double counted; sessions are
/// chronological and non-overlapping, so the partition is gap-aware and
/// no event can sit on both sides; and the confirmation set is exactly
/// the final `confirmation_sessions` records with at least one
/// development session before it. Returns every failure found.
pub fn validate_manifest(
    records: &[SessionRecord],
    confirmation_sessions: usize,
) -> Result<(), Vec<String>> {
    let mut failures: Vec<String> = Vec::new();
    if records.is_empty() {
        failures.push("manifest holds no sessions".to_string());
        return Err(failures);
    }
    if confirmation_sessions == 0 || confirmation_sessions >= records.len() {
        failures.push(format!(
            "confirmation set of {confirmation_sessions} leaves no development sessions in {} records",
            records.len()
        ));
    }
    for record in records {
        if record.symbol != P5_SYMBOL {
            failures.push(format!(
                "{}: symbol {} is not the contract symbol {P5_SYMBOL}",
                record.id, record.symbol
            ));
        }
        if record.t1_ms <= record.t0_ms {
            failures.push(format!("{}: non-positive session span", record.id));
        }
        if record.n_trades == 0 || record.n_quotes == 0 {
            failures.push(format!(
                "{}: empty capture ({} trades, {} quotes)",
                record.id, record.n_trades, record.n_quotes
            ));
        }
        for (name, hash, bytes) in [
            ("trades", &record.trades_sha256, record.trades_bytes),
            ("quotes", &record.quotes_sha256, record.quotes_bytes),
            ("meta", &record.meta_sha256, record.meta_bytes),
        ] {
            if !is_sha256_hex(hash) {
                failures.push(format!(
                    "{}: {name} checksum is not lowercase SHA-256 hex",
                    record.id
                ));
            }
            if bytes == 0 {
                failures.push(format!("{}: {name} file is empty", record.id));
            }
        }
    }
    let mut ids: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        failures.push("duplicate session id in manifest".to_string());
    }
    let mut hashes: Vec<&str> = records.iter().map(|r| r.trades_sha256.as_str()).collect();
    hashes.sort_unstable();
    if hashes.windows(2).any(|w| w[0] == w[1]) {
        failures.push("duplicate trades checksum: a session is counted twice".to_string());
    }
    for pair in records.windows(2) {
        if pair[1].t0_ms <= pair[0].t0_ms {
            failures.push(format!(
                "{} does not start after {}: manifest is not chronological",
                pair[1].id, pair[0].id
            ));
        }
        if pair[1].t0_ms <= pair[0].t1_ms {
            failures.push(format!(
                "{} overlaps {}: sessions must be separated by a gap",
                pair[1].id, pair[0].id
            ));
        }
    }
    let split = records.len().saturating_sub(confirmation_sessions);
    for (i, record) in records.iter().enumerate() {
        let expected = if i < split {
            Partition::Development
        } else {
            Partition::Confirmation
        };
        if record.partition != expected {
            failures.push(format!(
                "{}: partition {} breaks the predeclared suffix rule (expected {})",
                record.id,
                record.partition.as_str(),
                expected.as_str()
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures)
    }
}

/// Per-session baseline measurements on one development session.
/// Descriptive only: no label, no model, no performance quantity.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionBaseline {
    /// Session identifier, matching the manifest record.
    pub id: String,
    /// Session span in seconds.
    pub duration_s: f64,
    /// Trades per second over the session span.
    pub trade_rate_per_s: f64,
    /// Total traded volume, BTC.
    pub volume_btc: f64,
    /// Signed volume imbalance, (buy - sell) / total, in [-1, 1].
    pub signed_imbalance: f64,
    /// Mean quoted spread in basis points of mid.
    pub mean_spread_bps: f64,
    /// Median quoted spread in basis points of mid.
    pub median_spread_bps: f64,
    /// Realized mid-price volatility over the session: square root of
    /// summed squared quote-to-quote log mid returns, in basis points.
    pub realized_vol_bps: f64,
    /// The same volatility scaled to a one-hour horizon by square root
    /// of time, in basis points.
    pub hourly_vol_bps: f64,
    /// First-to-last mid change, basis points.
    pub mid_change_bps: f64,
    /// Largest gap between consecutive quotes, milliseconds.
    pub max_quote_gap_ms: f64,
    /// Recorded quotes over the nominal 100 ms cadence count.
    pub quote_coverage: f64,
    /// Book resyncs during capture, from the session metadata.
    pub resyncs: u32,
}

/// Median of a non-empty slice. The slice is not modified.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// Measure the baseline of one session from its recorded trades and
/// quotes. Rejects empty input, non-monotonic timestamps, non-positive
/// prices or quantities, and crossed quotes, rather than summarizing
/// a capture that does not meet the contract.
pub fn session_baseline(
    id: &str,
    trades: &[Trade],
    quotes: &[Quote],
    resyncs: u32,
) -> Result<SessionBaseline, String> {
    if trades.is_empty() || quotes.is_empty() {
        return Err(format!("{id}: baseline needs trades and quotes"));
    }
    for pair in trades.windows(2) {
        if pair[1].time_ms < pair[0].time_ms {
            return Err(format!("{id}: trade timestamps decrease"));
        }
    }
    for pair in quotes.windows(2) {
        if pair[1].time_ms < pair[0].time_ms {
            return Err(format!("{id}: quote timestamps decrease"));
        }
    }
    let mut volume_btc = 0.0;
    let mut signed_btc = 0.0;
    for trade in trades {
        if !(trade.price > 0.0 && trade.qty > 0.0) {
            return Err(format!("{id}: non-positive trade price or quantity"));
        }
        volume_btc += trade.qty;
        // is_buyer_maker means the seller initiated the trade.
        signed_btc += if trade.is_buyer_maker {
            -trade.qty
        } else {
            trade.qty
        };
    }
    let mut spreads_bps: Vec<f64> = Vec::with_capacity(quotes.len());
    let mut sum_sq_log_returns = 0.0;
    let mut max_quote_gap_ms = 0.0_f64;
    let mut prev_mid: Option<f64> = None;
    for (i, quote) in quotes.iter().enumerate() {
        if !(quote.bid_px > 0.0 && quote.ask_px >= quote.bid_px) {
            return Err(format!("{id}: crossed or non-positive quote"));
        }
        let mid = quote.mid();
        spreads_bps.push((quote.ask_px - quote.bid_px) / mid * 10_000.0);
        if let Some(prev) = prev_mid {
            let r = (mid / prev).ln();
            sum_sq_log_returns += r * r;
        }
        prev_mid = Some(mid);
        if i > 0 {
            let gap = (quote.time_ms - quotes[i - 1].time_ms) as f64;
            if gap > max_quote_gap_ms {
                max_quote_gap_ms = gap;
            }
        }
    }
    let duration_s =
        (quotes.last().unwrap().time_ms - quotes.first().unwrap().time_ms) as f64 / 1000.0;
    if duration_s <= 0.0 {
        return Err(format!("{id}: quotes span no time"));
    }
    let realized_vol_bps = sum_sq_log_returns.sqrt() * 10_000.0;
    Ok(SessionBaseline {
        id: id.to_string(),
        duration_s,
        trade_rate_per_s: trades.len() as f64 / duration_s,
        volume_btc,
        signed_imbalance: signed_btc / volume_btc,
        mean_spread_bps: spreads_bps.iter().sum::<f64>() / spreads_bps.len() as f64,
        median_spread_bps: median(&spreads_bps),
        realized_vol_bps,
        hourly_vol_bps: realized_vol_bps * (3600.0 / duration_s).sqrt(),
        mid_change_bps: (quotes.last().unwrap().mid() / quotes.first().unwrap().mid()).ln()
            * 10_000.0,
        max_quote_gap_ms,
        quote_coverage: quotes.len() as f64 / (duration_s * 1000.0 / P5_QUOTE_CADENCE_MS),
        resyncs,
    })
}

/// Distribution summary of one quantity across sessions.
#[derive(Debug, Clone, PartialEq)]
pub struct Heterogeneity {
    /// Number of sessions summarized.
    pub n: usize,
    /// Smallest per-session value.
    pub min: f64,
    /// Median per-session value.
    pub median: f64,
    /// Largest per-session value.
    pub max: f64,
    /// Mean per-session value.
    pub mean: f64,
    /// Population standard deviation across sessions.
    pub std: f64,
    /// Largest over smallest, the plain-language contrast ratio.
    /// Infinite when the smallest value is zero and the largest is not.
    pub max_over_min: f64,
}

/// Summarize cross-session heterogeneity of one measured quantity.
pub fn heterogeneity(values: &[f64]) -> Heterogeneity {
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Heterogeneity {
        n,
        min,
        median: median(values),
        max,
        mean,
        std: variance.sqrt(),
        max_over_min: if min > 0.0 {
            max / min
        } else if max > 0.0 {
            f64::INFINITY
        } else {
            1.0
        },
    }
}

fn coverage_json(coverage: &RegimeCoverage) -> Value {
    json!({
        "sessions": coverage.sessions,
        "total_trades": coverage.total_trades,
        "total_quotes": coverage.total_quotes,
        "utc_start_hours": coverage.utc_hours,
        "weekdays": coverage.weekdays,
        "weekend_sessions": coverage.weekend_sessions,
        "span_days": coverage.span_days,
        "min_gap_s": coverage.min_gap_s,
        "max_gap_s": coverage.max_gap_s,
    })
}

fn heterogeneity_json(summary: &Heterogeneity) -> Value {
    // The contrast ratio is only meaningful for positive quantities;
    // signed quantities such as imbalance omit it rather than
    // reporting an infinite or negative ratio.
    let mut value = json!({
        "n": summary.n,
        "min": summary.min,
        "median": summary.median,
        "max": summary.max,
        "mean": summary.mean,
        "std": summary.std,
    });
    if summary.min > 0.0 {
        value["max_over_min"] = json!(summary.max_over_min);
    }
    value
}

/// Serialize the manifest artifact: source contract, partition rule,
/// per-session provenance, and time coverage per partition. Contains
/// no baseline statistic for confirmation sessions.
pub fn manifest_json(records: &[SessionRecord]) -> Value {
    let development: Vec<SessionRecord> = records
        .iter()
        .filter(|r| r.partition == Partition::Development)
        .cloned()
        .collect();
    let confirmation: Vec<SessionRecord> = records
        .iter()
        .filter(|r| r.partition == Partition::Confirmation)
        .cloned()
        .collect();
    json!({
        "schema": P5_MANIFEST_SCHEMA,
        "study": "P5 multi-session regime transfer and falsification, part 1 of 2",
        "source_contract": {
            "symbol": P5_SYMBOL,
            "capture": "independent sessions recorded by the toxicflow recorder from public market-data endpoints, no account or API key",
            "ws_endpoint": crate::evidence::WS_HOST,
            "rest_endpoint": crate::evidence::REST_HOST,
            "streams": ["aggTrade", "depth@100ms"],
            "raw_data": "raw captures stay local and are not committed; this manifest records SHA-256 checksums, byte counts, and session metadata only",
            "session_rule": "one capture directory per session; failed empty captures are excluded and never relabelled",
        },
        "partition_rule": {
            "rule": "chronological by first recorded event, partitioned by whole session; sessions never split and never overlap",
            "confirmation_sessions": P5_CONFIRMATION_SESSIONS,
            "confirmation_status": "untouched in part 1: provenance and time coverage only, no baseline statistics and no model result",
        },
        "coverage": {
            "all": coverage_json(&regime_coverage(records)),
            "development": coverage_json(&regime_coverage(&development)),
            "confirmation_time_only": coverage_json(&regime_coverage(&confirmation)),
        },
        "sessions": records.iter().map(|r| json!({
            "id": r.id,
            "symbol": r.symbol,
            "t0_ms": r.t0_ms,
            "t1_ms": r.t1_ms,
            "utc_start": crate::evidence::ms_to_utc_iso(r.t0_ms),
            "utc_hour": r.utc_hour(),
            "weekday": weekday_name(r.weekday()),
            "duration_s": r.duration_s(),
            "n_trades": r.n_trades,
            "n_quotes": r.n_quotes,
            "resyncs": r.resyncs,
            "partition": r.partition.as_str(),
            "files": {
                "trades.parquet": {"sha256": r.trades_sha256, "bytes": r.trades_bytes},
                "quotes.parquet": {"sha256": r.quotes_sha256, "bytes": r.quotes_bytes},
                "meta.json": {"sha256": r.meta_sha256, "bytes": r.meta_bytes},
            },
        })).collect::<Vec<_>>(),
    })
}

/// Serialize the baseline artifact: development per-session rows and
/// cross-session heterogeneity. Confirmation sessions are absent by
/// construction; callers pass development baselines only and the
/// artifact states the boundary in plain language.
pub fn baseline_json(baselines: &[SessionBaseline]) -> Value {
    let pick = |f: &dyn Fn(&SessionBaseline) -> f64| -> Value {
        heterogeneity_json(&heterogeneity(&baselines.iter().map(f).collect::<Vec<_>>()))
    };
    json!({
        "schema": P5_BASELINE_SCHEMA,
        "study": "P5 multi-session regime transfer and falsification, part 1 of 2",
        "scope": "development sessions only; the confirmation set is untouched and absent from every row and summary below",
        "definitions": {
            "trade_rate_per_s": "recorded trades divided by quote-span seconds",
            "signed_imbalance": "(buyer-initiated volume - seller-initiated volume) / total volume",
            "spread_bps": "(ask - bid) / mid * 10000 per quote",
            "realized_vol_bps": "sqrt of summed squared quote-to-quote log mid returns * 10000",
            "hourly_vol_bps": "realized_vol_bps scaled by sqrt(3600 / duration_s)",
            "quote_coverage": "recorded quotes over the nominal 100 ms cadence count",
        },
        "sessions": baselines.iter().map(|b| json!({
            "id": b.id,
            "duration_s": b.duration_s,
            "trade_rate_per_s": b.trade_rate_per_s,
            "volume_btc": b.volume_btc,
            "signed_imbalance": b.signed_imbalance,
            "mean_spread_bps": b.mean_spread_bps,
            "median_spread_bps": b.median_spread_bps,
            "realized_vol_bps": b.realized_vol_bps,
            "hourly_vol_bps": b.hourly_vol_bps,
            "mid_change_bps": b.mid_change_bps,
            "max_quote_gap_ms": b.max_quote_gap_ms,
            "quote_coverage": b.quote_coverage,
            "resyncs": b.resyncs,
        })).collect::<Vec<_>>(),
        "heterogeneity": {
            "trade_rate_per_s": pick(&|b| b.trade_rate_per_s),
            "volume_btc": pick(&|b| b.volume_btc),
            "mean_spread_bps": pick(&|b| b.mean_spread_bps),
            "hourly_vol_bps": pick(&|b| b.hourly_vol_bps),
            "signed_imbalance": pick(&|b| b.signed_imbalance),
            "quote_coverage": pick(&|b| b.quote_coverage),
        },
        "null": "part 1 measures regimes and heterogeneity only; it supports no claim that any signal persists across sessions, which is the part 2 question",
    })
}

/// Parse session records back from a manifest artifact, so tests and
/// part 2 consume exactly what was committed.
pub fn records_from_manifest_json(value: &Value) -> Result<Vec<SessionRecord>, String> {
    if value.get("schema").and_then(Value::as_str) != Some(P5_MANIFEST_SCHEMA) {
        return Err("manifest schema mismatch".to_string());
    }
    let sessions = value
        .get("sessions")
        .and_then(Value::as_array)
        .ok_or("manifest has no sessions array")?;
    let mut records = Vec::with_capacity(sessions.len());
    for session in sessions {
        let text = |key: &str| -> Result<String, String> {
            session
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("session missing {key}"))
        };
        let int = |key: &str| -> Result<i64, String> {
            session
                .get(key)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("session missing {key}"))
        };
        let file = |name: &str| -> Result<(String, u64), String> {
            let entry = session
                .get("files")
                .and_then(|files| files.get(name))
                .ok_or_else(|| format!("session missing files.{name}"))?;
            let hash = entry
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("session missing files.{name}.sha256"))?
                .to_string();
            let bytes = entry
                .get("bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("session missing files.{name}.bytes"))?;
            Ok((hash, bytes))
        };
        let (trades_sha256, trades_bytes) = file("trades.parquet")?;
        let (quotes_sha256, quotes_bytes) = file("quotes.parquet")?;
        let (meta_sha256, meta_bytes) = file("meta.json")?;
        records.push(SessionRecord {
            id: text("id")?,
            symbol: text("symbol")?,
            t0_ms: int("t0_ms")?,
            t1_ms: int("t1_ms")?,
            n_trades: int("n_trades")? as usize,
            n_quotes: int("n_quotes")? as usize,
            resyncs: int("resyncs")? as u32,
            trades_sha256,
            trades_bytes,
            quotes_sha256,
            quotes_bytes,
            meta_sha256,
            meta_bytes,
            partition: match text("partition")?.as_str() {
                "development" => Partition::Development,
                "confirmation" => Partition::Confirmation,
                other => return Err(format!("unknown partition {other}")),
            },
        });
    }
    Ok(records)
}
