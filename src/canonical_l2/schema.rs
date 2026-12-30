//! Venue-agnostic canonical L2 schema and exact Arrow schema validation.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema};

use crate::direction_manifest::sha256_hex;

use super::CanonicalL2Error;

/// Version tag stamped into canonical L2 Arrow schema metadata.
pub const CANONICAL_L2_SCHEMA_VERSION: &str = "1.0";

/// Default tick scale (1e-8 integer price ticks per unit price).
pub const DEFAULT_TICK_SCALE: i64 = 100_000_000;

/// Kind of canonical L2 market-data row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalRecordKind {
    Snapshot,
    DepthDiff,
    Trade,
}

impl CanonicalRecordKind {
    pub fn as_str(self) -> &'static str {
        match self {
            CanonicalRecordKind::Snapshot => "snapshot",
            CanonicalRecordKind::DepthDiff => "depth_diff",
            CanonicalRecordKind::Trade => "trade",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "snapshot" => Ok(CanonicalRecordKind::Snapshot),
            "depth_diff" => Ok(CanonicalRecordKind::DepthDiff),
            "trade" => Ok(CanonicalRecordKind::Trade),
            other => Err(format!("unknown canonical record kind '{other}'")),
        }
    }
}

/// Book side for snapshot and depth-diff level updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalSide {
    Bid,
    Ask,
}

impl CanonicalSide {
    pub fn as_str(self) -> &'static str {
        match self {
            CanonicalSide::Bid => "bid",
            CanonicalSide::Ask => "ask",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "bid" => Ok(CanonicalSide::Bid),
            "ask" => Ok(CanonicalSide::Ask),
            other => Err(format!("unknown canonical side '{other}'")),
        }
    }
}

/// One venue-agnostic canonical L2 record.
///
/// Snapshot and depth-diff events are stored as normalized level rows
/// (`side = Some(Bid | Ask)`, `price_ticks = Some(...)`, `is_buyer_maker = None`).
/// Trade prints set `kind = Trade`, `side = None`, and `is_buyer_maker = Some(...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalL2Record {
    pub venue: String,
    pub symbol: String,
    pub kind: CanonicalRecordKind,
    pub event_ms: i64,
    pub recv_ms: i64,
    pub seq_first: i64,
    pub seq_last: i64,
    pub side: Option<CanonicalSide>,
    pub price_ticks: Option<i64>,
    pub price: f64,
    pub qty: f64,
    pub is_buyer_maker: Option<bool>,
    pub segment: u32,
}

/// Ordered sequence of canonical L2 records from one venue/symbol stream.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalL2Stream {
    pub venue: String,
    pub symbol: String,
    pub tick_scale: i64,
    pub records: Vec<CanonicalL2Record>,
}

impl CanonicalL2Stream {
    pub fn new(venue: impl Into<String>, symbol: impl Into<String>, tick_scale: i64) -> Self {
        Self {
            venue: venue.into(),
            symbol: symbol.into(),
            tick_scale,
            records: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Deterministic SHA-256 digest over all canonical fields.
    pub fn digest(&self) -> String {
        let mut buf = Vec::with_capacity(self.records.len() * 64 + 32);
        buf.extend_from_slice(CANONICAL_L2_SCHEMA_VERSION.as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.venue.as_bytes());
        buf.push(0);
        buf.extend_from_slice(self.symbol.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&self.tick_scale.to_le_bytes());
        for r in &self.records {
            buf.extend_from_slice(r.venue.as_bytes());
            buf.push(0);
            buf.extend_from_slice(r.symbol.as_bytes());
            buf.push(0);
            buf.extend_from_slice(r.kind.as_str().as_bytes());
            buf.push(0);
            buf.extend_from_slice(&r.event_ms.to_le_bytes());
            buf.extend_from_slice(&r.recv_ms.to_le_bytes());
            buf.extend_from_slice(&r.seq_first.to_le_bytes());
            buf.extend_from_slice(&r.seq_last.to_le_bytes());
            match r.side {
                Some(s) => {
                    buf.push(1);
                    buf.extend_from_slice(s.as_str().as_bytes());
                }
                None => buf.push(0),
            }
            match r.price_ticks {
                Some(t) => {
                    buf.push(1);
                    buf.extend_from_slice(&t.to_le_bytes());
                }
                None => buf.push(0),
            }
            buf.extend_from_slice(&r.price.to_bits().to_le_bytes());
            buf.extend_from_slice(&r.qty.to_bits().to_le_bytes());
            match r.is_buyer_maker {
                Some(flag) => {
                    buf.push(1);
                    buf.push(u8::from(flag));
                }
                None => buf.push(0),
            }
            buf.extend_from_slice(&r.segment.to_le_bytes());
        }
        sha256_hex(&buf)
    }
}

/// Exact Arrow schema required for canonical L2 Parquet and Arrow IPC files.
pub fn canonical_arrow_schema() -> Arc<Schema> {
    let fields = vec![
        Field::new("venue", DataType::Utf8, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("event_ms", DataType::Int64, false),
        Field::new("recv_ms", DataType::Int64, false),
        Field::new("seq_first", DataType::Int64, false),
        Field::new("seq_last", DataType::Int64, false),
        Field::new("side", DataType::Utf8, true),
        Field::new("price_ticks", DataType::Int64, true),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("is_buyer_maker", DataType::Boolean, true),
        Field::new("segment", DataType::Int64, false),
    ];
    let mut metadata = std::collections::HashMap::new();
    metadata.insert(
        "toxicflow.canonical_l2.schema_version".to_string(),
        CANONICAL_L2_SCHEMA_VERSION.to_string(),
    );
    metadata.insert(
        "toxicflow.canonical_l2.tick_scale".to_string(),
        DEFAULT_TICK_SCALE.to_string(),
    );
    Arc::new(Schema::new_with_metadata(fields, metadata))
}

/// Validate that an incoming Arrow schema matches the canonical L2 schema
/// in exact column names, order, data types, and nullability.
pub fn validate_arrow_schema(actual: &Schema) -> Result<(), CanonicalL2Error> {
    let expected = canonical_arrow_schema();
    if actual.fields().len() != expected.fields().len() {
        return Err(CanonicalL2Error::SchemaMismatch(format!(
            "expected {} columns, got {}",
            expected.fields().len(),
            actual.fields().len()
        )));
    }
    for (idx, exp) in expected.fields().iter().enumerate() {
        let got = &actual.fields()[idx];
        if got.name() != exp.name() {
            return Err(CanonicalL2Error::SchemaMismatch(format!(
                "column {idx}: expected name '{}', got '{}'",
                exp.name(),
                got.name()
            )));
        }
        if got.data_type() != exp.data_type() {
            return Err(CanonicalL2Error::SchemaMismatch(format!(
                "column '{}': expected type {:?}, got {:?}",
                exp.name(),
                exp.data_type(),
                got.data_type()
            )));
        }
        if got.is_nullable() != exp.is_nullable() {
            return Err(CanonicalL2Error::SchemaMismatch(format!(
                "column '{}': expected nullable={}, got nullable={}",
                exp.name(),
                exp.is_nullable(),
                got.is_nullable()
            )));
        }
    }
    if let Some(ver) = actual
        .metadata()
        .get("toxicflow.canonical_l2.schema_version")
    {
        if ver != CANONICAL_L2_SCHEMA_VERSION {
            return Err(CanonicalL2Error::SchemaMismatch(format!(
                "expected schema_version '{}', got '{}'",
                CANONICAL_L2_SCHEMA_VERSION, ver
            )));
        }
    }
    Ok(())
}

/// Validate row-level invariants before writing or after reading.
pub fn validate_record(row: usize, rec: &CanonicalL2Record) -> Result<(), CanonicalL2Error> {
    if rec.venue.is_empty() {
        return Err(CanonicalL2Error::InvalidField {
            column: "venue",
            row,
            detail: "must be non-empty".to_string(),
        });
    }
    if rec.symbol.is_empty() {
        return Err(CanonicalL2Error::InvalidField {
            column: "symbol",
            row,
            detail: "must be non-empty".to_string(),
        });
    }
    if rec.seq_last < rec.seq_first {
        return Err(CanonicalL2Error::InvalidField {
            column: "seq_last",
            row,
            detail: format!(
                "seq_last ({}) < seq_first ({})",
                rec.seq_last, rec.seq_first
            ),
        });
    }
    if !rec.price.is_finite() || rec.price < 0.0 {
        return Err(CanonicalL2Error::InvalidField {
            column: "price",
            row,
            detail: format!("must be finite and non-negative, got {}", rec.price),
        });
    }
    if !rec.qty.is_finite() || rec.qty < 0.0 {
        return Err(CanonicalL2Error::InvalidField {
            column: "qty",
            row,
            detail: format!("must be finite and non-negative, got {}", rec.qty),
        });
    }
    match rec.kind {
        CanonicalRecordKind::Snapshot | CanonicalRecordKind::DepthDiff => {
            if rec.side.is_none() {
                return Err(CanonicalL2Error::InvalidField {
                    column: "side",
                    row,
                    detail: "required for snapshot and depth_diff rows".to_string(),
                });
            }
            if rec.price_ticks.is_none() {
                return Err(CanonicalL2Error::InvalidField {
                    column: "price_ticks",
                    row,
                    detail: "required for snapshot and depth_diff rows".to_string(),
                });
            }
            if rec.is_buyer_maker.is_some() {
                return Err(CanonicalL2Error::InvalidField {
                    column: "is_buyer_maker",
                    row,
                    detail: "must be null for snapshot and depth_diff rows".to_string(),
                });
            }
        }
        CanonicalRecordKind::Trade => {
            if rec.side.is_some() {
                return Err(CanonicalL2Error::InvalidField {
                    column: "side",
                    row,
                    detail: "must be null for trade rows".to_string(),
                });
            }
            if rec.is_buyer_maker.is_none() {
                return Err(CanonicalL2Error::InvalidField {
                    column: "is_buyer_maker",
                    row,
                    detail: "required for trade rows".to_string(),
                });
            }
        }
    }
    Ok(())
}
