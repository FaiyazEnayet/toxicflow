//! Parquet and Arrow IPC columnar replay I/O with exact schema validation.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

use super::schema::{
    canonical_arrow_schema, validate_arrow_schema, validate_record, CanonicalL2Record,
    CanonicalL2Stream, CanonicalRecordKind, CanonicalSide, DEFAULT_TICK_SCALE,
};
use super::CanonicalL2Error;

/// Convert canonical L2 records into a validated Arrow [`RecordBatch`].
pub fn records_to_record_batch(
    records: &[CanonicalL2Record],
) -> Result<RecordBatch, CanonicalL2Error> {
    for (idx, rec) in records.iter().enumerate() {
        validate_record(idx, rec)?;
    }
    let schema = canonical_arrow_schema();
    let venue = StringArray::from_iter_values(records.iter().map(|r| r.venue.as_str()));
    let symbol = StringArray::from_iter_values(records.iter().map(|r| r.symbol.as_str()));
    let kind = StringArray::from_iter_values(records.iter().map(|r| r.kind.as_str()));
    let event_ms = Int64Array::from_iter_values(records.iter().map(|r| r.event_ms));
    let recv_ms = Int64Array::from_iter_values(records.iter().map(|r| r.recv_ms));
    let seq_first = Int64Array::from_iter_values(records.iter().map(|r| r.seq_first));
    let seq_last = Int64Array::from_iter_values(records.iter().map(|r| r.seq_last));
    let side = StringArray::from_iter(records.iter().map(|r| r.side.map(CanonicalSide::as_str)));
    let price_ticks = Int64Array::from_iter(records.iter().map(|r| r.price_ticks));
    let price = Float64Array::from_iter_values(records.iter().map(|r| r.price));
    let qty = Float64Array::from_iter_values(records.iter().map(|r| r.qty));
    let is_buyer_maker = BooleanArray::from_iter(records.iter().map(|r| r.is_buyer_maker));
    let segment = Int64Array::from_iter_values(records.iter().map(|r| i64::from(r.segment)));

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(venue),
            Arc::new(symbol),
            Arc::new(kind),
            Arc::new(event_ms),
            Arc::new(recv_ms),
            Arc::new(seq_first),
            Arc::new(seq_last),
            Arc::new(side),
            Arc::new(price_ticks),
            Arc::new(price),
            Arc::new(qty),
            Arc::new(is_buyer_maker),
            Arc::new(segment),
        ],
    )
    .map_err(|e| CanonicalL2Error::Arrow(e.to_string()))
}

fn require_str<'a>(
    batch: &'a RecordBatch,
    col_idx: usize,
    name: &'static str,
) -> Result<&'a StringArray, CanonicalL2Error> {
    batch
        .column(col_idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| CanonicalL2Error::SchemaMismatch(format!("column '{name}' is not Utf8")))
}

fn require_i64<'a>(
    batch: &'a RecordBatch,
    col_idx: usize,
    name: &'static str,
) -> Result<&'a Int64Array, CanonicalL2Error> {
    batch
        .column(col_idx)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| CanonicalL2Error::SchemaMismatch(format!("column '{name}' is not Int64")))
}

fn require_f64<'a>(
    batch: &'a RecordBatch,
    col_idx: usize,
    name: &'static str,
) -> Result<&'a Float64Array, CanonicalL2Error> {
    batch
        .column(col_idx)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| CanonicalL2Error::SchemaMismatch(format!("column '{name}' is not Float64")))
}

fn require_bool<'a>(
    batch: &'a RecordBatch,
    col_idx: usize,
    name: &'static str,
) -> Result<&'a BooleanArray, CanonicalL2Error> {
    batch
        .column(col_idx)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| CanonicalL2Error::SchemaMismatch(format!("column '{name}' is not Boolean")))
}

/// Convert an Arrow [`RecordBatch`] into canonical L2 records after enforcing
/// exact schema matching and row-level invariant checks.
pub fn record_batch_to_records(
    batch: &RecordBatch,
) -> Result<Vec<CanonicalL2Record>, CanonicalL2Error> {
    validate_arrow_schema(&batch.schema())?;
    let n = batch.num_rows();
    let venue = require_str(batch, 0, "venue")?;
    let symbol = require_str(batch, 1, "symbol")?;
    let kind = require_str(batch, 2, "kind")?;
    let event_ms = require_i64(batch, 3, "event_ms")?;
    let recv_ms = require_i64(batch, 4, "recv_ms")?;
    let seq_first = require_i64(batch, 5, "seq_first")?;
    let seq_last = require_i64(batch, 6, "seq_last")?;
    let side = require_str(batch, 7, "side")?;
    let price_ticks = require_i64(batch, 8, "price_ticks")?;
    let price = require_f64(batch, 9, "price")?;
    let qty = require_f64(batch, 10, "qty")?;
    let is_buyer_maker = require_bool(batch, 11, "is_buyer_maker")?;
    let segment = require_i64(batch, 12, "segment")?;

    let mut out = Vec::with_capacity(n);
    for row in 0..n {
        if venue.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "venue",
                row,
            });
        }
        if symbol.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "symbol",
                row,
            });
        }
        if kind.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "kind",
                row,
            });
        }
        if event_ms.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "event_ms",
                row,
            });
        }
        if recv_ms.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "recv_ms",
                row,
            });
        }
        if seq_first.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "seq_first",
                row,
            });
        }
        if seq_last.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "seq_last",
                row,
            });
        }
        if price.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "price",
                row,
            });
        }
        if qty.is_null(row) {
            return Err(CanonicalL2Error::NullValue { column: "qty", row });
        }
        if segment.is_null(row) {
            return Err(CanonicalL2Error::NullValue {
                column: "segment",
                row,
            });
        }

        let parsed_kind = CanonicalRecordKind::parse(kind.value(row)).map_err(|detail| {
            CanonicalL2Error::InvalidField {
                column: "kind",
                row,
                detail,
            }
        })?;
        let parsed_side = if side.is_null(row) {
            None
        } else {
            Some(CanonicalSide::parse(side.value(row)).map_err(|detail| {
                CanonicalL2Error::InvalidField {
                    column: "side",
                    row,
                    detail,
                }
            })?)
        };
        let seg_val =
            u32::try_from(segment.value(row)).map_err(|_| CanonicalL2Error::InvalidField {
                column: "segment",
                row,
                detail: format!("segment out of u32 range: {}", segment.value(row)),
            })?;
        let rec = CanonicalL2Record {
            venue: venue.value(row).to_string(),
            symbol: symbol.value(row).to_string(),
            kind: parsed_kind,
            event_ms: event_ms.value(row),
            recv_ms: recv_ms.value(row),
            seq_first: seq_first.value(row),
            seq_last: seq_last.value(row),
            side: parsed_side,
            price_ticks: if price_ticks.is_null(row) {
                None
            } else {
                Some(price_ticks.value(row))
            },
            price: price.value(row),
            qty: qty.value(row),
            is_buyer_maker: if is_buyer_maker.is_null(row) {
                None
            } else {
                Some(is_buyer_maker.value(row))
            },
            segment: seg_val,
        };
        validate_record(row, &rec)?;
        out.push(rec);
    }
    Ok(out)
}

/// Write a canonical L2 stream to a Parquet file using the exact canonical schema.
pub fn write_parquet(path: &Path, stream: &CanonicalL2Stream) -> Result<(), CanonicalL2Error> {
    let batch = records_to_record_batch(&stream.records)?;
    let file = File::create(path).map_err(|e| CanonicalL2Error::Io(e.to_string()))?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None)
        .map_err(|e| CanonicalL2Error::Parquet(e.to_string()))?;
    writer
        .write(&batch)
        .map_err(|e| CanonicalL2Error::Parquet(e.to_string()))?;
    writer
        .close()
        .map_err(|e| CanonicalL2Error::Parquet(e.to_string()))?;
    Ok(())
}

/// Read and strictly validate a canonical L2 stream from a Parquet file.
pub fn read_parquet(path: &Path) -> Result<CanonicalL2Stream, CanonicalL2Error> {
    let file = File::open(path).map_err(|e| CanonicalL2Error::Io(e.to_string()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| CanonicalL2Error::Parquet(e.to_string()))?;
    validate_arrow_schema(builder.schema())?;
    let reader = builder
        .build()
        .map_err(|e| CanonicalL2Error::Parquet(e.to_string()))?;
    let mut records = Vec::new();
    for maybe_batch in reader {
        let batch = maybe_batch.map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
        records.extend(record_batch_to_records(&batch)?);
    }
    let (venue, symbol) = records
        .first()
        .map(|r| (r.venue.clone(), r.symbol.clone()))
        .unwrap_or_default();
    Ok(CanonicalL2Stream {
        venue,
        symbol,
        tick_scale: DEFAULT_TICK_SCALE,
        records,
    })
}

/// Write a canonical L2 stream to an Arrow IPC file using the exact canonical schema.
pub fn write_arrow_ipc(path: &Path, stream: &CanonicalL2Stream) -> Result<(), CanonicalL2Error> {
    let batch = records_to_record_batch(&stream.records)?;
    let file = File::create(path).map_err(|e| CanonicalL2Error::Io(e.to_string()))?;
    let mut writer = FileWriter::try_new(file, &batch.schema())
        .map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
    writer
        .write(&batch)
        .map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
    writer
        .finish()
        .map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
    Ok(())
}

/// Read and strictly validate a canonical L2 stream from an Arrow IPC file.
pub fn read_arrow_ipc(path: &Path) -> Result<CanonicalL2Stream, CanonicalL2Error> {
    let file = File::open(path).map_err(|e| CanonicalL2Error::Io(e.to_string()))?;
    let reader =
        FileReader::try_new(file, None).map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
    validate_arrow_schema(&reader.schema())?;
    let mut records = Vec::new();
    for maybe_batch in reader {
        let batch = maybe_batch.map_err(|e| CanonicalL2Error::Arrow(e.to_string()))?;
        records.extend(record_batch_to_records(&batch)?);
    }
    let (venue, symbol) = records
        .first()
        .map(|r| (r.venue.clone(), r.symbol.clone()))
        .unwrap_or_default();
    Ok(CanonicalL2Stream {
        venue,
        symbol,
        tick_scale: DEFAULT_TICK_SCALE,
        records,
    })
}
