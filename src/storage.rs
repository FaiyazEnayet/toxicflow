//! Parquet read/write for recorded sessions, via arrow record batches.

use std::collections::VecDeque;
use std::error::Error;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde::{Deserialize, Serialize};

use crate::metrics::{Quote, Trade};
/// Typed error for Parquet session reads. Every variant carries the
/// column and row needed to locate the bad record; no invalid record
/// is silently coerced into a default value.
#[derive(Debug)]
pub enum StorageError {
    Io(String),
    Parquet(String),
    Arrow(String),
    MissingColumn(String),
    WrongType {
        column: String,
        expected: String,
    },
    InconsistentLength {
        column: String,
        expected: usize,
        actual: usize,
    },
    NullValue {
        column: String,
        row: usize,
    },
    NonFinite {
        column: String,
        row: usize,
    },
    InvalidValue {
        column: String,
        row: usize,
        reason: String,
    },
    NonMonotonicTimestamp {
        row: usize,
        previous: i64,
        current: i64,
    },
}

impl std::fmt::Display for StorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageError::Io(m) => write!(f, "io error: {m}"),
            StorageError::Parquet(m) => write!(f, "parquet error: {m}"),
            StorageError::Arrow(m) => write!(f, "arrow error: {m}"),
            StorageError::MissingColumn(c) => {
                write!(f, "parquet batch is missing column '{c}'")
            }
            StorageError::WrongType { column, expected } => {
                write!(f, "parquet column '{column}' is not {expected}")
            }
            StorageError::InconsistentLength {
                column,
                expected,
                actual,
            } => write!(
                f,
                "parquet column '{column}' has {actual} values for {expected} rows"
            ),
            StorageError::NullValue { column, row } => {
                write!(f, "parquet column '{column}' has a null value at row {row}")
            }
            StorageError::NonFinite { column, row } => {
                write!(
                    f,
                    "parquet column '{column}' has a nonfinite value at row {row}"
                )
            }
            StorageError::InvalidValue {
                column,
                row,
                reason,
            } => {
                write!(
                    f,
                    "parquet column '{column}' is invalid at row {row}: {reason}"
                )
            }
            StorageError::NonMonotonicTimestamp {
                row,
                previous,
                current,
            } => write!(
                f,
                "timestamps are not monotonic at row {row}: {current} follows {previous}"
            ),
        }
    }
}

impl Error for StorageError {}

fn trades_schema() -> Schema {
    Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("price", DataType::Float64, false),
        Field::new("qty", DataType::Float64, false),
        Field::new("is_buyer_maker", DataType::Boolean, false),
    ])
}

fn quotes_schema() -> Schema {
    Schema::new(vec![
        Field::new("time", DataType::Int64, false),
        Field::new("bid_px", DataType::Float64, false),
        Field::new("bid_sz", DataType::Float64, false),
        Field::new("ask_px", DataType::Float64, false),
        Field::new("ask_sz", DataType::Float64, false),
        // Acquisition segment. Readers treat a missing column as
        // segment 0, so quote files written before segments existed
        // stay readable; new files always carry the column.
        Field::new("segment", DataType::Int64, false),
    ])
}

pub fn write_trades(path: &str, trades: &[Trade]) -> Result<(), Box<dyn Error>> {
    write_trades_chunked(path, trades, PARQUET_CHUNK_ROWS)
}

/// Rows per record batch when streaming a session file to Parquet.
/// The writer holds one chunk in memory, never the whole session.
pub const PARQUET_CHUNK_ROWS: usize = 8192;

/// Stream trades to Parquet in bounded chunks of `chunk_rows` rows.
/// The file is written to a `.tmp` sibling, synced, and renamed into
/// place, so a reader never sees a partial file and a failed write
/// leaves any previous file untouched. Reading the result back gives
/// exactly the input rows, in order.
pub fn write_trades_chunked(
    path: &str,
    trades: &[Trade],
    chunk_rows: usize,
) -> Result<(), Box<dyn Error>> {
    let chunk_rows = chunk_rows.max(1);
    let schema = Arc::new(trades_schema());
    let tmp_path = format!("{path}.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = ArrowWriter::try_new(file, schema.clone(), None)?;
    for chunk in trades.chunks(chunk_rows) {
        w.write(&trades_batch(&schema, chunk)?)?;
    }
    w.close()?;
    File::open(&tmp_path)?.sync_all()?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// One record batch for a chunk of trades.
fn trades_batch(schema: &Arc<Schema>, trades: &[Trade]) -> Result<RecordBatch, Box<dyn Error>> {
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(
                trades.iter().map(|t| t.time_ms),
            )),
            Arc::new(Float64Array::from_iter_values(
                trades.iter().map(|t| t.price()),
            )),
            Arc::new(Float64Array::from_iter_values(trades.iter().map(|t| t.qty))),
            Arc::new(BooleanArray::from_iter(
                trades.iter().map(|t| Some(t.is_buyer_maker)),
            )),
        ],
    )?)
}

pub fn write_quotes(path: &str, quotes: &[Quote]) -> Result<(), Box<dyn Error>> {
    write_quotes_chunked(path, quotes, PARQUET_CHUNK_ROWS)
}

/// Stream quotes to Parquet in bounded chunks of `chunk_rows` rows,
/// with the same write-to-temp, sync, rename publish step as
/// `write_trades_chunked`.
pub fn write_quotes_chunked(
    path: &str,
    quotes: &[Quote],
    chunk_rows: usize,
) -> Result<(), Box<dyn Error>> {
    let chunk_rows = chunk_rows.max(1);
    let schema = Arc::new(quotes_schema());
    let tmp_path = format!("{path}.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = ArrowWriter::try_new(file, schema.clone(), None)?;
    for chunk in quotes.chunks(chunk_rows) {
        w.write(&quotes_batch(&schema, chunk)?)?;
    }
    w.close()?;
    File::open(&tmp_path)?.sync_all()?;
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// One record batch for a chunk of quotes.
fn quotes_batch(schema: &Arc<Schema>, quotes: &[Quote]) -> Result<RecordBatch, Box<dyn Error>> {
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from_iter_values(
                quotes.iter().map(|q| q.time_ms),
            )),
            Arc::new(Float64Array::from_iter_values(
                quotes.iter().map(|q| q.bid_px),
            )),
            Arc::new(Float64Array::from_iter_values(
                quotes.iter().map(|q| q.bid_sz),
            )),
            Arc::new(Float64Array::from_iter_values(
                quotes.iter().map(|q| q.ask_px),
            )),
            Arc::new(Float64Array::from_iter_values(
                quotes.iter().map(|q| q.ask_sz),
            )),
            Arc::new(Int64Array::from_iter_values(
                quotes.iter().map(|q| q.segment as i64),
            )),
        ],
    )?)
}

fn col_i64(batch: &RecordBatch, name: &str, row_offset: usize) -> Result<Vec<i64>, StorageError> {
    let a = batch
        .column_by_name(name)
        .ok_or_else(|| StorageError::MissingColumn(name.to_string()))?
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| StorageError::WrongType {
            column: name.to_string(),
            expected: "int64".to_string(),
        })?;
    if a.len() != batch.num_rows() {
        return Err(StorageError::InconsistentLength {
            column: name.to_string(),
            expected: batch.num_rows(),
            actual: a.len(),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            return Err(StorageError::NullValue {
                column: name.to_string(),
                row: row_offset + i,
            });
        }
        out.push(a.value(i));
    }
    Ok(out)
}

fn col_f64(batch: &RecordBatch, name: &str, row_offset: usize) -> Result<Vec<f64>, StorageError> {
    let a = batch
        .column_by_name(name)
        .ok_or_else(|| StorageError::MissingColumn(name.to_string()))?
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| StorageError::WrongType {
            column: name.to_string(),
            expected: "float64".to_string(),
        })?;
    if a.len() != batch.num_rows() {
        return Err(StorageError::InconsistentLength {
            column: name.to_string(),
            expected: batch.num_rows(),
            actual: a.len(),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            return Err(StorageError::NullValue {
                column: name.to_string(),
                row: row_offset + i,
            });
        }
        out.push(a.value(i));
    }
    Ok(out)
}

fn col_bool(batch: &RecordBatch, name: &str, row_offset: usize) -> Result<Vec<bool>, StorageError> {
    let a = batch
        .column_by_name(name)
        .ok_or_else(|| StorageError::MissingColumn(name.to_string()))?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| StorageError::WrongType {
            column: name.to_string(),
            expected: "boolean".to_string(),
        })?;
    if a.len() != batch.num_rows() {
        return Err(StorageError::InconsistentLength {
            column: name.to_string(),
            expected: batch.num_rows(),
            actual: a.len(),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            return Err(StorageError::NullValue {
                column: name.to_string(),
                row: row_offset + i,
            });
        }
        out.push(a.value(i));
    }
    Ok(out)
}

fn check_finite(column: &str, row: usize, v: f64) -> Result<(), StorageError> {
    if !v.is_finite() {
        return Err(StorageError::NonFinite {
            column: column.to_string(),
            row,
        });
    }
    Ok(())
}

fn check_positive(column: &str, row: usize, v: f64) -> Result<(), StorageError> {
    check_finite(column, row, v)?;
    if v <= 0.0 {
        return Err(StorageError::InvalidValue {
            column: column.to_string(),
            row,
            reason: "value must be positive".to_string(),
        });
    }
    Ok(())
}

fn check_timestamp(row: usize, t: i64, prev: &mut Option<i64>) -> Result<(), StorageError> {
    if t < 0 {
        return Err(StorageError::InvalidValue {
            column: "time".to_string(),
            row,
            reason: "timestamp must not be negative".to_string(),
        });
    }
    if let Some(p) = *prev {
        if t < p {
            return Err(StorageError::NonMonotonicTimestamp {
                row,
                previous: p,
                current: t,
            });
        }
    }
    *prev = Some(t);
    Ok(())
}

pub fn read_trades(path: &str) -> Result<Vec<Trade>, StorageError> {
    let file = File::open(path).map_err(|e| StorageError::Io(e.to_string()))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| StorageError::Parquet(e.to_string()))?
        .build()
        .map_err(|e| StorageError::Parquet(e.to_string()))?;
    let mut out = Vec::new();
    let mut prev_time: Option<i64> = None;
    for batch in reader {
        let b = batch.map_err(|e| StorageError::Parquet(e.to_string()))?;
        let row_offset = out.len();
        let time = col_i64(&b, "time", row_offset)?;
        let price = col_f64(&b, "price", row_offset)?;
        let qty = col_f64(&b, "qty", row_offset)?;
        let mbm = col_bool(&b, "is_buyer_maker", row_offset)?;
        for i in 0..b.num_rows() {
            let row = row_offset + i;
            check_timestamp(row, time[i], &mut prev_time)?;
            check_positive("price", row, price[i])?;
            check_positive("qty", row, qty[i])?;
            out.push(Trade {
                time_ms: time[i],
                price: price[i],
                qty: qty[i],
                is_buyer_maker: mbm[i],
            });
        }
    }
    Ok(out)
}

pub fn read_quotes(path: &str) -> Result<Vec<Quote>, StorageError> {
    let file = File::open(path).map_err(|e| StorageError::Io(e.to_string()))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| StorageError::Parquet(e.to_string()))?
        .build()
        .map_err(|e| StorageError::Parquet(e.to_string()))?;
    let mut out = Vec::new();
    let mut prev_time: Option<i64> = None;
    for batch in reader {
        let b = batch.map_err(|e| StorageError::Parquet(e.to_string()))?;
        let row_offset = out.len();
        let time = col_i64(&b, "time", row_offset)?;
        let bp = col_f64(&b, "bid_px", row_offset)?;
        let bq = col_f64(&b, "bid_sz", row_offset)?;
        let ap = col_f64(&b, "ask_px", row_offset)?;
        let aq = col_f64(&b, "ask_sz", row_offset)?;
        // Backward-compatible optional column: files written before
        // segments existed have no segment column and read as the
        // single original segment 0.
        let segment = if b.column_by_name("segment").is_some() {
            col_i64(&b, "segment", row_offset)?
        } else {
            vec![0; b.num_rows()]
        };
        for i in 0..b.num_rows() {
            let row = row_offset + i;
            check_timestamp(row, time[i], &mut prev_time)?;
            check_positive("bid_px", row, bp[i])?;
            check_positive("bid_sz", row, bq[i])?;
            check_positive("ask_px", row, ap[i])?;
            check_positive("ask_sz", row, aq[i])?;
            if bp[i] >= ap[i] {
                return Err(StorageError::InvalidValue {
                    column: "bid_px".to_string(),
                    row,
                    reason: "bid price must be below ask price (crossed book)".to_string(),
                });
            }
            if segment[i] < 0 || segment[i] > u32::MAX as i64 {
                return Err(StorageError::InvalidValue {
                    column: "segment".to_string(),
                    row,
                    reason: "segment id must fit in u32".to_string(),
                });
            }
            out.push(Quote {
                time_ms: time[i],
                bid_px: bp[i],
                bid_sz: bq[i],
                ask_px: ap[i],
                ask_sz: aq[i],
                segment: segment[i] as u32,
            });
        }
    }
    Ok(out)
}

/// One typed record in the append-only session journal. The journal
/// is the raw event record of a recording session: unlike the
/// end-of-session trades/quotes files it keeps every depth update and
/// every snapshot, so a session can be replayed exactly and a resync
/// boundary is visible as the snapshot record that marks it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JournalRecord {
    SessionStart {
        symbol: String,
    },
    Snapshot {
        last_update_id: i64,
        bids: Vec<(f64, f64)>,
        asks: Vec<(f64, f64)>,
    },
    Depth {
        time_ms: i64,
        u_first: i64,
        u_last: i64,
        bids: Vec<(f64, f64)>,
        asks: Vec<(f64, f64)>,
    },
    Trade {
        time_ms: i64,
        price: f64,
        qty: f64,
        is_buyer_maker: bool,
    },
    /// Records dropped because the sink could not keep up. Written
    /// into the journal itself, so a loss is never silent.
    Overflow {
        dropped: u64,
    },
    SessionEnd {
        records: u64,
    },
}

impl JournalRecord {
    pub fn kind_str(&self) -> &'static str {
        match self {
            JournalRecord::SessionStart { .. } => "session_start",
            JournalRecord::Snapshot { .. } => "snapshot",
            JournalRecord::Depth { .. } => "depth",
            JournalRecord::Trade { .. } => "trade",
            JournalRecord::Overflow { .. } => "overflow",
            JournalRecord::SessionEnd { .. } => "session_end",
        }
    }

    fn time_ms(&self) -> i64 {
        match self {
            JournalRecord::Depth { time_ms, .. } | JournalRecord::Trade { time_ms, .. } => *time_ms,
            _ => 0,
        }
    }

    /// Canonical payload bytes for this record. serde_json emits
    /// struct fields in declaration order, so the encoding is stable
    /// for a given record value.
    fn payload(&self) -> String {
        serde_json::to_string(self).expect("journal record serializes")
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn record_checksum(payload: &str) -> u64 {
    fnv1a(FNV_OFFSET, payload.as_bytes())
}

/// Fold a record sequence into one digest. Replaying a journal and
/// folding the records it yields must reproduce the digest recorded
/// from the original sequence.
pub fn journal_digest(records: &[JournalRecord]) -> String {
    let mut h = FNV_OFFSET;
    for (i, r) in records.iter().enumerate() {
        h = fnv1a(h, &(i as u64).to_le_bytes());
        h = fnv1a(h, r.payload().as_bytes());
    }
    format!("{h:016x}")
}

/// A journal record with its assigned sequence number.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalEntry {
    pub seq: u64,
    pub record: JournalRecord,
}

/// A completed batch of journal entries, ready for a sink.
#[derive(Debug, Clone, PartialEq)]
pub struct JournalBatch {
    pub session_id: String,
    pub entries: Vec<JournalEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JournalAppend {
    Stored,
    Dropped,
}

/// The in-memory front of the journal. Records accumulate into a
/// filling batch; a full batch moves to a bounded pending queue for
/// the sink. When the queue and the filling batch are both at
/// capacity, appends drop the incoming record and count it; the next
/// append that finds room first writes an explicit `Overflow` record
/// carrying the count, and `finish` does the same at the end. Memory
/// is therefore bounded by `batch_size * (max_pending_batches + 1)`
/// records no matter how slow the sink is.
pub struct JournalCore {
    session_id: String,
    batch_size: usize,
    max_pending_batches: usize,
    filling: Vec<JournalEntry>,
    pending: VecDeque<JournalBatch>,
    next_seq: u64,
    dropped_pending: u64,
    stored: u64,
}

impl JournalCore {
    pub fn new(session_id: &str, batch_size: usize, max_pending_batches: usize) -> Self {
        assert!(batch_size >= 1, "journal batch size must be positive");
        Self {
            session_id: session_id.to_string(),
            batch_size,
            max_pending_batches,
            filling: Vec::new(),
            pending: VecDeque::new(),
            next_seq: 0,
            dropped_pending: 0,
            stored: 0,
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Hard bound on records held in memory.
    pub fn max_buffered_records(&self) -> usize {
        self.batch_size * (self.max_pending_batches + 1)
    }

    pub fn buffered_records(&self) -> usize {
        self.filling.len() + self.pending.iter().map(|b| b.entries.len()).sum::<usize>()
    }

    /// Records dropped so far that no overflow record has covered yet.
    pub fn dropped_pending(&self) -> u64 {
        self.dropped_pending
    }

    /// Total records stored, including overflow records.
    pub fn stored_records(&self) -> u64 {
        self.stored
    }

    fn store(&mut self, record: JournalRecord) {
        let entry = JournalEntry {
            seq: self.next_seq,
            record,
        };
        self.next_seq += 1;
        self.stored += 1;
        self.filling.push(entry);
        if self.filling.len() == self.batch_size {
            let entries = std::mem::take(&mut self.filling);
            self.pending.push_back(JournalBatch {
                session_id: self.session_id.clone(),
                entries,
            });
        }
    }

    pub fn append(&mut self, record: JournalRecord) -> JournalAppend {
        if self.dropped_pending > 0 && self.buffered_records() < self.max_buffered_records() {
            let dropped = self.dropped_pending;
            self.dropped_pending = 0;
            self.store(JournalRecord::Overflow { dropped });
        }
        if self.buffered_records() >= self.max_buffered_records() {
            self.dropped_pending += 1;
            return JournalAppend::Dropped;
        }
        self.store(record);
        JournalAppend::Stored
    }

    /// Take the oldest completed batch for the sink.
    pub fn take_batch(&mut self) -> Option<JournalBatch> {
        self.pending.pop_front()
    }

    /// Put a batch back after a failed sink write, so a transient
    /// sink error does not lose journaled records.
    pub fn restore_front(&mut self, batch: JournalBatch) {
        self.pending.push_front(batch);
    }

    /// Flush everything left: pending batches, the partial filling
    /// batch, and a trailing overflow record if drops are still
    /// uncovered. The returned batch may exceed the nominal batch
    /// size; it is the final write of the journal.
    pub fn finish(mut self) -> Option<JournalBatch> {
        let mut entries: Vec<JournalEntry> = Vec::new();
        for batch in self.pending.drain(..) {
            entries.extend(batch.entries);
        }
        entries.append(&mut self.filling);
        if self.dropped_pending > 0 {
            entries.push(JournalEntry {
                seq: self.next_seq,
                record: JournalRecord::Overflow {
                    dropped: self.dropped_pending,
                },
            });
        }
        if entries.is_empty() {
            None
        } else {
            Some(JournalBatch {
                session_id: self.session_id.clone(),
                entries,
            })
        }
    }
}

/// Destination for completed journal batches.
pub trait JournalSink {
    fn write_batch(&mut self, batch: &JournalBatch) -> Result<(), StorageError>;
}

/// Move every completed batch from the core to the sink. Returns the
/// number of batches written. On a sink error the batch is restored
/// to the front of the queue and the error is returned.
pub fn pump_journal(
    core: &mut JournalCore,
    sink: &mut dyn JournalSink,
) -> Result<usize, StorageError> {
    let mut written = 0;
    while let Some(batch) = core.take_batch() {
        match sink.write_batch(&batch) {
            Ok(()) => written += 1,
            Err(e) => {
                core.restore_front(batch);
                return Err(e);
            }
        }
    }
    Ok(written)
}

fn journal_schema() -> Schema {
    Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("session_id", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("time_ms", DataType::Int64, false),
        Field::new("checksum", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ])
}

fn journal_batch(batch: &JournalBatch) -> Result<RecordBatch, StorageError> {
    let n = batch.entries.len();
    let mut seqs = Vec::with_capacity(n);
    let mut kinds = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    let mut checksums = Vec::with_capacity(n);
    let mut payloads = Vec::with_capacity(n);
    for e in &batch.entries {
        let payload = e.record.payload();
        seqs.push(e.seq as i64);
        kinds.push(e.record.kind_str());
        times.push(e.record.time_ms());
        checksums.push(record_checksum(&payload) as i64);
        payloads.push(payload);
    }
    RecordBatch::try_new(
        Arc::new(journal_schema()),
        vec![
            Arc::new(Int64Array::from_iter_values(seqs)),
            Arc::new(StringArray::from(vec![batch.session_id.as_str(); n])),
            Arc::new(StringArray::from(kinds)),
            Arc::new(Int64Array::from_iter_values(times)),
            Arc::new(Int64Array::from_iter_values(checksums)),
            Arc::new(StringArray::from(payloads)),
        ],
    )
    .map_err(|e| StorageError::Arrow(e.to_string()))
}

fn segment_index(name: &str) -> Option<u64> {
    name.strip_prefix("seg-")?
        .strip_suffix(".parquet")?
        .parse()
        .ok()
}

/// Check that `dir` can hold a fresh recording without touching
/// anything already there: a missing directory and an existing
/// empty directory are both fine, an existing file or a non-empty
/// directory is refused. This check modifies nothing, so callers
/// can run it before any other setup and a refused second recording
/// leaves the first session byte for byte untouched.
pub fn check_fresh_output_dir(dir: &Path) -> Result<(), StorageError> {
    match std::fs::metadata(dir) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(StorageError::Io(format!(
                    "output path {} already exists and is not a directory; refusing to overwrite it",
                    dir.display()
                )));
            }
            let mut rd = std::fs::read_dir(dir).map_err(|e| StorageError::Io(e.to_string()))?;
            if rd.next().is_some() {
                return Err(StorageError::Io(format!(
                    "output directory {} already exists and is not empty; refusing to overwrite the existing session",
                    dir.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(StorageError::Io(e.to_string())),
    }
}

/// Create `dir` (and any missing parents) for a fresh recording,
/// refusing an occupied directory exactly as
/// [`check_fresh_output_dir`] does. The emptiness check runs again
/// after creation so a directory filled between the first check and
/// creation is still refused before anything is written into it.
pub fn create_fresh_output_dir(dir: &Path) -> Result<(), StorageError> {
    check_fresh_output_dir(dir)?;
    std::fs::create_dir_all(dir).map_err(|e| StorageError::Io(e.to_string()))?;
    check_fresh_output_dir(dir)
}

/// Journal sink that writes each batch as one segment file,
/// `seg-NNNNNN.parquet`, inside a journal directory. A batch is
/// written to a `.tmp` file, synced, and renamed into place, so a
/// segment only becomes visible to replay once it is complete: a
/// process killed mid-write leaves a `.tmp` file that replay
/// ignores, and every completed batch survives. One journal
/// directory holds one session: creating a sink over a non-empty
/// directory is refused instead of appending a second session to
/// the first session's journal or overwriting its segments.
pub struct JournalFileSink {
    dir: PathBuf,
    next_segment: u64,
}

impl JournalFileSink {
    pub fn create(dir: &Path) -> Result<Self, StorageError> {
        create_fresh_output_dir(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            next_segment: 0,
        })
    }
}

impl JournalSink for JournalFileSink {
    fn write_batch(&mut self, batch: &JournalBatch) -> Result<(), StorageError> {
        if batch.entries.is_empty() {
            return Ok(());
        }
        let rb = journal_batch(batch)?;
        let tmp = self
            .dir
            .join(format!("seg-{:06}.parquet.tmp", self.next_segment));
        let fin = self
            .dir
            .join(format!("seg-{:06}.parquet", self.next_segment));
        {
            let f = File::create(&tmp).map_err(|e| StorageError::Io(e.to_string()))?;
            let mut w = ArrowWriter::try_new(f, Arc::new(journal_schema()), None)
                .map_err(|e| StorageError::Parquet(e.to_string()))?;
            w.write(&rb)
                .map_err(|e| StorageError::Parquet(e.to_string()))?;
            w.close()
                .map_err(|e| StorageError::Parquet(e.to_string()))?;
        }
        File::open(&tmp)
            .and_then(|f| f.sync_all())
            .map_err(|e| StorageError::Io(e.to_string()))?;
        std::fs::rename(&tmp, &fin).map_err(|e| StorageError::Io(e.to_string()))?;
        self.next_segment += 1;
        Ok(())
    }
}

/// The result of replaying a journal directory.
#[derive(Debug)]
pub struct JournalReplay {
    pub session_id: String,
    pub records: Vec<JournalRecord>,
    pub digest: String,
}

fn col_str(
    batch: &RecordBatch,
    name: &str,
    row_offset: usize,
) -> Result<Vec<String>, StorageError> {
    let a = batch
        .column_by_name(name)
        .ok_or_else(|| StorageError::MissingColumn(name.to_string()))?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| StorageError::WrongType {
            column: name.to_string(),
            expected: "utf8".to_string(),
        })?;
    if a.len() != batch.num_rows() {
        return Err(StorageError::InconsistentLength {
            column: name.to_string(),
            expected: batch.num_rows(),
            actual: a.len(),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        if a.is_null(i) {
            return Err(StorageError::NullValue {
                column: name.to_string(),
                row: row_offset + i,
            });
        }
        out.push(a.value(i).to_string());
    }
    Ok(out)
}

/// The segment files in a journal directory, in segment order.
/// Incomplete `.tmp` segments are not segments and are left out.
fn journal_segments(dir: &Path) -> Result<Vec<(u64, PathBuf)>, StorageError> {
    let rd = std::fs::read_dir(dir).map_err(|e| StorageError::Io(e.to_string()))?;
    let mut segments: Vec<(u64, PathBuf)> = Vec::new();
    for entry in rd {
        let entry = entry.map_err(|e| StorageError::Io(e.to_string()))?;
        if let Some(name) = entry.file_name().to_str() {
            if let Some(idx) = segment_index(name) {
                segments.push((idx, entry.path()));
            }
        }
    }
    segments.sort();
    Ok(segments)
}

/// Read a journal directory back, in segment order. Every record is
/// validated before it is returned: sequence numbers must be
/// contiguous from zero, the session id must not change, the kind
/// column must match the payload, and each payload must match its
/// stored checksum. Incomplete `.tmp` segments are ignored.
pub fn replay_journal(dir: &Path) -> Result<JournalReplay, StorageError> {
    let segments = journal_segments(dir)?;
    if segments.is_empty() {
        return Err(StorageError::Io(format!(
            "no journal segments in {}",
            dir.display()
        )));
    }
    let mut records: Vec<JournalRecord> = Vec::new();
    let mut session_id: Option<String> = None;
    let mut expected_seq: u64 = 0;
    let mut row_base = 0usize;
    for (_, path) in &segments {
        let file = File::open(path).map_err(|e| StorageError::Io(e.to_string()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| StorageError::Parquet(e.to_string()))?
            .build()
            .map_err(|e| StorageError::Parquet(e.to_string()))?;
        for batch in reader {
            let b = batch.map_err(|e| StorageError::Parquet(e.to_string()))?;
            let seqs = col_i64(&b, "seq", row_base)?;
            let sessions = col_str(&b, "session_id", row_base)?;
            let kinds = col_str(&b, "kind", row_base)?;
            let _times = col_i64(&b, "time_ms", row_base)?;
            let checksums = col_i64(&b, "checksum", row_base)?;
            let payloads = col_str(&b, "payload", row_base)?;
            for i in 0..b.num_rows() {
                let row = row_base + i;
                match &session_id {
                    None => session_id = Some(sessions[i].clone()),
                    Some(s) if *s != sessions[i] => {
                        return Err(StorageError::InvalidValue {
                            column: "session_id".to_string(),
                            row,
                            reason: "session id changes mid-journal".to_string(),
                        });
                    }
                    _ => {}
                }
                if seqs[i] < 0 || seqs[i] as u64 != expected_seq {
                    return Err(StorageError::InvalidValue {
                        column: "seq".to_string(),
                        row,
                        reason: format!("expected sequence {expected_seq}, found {}", seqs[i]),
                    });
                }
                expected_seq += 1;
                if record_checksum(&payloads[i]) != checksums[i] as u64 {
                    return Err(StorageError::InvalidValue {
                        column: "checksum".to_string(),
                        row,
                        reason: "payload checksum mismatch".to_string(),
                    });
                }
                let record: JournalRecord =
                    serde_json::from_str(&payloads[i]).map_err(|e| StorageError::InvalidValue {
                        column: "payload".to_string(),
                        row,
                        reason: format!("payload does not decode: {e}"),
                    })?;
                if record.kind_str() != kinds[i] {
                    return Err(StorageError::InvalidValue {
                        column: "kind".to_string(),
                        row,
                        reason: "kind column does not match payload".to_string(),
                    });
                }
                records.push(record);
            }
            row_base += b.num_rows();
        }
    }
    let digest = journal_digest(&records);
    Ok(JournalReplay {
        session_id: session_id.unwrap_or_default(),
        records,
        digest,
    })
}

/// Per-segment facts for a capture log: the segment file name, the
/// SHA-256 of its exact bytes, its row count, and its byte count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalSegmentReport {
    pub file_name: String,
    pub sha256: String,
    pub rows: u64,
    pub bytes: u64,
}

/// The outcome of validating one session journal directory. The
/// journal is valid only when `violations` is empty; every problem
/// found is listed, with the segment, row, or sequence number needed
/// to locate it. Segment hashes and row counts are reported whether
/// or not the journal is valid, so a capture log can record exactly
/// what was on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournalValidation {
    pub session_id: Option<String>,
    pub segments: Vec<JournalSegmentReport>,
    pub records: u64,
    pub snapshots: u64,
    pub depth_records: u64,
    pub trades: u64,
    pub violations: Vec<String>,
}

impl JournalValidation {
    pub fn is_valid(&self) -> bool {
        self.violations.is_empty()
    }

    /// The validation report as plain log lines, one fact per line,
    /// suitable for pasting into a capture log.
    pub fn render_log(&self) -> String {
        let mut out = String::new();
        out.push_str(if self.is_valid() {
            "journal_validation: ok\n"
        } else {
            "journal_validation: FAILED\n"
        });
        out.push_str(&format!(
            "session_id: {}\n",
            self.session_id.as_deref().unwrap_or("(none)")
        ));
        for seg in &self.segments {
            out.push_str(&format!(
                "segment {} sha256={} rows={} bytes={}\n",
                seg.file_name, seg.sha256, seg.rows, seg.bytes
            ));
        }
        out.push_str(&format!(
            "records: {} snapshots: {} depth_records: {} trades: {}\n",
            self.records, self.snapshots, self.depth_records, self.trades
        ));
        for v in &self.violations {
            out.push_str(&format!("violation: {v}\n"));
        }
        out
    }
}

fn check_levels(seq: usize, side: &str, levels: &[(f64, f64)], violations: &mut Vec<String>) {
    for (i, (price, qty)) in levels.iter().enumerate() {
        if !price.is_finite() || *price <= 0.0 {
            violations.push(format!(
                "seq {seq}: {side} level {i} has invalid price {price}"
            ));
        }
        if !qty.is_finite() || *qty < 0.0 {
            violations.push(format!(
                "seq {seq}: {side} level {i} has invalid quantity {qty}"
            ));
        }
    }
}

/// Record-level journal validation, independent of the segment files:
/// session framing, depth update-id continuity, and the snapshot
/// straddle rule. Returns every violation found; an empty list means
/// the record sequence is a complete, gap-free capture whose book
/// reconstructs from the journal alone. In particular the first
/// depth record after each snapshot must straddle the snapshot
/// (`u_first <= last_update_id + 1 <= u_last`): a journal written
/// before the bridging updates were recorded fails here with the
/// size of the gap, instead of reconstructing a silently wrong book.
///
/// The same pass also runs the reconstruction book simulation, so
/// the validator, [`reconstruct_session`], and the typed replay
/// reducer share one set of invariants: a crossed snapshot, a depth
/// update that crosses the book, a terminal update id that does not
/// advance past the previous one (an equal terminal id is a stale
/// redelivery, while a range overlapping the previous range and
/// ending past it is valid), and timestamps that go backwards
/// within the depth stream or within the trade stream are all
/// violations here and rejections there. Timestamps are compared
/// per stream, not across streams: a snapshot merge journals its
/// buffered depth updates after trades that arrived while the merge
/// was pending, so depth and trade times legitimately interleave.
pub fn validate_journal_records(records: &[JournalRecord]) -> Vec<String> {
    use crate::orderbook::{OrderBook, SyncResult};
    let mut violations = Vec::new();
    if records.is_empty() {
        violations.push("journal has no records".to_string());
        return violations;
    }
    if !matches!(records[0], JournalRecord::SessionStart { .. }) {
        violations.push(format!(
            "seq 0: first record is {}, expected session_start",
            records[0].kind_str()
        ));
    }
    let mut snapshots = 0u64;
    let mut pending_snapshot: Option<i64> = None;
    let mut prev_u_last: Option<i64> = None;
    let mut session_ended = false;
    // Reconstruction simulation state: the committed book, present
    // only while the journal so far reconstructs cleanly.
    let mut book: Option<OrderBook> = None;
    let mut prev_depth_time_ms: Option<i64> = None;
    let mut prev_trade_time_ms: Option<i64> = None;
    for (seq, record) in records.iter().enumerate() {
        if session_ended {
            violations.push(format!(
                "seq {seq}: {} record after session_end",
                record.kind_str()
            ));
            continue;
        }
        match record {
            JournalRecord::SessionStart { .. } => {
                if seq != 0 {
                    violations.push(format!("seq {seq}: session_start is not the first record"));
                }
                book = None;
                prev_depth_time_ms = None;
                prev_trade_time_ms = None;
            }
            JournalRecord::Snapshot {
                last_update_id,
                bids,
                asks,
            } => {
                snapshots += 1;
                if *last_update_id < 0 {
                    violations.push(format!(
                        "seq {seq}: snapshot last_update_id {last_update_id} is negative"
                    ));
                }
                check_levels(seq, "bid", bids, &mut violations);
                check_levels(seq, "ask", asks, &mut violations);
                let mut cand = OrderBook::new();
                cand.from_snapshot(bids, asks, *last_update_id);
                if cand.is_crossed() {
                    violations.push(format!(
                        "seq {seq}: snapshot book is crossed (best bid at or above best ask)"
                    ));
                    book = None;
                } else {
                    book = Some(cand);
                }
                pending_snapshot = Some(*last_update_id);
                prev_u_last = None;
            }
            JournalRecord::Depth {
                time_ms,
                u_first,
                u_last,
                bids,
                asks,
            } => {
                if *time_ms < 0 {
                    violations.push(format!("seq {seq}: depth time_ms {time_ms} is negative"));
                }
                let mut depth_time_ok = true;
                if let Some(prev) = prev_depth_time_ms {
                    if *time_ms < prev {
                        violations.push(format!(
                            "seq {seq}: depth time_ms {time_ms} goes backwards from previous depth time_ms {prev}"
                        ));
                        depth_time_ok = false;
                    }
                }
                prev_depth_time_ms = Some(prev_depth_time_ms.map_or(*time_ms, |p| p.max(*time_ms)));
                if *u_first < 1 || *u_last < *u_first {
                    violations.push(format!(
                        "seq {seq}: depth update id range [{u_first}, {u_last}] is out of order"
                    ));
                }
                check_levels(seq, "bid", bids, &mut violations);
                check_levels(seq, "ask", asks, &mut violations);
                if snapshots == 0 {
                    violations.push(format!("seq {seq}: depth record before the first snapshot"));
                } else if let Some(snap_id) = pending_snapshot.take() {
                    // Straddle: u_first <= snap_id + 1 <= u_last.
                    if !(*u_first <= snap_id + 1 && snap_id < *u_last) {
                        let missing = (u_first - (snap_id + 1)).max(0);
                        violations.push(format!(
                            "seq {seq}: first depth after snapshot does not straddle \
                             last_update_id {snap_id}: U={u_first} u={u_last} \
                             ({missing} update ids missing at the join)"
                        ));
                    }
                } else if let Some(prev) = prev_u_last {
                    if *u_first > prev + 1 {
                        violations.push(format!(
                            "seq {seq}: depth update id gap: U={u_first} follows u={prev} \
                             ({} update ids missing)",
                            u_first - prev - 1
                        ));
                    }
                    if *u_last == prev {
                        violations.push(format!(
                            "seq {seq}: depth u={u_last} does not advance past previous u={prev} (equal terminal update id)"
                        ));
                    } else if *u_last < prev {
                        violations.push(format!(
                            "seq {seq}: depth u={u_last} goes backwards past previous u={prev}"
                        ));
                    }
                }
                prev_u_last = Some(prev_u_last.map_or(*u_last, |p| p.max(*u_last)));
                // Reconstruction simulation on a candidate book: a
                // diff that would cross the book is a violation and
                // does not commit. Gap and stale outcomes add no
                // violation of their own here, because the update-id
                // checks above already named them; they only end the
                // simulation until the next snapshot.
                if depth_time_ok {
                    if let Some(current) = &book {
                        let mut cand = current.clone();
                        match cand.apply_diff(*u_first, *u_last, bids, asks) {
                            SyncResult::Applied => {
                                if cand.is_crossed() {
                                    violations.push(format!(
                                        "seq {seq}: depth update crosses the book (best bid at or above best ask)"
                                    ));
                                    book = None;
                                } else {
                                    book = Some(cand);
                                }
                            }
                            SyncResult::Gap | SyncResult::Stale => {
                                book = None;
                            }
                        }
                    }
                }
            }
            JournalRecord::Trade {
                time_ms,
                price,
                qty,
                ..
            } => {
                if *time_ms < 0 {
                    violations.push(format!("seq {seq}: trade time_ms {time_ms} is negative"));
                }
                if let Some(prev) = prev_trade_time_ms {
                    if *time_ms < prev {
                        violations.push(format!(
                            "seq {seq}: trade time_ms {time_ms} goes backwards from previous trade time_ms {prev}"
                        ));
                    }
                }
                prev_trade_time_ms = Some(prev_trade_time_ms.map_or(*time_ms, |p| p.max(*time_ms)));
                if !price.is_finite() || *price <= 0.0 {
                    violations.push(format!("seq {seq}: trade price {price} is not positive"));
                }
                if !qty.is_finite() || *qty <= 0.0 {
                    violations.push(format!("seq {seq}: trade quantity {qty} is not positive"));
                }
            }
            JournalRecord::Overflow { dropped } => {
                violations.push(format!(
                    "seq {seq}: journal overflow, {dropped} records were dropped; \
                     the journal is incomplete"
                ));
                // Dropped records may have changed the book, so the
                // simulation cannot trust it past this point.
                book = None;
            }
            JournalRecord::SessionEnd { records: claimed } => {
                session_ended = true;
                if *claimed != seq as u64 {
                    violations.push(format!(
                        "seq {seq}: session_end claims {claimed} records before it, found {seq}"
                    ));
                }
            }
        }
    }
    if snapshots == 0 {
        violations.push("journal has no snapshot record; the book never synced".to_string());
    }
    if !session_ended {
        violations.push(
            "journal has no session_end record; the capture is incomplete or still running"
                .to_string(),
        );
    }
    violations
}

/// Validate a session journal directory end to end and report
/// per-segment SHA-256 hashes and row counts for the capture log.
/// Checks, failing closed with an explicit diagnostic for each
/// violation: segment indices contiguous from zero with no duplicate
/// or incomplete `.tmp` segment left behind, every payload matching
/// its stored checksum, sequence numbers contiguous from zero, one
/// session id throughout, kind and time columns matching each
/// payload, and the record-level rules of
/// [`validate_journal_records`] (depth update-id continuity and the
/// snapshot straddle for every snapshot). An unreadable directory or
/// a directory with no segments is an error, not a report.
pub fn validate_journal_dir(dir: &Path) -> Result<JournalValidation, StorageError> {
    let segments = journal_segments(dir)?;
    if segments.is_empty() {
        return Err(StorageError::Io(format!(
            "no journal segments in {}",
            dir.display()
        )));
    }
    let mut violations: Vec<String> = Vec::new();
    // An incomplete segment means a write was interrupted; the
    // records it held are not in the journal.
    let rd = std::fs::read_dir(dir).map_err(|e| StorageError::Io(e.to_string()))?;
    for entry in rd {
        let entry = entry.map_err(|e| StorageError::Io(e.to_string()))?;
        if let Some(name) = entry.file_name().to_str() {
            if name.ends_with(".parquet.tmp") {
                violations.push(format!(
                    "incomplete segment file {name} present; a journal write was interrupted"
                ));
            }
        }
    }
    for (expected, (idx, _)) in segments.iter().enumerate() {
        if *idx != expected as u64 {
            violations.push(format!(
                "segment index {idx} where segment {expected} was expected; \
                 segments are missing or duplicated"
            ));
            break;
        }
    }
    let mut reports = Vec::new();
    let mut records: Vec<JournalRecord> = Vec::new();
    let mut session_id: Option<String> = None;
    let mut expected_seq: i64 = 0;
    let mut total_rows: u64 = 0;
    let mut undecodable: u64 = 0;
    for (_, path) in &segments {
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = std::fs::read(path).map_err(|e| StorageError::Io(e.to_string()))?;
        let sha256 = crate::direction_manifest::sha256_hex(&bytes);
        let mut rows: u64 = 0;
        let file = File::open(path).map_err(|e| StorageError::Io(e.to_string()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| StorageError::Parquet(e.to_string()))?
            .build()
            .map_err(|e| StorageError::Parquet(e.to_string()))?;
        for batch in reader {
            let b = batch.map_err(|e| StorageError::Parquet(e.to_string()))?;
            let row_base = (total_rows + rows) as usize;
            let seqs = col_i64(&b, "seq", row_base)?;
            let sessions = col_str(&b, "session_id", row_base)?;
            let kinds = col_str(&b, "kind", row_base)?;
            let times = col_i64(&b, "time_ms", row_base)?;
            let checksums = col_i64(&b, "checksum", row_base)?;
            let payloads = col_str(&b, "payload", row_base)?;
            for i in 0..b.num_rows() {
                let row = row_base + i;
                match &session_id {
                    None => session_id = Some(sessions[i].clone()),
                    Some(s) if *s != sessions[i] => violations.push(format!(
                        "row {row}: session id changes mid-journal ({s} then {})",
                        sessions[i]
                    )),
                    _ => {}
                }
                if seqs[i] != expected_seq {
                    violations.push(format!(
                        "row {row}: expected sequence {expected_seq}, found {}",
                        seqs[i]
                    ));
                }
                expected_seq = seqs[i].saturating_add(1).max(expected_seq + 1);
                if record_checksum(&payloads[i]) != checksums[i] as u64 {
                    violations.push(format!(
                        "row {row} in {file_name}: payload checksum mismatch"
                    ));
                }
                match serde_json::from_str::<JournalRecord>(&payloads[i]) {
                    Ok(record) => {
                        if record.kind_str() != kinds[i] {
                            violations.push(format!(
                                "row {row}: kind column {} does not match payload {}",
                                kinds[i],
                                record.kind_str()
                            ));
                        }
                        if record.time_ms() != times[i] {
                            violations.push(format!(
                                "row {row}: time_ms column {} does not match payload {}",
                                times[i],
                                record.time_ms()
                            ));
                        }
                        records.push(record);
                    }
                    Err(e) => {
                        undecodable += 1;
                        violations.push(format!("row {row}: payload does not decode: {e}"));
                    }
                }
            }
            rows += b.num_rows() as u64;
        }
        total_rows += rows;
        reports.push(JournalSegmentReport {
            file_name,
            sha256,
            rows,
            bytes: bytes.len() as u64,
        });
    }
    if undecodable == 0 {
        violations.extend(validate_journal_records(&records));
    } else {
        violations.push(format!(
            "record-level checks skipped: {undecodable} payloads did not decode"
        ));
    }
    let count = |kind: &str| records.iter().filter(|r| r.kind_str() == kind).count() as u64;
    Ok(JournalValidation {
        session_id,
        segments: reports,
        records: total_rows,
        snapshots: count("snapshot"),
        depth_records: count("depth"),
        trades: count("trade"),
        violations,
    })
}

/// One row of a journal stored as text (JSON lines), the format the
/// raw-to-report fixture ships in. The payload is the same canonical
/// JSON the parquet journal stores, so the checksum rule is shared.
#[derive(Debug, Deserialize)]
struct JournalJsonlRow {
    seq: i64,
    session_id: String,
    kind: String,
    time_ms: i64,
    checksum: i64,
    payload: String,
}

/// Read a journal fixture in JSON-lines form, with the same validation
/// `replay_journal` applies to parquet segments: sequence numbers
/// contiguous from zero, one session id throughout, the kind column
/// matching each payload, and every payload matching its stored
/// checksum. A row that fails any of these is an error, never a
/// skipped line.
pub fn load_journal_jsonl(path: &Path) -> Result<Vec<JournalRecord>, StorageError> {
    let text = std::fs::read_to_string(path).map_err(|e| StorageError::Io(e.to_string()))?;
    let mut records = Vec::new();
    let mut session_id: Option<String> = None;
    for (line_no, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: JournalJsonlRow =
            serde_json::from_str(line).map_err(|e| StorageError::InvalidValue {
                column: "payload".to_string(),
                row: line_no,
                reason: format!("journal line does not decode: {e}"),
            })?;
        if row.seq < 0 || row.seq as u64 != records.len() as u64 {
            return Err(StorageError::InvalidValue {
                column: "seq".to_string(),
                row: line_no,
                reason: format!("expected sequence {}, found {}", records.len(), row.seq),
            });
        }
        match &session_id {
            None => session_id = Some(row.session_id.clone()),
            Some(s) if *s != row.session_id => {
                return Err(StorageError::InvalidValue {
                    column: "session_id".to_string(),
                    row: line_no,
                    reason: "session id changes mid-journal".to_string(),
                });
            }
            _ => {}
        }
        if record_checksum(&row.payload) != row.checksum as u64 {
            return Err(StorageError::InvalidValue {
                column: "checksum".to_string(),
                row: line_no,
                reason: "payload checksum mismatch".to_string(),
            });
        }
        let record: JournalRecord =
            serde_json::from_str(&row.payload).map_err(|e| StorageError::InvalidValue {
                column: "payload".to_string(),
                row: line_no,
                reason: format!("payload does not decode: {e}"),
            })?;
        if record.kind_str() != row.kind {
            return Err(StorageError::InvalidValue {
                column: "kind".to_string(),
                row: line_no,
                reason: "kind column does not match payload".to_string(),
            });
        }
        if record.time_ms() != row.time_ms {
            return Err(StorageError::InvalidValue {
                column: "time_ms".to_string(),
                row: line_no,
                reason: "time column does not match payload".to_string(),
            });
        }
        records.push(record);
    }
    if records.is_empty() {
        return Err(StorageError::Io(format!(
            "no journal records in {}",
            path.display()
        )));
    }
    Ok(records)
}

/// Rebuild the recorded trades and touch quotes from a journal, folding
/// the records in sequence order exactly as the recorder committed
/// them: a snapshot loads the book, an applied depth update emits a
/// touch quote at the update time, a trade appends a trade. Journals
/// written by the current recorder journal the bridging updates a
/// snapshot merge applied, so the first depth record after a snapshot
/// straddles it and reconstruction matches the recorded session from
/// the first quote.
///
/// The snapshot join is strict, with no degraded baseline mode: a
/// first depth record that starts past the snapshot (update ids
/// missing at the join) is a gap and fails here, exactly as
/// [`validate_journal_records`] flags it and the typed replay reducer
/// invalidates on it. Journals written before the bridging updates
/// were recorded therefore fail reconstruction instead of producing
/// a silently wrong book. The shared invariants are enforced the
/// same way everywhere: a crossed snapshot, a depth update that
/// crosses the book, a stale update (including an equal terminal
/// update id; a range overlapping the previous range and ending past
/// it is valid), timestamps going backwards within the depth stream
/// or within the trade stream, depth before the first snapshot, and
/// an overflow record (the source is incomplete) all fail here
/// instead of producing a silently wrong session.
///
/// Quotes carry the acquisition segment: segment 0 from the first
/// snapshot, incremented at each later snapshot, so quotes after a
/// resync never share a segment with quotes before it.
/// Snapshot-join policy for journal reconstruction and replay.
/// Strict is the default everywhere: the first depth update after a
/// snapshot must straddle it, so missing bridging updates reject.
/// LegacyDegraded is an explicit opt-in for journals recorded
/// before bridging updates were journaled; it takes a gapped first
/// update after a snapshot as the new baseline and can therefore
/// carry stale levels the missing updates would have deleted. It
/// never relaxes mid-stream gaps or any other invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JoinMode {
    #[default]
    Strict,
    LegacyDegraded,
}

pub fn reconstruct_session(
    records: &[JournalRecord],
) -> Result<(Vec<Trade>, Vec<Quote>), StorageError> {
    reconstruct_session_with_mode(records, JoinMode::Strict)
}

pub fn reconstruct_session_with_mode(
    records: &[JournalRecord],
    join_mode: JoinMode,
) -> Result<(Vec<Trade>, Vec<Quote>), StorageError> {
    use crate::orderbook::{OrderBook, SyncResult};
    let mut book = OrderBook::new();
    let mut synced = false;
    let mut segment: u32 = 0;
    let mut snapshots_seen: u64 = 0;
    let mut just_snapshot = false;
    let mut prev_depth_time_ms: Option<i64> = None;
    let mut prev_trade_time_ms: Option<i64> = None;
    let mut trades = Vec::new();
    let mut quotes = Vec::new();
    for (i, record) in records.iter().enumerate() {
        match record {
            JournalRecord::SessionStart { .. } => {
                book = OrderBook::new();
                synced = false;
                prev_depth_time_ms = None;
                prev_trade_time_ms = None;
            }
            JournalRecord::Snapshot {
                last_update_id,
                bids,
                asks,
            } => {
                if snapshots_seen > 0 {
                    segment = segment.saturating_add(1);
                }
                snapshots_seen += 1;
                let mut cand = OrderBook::new();
                cand.from_snapshot(bids, asks, *last_update_id);
                if cand.is_crossed() {
                    return Err(StorageError::InvalidValue {
                        column: "snapshot".to_string(),
                        row: i,
                        reason: "snapshot book is crossed".to_string(),
                    });
                }
                book = cand;
                synced = true;
                just_snapshot = true;
            }
            JournalRecord::Depth {
                time_ms,
                u_first,
                u_last,
                bids,
                asks,
            } => {
                if !synced {
                    return Err(StorageError::InvalidValue {
                        column: "kind".to_string(),
                        row: i,
                        reason: "depth update before the first snapshot".to_string(),
                    });
                }
                if let Some(prev) = prev_depth_time_ms {
                    if *time_ms < prev {
                        return Err(StorageError::InvalidValue {
                            column: "time_ms".to_string(),
                            row: i,
                            reason: format!(
                                "depth time_ms {time_ms} goes backwards from previous depth time_ms {prev}"
                            ),
                        });
                    }
                }
                prev_depth_time_ms = Some(prev_depth_time_ms.map_or(*time_ms, |p| p.max(*time_ms)));
                // Apply to a candidate first: a diff that would cross
                // the book must not commit. There is no baseline
                // retry after a snapshot; a gap at the join rejects.
                let mut cand = book.clone();
                let outcome = if join_mode == JoinMode::LegacyDegraded && just_snapshot {
                    cand.apply_diff_baseline(*u_first, *u_last, bids, asks)
                } else {
                    cand.apply_diff(*u_first, *u_last, bids, asks)
                };
                just_snapshot = false;
                match outcome {
                    SyncResult::Applied => {
                        if cand.is_crossed() {
                            return Err(StorageError::InvalidValue {
                                column: "depth".to_string(),
                                row: i,
                                reason: "depth update crosses the book".to_string(),
                            });
                        }
                        book = cand;
                        if let Some((bp, bq, ap, aq)) = book.touch() {
                            quotes.push(Quote {
                                time_ms: *time_ms,
                                bid_px: bp,
                                bid_sz: bq,
                                ask_px: ap,
                                ask_sz: aq,
                                segment,
                            });
                        }
                    }
                    SyncResult::Stale => {
                        return Err(StorageError::InvalidValue {
                            column: "u_last".to_string(),
                            row: i,
                            reason: "depth update is older than the book".to_string(),
                        });
                    }
                    SyncResult::Gap => {
                        return Err(StorageError::InvalidValue {
                            column: "u_first".to_string(),
                            row: i,
                            reason: format!(
                                "depth update skips past the book: U={u_first} follows last_update_id {} ({} update ids missing)",
                                book.last_id,
                                u_first - book.last_id - 1
                            ),
                        });
                    }
                }
            }
            JournalRecord::Trade {
                time_ms,
                price,
                qty,
                is_buyer_maker,
            } => {
                if let Some(prev) = prev_trade_time_ms {
                    if *time_ms < prev {
                        return Err(StorageError::InvalidValue {
                            column: "time_ms".to_string(),
                            row: i,
                            reason: format!(
                                "trade time_ms {time_ms} goes backwards from previous trade time_ms {prev}"
                            ),
                        });
                    }
                }
                prev_trade_time_ms = Some(prev_trade_time_ms.map_or(*time_ms, |p| p.max(*time_ms)));
                trades.push(Trade {
                    time_ms: *time_ms,
                    price: *price,
                    qty: *qty,
                    is_buyer_maker: *is_buyer_maker,
                });
            }
            JournalRecord::Overflow { dropped } => {
                return Err(StorageError::InvalidValue {
                    column: "kind".to_string(),
                    row: i,
                    reason: format!(
                        "journal overflow, {dropped} records were dropped; the source is incomplete"
                    ),
                });
            }
            JournalRecord::SessionEnd { .. } => {}
        }
    }
    Ok((trades, quotes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    fn write_batch(dir: &str, file: &str, schema: Schema, cols: Vec<ArrayRef>) {
        let schema = Arc::new(schema);
        let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
        let path = std::path::Path::new(dir).join(file);
        let f = File::create(&path).unwrap();
        let mut w = ArrowWriter::try_new(f, schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    fn tmpdir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("toxicflow_h3_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn trades_schema_opt() -> Schema {
        Schema::new(vec![
            Field::new("time", DataType::Int64, true),
            Field::new("price", DataType::Float64, true),
            Field::new("qty", DataType::Float64, true),
            Field::new("is_buyer_maker", DataType::Boolean, true),
        ])
    }

    fn quotes_schema_opt() -> Schema {
        Schema::new(vec![
            Field::new("time", DataType::Int64, true),
            Field::new("bid_px", DataType::Float64, true),
            Field::new("bid_sz", DataType::Float64, true),
            Field::new("ask_px", DataType::Float64, true),
            Field::new("ask_sz", DataType::Float64, true),
        ])
    }

    fn valid_trades_file(dir: &std::path::Path) -> String {
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            trades_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 2000, 2000, 3000])),
                Arc::new(Float64Array::from(vec![100.0f64, 100.5, 101.0, 99.5])),
                Arc::new(Float64Array::from(vec![0.5f64, 1.0, 0.25, 2.0])),
                Arc::new(BooleanArray::from(vec![true, false, true, false])),
            ],
        );
        dir.join("trades.parquet").to_str().unwrap().to_string()
    }

    fn valid_quotes_file(dir: &std::path::Path) -> String {
        write_batch(
            dir.to_str().unwrap(),
            "quotes.parquet",
            quotes_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 2000, 3000])),
                Arc::new(Float64Array::from(vec![99.9f64, 100.4, 99.4])),
                Arc::new(Float64Array::from(vec![5.0f64, 4.0, 6.0])),
                Arc::new(Float64Array::from(vec![100.1f64, 100.6, 99.6])),
                Arc::new(Float64Array::from(vec![5.0f64, 3.0, 6.0])),
            ],
        );
        dir.join("quotes.parquet").to_str().unwrap().to_string()
    }

    #[test]
    fn stage3_toxicflow_3_valid_fixture_unchanged() {
        let dir = tmpdir("valid");
        let trades = read_trades(&valid_trades_file(&dir)).unwrap();
        let quotes = read_quotes(&valid_quotes_file(&dir)).unwrap();
        assert_eq!(trades.len(), 4);
        assert_eq!(trades[0].time_ms, 1000);
        assert_eq!(trades[0].price, 100.0);
        assert_eq!(trades[0].qty, 0.5);
        assert!(trades[0].is_buyer_maker);
        assert_eq!(trades[2].time_ms, 2000);
        assert_eq!(quotes.len(), 3);
        assert_eq!(quotes[1].bid_px, 100.4);
        assert_eq!(quotes[1].ask_px, 100.6);
        assert_eq!(quotes[1].bid_sz, 4.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_null_price_rejected() {
        let dir = tmpdir("null");
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            trades_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 2000])),
                Arc::new(Float64Array::from(vec![Some(100.0f64), None])),
                Arc::new(Float64Array::from(vec![0.5f64, 1.0])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        );
        let err = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap_err();
        assert!(matches!(err, StorageError::NullValue { .. }), "got {err}");
        assert!(err.to_string().contains("price"), "got {err}");
        assert!(err.to_string().contains('1'), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_nan_price_rejected() {
        let dir = tmpdir("nan");
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            trades_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 2000])),
                Arc::new(Float64Array::from(vec![100.0f64, f64::NAN])),
                Arc::new(Float64Array::from(vec![0.5f64, 1.0])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        );
        let err = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap_err();
        assert!(matches!(err, StorageError::NonFinite { .. }), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_negative_qty_rejected() {
        let dir = tmpdir("negqty");
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            trades_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64, 2000])),
                Arc::new(Float64Array::from(vec![100.0f64, 100.5])),
                Arc::new(Float64Array::from(vec![0.5f64, -1.0])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        );
        let err = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap_err();
        assert!(
            matches!(err, StorageError::InvalidValue { .. }),
            "got {err}"
        );
        assert!(err.to_string().contains("qty"), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_nonmonotonic_timestamps_rejected() {
        let dir = tmpdir("nonmono");
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            trades_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![3000i64, 2000])),
                Arc::new(Float64Array::from(vec![100.0f64, 100.5])),
                Arc::new(Float64Array::from(vec![0.5f64, 1.0])),
                Arc::new(BooleanArray::from(vec![true, false])),
            ],
        );
        let err = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap_err();
        assert!(
            matches!(err, StorageError::NonMonotonicTimestamp { .. }),
            "got {err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_missing_column_typed_error() {
        let dir = tmpdir("schema");
        let schema = Schema::new(vec![
            Field::new("time", DataType::Int64, true),
            Field::new("qty", DataType::Float64, true),
        ]);
        write_batch(
            dir.to_str().unwrap(),
            "trades.parquet",
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1000i64])),
                Arc::new(Float64Array::from(vec![0.5f64])),
            ],
        );
        let err = read_trades(dir.join("trades.parquet").to_str().unwrap()).unwrap_err();
        assert!(matches!(err, StorageError::MissingColumn(_)), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_crossed_book_rejected() {
        let dir = tmpdir("crossed");
        write_batch(
            dir.to_str().unwrap(),
            "quotes.parquet",
            quotes_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64])),
                Arc::new(Float64Array::from(vec![100.1f64])),
                Arc::new(Float64Array::from(vec![5.0f64])),
                Arc::new(Float64Array::from(vec![100.1f64])),
                Arc::new(Float64Array::from(vec![5.0f64])),
            ],
        );
        let err = read_quotes(dir.join("quotes.parquet").to_str().unwrap()).unwrap_err();
        assert!(
            matches!(err, StorageError::InvalidValue { .. }),
            "got {err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_zero_quote_size_rejected() {
        let dir = tmpdir("zerosize");
        write_batch(
            dir.to_str().unwrap(),
            "quotes.parquet",
            quotes_schema_opt(),
            vec![
                Arc::new(Int64Array::from(vec![1000i64])),
                Arc::new(Float64Array::from(vec![99.9f64])),
                Arc::new(Float64Array::from(vec![0.0f64])),
                Arc::new(Float64Array::from(vec![100.1f64])),
                Arc::new(Float64Array::from(vec![5.0f64])),
            ],
        );
        let err = read_quotes(dir.join("quotes.parquet").to_str().unwrap()).unwrap_err();
        assert!(
            matches!(err, StorageError::InvalidValue { .. }),
            "got {err}"
        );
        assert!(err.to_string().contains("bid_sz"), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_inconsistent_length_rejected() {
        // RecordBatch construction enforces equal lengths, so the guard
        // is exercised directly with an unchecked batch: a price column
        // one element short of the batch row count must fail, not panic.
        let schema = Arc::new(trades_schema_opt());
        let batch = unsafe {
            RecordBatch::new_unchecked(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![1000i64, 2000])),
                    Arc::new(Float64Array::from(vec![100.0f64])),
                    Arc::new(Float64Array::from(vec![0.5f64, 1.0])),
                    Arc::new(BooleanArray::from(vec![true, false])),
                ],
                2,
            )
        };
        let err = col_f64(&batch, "price", 0).unwrap_err();
        assert!(
            matches!(err, StorageError::InconsistentLength { .. }),
            "got {err}"
        );
    }

    // ---- TF3 journal fixtures ----
    // The acceptance clauses, as independent known-answer fixtures:
    // replay determinism, termination preserving completed batches,
    // and bounded memory with an explicit overflow record under a
    // slow sink.

    fn journal_records() -> Vec<JournalRecord> {
        vec![
            JournalRecord::SessionStart {
                symbol: "BTCUSDT".to_string(),
            },
            JournalRecord::Snapshot {
                last_update_id: 100,
                bids: vec![(100.0, 5.0), (99.9, 3.0)],
                asks: vec![(100.1, 4.0)],
            },
            JournalRecord::Depth {
                time_ms: 1_700_000_000_000,
                u_first: 101,
                u_last: 102,
                bids: vec![(100.0, 6.0)],
                asks: vec![],
            },
            JournalRecord::Trade {
                time_ms: 1_700_000_000_100,
                price: 100.05,
                qty: 0.25,
                is_buyer_maker: true,
            },
            JournalRecord::Depth {
                time_ms: 1_700_000_000_200,
                u_first: 103,
                u_last: 103,
                bids: vec![],
                asks: vec![(100.2, 9.0)],
            },
            JournalRecord::Trade {
                time_ms: 1_700_000_000_300,
                price: 100.1,
                qty: 1.5,
                is_buyer_maker: false,
            },
            JournalRecord::SessionEnd { records: 5 },
        ]
    }

    /// Drain every completed batch plus the final partial batch into
    /// the sink, in order.
    fn drain_journal(core: JournalCore, sink: &mut dyn JournalSink) {
        let mut core = core;
        while let Some(batch) = core.take_batch() {
            sink.write_batch(&batch).unwrap();
        }
        if let Some(batch) = core.finish() {
            sink.write_batch(&batch).unwrap();
        }
    }

    #[test]
    fn stage3_toxicflow_3_journal_replay_digest_deterministic() {
        let dir = tmpdir("journal_digest");
        let jdir = dir.join("journal");
        let records = journal_records();
        let mut core = JournalCore::new("sess-digest", 3, 4);
        for r in &records {
            assert_eq!(core.append(r.clone()), JournalAppend::Stored);
        }
        let mut sink = JournalFileSink::create(&jdir).unwrap();
        drain_journal(core, &mut sink);

        let first = replay_journal(&jdir).unwrap();
        let second = replay_journal(&jdir).unwrap();
        assert_eq!(first.records, records, "journal must round-trip exactly");
        assert_eq!(first.digest, second.digest, "replay digest must be stable");
        assert_eq!(first.digest, journal_digest(&records));
        assert_eq!(first.session_id, "sess-digest");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_journal_termination_preserves_completed_batches() {
        let dir = tmpdir("journal_crash");
        let jdir = dir.join("journal");
        let records = journal_records();
        let mut core = JournalCore::new("sess-crash", 3, 4);
        // 6 records = exactly 2 completed batches of 3.
        for r in &records[..6] {
            core.append(r.clone());
        }
        let mut sink = JournalFileSink::create(&jdir).unwrap();
        let mut written = 0;
        while let Some(batch) = core.take_batch() {
            sink.write_batch(&batch).unwrap();
            written += 1;
        }
        assert_eq!(written, 2);
        // More records arrive and sit in the filling batch; then the
        // process is killed: no finish(), and the segment being
        // written is left behind as a partial .tmp file.
        core.append(records[6].clone());
        std::fs::write(jdir.join("seg-000002.parquet.tmp"), b"PAR1partial").unwrap();
        drop(core);
        drop(sink);

        let replay = replay_journal(&jdir).unwrap();
        assert_eq!(
            replay.records,
            records[..6].to_vec(),
            "exactly the completed batches survive a kill"
        );
        assert_eq!(replay.digest, journal_digest(&records[..6]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_journal_slow_sink_bounded_with_overflow_record() {
        let dir = tmpdir("journal_slow");
        let jdir = dir.join("journal");
        // batch of 4, at most 2 pending batches: buffer bound is 12.
        let mut core = JournalCore::new("sess-slow", 4, 2);
        assert_eq!(core.max_buffered_records(), 12);
        let trade = JournalRecord::Trade {
            time_ms: 1_700_000_000_000,
            price: 100.0,
            qty: 0.5,
            is_buyer_maker: false,
        };
        // The sink never drains during the feed: memory must stay
        // bounded and the excess must be counted, not held.
        for _ in 0..100 {
            core.append(trade.clone());
            assert!(
                core.buffered_records() <= 12,
                "buffer grew to {}",
                core.buffered_records()
            );
        }
        assert_eq!(core.buffered_records(), 12);
        assert_eq!(core.dropped_pending(), 88);

        let mut sink = JournalFileSink::create(&jdir).unwrap();
        drain_journal(core, &mut sink);
        let replay = replay_journal(&jdir).unwrap();
        assert_eq!(replay.records.len(), 13, "12 stored + 1 overflow record");
        assert!(
            matches!(replay.records[12], JournalRecord::Overflow { dropped: 88 }),
            "last record must be the explicit overflow record, got {:?}",
            replay.records[12]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stage3_toxicflow_3_journal_checksum_mismatch_rejected() {
        let dir = tmpdir("journal_tamper");
        let jdir = dir.join("journal");
        let mut core = JournalCore::new("sess-tamper", 8, 2);
        core.append(JournalRecord::Trade {
            time_ms: 1_700_000_000_000,
            price: 100.0,
            qty: 0.5,
            is_buyer_maker: false,
        });
        let mut sink = JournalFileSink::create(&jdir).unwrap();
        drain_journal(core, &mut sink);

        // Tamper with the stored payload (price 100.0 -> 900.0) while
        // leaving the stored checksum untouched: replay must refuse.
        let seg = jdir.join("seg-000000.parquet");
        let file = File::open(&seg).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.into_iter().next().unwrap().unwrap();
        let payloads = batch
            .column_by_name("payload")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::StringArray>()
            .unwrap();
        let tampered: Vec<String> = (0..payloads.len())
            .map(|i| payloads.value(i).replace("100.0", "900.0"))
            .collect();
        let mut cols: Vec<ArrayRef> = Vec::new();
        for (i, name) in [
            "seq",
            "session_id",
            "kind",
            "time_ms",
            "checksum",
            "payload",
        ]
        .iter()
        .enumerate()
        {
            if *name == "payload" {
                cols.push(Arc::new(arrow::array::StringArray::from(
                    tampered.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                )));
            } else {
                cols.push(batch.column(i).clone());
            }
        }
        let schema = Arc::new(journal_schema());
        let new_batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
        let f = File::create(&seg).unwrap();
        let mut w = ArrowWriter::try_new(f, schema, None).unwrap();
        w.write(&new_batch).unwrap();
        w.close().unwrap();

        let err = replay_journal(&jdir).unwrap_err();
        assert!(
            matches!(err, StorageError::InvalidValue { .. }),
            "tampered payload must be rejected, got {err}"
        );
        assert!(err.to_string().contains("checksum"), "got {err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    // ---- Audit regression fixtures: strict join, shared
    // invariants, segment persistence, occupied output ----

    fn audit_journal(body: Vec<JournalRecord>) -> Vec<JournalRecord> {
        let mut records = vec![JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        }];
        records.extend(body);
        let claimed = records.len() as u64;
        records.push(JournalRecord::SessionEnd { records: claimed });
        records
    }

    fn audit_snap(last_update_id: i64, bid: f64, ask: f64) -> JournalRecord {
        JournalRecord::Snapshot {
            last_update_id,
            bids: vec![(bid, 5.0)],
            asks: vec![(ask, 4.0)],
        }
    }

    fn audit_depth(
        time_ms: i64,
        u_first: i64,
        u_last: i64,
        bids: Vec<(f64, f64)>,
    ) -> JournalRecord {
        JournalRecord::Depth {
            time_ms,
            u_first,
            u_last,
            bids,
            asks: vec![],
        }
    }

    #[test]
    fn audit_p1_2_strict_snapshot_join_rejected_by_validator_and_reconstruction() {
        // Snapshot at 100, first depth at 105: update ids 101-104 are
        // missing at the join. No silent baseline retry anywhere.
        let records = audit_journal(vec![
            audit_snap(100, 100.0, 100.1),
            audit_depth(1_000, 105, 105, vec![(100.0, 6.0)]),
        ]);
        let violations = validate_journal_records(&records);
        assert!(
            violations
                .iter()
                .any(|v| v.contains("does not straddle") && v.contains("4 update ids missing")),
            "violations: {violations:?}"
        );
        assert!(
            reconstruct_session(&records).is_err(),
            "strict join must reject reconstruction"
        );
        // A valid straddling join still works: U=100, u=101 covers
        // last_update_id + 1 = 101.
        let ok = audit_journal(vec![
            audit_snap(100, 100.0, 100.1),
            audit_depth(1_000, 100, 101, vec![(100.0, 6.0)]),
        ]);
        assert!(validate_journal_records(&ok).is_empty());
        let (_, quotes) = reconstruct_session(&ok).unwrap();
        assert_eq!(quotes.len(), 1);
        assert_eq!(quotes[0].segment, 0);
    }

    #[test]
    fn audit_p1_5_shared_invariants_rejected_by_validator_and_reconstruction() {
        let trade = |time_ms: i64| JournalRecord::Trade {
            time_ms,
            price: 100.05,
            qty: 0.5,
            is_buyer_maker: false,
        };
        let cases: Vec<(&str, Vec<JournalRecord>)> = vec![
            (
                "crossed snapshot",
                vec![
                    audit_snap(100, 102.0, 101.0),
                    audit_depth(1_000, 101, 101, vec![(102.0, 6.0)]),
                ],
            ),
            (
                "crossed diff",
                vec![
                    audit_snap(100, 100.0, 102.0),
                    audit_depth(1_000, 101, 101, vec![(103.0, 6.0)]),
                ],
            ),
            (
                "equal terminal update id",
                vec![
                    audit_snap(100, 100.0, 100.1),
                    audit_depth(1_000, 101, 102, vec![(100.0, 6.0)]),
                    audit_depth(1_100, 102, 102, vec![(100.0, 7.0)]),
                ],
            ),
            (
                "backwards depth timestamp",
                vec![
                    audit_snap(100, 100.0, 100.1),
                    audit_depth(2_000, 101, 101, vec![(100.0, 6.0)]),
                    audit_depth(1_000, 102, 102, vec![(100.0, 7.0)]),
                ],
            ),
            (
                "backwards trade timestamp",
                vec![
                    audit_snap(100, 100.0, 100.1),
                    audit_depth(1_000, 101, 101, vec![(100.0, 6.0)]),
                    trade(2_000),
                    trade(1_500),
                ],
            ),
        ];
        for (name, body) in cases {
            let records = audit_journal(body);
            let violations = validate_journal_records(&records);
            assert!(!violations.is_empty(), "{name} must be a violation");
            assert!(
                reconstruct_session(&records).is_err(),
                "{name} must reject reconstruction"
            );
        }
        // A valid overlapping range is accepted by both: 102-103
        // overlaps 101-102 and ends past it.
        let ok = audit_journal(vec![
            audit_snap(100, 100.0, 100.1),
            audit_depth(1_000, 101, 102, vec![(100.0, 6.0)]),
            audit_depth(1_100, 102, 103, vec![(100.0, 7.0)]),
        ]);
        assert!(
            validate_journal_records(&ok).is_empty(),
            "violations: {:?}",
            validate_journal_records(&ok)
        );
        let (_, quotes) = reconstruct_session(&ok).unwrap();
        assert_eq!(quotes.len(), 2);
    }

    #[test]
    fn audit_segment_increments_at_each_snapshot_after_first() {
        let records = audit_journal(vec![
            audit_snap(100, 100.0, 100.1),
            audit_depth(1_000, 101, 101, vec![(100.0, 6.0)]),
            audit_snap(200, 101.0, 101.1),
            audit_depth(2_000, 201, 201, vec![(101.0, 6.0)]),
            audit_snap(300, 102.0, 102.1),
            audit_depth(3_000, 301, 301, vec![(102.0, 6.0)]),
        ]);
        assert!(validate_journal_records(&records).is_empty());
        let (_, quotes) = reconstruct_session(&records).unwrap();
        let segments: Vec<u32> = quotes.iter().map(|q| q.segment).collect();
        assert_eq!(segments, vec![0, 1, 2]);
    }

    #[test]
    fn audit_segment_parquet_roundtrip_and_legacy_default() {
        let dir = tmpdir("segment_parquet");
        let quotes = vec![
            Quote {
                time_ms: 1_000,
                bid_px: 99.9,
                bid_sz: 5.0,
                ask_px: 100.1,
                ask_sz: 5.0,
                segment: 0,
            },
            Quote {
                time_ms: 2_000,
                bid_px: 100.4,
                bid_sz: 4.0,
                ask_px: 100.6,
                ask_sz: 3.0,
                segment: 7,
            },
        ];
        let path = dir.join("quotes.parquet");
        write_quotes(path.to_str().unwrap(), &quotes).unwrap();
        assert_eq!(read_quotes(path.to_str().unwrap()).unwrap(), quotes);
        // A legacy file with no segment column reads as segment 0.
        let legacy = read_quotes(&valid_quotes_file(&dir)).unwrap();
        assert!(legacy.iter().all(|q| q.segment == 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn audit_p1_4_journal_sink_refuses_occupied_dir_and_leaves_it_untouched() {
        let dir = tmpdir("occupied_sink");
        let jdir = dir.join("journal");
        let mut sink = JournalFileSink::create(&jdir).unwrap();
        let mut core = JournalCore::new("sess-first", 8, 2);
        core.append(JournalRecord::SessionStart {
            symbol: "BTCUSDT".to_string(),
        });
        if let Some(batch) = core.finish() {
            sink.write_batch(&batch).unwrap();
        }
        drop(sink);
        let seg = jdir.join("seg-000000.parquet");
        let before = std::fs::read(&seg).unwrap();
        // A second sink over the same journal directory fails before
        // modifying anything.
        let err = match JournalFileSink::create(&jdir) {
            Ok(_) => panic!("occupied journal directory must be refused"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("not empty"), "got {err}");
        assert_eq!(std::fs::read(&seg).unwrap(), before);
        let names: Vec<String> = std::fs::read_dir(&jdir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["seg-000000.parquet".to_string()]);
        // Fresh and existing-but-empty directories are fine.
        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(JournalFileSink::create(&empty).is_ok());
        assert!(JournalFileSink::create(&dir.join("fresh")).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
