//! Canonical L2 Parquet/Arrow replay adapter parity and schema validation tests.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arrow::array::{Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use toxicflow::canonical_l2::{
    canonical_arrow_schema, compare_replayed_bars, from_depth_stream, parse_binance_jsonl,
    read_arrow_ipc, read_parquet, record_batch_to_records, records_to_record_batch, replay_metrics,
    to_binance_jsonl, to_depth_stream, validate_arrow_schema, write_arrow_ipc, write_parquet,
    CanonicalL2Error, CanonicalL2Stream,
};
use toxicflow::fault_injection::{
    build_clean_stream, digest_touch_quotes, inject_fault, replay_delivered_stream, FaultKind,
    FaultSpec, BASE_SEED, N_EVENTS,
};
use toxicflow::streaming::StreamingConfig;

fn temp_file(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "toxicflow_l2_{}_{}_{}",
        std::process::id(),
        nanos,
        name
    ))
}

/// Build a deterministic multi-bar Binance JSONL stream with an opening
/// snapshot, 30 depth updates, and 30 trades so OFI, VPIN, and Kyle lambda
/// are all populated and non-trivial.
fn build_binance_jsonl_fixture() -> String {
    let mut lines = Vec::new();
    let t0 = 1_700_000_000_000i64;
    lines.push(format!(
        r#"{{"lastUpdateId":100,"E":{t0},"recv_ms":{t0},"segment":0,"bids":[["100.00","5.0"],["99.90","3.0"]],"asks":[["100.10","4.0"],["100.20","2.0"]]}}"#
    ));
    for i in 1..=30i64 {
        let u = 100 + i;
        let t = t0 + i * 1_000;
        let bid_px = format!("{:.2}", 100.00 + ((i % 5) as f64) * 0.02);
        let ask_px = format!("{:.2}", 100.12 + ((i % 5) as f64) * 0.02);
        let bid_qty = format!("{:.1}", 4.0 + (i % 4) as f64);
        let ask_qty = format!("{:.1}", 3.5 + ((i + 1) % 3) as f64);
        lines.push(format!(
            r#"{{"e":"depthUpdate","E":{t},"recv_ms":{t},"U":{u},"u":{u},"segment":0,"b":[["{bid_px}","{bid_qty}"]],"a":[["{ask_px}","{ask_qty}"]]}}"#
        ));
        let trade_t = t + 250;
        let trade_px = format!("{:.2}", 100.06 + ((i % 5) as f64) * 0.02);
        let trade_qty = format!("{:.1}", 1.5 + (i % 3) as f64);
        let maker = i % 2 == 0;
        lines.push(format!(
            r#"{{"e":"trade","E":{trade_t},"T":{trade_t},"recv_ms":{trade_t},"t":{i},"p":"{trade_px}","q":"{trade_qty}","m":{maker},"segment":0}}"#
        ));
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

#[test]
fn canonical_l2_roundtrip_jsonl_parquet_arrow_parity() {
    let jsonl = build_binance_jsonl_fixture();
    let from_jsonl = parse_binance_jsonl(&jsonl, "binance", "BTCUSDT").unwrap();
    assert!(!from_jsonl.is_empty());

    let pq_path = temp_file("fixture.parquet");
    let ipc_path = temp_file("fixture.arrow");
    write_parquet(&pq_path, &from_jsonl).unwrap();
    write_arrow_ipc(&ipc_path, &from_jsonl).unwrap();

    let from_pq = read_parquet(&pq_path).unwrap();
    let from_ipc = read_arrow_ipc(&ipc_path).unwrap();

    let _ = std::fs::remove_file(&pq_path);
    let _ = std::fs::remove_file(&ipc_path);

    // Exact canonical stream digest equality across all three encodings.
    assert_eq!(from_jsonl.digest(), from_pq.digest());
    assert_eq!(from_jsonl.digest(), from_ipc.digest());

    // JSONL round-trip through serializer preserves exact canonical digest.
    let reencoded = to_binance_jsonl(&from_pq).unwrap();
    let reparsed = parse_binance_jsonl(&reencoded, "binance", "BTCUSDT").unwrap();
    assert_eq!(from_jsonl.digest(), reparsed.digest());

    // Replay OFI, VPIN, and Kyle lambda through StreamingEngine from all 3 formats.
    let cfg = StreamingConfig::new(1_000, 4.0, 4, 12).unwrap();
    let bars_jsonl = replay_metrics(&from_jsonl, cfg).unwrap();
    let bars_pq = replay_metrics(&from_pq, cfg).unwrap();
    let bars_ipc = replay_metrics(&from_ipc, cfg).unwrap();

    assert!(bars_jsonl.iter().any(|b| b.vpin.is_some()));
    assert!(bars_jsonl.iter().any(|b| b.lambda.is_some()));

    let pq_report = compare_replayed_bars(&bars_jsonl, &bars_pq).unwrap();
    let ipc_report = compare_replayed_bars(&bars_jsonl, &bars_ipc).unwrap();
    assert!(
        pq_report.within(1e-12),
        "Parquet parity diff: {pq_report:?}"
    );
    assert!(
        ipc_report.within(1e-12),
        "Arrow IPC parity diff: {ipc_report:?}"
    );
    assert_eq!(pq_report.max_ofi_diff, 0.0);
    assert_eq!(pq_report.max_vpin_diff, 0.0);
    assert_eq!(pq_report.max_lambda_diff, 0.0);
    assert_eq!(ipc_report.max_ofi_diff, 0.0);
    assert_eq!(ipc_report.max_vpin_diff, 0.0);
    assert_eq!(ipc_report.max_lambda_diff, 0.0);
}

#[test]
fn canonical_l2_fault_injection_gap_handling_parity() {
    let stream = build_clean_stream(N_EVENTS, BASE_SEED);
    for (idx, kind) in FaultKind::all().into_iter().enumerate() {
        let spec = FaultSpec {
            seed: BASE_SEED + idx as u64,
            kind,
            event_index: 5 + idx,
        };
        let delivered = inject_fault(&stream, spec);
        let baseline_obs = replay_delivered_stream(&stream, &delivered);

        let canonical = from_depth_stream(&stream.snapshot, &delivered, "binance", "BTCUSDT");
        let jsonl = to_binance_jsonl(&canonical).unwrap();
        let reparsed_jsonl = parse_binance_jsonl(&jsonl, "binance", "BTCUSDT").unwrap();

        let pq_path = temp_file(&format!("fault_{}.parquet", kind.name()));
        let ipc_path = temp_file(&format!("fault_{}.arrow", kind.name()));
        write_parquet(&pq_path, &canonical).unwrap();
        write_arrow_ipc(&ipc_path, &canonical).unwrap();

        let from_pq = read_parquet(&pq_path).unwrap();
        let from_ipc = read_arrow_ipc(&ipc_path).unwrap();
        let _ = std::fs::remove_file(&pq_path);
        let _ = std::fs::remove_file(&ipc_path);

        for (label, loaded) in [
            ("jsonl", reparsed_jsonl),
            ("parquet", from_pq),
            ("arrow_ipc", from_ipc),
        ] {
            let reconstructed = to_depth_stream(&loaded).unwrap();
            let obs = replay_delivered_stream(&stream, &reconstructed.events);
            assert_eq!(
                obs.len(),
                baseline_obs.len(),
                "{label} observation count mismatch for {kind:?}"
            );
            for (a, b) in baseline_obs.iter().zip(obs.iter()) {
                assert_eq!(
                    a.integrity, b.integrity,
                    "{label} integrity mismatch for {kind:?}"
                );
                assert_eq!(a.touch, b.touch, "{label} touch mismatch for {kind:?}");
                match (a.signal, b.signal) {
                    (Some(sa), Some(sb)) => assert!(
                        (sa - sb).abs() <= 1e-12,
                        "{label} signal diff {} for {kind:?}",
                        (sa - sb).abs()
                    ),
                    (None, None) => {}
                    _ => panic!("{label} signal presence mismatch for {kind:?}"),
                }
            }
            let base_digest = digest_touch_quotes(
                &baseline_obs
                    .iter()
                    .filter(|o| o.integrity.is_valid())
                    .filter_map(|o| o.touch.map(|t| (o.event_ms, t)))
                    .collect::<Vec<_>>(),
            );
            let got_digest = digest_touch_quotes(
                &obs.iter()
                    .filter(|o| o.integrity.is_valid())
                    .filter_map(|o| o.touch.map(|t| (o.event_ms, t)))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(
                base_digest, got_digest,
                "{label} digest mismatch for {kind:?}"
            );
        }
    }
}

#[test]
fn canonical_l2_rejects_invalid_schemas_and_rows() {
    let expected = canonical_arrow_schema();
    assert!(validate_arrow_schema(&expected).is_ok());

    // Missing column
    let mut missing_fields = expected.fields().iter().cloned().collect::<Vec<_>>();
    missing_fields.pop();
    let missing_schema = Schema::new(missing_fields);
    assert!(matches!(
        validate_arrow_schema(&missing_schema),
        Err(CanonicalL2Error::SchemaMismatch(_))
    ));

    // Wrong column data type
    let mut wrong_type_fields = expected.fields().iter().cloned().collect::<Vec<_>>();
    wrong_type_fields[3] = Arc::new(Field::new("event_ms", DataType::Float64, false));
    assert!(matches!(
        validate_arrow_schema(&Schema::new(wrong_type_fields)),
        Err(CanonicalL2Error::SchemaMismatch(_))
    ));

    // Wrong nullability
    let mut wrong_null_fields = expected.fields().iter().cloned().collect::<Vec<_>>();
    wrong_null_fields[0] = Arc::new(Field::new("venue", DataType::Utf8, true));
    assert!(matches!(
        validate_arrow_schema(&Schema::new(wrong_null_fields)),
        Err(CanonicalL2Error::SchemaMismatch(_))
    ));

    // Incompatible schema version metadata
    let mut bad_meta = HashMap::new();
    bad_meta.insert(
        "toxicflow.canonical_l2.schema_version".to_string(),
        "99.0".to_string(),
    );
    let bad_ver_schema = Schema::new_with_metadata(
        expected.fields().iter().cloned().collect::<Vec<_>>(),
        bad_meta,
    );
    assert!(matches!(
        validate_arrow_schema(&bad_ver_schema),
        Err(CanonicalL2Error::SchemaMismatch(_))
    ));

    // Reject non-finite price in RecordBatch conversion
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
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
        ])),
        vec![
            Arc::new(StringArray::from(vec!["binance"])),
            Arc::new(StringArray::from(vec!["BTCUSDT"])),
            Arc::new(StringArray::from(vec!["trade"])),
            Arc::new(Int64Array::from(vec![1_700_000_000_000])),
            Arc::new(Int64Array::from(vec![1_700_000_000_000])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(Int64Array::from(vec![Some(10_000_000_000)])),
            Arc::new(Float64Array::from(vec![f64::NAN])),
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(arrow::array::BooleanArray::from(vec![Some(false)])),
            Arc::new(Int64Array::from(vec![0])),
        ],
    )
    .unwrap();
    assert!(matches!(
        record_batch_to_records(&batch),
        Err(CanonicalL2Error::InvalidField {
            column: "price",
            ..
        })
    ));

    // Reject empty stream missing snapshot when reconstructing depth stream
    let empty = CanonicalL2Stream::new("binance", "BTCUSDT", 100_000_000);
    assert!(records_to_record_batch(&empty.records).is_ok());
    assert!(matches!(
        to_depth_stream(&empty),
        Err(CanonicalL2Error::MissingSnapshot)
    ));
}
