use toxicflow::metrics::{ofi_events, Quote, Trade};
use toxicflow::streaming::{verify_parity, StreamEvent, StreamingConfig, StreamingEngine};

#[test]
fn ofi_events_match_cks_formula_within_1e_12() {
    let quotes = vec![
        Quote {
            time_ms: 0,
            bid_px: 100.0,
            bid_sz: 2.0,
            ask_px: 100.1,
            ask_sz: 3.0,
            segment: 0,
        },
        Quote {
            time_ms: 100,
            bid_px: 100.0,
            bid_sz: 3.5,
            ask_px: 100.1,
            ask_sz: 2.0,
            segment: 0,
        },
        Quote {
            time_ms: 200,
            bid_px: 100.2,
            bid_sz: 1.5,
            ask_px: 100.3,
            ask_sz: 4.0,
            segment: 0,
        },
        Quote {
            time_ms: 300,
            bid_px: 105.0,
            bid_sz: 1.0,
            ask_px: 105.1,
            ask_sz: 1.0,
            segment: 1,
        },
    ];
    let batch = ofi_events(&quotes);
    assert!((batch[0] - 0.0).abs() <= 1e-12);
    assert!((batch[1] - 2.5).abs() <= 1e-12);
    // Segment boundary resets OFI in batch path.
    assert!((batch[3] - 0.0).abs() <= 1e-12);
}

#[test]
fn bucket_split_and_parity_are_exact() {
    let cfg = StreamingConfig::new(1_000, 1.0, 10, 10).unwrap();
    let mut engine = StreamingEngine::new(cfg).unwrap();
    let trade = Trade {
        time_ms: 1_500,
        price: 100.0,
        qty: 3.25,
        is_buyer_maker: false,
    };
    let out = engine.push(StreamEvent::Trade(trade)).unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(engine.buckets_completed(), 3);
    assert!((engine.partial_bucket_fill() - 0.25).abs() <= 1e-12);

    let quotes = vec![
        Quote {
            time_ms: 1_000,
            bid_px: 100.0,
            bid_sz: 2.0,
            ask_px: 100.1,
            ask_sz: 3.0,
            segment: 0,
        },
        Quote {
            time_ms: 2_000,
            bid_px: 100.05,
            bid_sz: 2.0,
            ask_px: 100.15,
            ask_sz: 3.0,
            segment: 0,
        },
    ];
    let report = verify_parity(&[trade], &quotes, cfg).unwrap();
    assert!(report.ok(), "mismatch: {:?}", report.first_mismatch);
    assert!(report.max_ofi_diff <= 1e-12);
    assert!(report.max_bucket_diff <= 1e-12);
    assert!(report.max_vpin_diff <= 1e-12);
}
