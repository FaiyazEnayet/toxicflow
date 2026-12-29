use toxicflow::metrics::{ofi_event, ofi_events, Quote, Trade};
use toxicflow::streaming::{StreamingConfig, StreamingEngine};

#[test]
fn ofi_event_matches_ofi_events_within_1e_12() {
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
    assert!((ofi_event(&quotes[0], &quotes[1]) - batch[1]).abs() <= 1e-12);
    assert!((ofi_event(&quotes[1], &quotes[2]) - batch[2]).abs() <= 1e-12);
    // Segment boundary resets OFI in batch path.
    assert!((batch[3] - 0.0).abs() <= 1e-12);
}

#[test]
fn simulate_bucket_split_is_pure_and_exact() {
    let cfg = StreamingConfig::new(1_000, 1.0, 10, 10).unwrap();
    let engine = StreamingEngine::new(cfg).unwrap();
    let digest_before = engine.state_digest();

    let trade = Trade {
        time_ms: 1_500,
        price: 100.0,
        qty: 3.25,
        is_buyer_maker: false,
    };
    let (done, buy, sell, filled, end_ms) = engine.simulate_bucket_split(&trade).unwrap();
    assert_eq!(done.len(), 3);
    for b in &done {
        assert!((b.buy_vol - 1.0).abs() <= 1e-12);
        assert!((b.sell_vol - 0.0).abs() <= 1e-12);
        assert!((b.imbalance - 1.0).abs() <= 1e-12);
        assert_eq!(b.time_ms, 1_500);
    }
    assert!((buy - 0.25).abs() <= 1e-12);
    assert!((sell - 0.0).abs() <= 1e-12);
    assert!((filled - 0.25).abs() <= 1e-12);
    assert_eq!(end_ms, 1_500);
    assert_eq!(engine.state_digest(), digest_before);
}
