//! Wire fields that used to default silently now fail closed: a
//! depth event without an integer event time `E` stamped its quote
//! at the epoch, and an aggTrade without a trade time `T` or a
//! buyer-maker flag `m` was recorded at time zero as
//! buyer-initiated, flipping its signed flow. The live dashboard
//! also parsed trades loosely, so a non-finite quantity could
//! reach the VPIN bucket splitter, which cannot drain it; it now
//! shares the recorder's strict parser.

use toxicflow::booksync::DepthEvent;
use toxicflow::recorder::parse_agg_trade;

fn depth_event() -> serde_json::Value {
    serde_json::json!({
        "e": "depthUpdate",
        "E": 1_700_000_000_123i64,
        "U": 101,
        "u": 102,
        "b": [["100.0", "6.0"]],
        "a": [["100.1", "4.0"]],
    })
}

#[test]
fn depth_event_requires_an_integer_event_time() {
    let ok = DepthEvent::from_json(&depth_event()).expect("valid event parses");
    assert_eq!(ok.event_ms, 1_700_000_000_123);

    for bad_e in [
        serde_json::Value::Null,
        serde_json::json!("1700000000123"),
        serde_json::json!(1_700_000_000_123.5),
        serde_json::json!(-1),
    ] {
        let mut bad = depth_event();
        bad["E"] = bad_e;
        assert!(
            DepthEvent::from_json(&bad).is_err(),
            "E = {} must be rejected, not defaulted to the epoch",
            bad["E"]
        );
    }

    let mut missing = depth_event();
    missing.as_object_mut().unwrap().remove("E");
    assert!(DepthEvent::from_json(&missing).is_err());
}

#[test]
fn agg_trade_requires_time_and_buyer_maker_flag() {
    let good = serde_json::json!({
        "T": 1_700_000_000_456i64, "p": "100.5", "q": "0.25", "m": true
    });
    let t = parse_agg_trade(&good).expect("valid trade parses");
    assert_eq!(t.time_ms, 1_700_000_000_456);
    assert!(t.is_buyer_maker);
    assert_eq!(t.signed_qty(), -0.25);

    // Missing or malformed T: never the epoch.
    for bad_t in [
        serde_json::Value::Null,
        serde_json::json!("1700000000456"),
        serde_json::json!(1_700_000_000_456.5),
        serde_json::json!(-1),
    ] {
        let mut bad = good.clone();
        bad["T"] = bad_t;
        assert!(
            parse_agg_trade(&bad).is_err(),
            "T = {} must be rejected, not defaulted to the epoch",
            bad["T"]
        );
    }
    let mut missing_t = good.clone();
    missing_t.as_object_mut().unwrap().remove("T");
    assert!(parse_agg_trade(&missing_t).is_err());

    // Missing or malformed m: never a guessed aggressor side.
    for bad_m in [
        serde_json::Value::Null,
        serde_json::json!("true"),
        serde_json::json!(1),
    ] {
        let mut bad = good.clone();
        bad["m"] = bad_m;
        assert!(
            parse_agg_trade(&bad).is_err(),
            "m = {} must be rejected, not defaulted to buyer-initiated",
            bad["m"]
        );
    }
    let mut missing_m = good.clone();
    missing_m.as_object_mut().unwrap().remove("m");
    assert!(parse_agg_trade(&missing_m).is_err());

    // The non-finite quantity the loose dashboard parse let through
    // to the bucket splitter is rejected by the shared parser.
    let mut inf_qty = good.clone();
    inf_qty["q"] = serde_json::json!("inf");
    assert!(parse_agg_trade(&inf_qty).is_err());
}
