//! Streaming parity engine and the bar-grid audit fixes it relies
//! on: one Euclidean grid shared by every bar builder, typed
//! refusal of unbounded grids, and segment-boundary gap flags.

use toxicflow::metrics::{bar_status, ofi_bars, ofi_events, touch_bars, BarError, Quote, Trade};
use toxicflow::robustness::flow_bars;
use toxicflow::streaming::{verify_parity, StreamingConfig};

fn q(t: i64, segment: u32) -> Quote {
    Quote {
        time_ms: t,
        bid_px: 100.0,
        bid_sz: 2.0,
        ask_px: 100.1,
        ask_sz: 3.0,
        segment,
    }
}

#[test]
fn negative_timestamps_share_one_euclidean_grid() {
    // Quotes straddling the epoch: every builder claiming the
    // ofi_bars grid must agree on bar starts.
    let quotes = vec![q(-1_500, 0), q(-500, 0), q(500, 0), q(1_500, 0)];
    let events = ofi_events(&quotes);
    let ofi = ofi_bars(&quotes, &events, 1_000).unwrap();
    let touch = touch_bars(&quotes, 1_000);
    let status = bar_status(&quotes, 1_000);
    let trades = vec![Trade {
        time_ms: -400,
        price: 100.05,
        qty: 1.0,
        is_buyer_maker: false,
    }];
    let flow = flow_bars(&trades, &quotes, 1_000);
    let starts: Vec<i64> = ofi.iter().map(|b| b.0).collect();
    assert_eq!(starts, vec![-2_000, -1_000, 0, 1_000]);
    assert_eq!(touch.iter().map(|b| b.time_ms).collect::<Vec<_>>(), starts);
    assert_eq!(status.iter().map(|b| b.time_ms).collect::<Vec<_>>(), starts);
    assert_eq!(
        flow.iter().map(|b| b.time_ms).collect::<Vec<_>>(),
        starts[1..]
    );
    // And the streaming engine lands on the same grid.
    let report = verify_parity(
        &trades,
        &quotes,
        StreamingConfig::new(1_000, 10.0, 5, 20).unwrap(),
    )
    .unwrap();
    assert!(report.ok(), "mismatch: {:?}", report.first_mismatch);
    assert_eq!(report.bars, 4);
}

#[test]
fn unbounded_bar_grids_are_refused_not_allocated() {
    // Two quotes a year apart on a 1 ms grid imply about 3.15e10
    // bars. Every builder refuses instead of allocating.
    let quotes = vec![q(0, 0), q(31_536_000_000, 0)];
    let events = ofi_events(&quotes);
    assert!(matches!(
        ofi_bars(&quotes, &events, 1),
        Err(BarError::TooManyBars { .. })
    ));
    assert!(touch_bars(&quotes, 1).is_empty());
    assert!(bar_status(&quotes, 1).is_empty());
    let trades = vec![Trade {
        time_ms: 0,
        price: 100.05,
        qty: 1.0,
        is_buyer_maker: false,
    }];
    assert!(flow_bars(&trades, &quotes, 1).is_empty());
}

#[test]
fn bar_status_refuses_non_monotonic_quotes() {
    let quotes = vec![q(0, 0), q(5_000, 0), q(2_000, 0)];
    assert!(bar_status(&quotes, 1_000).is_empty());
}

#[test]
fn flow_bars_flag_segment_boundary_inside_one_bar() {
    // Resync recovers inside bar 2 with no empty bar: the midprice
    // move across the boundary is still not price impact, so the
    // bar is a gap bar and lambda restarts after it.
    let mut quotes = Vec::new();
    for i in 0..6i64 {
        quotes.push(q(i * 1_000, 0));
    }
    quotes.push(Quote {
        bid_px: 110.0,
        ask_px: 110.1,
        ..q(6_500, 1)
    });
    for i in 7..12i64 {
        quotes.push(Quote {
            bid_px: 110.0,
            ask_px: 110.1,
            ..q(i * 1_000, 1)
        });
    }
    let trades: Vec<Trade> = (0..12i64)
        .map(|i| Trade {
            time_ms: i * 1_000 + 10,
            price: 100.05,
            qty: 1.0,
            is_buyer_maker: false,
        })
        .collect();
    let flow = flow_bars(&trades, &quotes, 1_000);
    // Flow bars are grid bars 1..=11; boundary sits in grid bar 6.
    assert!(flow[5].gap_before, "boundary bar flagged");
    assert!(!flow[6].gap_before, "first clean bar of new segment");
    let status = bar_status(&quotes, 1_000);
    assert!(status[6].segment_boundary && !status[6].observed);
    assert!(status[7].observed);
}
