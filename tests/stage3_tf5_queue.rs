//! Stage 3 toxicflow TF5: conservative queue and latency simulation.
//!
//! Twenty manually enumerated execution fixtures (see the contract:
//! cash + holdings accounting residual at most 1e-10 per trade,
//! cancel-before-arrival fills equal 0, pessimistic filled quantity
//! at most optimistic in all cases), plus fee/latency sweeps under
//! both queue bounds. Every expected number below is hand-computed
//! from the simulator's documented rules, not copied from its output:
//! an order arrives at `decision_ms + decision_latency_ms +
//! entry_latency_ms`; an opposing event first consumes the quantity
//! ahead of the order in the queue, then fills the remainder up to
//! the order's remaining quantity and the inventory headroom; limit
//! fills pay the maker fee at the limit price, market fills pay the
//! taker fee at the event price; a cancel at or before arrival means
//! the order never fills.

use toxicflow::strategy::{
    simulate_executions, ExecConfig, ExecEvent, ExecOrder, ExecSide, QueueBound,
};

fn ev(time_ms: i64, qty: f64, price: f64, is_buy: bool) -> ExecEvent {
    ExecEvent {
        time_ms,
        qty,
        price,
        is_buy,
    }
}

fn buy(qty: f64) -> ExecOrder {
    ExecOrder {
        side: ExecSide::Buy,
        qty,
        limit_price: 100.0,
        is_market: false,
        decision_ms: 0,
        cancel_ms: None,
    }
}

fn sell(qty: f64) -> ExecOrder {
    ExecOrder {
        side: ExecSide::Sell,
        qty,
        limit_price: 100.0,
        is_market: false,
        decision_ms: 0,
        cancel_ms: None,
    }
}

struct Fixture {
    name: &'static str,
    orders: Vec<ExecOrder>,
    events: Vec<ExecEvent>,
    cfg: ExecConfig,
    /// queue ahead in the pessimistic bound (optimistic is always 0)
    queue_pess: f64,
    expect_filled_opt: f64,
    expect_filled_pess: f64,
    expect_cash_opt: f64,
    expect_cash_pess: f64,
    expect_inv_opt: f64,
    expect_inv_pess: f64,
}

fn fixtures() -> Vec<Fixture> {
    let base = ExecConfig::default();
    vec![
        // 1. No opposing volume: a buyer-aggressor trade cannot fill our bid.
        Fixture {
            name: "no_opposing_volume",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 5.0, 100.0, true)],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 0.0,
            expect_filled_pess: 0.0,
            expect_cash_opt: 0.0,
            expect_cash_pess: 0.0,
            expect_inv_opt: 0.0,
            expect_inv_pess: 0.0,
        },
        // 2. Full fill at the limit price; markout at 102 is +2.
        Fixture {
            name: "full_fill",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 1.0,
            expect_filled_pess: 1.0,
            expect_cash_opt: -100.0,
            expect_cash_pess: -100.0,
            expect_inv_opt: 1.0,
            expect_inv_pess: 1.0,
        },
        // 3. Partial fill: only 0.4 of the 1.0 order meets opposing volume.
        Fixture {
            name: "partial_fill",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 0.4, 100.0, false)],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 0.4,
            expect_filled_pess: 0.4,
            expect_cash_opt: -40.0,
            expect_cash_pess: -40.0,
            expect_inv_opt: 0.4,
            expect_inv_pess: 0.4,
        },
        // 4. Queue bounds: 0.5 opposing, 0.3 ahead in the pessimistic bound.
        Fixture {
            name: "queue_bounds",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 0.5, 100.0, false)],
            cfg: base.clone(),
            queue_pess: 0.3,
            expect_filled_opt: 0.5,
            expect_filled_pess: 0.2,
            expect_cash_opt: -50.0,
            expect_cash_pess: -20.0,
            expect_inv_opt: 0.5,
            expect_inv_pess: 0.2,
        },
        // 5. Queue blocks everything in the pessimistic bound.
        Fixture {
            name: "queue_blocks",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 0.5, 100.0, false)],
            cfg: base.clone(),
            queue_pess: 1.0,
            expect_filled_opt: 0.5,
            expect_filled_pess: 0.0,
            expect_cash_opt: -50.0,
            expect_cash_pess: 0.0,
            expect_inv_opt: 0.5,
            expect_inv_pess: 0.0,
        },
        // 6. Queue depletes across events: 0.3 + 0.2 of the 0.5 ahead
        //    is consumed, then 0.1 + 0.3 fills.
        Fixture {
            name: "queue_depletes_across_events",
            orders: vec![buy(1.0)],
            events: vec![
                ev(0, 0.3, 100.0, false),
                ev(100, 0.3, 100.0, false),
                ev(200, 0.3, 100.0, false),
            ],
            cfg: base.clone(),
            queue_pess: 0.5,
            expect_filled_opt: 0.9,
            expect_filled_pess: 0.4,
            expect_cash_opt: -90.0,
            expect_cash_pess: -40.0,
            expect_inv_opt: 0.9,
            expect_inv_pess: 0.4,
        },
        // 7. Cancel (50 ms) before arrival (100 ms latency): never fills.
        Fixture {
            name: "cancel_before_arrival",
            orders: vec![ExecOrder {
                cancel_ms: Some(50),
                ..buy(1.0)
            }],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: ExecConfig {
                decision_latency_ms: 100,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 0.0,
            expect_filled_pess: 0.0,
            expect_cash_opt: 0.0,
            expect_cash_pess: 0.0,
            expect_inv_opt: 0.0,
            expect_inv_pess: 0.0,
        },
        // 8. Cancel exactly at arrival: never fills.
        Fixture {
            name: "cancel_at_arrival",
            orders: vec![ExecOrder {
                cancel_ms: Some(100),
                ..buy(1.0)
            }],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: ExecConfig {
                decision_latency_ms: 100,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 0.0,
            expect_filled_pess: 0.0,
            expect_cash_opt: 0.0,
            expect_cash_pess: 0.0,
            expect_inv_opt: 0.0,
            expect_inv_pess: 0.0,
        },
        // 9. Cancel after a partial fill keeps the early fill only.
        Fixture {
            name: "cancel_after_partial_fill",
            orders: vec![ExecOrder {
                cancel_ms: Some(100),
                ..buy(1.0)
            }],
            events: vec![ev(0, 0.4, 100.0, false), ev(200, 0.6, 100.0, false)],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 0.4,
            expect_filled_pess: 0.4,
            expect_cash_opt: -40.0,
            expect_cash_pess: -40.0,
            expect_inv_opt: 0.4,
            expect_inv_pess: 0.4,
        },
        // 10. Decision latency 500 ms: the 200 ms event is before
        //     arrival and never fills; the 600 ms event does.
        Fixture {
            name: "decision_latency_skips_early_event",
            orders: vec![buy(1.0)],
            events: vec![ev(200, 1.0, 100.0, false), ev(600, 1.0, 100.0, false)],
            cfg: ExecConfig {
                decision_latency_ms: 500,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 1.0,
            expect_filled_pess: 1.0,
            expect_cash_opt: -100.0,
            expect_cash_pess: -100.0,
            expect_inv_opt: 1.0,
            expect_inv_pess: 1.0,
        },
        // 11. Decision 100 ms + entry 400 ms = arrival 500 ms; the
        //     event exactly at arrival fills 0.7.
        Fixture {
            name: "entry_latency_adds",
            orders: vec![buy(1.0)],
            events: vec![ev(300, 1.0, 100.0, false), ev(500, 0.7, 100.0, false)],
            cfg: ExecConfig {
                decision_latency_ms: 100,
                entry_latency_ms: 400,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 0.7,
            expect_filled_pess: 0.7,
            expect_cash_opt: -70.0,
            expect_cash_pess: -70.0,
            expect_inv_opt: 0.7,
            expect_inv_pess: 0.7,
        },
        // 12. Sell full fill: +200 cash, -2 inventory.
        Fixture {
            name: "sell_full_fill",
            orders: vec![sell(2.0)],
            events: vec![ev(0, 2.0, 100.0, true)],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 2.0,
            expect_filled_pess: 2.0,
            expect_cash_opt: 200.0,
            expect_cash_pess: 200.0,
            expect_inv_opt: -2.0,
            expect_inv_pess: -2.0,
        },
        // 13. Sell under the pessimistic queue: 0.8 opposing, 0.5 ahead.
        Fixture {
            name: "sell_queue_pessimistic",
            orders: vec![sell(1.0)],
            events: vec![ev(0, 0.8, 100.0, true)],
            cfg: base.clone(),
            queue_pess: 0.5,
            expect_filled_opt: 0.8,
            expect_filled_pess: 0.3,
            expect_cash_opt: 80.0,
            expect_cash_pess: 30.0,
            expect_inv_opt: -0.8,
            expect_inv_pess: -0.3,
        },
        // 14. Maker fee 10 bps on 1.0 @ 100: fee 0.10, cash -100.10.
        Fixture {
            name: "maker_fee",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: ExecConfig {
                maker_fee_bps: 10.0,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 1.0,
            expect_filled_pess: 1.0,
            expect_cash_opt: -100.10,
            expect_cash_pess: -100.10,
            expect_inv_opt: 1.0,
            expect_inv_pess: 1.0,
        },
        // 15. Market buy: single taker fill at the event price 101,
        //     taker fee 20 bps: fee 0.202, cash -101.202.
        Fixture {
            name: "market_taker_fee",
            orders: vec![ExecOrder {
                is_market: true,
                ..buy(1.0)
            }],
            events: vec![ev(0, 1.0, 101.0, false)],
            cfg: ExecConfig {
                taker_fee_bps: 20.0,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 1.0,
            expect_filled_pess: 1.0,
            expect_cash_opt: -101.202,
            expect_cash_pess: -101.202,
            expect_inv_opt: 1.0,
            expect_inv_pess: 1.0,
        },
        // 16. Inventory cap 0.5: a 1.0 buy fills only 0.5.
        Fixture {
            name: "inventory_cap_buy",
            orders: vec![buy(1.0)],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: ExecConfig {
                max_inventory: 0.5,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 0.5,
            expect_filled_pess: 0.5,
            expect_cash_opt: -50.0,
            expect_cash_pess: -50.0,
            expect_inv_opt: 0.5,
            expect_inv_pess: 0.5,
        },
        // 17. Inventory cap 0.5: a 1.0 sell fills only 0.5.
        Fixture {
            name: "inventory_cap_sell",
            orders: vec![sell(1.0)],
            events: vec![ev(0, 1.0, 100.0, true)],
            cfg: ExecConfig {
                max_inventory: 0.5,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 0.5,
            expect_filled_pess: 0.5,
            expect_cash_opt: 50.0,
            expect_cash_pess: 50.0,
            expect_inv_opt: -0.5,
            expect_inv_pess: -0.5,
        },
        // 18. Two orders under one cap: the buy fills 0.5 (capped),
        //     then the sell fills 1.0 (headroom 0.5 + 0.5), ending
        //     at -0.5 inventory and +50 cash.
        Fixture {
            name: "inventory_cap_two_orders",
            orders: vec![buy(1.0), sell(1.0)],
            events: vec![ev(0, 1.0, 100.0, false), ev(100, 1.0, 100.0, true)],
            cfg: ExecConfig {
                max_inventory: 0.5,
                ..ExecConfig::default()
            },
            queue_pess: 0.0,
            expect_filled_opt: 1.5,
            expect_filled_pess: 1.5,
            expect_cash_opt: 50.0,
            expect_cash_pess: 50.0,
            expect_inv_opt: -0.5,
            expect_inv_pess: -0.5,
        },
        // 19. Partial fills accumulate across four events to 2.0.
        Fixture {
            name: "partials_accumulate",
            orders: vec![buy(2.0)],
            events: vec![
                ev(0, 0.5, 100.0, false),
                ev(100, 0.5, 100.0, false),
                ev(200, 0.5, 100.0, false),
                ev(300, 0.5, 100.0, false),
            ],
            cfg: base.clone(),
            queue_pess: 0.0,
            expect_filled_opt: 2.0,
            expect_filled_pess: 2.0,
            expect_cash_opt: -200.0,
            expect_cash_pess: -200.0,
            expect_inv_opt: 2.0,
            expect_inv_pess: 2.0,
        },
        // 20. No orders: nothing fills, nothing is spent.
        Fixture {
            name: "no_orders",
            orders: vec![],
            events: vec![ev(0, 1.0, 100.0, false)],
            cfg: base,
            queue_pess: 0.0,
            expect_filled_opt: 0.0,
            expect_filled_pess: 0.0,
            expect_cash_opt: 0.0,
            expect_cash_pess: 0.0,
            expect_inv_opt: 0.0,
            expect_inv_pess: 0.0,
        },
    ]
}

fn run_both(
    f: &Fixture,
) -> (
    toxicflow::strategy::ExecReport,
    toxicflow::strategy::ExecReport,
) {
    let mut cfg_opt = f.cfg.clone();
    cfg_opt.queue_ahead_optimistic = 0.0;
    cfg_opt.queue_ahead_pessimistic = 0.0;
    let mut cfg_pess = f.cfg.clone();
    cfg_pess.queue_ahead_optimistic = 0.0;
    cfg_pess.queue_ahead_pessimistic = f.queue_pess;
    (
        simulate_executions(&f.orders, &f.events, &cfg_opt, QueueBound::Optimistic),
        simulate_executions(&f.orders, &f.events, &cfg_pess, QueueBound::Pessimistic),
    )
}

#[test]
fn stage3_toxicflow_5_queue_twenty_fixtures() {
    let fs = fixtures();
    assert_eq!(fs.len(), 20, "the contract requires 20 fixtures");
    for f in &fs {
        let (opt, pess) = run_both(f);
        for (label, r, ef, ec, ei) in [
            (
                "optimistic",
                &opt,
                f.expect_filled_opt,
                f.expect_cash_opt,
                f.expect_inv_opt,
            ),
            (
                "pessimistic",
                &pess,
                f.expect_filled_pess,
                f.expect_cash_pess,
                f.expect_inv_pess,
            ),
        ] {
            assert!(
                (r.filled_qty - ef).abs() < 1e-9,
                "{} {}: filled {} != {}",
                f.name,
                label,
                r.filled_qty,
                ef
            );
            assert!(
                (r.cash - ec).abs() < 1e-9,
                "{} {}: cash {} != {}",
                f.name,
                label,
                r.cash,
                ec
            );
            assert!(
                (r.inventory - ei).abs() < 1e-9,
                "{} {}: inventory {} != {}",
                f.name,
                label,
                r.inventory,
                ei
            );
        }
        assert!(
            pess.filled_qty <= opt.filled_qty + 1e-12,
            "{}: pessimistic filled {} exceeds optimistic {}",
            f.name,
            pess.filled_qty,
            opt.filled_qty
        );
    }
}

#[test]
fn stage3_toxicflow_5_queue_cancel_before_arrival_never_fills() {
    // Fixtures 7 and 8: cancel before arrival, and cancel at arrival.
    // (cancel_after_partial_fill is a different case: the cancel lands
    // after arrival and keeps the early fill; it is covered by the
    // twenty-fixture table test, not here.)
    for f in fixtures()
        .iter()
        .filter(|f| f.name == "cancel_before_arrival" || f.name == "cancel_at_arrival")
    {
        let (opt, pess) = run_both(f);
        assert_eq!(opt.filled_qty, 0.0, "{} optimistic filled", f.name);
        assert_eq!(pess.filled_qty, 0.0, "{} pessimistic filled", f.name);
        assert_eq!(opt.cancelled_before_arrival, 1, "{}", f.name);
        assert_eq!(pess.cancelled_before_arrival, 1, "{}", f.name);
        assert!(opt.fills.is_empty() && pess.fills.is_empty());
    }
    // Cancel before the decision itself is also before arrival.
    let order = ExecOrder {
        cancel_ms: Some(-50),
        ..buy(1.0)
    };
    let r = simulate_executions(
        std::slice::from_ref(&order),
        &[ev(0, 1.0, 100.0, false)],
        &ExecConfig::default(),
        QueueBound::Optimistic,
    );
    assert_eq!(r.filled_qty, 0.0);
    assert_eq!(r.cancelled_before_arrival, 1);
    // A zero-quantity order never fills either.
    let r = simulate_executions(
        std::slice::from_ref(&buy(0.0)),
        &[ev(0, 1.0, 100.0, false)],
        &ExecConfig::default(),
        QueueBound::Optimistic,
    );
    assert_eq!(r.filled_qty, 0.0);
    assert_eq!(r.cash, 0.0);
}

#[test]
fn stage3_toxicflow_5_queue_accounting_residual_and_markout() {
    for f in &fixtures() {
        let (opt, pess) = run_both(f);
        for (label, r) in [("optimistic", &opt), ("pessimistic", &pess)] {
            assert!(
                r.accounting_residual() <= 1e-10,
                "{} {}: accounting residual {}",
                f.name,
                label,
                r.accounting_residual()
            );
            assert!(
                r.queue_conserved(),
                "{} {}: queue not conserved (consumed {} + filled {} > opposing {})",
                f.name,
                label,
                r.queue_ahead_consumed,
                r.filled_qty,
                r.opposing_volume
            );
            for mark in [99.0, 100.0, 102.0] {
                assert!(
                    (r.total_markout(mark) - r.pnl_marked(mark)).abs() < 1e-9,
                    "{} {} mark {}: markouts sum {} != marked pnl {}",
                    f.name,
                    label,
                    mark,
                    r.total_markout(mark),
                    r.pnl_marked(mark)
                );
            }
            assert!(
                r.limitations.contains("exogenous"),
                "replay limitations must stay visible in the report"
            );
        }
    }
    // Hand-checked markouts: full fill at 100, marked at 102.
    let f = &fixtures()[1];
    let (opt, _) = run_both(f);
    assert!((opt.pnl_marked(102.0) - 2.0).abs() < 1e-9);
    assert_eq!(opt.markouts(102.0).len(), 1);
    assert!((opt.markouts(102.0)[0] - 2.0).abs() < 1e-9);
    // Maker-fee markout: (102 - 100) * 1 - 0.10 = 1.90.
    let f = &fixtures()[13];
    let (opt, _) = run_both(f);
    assert!((opt.fees_paid - 0.10).abs() < 1e-9);
    assert!((opt.pnl_marked(102.0) - 1.90).abs() < 1e-9);
    assert!((opt.total_markout(102.0) - 1.90).abs() < 1e-9);
    // Market fill is a taker fill, not a maker fill.
    let f = &fixtures()[14];
    let (opt, _) = run_both(f);
    assert_eq!(opt.fills.len(), 1);
    assert!(!opt.fills[0].maker);
    assert!((opt.fees_paid - 0.202).abs() < 1e-9);
}

#[test]
fn stage3_toxicflow_5_queue_partial_fills_and_inventory_limits() {
    // Partial fill leaves the rest unfilled.
    let f = &fixtures()[2];
    let (opt, _) = run_both(f);
    assert_eq!(opt.fills.len(), 1);
    assert!((opt.fills[0].qty - 0.4).abs() < 1e-12);
    assert!((opt.unfilled_qty - 0.6).abs() < 1e-12);
    // Inventory caps bind on both sides.
    let f = &fixtures()[15];
    let (opt, _) = run_both(f);
    assert!((opt.unfilled_qty - 0.5).abs() < 1e-12);
    let f = &fixtures()[16];
    let (opt, _) = run_both(f);
    assert!((opt.unfilled_qty - 0.5).abs() < 1e-12);
    // Two orders: fills are tagged with their order index.
    let f = &fixtures()[17];
    let (opt, _) = run_both(f);
    assert_eq!(opt.fills.len(), 2);
    assert_eq!(opt.fills[0].order_index, 0);
    assert_eq!(opt.fills[1].order_index, 1);
    assert!((opt.fills[0].qty - 0.5).abs() < 1e-12);
    assert!((opt.fills[1].qty - 1.0).abs() < 1e-12);
}

#[test]
fn stage3_toxicflow_5_queue_conservation_explicit() {
    // Queue depletes across events (fixture 6, pessimistic): 0.5 of
    // queue consumed + 0.4 filled = 0.9 opposing, exactly conserved.
    let f = &fixtures()[5];
    let (_, pess) = run_both(f);
    assert!((pess.queue_ahead_consumed - 0.5).abs() < 1e-12);
    assert!((pess.opposing_volume - 0.9).abs() < 1e-12);
    assert!((pess.queue_ahead_consumed + pess.filled_qty - pess.opposing_volume).abs() < 1e-12);
    // Queue bounds (fixture 4, pessimistic): 0.3 + 0.2 = 0.5.
    let f = &fixtures()[3];
    let (_, pess) = run_both(f);
    assert!((pess.queue_ahead_consumed - 0.3).abs() < 1e-12);
    assert!((pess.queue_ahead_consumed + pess.filled_qty - pess.opposing_volume).abs() < 1e-12);
}

#[test]
fn stage3_toxicflow_5_queue_fee_latency_sweep() {
    // One opposing event at 200 ms; latency decides whether it is seen.
    let orders = vec![buy(1.0)];
    let events = vec![ev(200, 1.0, 100.0, false)];
    let mut prev_filled = f64::INFINITY;
    for latency in [0, 100, 500] {
        let cfg = ExecConfig {
            decision_latency_ms: latency,
            ..ExecConfig::default()
        };
        let r = simulate_executions(&orders, &events, &cfg, QueueBound::Optimistic);
        // Filled quantity never increases with latency.
        assert!(r.filled_qty <= prev_filled + 1e-12, "latency {latency}");
        prev_filled = r.filled_qty;
    }
    assert!(
        (prev_filled - 0.0).abs() < 1e-12,
        "500 ms latency must miss the event"
    );
    let r0 = simulate_executions(
        &orders,
        &events,
        &ExecConfig {
            decision_latency_ms: 0,
            ..ExecConfig::default()
        },
        QueueBound::Optimistic,
    );
    assert!((r0.filled_qty - 1.0).abs() < 1e-12);

    // Fees never change fills; they only move cash down for buys.
    let mut prev_cash = f64::INFINITY;
    for fee_bps in [0.0, 5.0, 10.0, 25.0] {
        let cfg = ExecConfig {
            maker_fee_bps: fee_bps,
            ..ExecConfig::default()
        };
        let r = simulate_executions(&orders, &events, &cfg, QueueBound::Optimistic);
        assert!(
            (r.filled_qty - 1.0).abs() < 1e-12,
            "fee {fee_bps} changed fills"
        );
        assert!(r.cash <= prev_cash + 1e-12, "fee {fee_bps} improved cash");
        prev_cash = r.cash;
    }
    assert!((prev_cash - -100.25).abs() < 1e-9, "25 bps on 100 is 0.25");

    // Taker sweep on a market order at event price 101.
    let market = vec![ExecOrder {
        is_market: true,
        ..buy(1.0)
    }];
    let market_events = vec![ev(0, 1.0, 101.0, false)];
    for (fee_bps, expect_cash) in [(0.0, -101.0), (10.0, -101.101), (20.0, -101.202)] {
        let cfg = ExecConfig {
            taker_fee_bps: fee_bps,
            ..ExecConfig::default()
        };
        let r = simulate_executions(&market, &market_events, &cfg, QueueBound::Optimistic);
        assert!((r.filled_qty - 1.0).abs() < 1e-12);
        assert!(
            (r.cash - expect_cash).abs() < 1e-9,
            "taker {fee_bps}: cash {}",
            r.cash
        );
    }

    // Both bounds across the whole sweep grid: pessimistic never
    // exceeds optimistic, and the accounting identity holds everywhere.
    // The sweep is negative in the honest sense: more latency never
    // fills more, more fee never pays less, and the pessimistic bound
    // never beats the optimistic one.
    let grid_latencies = [0, 100, 500];
    let grid_fees = [0.0, 10.0, 25.0];
    for latency in grid_latencies {
        for fee in grid_fees {
            let cfg = ExecConfig {
                decision_latency_ms: latency,
                maker_fee_bps: fee,
                queue_ahead_pessimistic: 0.3,
                ..ExecConfig::default()
            };
            let opt = simulate_executions(&orders, &events, &cfg, QueueBound::Optimistic);
            let pess = simulate_executions(&orders, &events, &cfg, QueueBound::Pessimistic);
            assert!(pess.filled_qty <= opt.filled_qty + 1e-12);
            assert!(opt.accounting_residual() <= 1e-10);
            assert!(pess.accounting_residual() <= 1e-10);
            eprintln!(
                "sweep latency={latency}ms maker_fee={fee}bps opt_filled={} pess_filled={} opt_cash={:.2} pess_cash={:.2}",
                opt.filled_qty, pess.filled_qty, opt.cash, pess.cash
            );
        }
    }
}
