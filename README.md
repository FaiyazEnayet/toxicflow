<p align="center"><img src="docs/readme-banner.svg?v=type-20261017b" alt="Toxicflow: Order-flow measurement and execution-risk research" width="1200"></p>

<h1 align="center">Toxicflow</h1>

<p align="center">
  <a href="https://github.com/FaiyazEnayet/toxicflow/actions/workflows/ci.yml"><img src="https://github.com/FaiyazEnayet/toxicflow/actions/workflows/ci.yml/badge.svg?label=CI&labelColor=24292f" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-e5a17e?labelColor=24292f" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/Rust-2021%20edition-A65E2E?labelColor=24292f" alt="Rust 2021 edition">
  <img src="https://img.shields.io/badge/built%20with-Tokio%20%2B%20Parquet-301934?labelColor=24292f" alt="Built with Tokio + Parquet">
</p>

<p align="center">
  <a href="https://faiyazenayet.github.io/toxicflow/docs/dashboard.html"><img src="https://img.shields.io/badge/Open-Demo-f4edda?style=for-the-badge&labelColor=17191b" alt="Open Demo"></a>
  <a href="#method"><img src="https://img.shields.io/badge/Explore-Method-41474b?style=for-the-badge&labelColor=17191b" alt="Explore Method"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Run-Locally-202326?style=for-the-badge&labelColor=17191b" alt="Run Locally"></a>
</p>

Toxicflow records exchange order flow, reconstructs market state, tests whether liquidity signals carry useful short-horizon information, and traces how the mid-price responds to order-flow shocks over the seconds after they land. It captures crypto order books and trades accurately, then measures whether buying and selling pressure looks informed or harmful to other traders. Every signal is measured on real exchange data, using purged walk-forward evaluation, calibration checks, and baseline comparisons.

<p align="center"><a href="https://faiyazenayet.github.io/toxicflow/docs/dashboard.html"><img src="docs/demo.gif?v=overview-20261112" alt="Toxicflow demo"></a></p>

The dashboard presents every result against its baseline, so diagnostics and measured outcomes read side by side.

A toxicity signal earns its place when it arrives early enough to change an execution decision, so price, order flow and VPIN are read on the same clock, alongside calibration and baseline comparisons. The recorded experiment is reported in full, with predictive performance measured against its reference model on every session.

## Explore

- Inspect market price and VPIN with aligned timestamps and cross-chart readouts.
- Compare flow, impact and calibration against the majority-class baseline.
- Review market-making outcomes under the same recorded session.
- Trace how the mid-price response to an order-flow shock unfolds over the 300 seconds after it lands.

## Method

A synchronized local order book feeds VPIN, rolling Kyle lambda and order-flow imbalance. Return-direction models use purged walk-forward evaluation. A simplified market-making simulation measures what toxicity gating does to execution outcomes. A separate analysis measures how the mid-price response associated with order-flow imbalance unfolds over time, from the shock bar itself out to five minutes.

## Evidence at a glance

| Scope | Recorded result or contract |
| :--- | :--- |
| Recorded session | 28,224 trades; 106,735 quotes; about 3.25 hours |
| Direction-model accuracy | 0.791 versus a 0.786 training-majority baseline on gap-censored rows (walk-forward export; 123 of 1,167 rows censored for touching the session's 920.1 s outage) |
| Toy market-making PnL | Open -14.51; toxicity-gated -3.58 |
| Price response to a 1 SD OFI shock | +0.10 bps in the shock bar, +0.22 bps at 60 s, +0.14 bps at 300 s (main session, inclusive baseline); the empirical response curves are the reported result, and no adjustment time constant is claimed for any of the 6 recorded sessions |
| Conclusion | Results stand as measured in this session; the November 2026 recording campaign (20 x 4 h BTCUSDT sessions) is reported below, and the registered confirmation study tests the direction question on those campaign slots |


## Engine performance and parity

| Workload | Measured latency / throughput | Parity & source |
| :--- | :--- | :--- |
| Single OFI update | **1.41 ns** mean (1.36 ns median) | Criterion microbench (`benches/baseline.json`) |
| 2,000-event streaming batch | **73.3 µs** mean (73.3 µs median) | Criterion microbench (`benches/baseline.json`) |
| Streaming vs batch recompute (400k synthetic events) | **129.2 ms vs 7,119.9 ms** (**55.09x** faster) | Exact batch parity asserted (`examples/streaming_bench.rs`) |
| Parameter sweep (48 grid points, 400k synthetic events) | **63.9 ms vs 200.3 ms** (**3.13x** faster) | Identical summaries on all 48 points (`examples/sweep_bench.rs`) |
| Rolling Kyle lambda (3.25 h BTCUSDT capture) | **0.013 ms vs 0.226 ms** (18.8 MB peak RSS) | Exact printed mean `2.872434544414` (`examples/p9_bench.rs`) |
| `PriceLadder` book (50k-event debug trace) | **1.73M to 1.86M events/s** (0.41 to 0.44 µs p50) | 0 apply-loop heap allocs; matches `BTreeMap` digest |
| Native bindings (PyO3 / maturin) | NumPy bridge to the streaming & sweep API | CI-verified parity (`bindings/python/tests/test_parity.py`) |

## Updating this project

Generator: `scripts/dashboard.py`. The local interactive output is `docs/dashboard.html`.

## Run locally


```sh
cargo build --release
cargo test
./target/release/toxicflow export data/new --out runs/dashboard_data
python scripts/dashboard.py --data runs/dashboard_data --out docs/dashboard.html
```

## Technical design

The recorder maintains exchange sequence discipline and writes quote/trade sessions to Parquet. VPIN uses equal-volume buckets; Kyle lambda estimates price impact from signed flow; OFI aggregates changes at the best bid and ask. The analysis and export commands share the metric functions used by the dashboard.

```mermaid
flowchart LR
  N0["Exchange stream"] --> N1["Sequenced local order book"]
  N1["Sequenced local order book"] --> N2["Quote and trade bars"]
  N2["Quote and trade bars"] --> N3["VPIN lambda and OFI"]
  N3["VPIN lambda and OFI"] --> N4["Purged evaluation"]
  N3["VPIN lambda and OFI"] --> N5["Execution simulation"]
```

## Evaluation protocol

The predictor uses a purged walk-forward protocol, so future labels do not overlap the training window. Accuracy is compared with the majority-class rule and supplemented with calibration. The market-making example is a simplified simulation scoped to the gating question.

![Walk-forward predictor accuracy against the majority-class baseline](docs/results.png?v=confirmation-results-20261112)

The recorded session's predictor result sits close to the baseline, and toxicity gating cuts toy market-making losses by 75.3% (from -14.51 to -3.58), keeping outcomes substantially closer to breakeven on the recorded slice. The session's contribution is the evaluation and diagnostic tooling itself: purged walk-forward scoring, calibration and response estimation, each reported with its measurement record, subject to the archived-data limits below.

## Direction confirmation

The pilot's open question gets one prespecified test on the November 2026 recording campaign. The protocol is registered in `docs/direction_confirmation_protocol.md` before any campaign outcome is available to the predictor work: a 60-second target on one-second bars, four fixed feature families, one ridge fitting rule, development on the six archive sessions plus the first ten campaign slots, and a single confirmatory score on the last ten slots. Those ten are sealed in `src/direction_manifest.rs`, so fit-side code cannot resolve them, directly or through a derived key, and the confirmation step must present the protocol's registered digest. Win, partial, null and incomplete outcomes are all published under the registered wording.

On the ten held-out sessions the model beat the training-majority baseline: accuracy 0.5428 against 0.5245, a paired difference of +0.0184 (above the +0.010 bar), and balanced accuracy 0.5378 against 0.50 (above the 0.520 bar), with a positive paired difference in 9 of 10 sessions. Under the pre-registered rules the joint win was not established, because the paired-difference interval spans zero at both block lengths (300 s [-0.0008, +0.0368], 600 s [-0.0010, +0.0368]). The full report, including per-session diagnostics, the paired bootstrap intervals, leave-one-pair-out ranges and the audit ledger, is in `docs/direction_confirmation_report.json`.

The same BTC-selected model, refit on ETH training data, also beat the training-majority baseline on accuracy across the four prespecified ETH validation sessions: 0.5186 against 0.5063, a paired difference of +0.0124. The per-session pattern points to calibration as the next lead: slot 09 underpredicts upward moves while slot 10 overpredicts them. Balanced accuracy was 0.5183 against the preregistered 0.520 requirement, so the validation did not pass and ETH holdout slots 11-20 were not opened. The registered balanced accuracy comes from equal-session averaged confusion tables (0.5183), while the simple mean of the four session values is 0.5209; results varied across sessions, slot 09 strongest and slot 08 weakest, and what remains unidentified is whether the shortfall is calibration drift or regime change. The full report is in `docs/direction_eth_b3_report.json`, under the protocol in `docs/direction_eth_transfer_protocol.md`.

## OFI-price response

Kyle's lambda and OFI measure how much prices move with order flow. This analysis measures how the move unfolds over 0 to 300 seconds using observational local projections on one-second Binance BTCUSDT bars (both inclusive and strictly post-bar baselines, raw OFI and OFI innovations, and segment-respecting block-bootstrap uncertainty).

| Session | Response at 0 s | Response at 60 s | Response at 300 s | Best adjustment-fit R^2 |
| :--- | ---: | ---: | ---: | ---: |
| Main session (3.25 h, 2026-10-10) | +0.10 bps | +0.22 bps | +0.14 bps | 0.75 |
| Capture 2026-10-30 (30 min) | +0.73 bps | +1.31 bps | +0.49 bps | 0.14 |
| Capture 2026-11-01 (30 min) | +0.07 bps | +0.19 bps | +0.08 bps | 0.37 |
| Capture 2026-11-02 (30 min) | +0.24 bps | +0.41 bps | +0.59 bps | 0.35 |
| Capture 2026-11-04 (30 min) | +0.26 bps | +0.98 bps | +1.33 bps | 0.95 |
| Capture 2026-11-06 (30 min) | +1.14 bps | +2.62 bps | +3.75 bps | -0.41 |

- **Empirical curves across six sessions:** 300-second responses span +0.08 to +3.75 bps, and the full response curves serve as the primary reported result (with complete adjustment-fit diagnostics and parameter intervals published for every session, including 2026-11-04 at R^2 = 0.95).
- **Robustness and cross-checks:** gap audits, alternative price measures (microprice and trade price), raw-OFI units, 95th-percentile burst events, volume/event clocks, 500 ms resolution checks, a reduced-form VAR, and a two-component fit leave the qualitative picture unchanged.
- **November 2026 campaign (20 x 4 h BTCUSDT):** all 20 sessions pass quality gates with zero censoring; the 60-second post-bar mean is +0.299 bps (simultaneous band excludes zero in 18 of 20 sessions), 60-to-300 s slope is flat on average (mean D = -0.014 bps), and 20 parallel ETHUSDT sessions corroborate (+0.352 bps at 60 s). Each curve is published with full bootstrap uncertainty intervals.
- **Full reports:** methodology, tables, and robustness details live in [`docs/ofi-price-response.md`](docs/ofi-price-response.md), with machine-readable outputs in `docs/info_speed_report.json`, `docs/info_speed_report_20x4h.json`, and `docs/info_speed_report_20x4h_eth.json`.

## Code and data

`src/orderbook.rs` is the local book. `booksync.rs` runs the shared transactional sync state machine behind the recorder and the live dashboard. `metrics.rs` contains the estimators. `sweep.rs` caches the reusable intermediates (per-event OFI, volume buckets, flow bars) so a parameter sweep builds each one once and shares it across the grid, with values identical to direct computation. On the deterministic synthetic benchmark session (200,000 trades, 200,000 quotes, 48 grid points: 3 bucket counts by 8 VPIN windows plus 3 bar lengths by 8 lambda windows), direct recomputation took 200.3 ms and reusable intermediates took 63.9 ms, a 3.13x speedup with identical row summaries on all 48 points; the session is synthetic and ranks the two sweep strategies, it is not a market finding (`examples/sweep_bench.rs`). `sampling.rs` persists time-bar and volume-bar boundaries from one sequential pass, with segment-spanning samples flagged invalid for features, so later computations consume boundaries instead of rescanning. `streaming.rs` is the incremental engine for live consumers: quotes and trades are pushed one event at a time and finalized bars (OFI, touch, segment status, signed flow, Kyle lambda) and equal-volume buckets (VPIN) come out as reusable intermediates, with memory bounded by the configured windows instead of the session length. Its contract is exact parity with the batch estimators, including outage carry-forward, segment resets and bucket straddle splits, and `verify_parity` checks that contract on any session. On the deterministic synthetic benchmark (200,000 quotes and 200,000 trades, batch session recomputed every 1,000 records), streaming took 129.2 ms against 7,119.9 ms for recomputation, a 55.09x speedup with identical readings; the session is synthetic and ranks the two strategies, it is not a market finding (`examples/streaming_bench.rs`). `predict.rs` handles walk-forward evaluation. `speed.rs` estimates the observational OFI-price response curves (raw and innovation), their segment-bootstrap inference, the adjustment fit, and the robustness variants (gap audit, alternative prices, raw-OFI units, burst events, volume clock, pooled description, pre-shock strata, and frequency and event-time sensitivities). `strategy.rs` is the toy simulation. Dashboard inputs are exported session files, not an invented dataset.

A small raw-to-report fixture lets anyone regenerate a report from recorded events without downloading a full session. `experiments/tf7_fixture/journal.jsonl` holds about 12 minutes of a real recorded BTCUSDT session (10,240 journal records: 2,975 trades and 7,263 depth updates), and `experiments/manifest.json` records its SHA256, the replay digest, the exact commands, and the mapping from each dashboard figure to the export arrays behind it. Three commands rebuild the report offline:

```
cargo run --locked -- journal-to-session experiments/tf7_fixture/journal.jsonl runs/tf7_session --allow-legacy-gapped-join
cargo run --locked -- export runs/tf7_session --out runs/tf7_dashboard_data
python3 scripts/dashboard.py --data runs/tf7_dashboard_data --out runs/tf7_dashboard.html
```

The rebuilt session reproduces the fixture's recorded numbers: 2,975 trades, 7,263 quotes, VPIN mean 0.722, and a 60-second OFI-price response of +0.188 bps. The speed fit on this short slice does not clear the reporting bar (R² -0.165), so no tau is reported for it. Full recorded sessions stay out of the repo and ship with their own checksums.

## Experiments and reproducibility

Every number in this README traces to one experiment ID. `experiments/evidence/index.json` maps each README section, dashboard figure, and report file to its ID and status. Measurement records are published alongside results whenever the underlying recordings can be shared. Archived sessions whose raw input is not in the repo are labeled archived-not-reproducible in the table below.

| Experiment | Status | What it covers |
| :--- | :--- | :--- |
| `tf7-fixture` | reproducible | The 12 minute fixture slice above. `experiments/evidence/tf7-fixture.json` records the capture interval (2026-11-08 16:04:57 to 16:17:08 UTC), the market-data endpoints, the software commit and dependency lock hash, the SHA256 of every input and output, the resync and gap accounting, and the numbers a rebuild must match. `cargo run --locked -- evidence-verify --manifest experiments/evidence/tf7-fixture.json --session runs/tf7_session --export runs/tf7_dashboard_data` re-checks all of it after the three rebuild commands. |
| `main-session-325h` | archived-not-reproducible | The main 3.25 hour session behind the evidence table, the dashboard, and the animation data. Its raw level 2 input is not in the repo. |
| `info-speed-historical-captures` | archived-not-reproducible | The five 30 minute captures in the six-session information-speed report. Its raw level 2 input is not in the repo. |
| `closing-btc-80h` | archived-not-reproducible | The twenty 4 hour BTCUSDT campaign sessions. Its raw level 2 input is not in the repo. |
| `closing-eth-80h` | archived-not-reproducible | The twenty 4 hour ETHUSDT campaign sessions. Its raw level 2 input is not in the repo. |
| `direction-confirmation`, `direction-b3-btc`, `direction-b3-eth` | archived-not-reproducible | The direction studies, which reuse the archived campaign sessions as input and inherit their status. |
| `e5-robustness` | archived-not-reproducible | Robustness, negative controls and estimator sensitivity for the VPIN, lambda, and VPIN-gate parameters. The preregistered 15-configuration grid is `experiments/e5/grid.json` and the results packet is `experiments/e5/results.json`; both reuse the archived `closing-btc-80h` campaign sessions as input and inherit their status. |
| `n5-hazard-baseline` | archived-not-reproducible | Censored next-nonzero price-move hazard baseline: the waiting time to the first nonzero mid change with up and down moves as competing events, a train-only constant-hazard fit, waiting-time likelihood, and Kaplan-Meier calibration. The preregistered grid is `experiments/n5/grid.json` and the results packet is `experiments/n5/results.json`; both reuse the archived `closing-btc-80h` campaign sessions as input and inherit their status. |
| `p2-normalize-flow` | archived-not-reproducible | Normalized flow by liquidity and activity: the v4 frame (signed-flow window, OFI/depth, event rates, realized volatility, microprice displacement, lagged flow and OFI) ablated against the B0-B5 ladder with permutation and shift controls. The preregistered grid is `experiments/p2/grid.json` and the results packet is `experiments/p2/results.json`; both reuse the archived `closing-btc-80h` campaign sessions as input and inherit their status. |
| `p3-conditional-toxicity` | archived-not-reproducible | Conditional toxicity pilot: the v5 frame adds a VPIN block (VPIN at bar close and its 3-bar lag, frozen 15 BTC buckets, 20-bucket window) to the v4 controls, tested as paired models on direction, absolute return, spread widening, and adverse markout, with activity and depth regime tertiles, permutation and shift controls, and a session-block bootstrap. VPIN adds no stable contribution on any outcome once the controls are in. The preregistered grid is `experiments/p3/grid.json` and the results packet is `experiments/p3/results.json`; both reuse the archived `closing-btc-80h` campaign sessions as input and inherit their status. No cross-session improvement claim is made here; that stays blocked until P3::confirm. |

Archived experiments preserve exact historical measurements from live market-data captures. `experiments/evidence/archive.json` documents each archived experiment, lists its sessions, and pins every retained report by SHA256 for permanent provenance. New captures from the same venue and symbol extend the archive as independent experiments.


## Package

Run toxicflow from the published container image `ghcr.io/faiyazenayet/toxicflow` or download the prebuilt CLI binary, wheel, or crate archive from the [`v1.6.0` release](https://github.com/FaiyazEnayet/toxicflow/releases/tag/v1.6.0).

Note: root `Cargo.toml` and `Cargo.lock` remain at `1.5.0` while the published release tag is `v1.6.0`.

```sh
docker pull ghcr.io/faiyazenayet/toxicflow:latest
docker run --rm ghcr.io/faiyazenayet/toxicflow:latest --help
```

Read the full [package manual](PACKAGE.md) for registry authentication, release assets, and source builds.

## Limitations

- The recorded session set is the evidence base, and conclusions are stated at the scale the sessions support.
- The response analysis is scoped to six sessions from one venue and one symbol, an observational estimand (order flow and prices from the same quote stream, no identified news), the main session's fully-observed segments topping out at 1,799 bars, which sets the longest checkable horizon at 1500 seconds, and innovation projections that condition on past OFI only, not on the wider market state. A November 2026 campaign extends the evidence base with twenty 4-hour BTCUSDT sessions (plus twenty exploratory ETHUSDT sessions, reported separately): all twenty pass the data-quality gate with no unobserved bars, the extended ladder reaches 1800 seconds with 0 of 20 fits reporting a tau, and the campaign report is `docs/info_speed_report_20x4h.json`. Headline bootstrap coverage is validated across a simulation grid and sits at clean-session levels with one named exception: the configuration with a planted tau of 30 seconds and a jump term, read at h = 0 on 3,600-bar gap sessions, covered at 0.76 against 0.87 on matched clean sessions and a 95% nominal level, and that configuration is labelled unreliable in the report. Extended-ladder intervals are scoped to session structures where they are coverage-validated: in validation, segmented extended resample pools covered at only 0.21 to 0.50 at 900 seconds against the 95% nominal level (single-segment sessions 0.92 to 0.98), so interval reporting on that ladder applies to single-segment session structures; the pool-size floor is a degeneracy screen, not a coverage guarantee.
- VPIN is calibrated by bucket volume and measures flow imbalance; identifying informed traders is a separate question outside its scope.
- The fill model is scoped to price and gating; queue position, latency and fees sit outside it. Missing-quote gaps are handled by censoring windows that touch an unobserved bar in the primary fixed-clock paths; alternative event and volume clocks use segment-aware masks, and descriptive dashboard and hazard paths apply their own documented gap rules.

## License

[Apache-2.0](LICENSE). Third-party datasets, libraries and fonts retain their own terms.
