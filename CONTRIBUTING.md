# Contributing to toxicflow

Thanks for your interest in toxicflow. Contributions that make the
recorder more reliable, the estimators sharper, the engine faster, or
the documentation clearer are all welcome.

## Getting set up

Toxicflow is Rust, 2021 edition, built with the stable toolchain.
From a fresh clone:

```sh
cargo build --release
cargo test --locked
```

CI runs the same checks on every pull request, so run them locally
before opening one:

```sh
cargo fmt --check
cargo test --locked
cargo clippy --all-targets -- -D warnings
```

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   a new indicator, a new study, or anything that changes reported
   numbers, please open an issue first so the design can be agreed
   before code is written. Performance work starts with a short design
   sketch and a benchmark that shows the bottleneck, so the measured
   improvement can be checked against the claim.
2. Fork the repository, create a branch from `main`, and keep the change
   focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure formatting, tests, and Clippy pass, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

Toxicflow is research code, and its results only mean something if the
measurement stays honest. Contributions are held to the same standard
as the existing code:

- **Causality first.** Features, labels, and signals at a decision
  point may only use data available at that point. Anything that reads
  later bars, later sessions, or future labels to inform an earlier
  decision is leakage and will not be merged.
- **Frozen protocols stay frozen.** The closing protocol, the direction
  confirmation protocol, and the sealed confirmation slots are fixed
  as registered. They do not change after results are seen, sealed
  slots are not opened outside the registered confirmation step, and
  evidence manifests stay pinned to the reports they describe. New
  questions get new studies, reported alongside the old ones.
- **Parity for engine changes.** Changes to the order book, sync
  machine, replay engine, or estimators need tests that pin exact
  parity with the existing behavior, or a clear account of every output
  that moves and why. The oracle implementations exist for this; keep
  them in agreement.
- **Numbers carry their context.** Reported results state the
  sessions, the population, and the protocol they came from, and
  fixture numbers are labeled as fixtures rather than compared with
  real-data results.
- **Baselines get a fair fight.** A new signal or model is compared
  against the existing baselines under identical splits, conditioning
  information, and tuning entitlement.

## Data policy

Please do not include raw market recordings or reconstructed
order-book records in pull requests. The recordings behind toxicflow
are not redistributed with this repository, and derived data carries
licensing constraints that code does not. Code, tests with small
synthetic fixtures, aggregate results, and documentation are all
welcome. If your change needs data to demonstrate, use a synthetic
fixture with known ground truth, as the existing tests do.

## Code style

Match the style of the surrounding code: plain Rust, clear names,
comments that state what a function guarantees, and tests that pin
behavior with known answers where possible. `cargo fmt` is the
formatter and Clippy warnings are treated as errors in CI.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.
