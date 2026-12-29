# toxicflow Criterion microbenchmarks

Standalone Criterion microbenchmark crate kept separate from the root `Cargo.lock` so the repository's committed evidence manifest stays intact.

## Run benchmarks

```bash
cd benches
cargo bench --bench microbench
```

For a quick smoke run:

```bash
cd benches
cargo bench --bench microbench -- --warm-up-time 1 --measurement-time 2 --sample-size 20
```

## Covered paths

- `simulate_bucket_split`: partial single-bucket trade and multi-bucket straddle trades (2, 10, 50 buckets).
- `ofi_event` and `ofi_events`: single quote update and 2,000-quote session with segment reset.
- `streaming_push_2000_events`: interleaved quote and trade stream through `StreamingEngine::push_batch` and `finish`.
- `sweep`: `SweepIntermediates::build`, cached `run_sweep` (13-point grid), and direct uncached recomputation baseline.

Baseline estimates are recorded in `baseline.json`.
