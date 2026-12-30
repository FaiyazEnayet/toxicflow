# toxicflow Python bindings

CPU-first PyO3/maturin bindings for `toxicflow` exposing `StreamingEngine`, `StreamingConfig`, `SweepIntermediates`, `ofi_event`, and `verify_parity` with NumPy array inputs.

This package is measurement-only and licensed under Apache-2.0.

## Build and test locally

```bash
cd bindings/python
pip install maturin numpy pytest
maturin develop --release
pytest -v
```

## Build wheels and publish

```bash
cd bindings/python
maturin build --release
```

When ready to publish to PyPI with your own token:

```bash
cd bindings/python && maturin publish --release
```

## Quick example

```python
import numpy as np
import toxicflow as tf

cfg = tf.StreamingConfig(bar_ms=1000, bucket_vol=2.0, vpin_window=20, lambda_window=30)
engine = tf.StreamingEngine(cfg)
engine.push_quote(0, 100.0, 2.0, 100.1, 3.0, segment=0)
engine.push_trade(500, 100.05, 2.5, is_buyer_maker=False)
outputs = engine.finish()
```

## Optional GitHub Actions workflow snippet

To add Python wheel and parity CI later without modifying the existing Rust workflow:

```yaml
name: Python Bindings
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
jobs:
  python:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - uses: dtolnay/rust-toolchain@stable
      - run: pip install maturin numpy pytest
      - working-directory: bindings/python
        run: |
          maturin develop --release
          pytest -v
```
