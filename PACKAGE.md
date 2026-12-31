# toxicflow Package Manual (`ghcr.io/faiyazenayet/toxicflow`)

Run toxicflow from the published container image or download the prebuilt CLI binary, wheel, or crate archive from the [`v1.6.0` release](https://github.com/FaiyazEnayet/toxicflow/releases/tag/v1.6.0).

Note: root `Cargo.toml` and `Cargo.lock` remain at `1.5.0` while the published release tag is `v1.6.0`.

## Quick start

### Option A: Container image (`ghcr.io`)

```sh
docker pull ghcr.io/faiyazenayet/toxicflow:latest
docker run --rm ghcr.io/faiyazenayet/toxicflow:latest --help
```

If authenticating to GitHub Container Registry, use a personal access token with `read:packages`:

```sh
echo "$GITHUB_TOKEN" | docker login ghcr.io -u <username> --password-stdin
```

Expected output: the CLI prints subcommands and options and exits cleanly.

### Option B: Release assets (`v1.6.0`)

All prebuilt assets are published on [`v1.6.0`](https://github.com/FaiyazEnayet/toxicflow/releases/tag/v1.6.0):

- [`toxicflow-v1.6.0-linux-x86_64.tar.gz`](https://github.com/FaiyazEnayet/toxicflow/releases/download/v1.6.0/toxicflow-v1.6.0-linux-x86_64.tar.gz) (prebuilt Linux x86_64 binary)
- [`toxicflow-1.5.0-cp312-cp312-manylinux_2_38_x86_64.whl`](https://github.com/FaiyazEnayet/toxicflow/releases/download/v1.6.0/toxicflow-1.5.0-cp312-cp312-manylinux_2_38_x86_64.whl) (prebuilt wheel)
- [`toxicflow-1.5.0.crate`](https://github.com/FaiyazEnayet/toxicflow/releases/download/v1.6.0/toxicflow-1.5.0.crate) (source crate archive)

```sh
# Run the prebuilt binary
tar -xzf toxicflow-v1.6.0-linux-x86_64.tar.gz
./toxicflow --help

# Or install the prebuilt wheel
pip install toxicflow-1.5.0-cp312-cp312-manylinux_2_38_x86_64.whl
```

## What it includes

- **Streaming incremental engine**: Exact batch parity with `55.09x` speedup on 400k synthetic events (`129.2 ms` vs `7,119.9 ms`).
- **Sampling-boundary intermediates**: Single sequential pass persisting time-bar and volume-bar boundaries.
- **Parameter-sweep reuse**: `3.13x` speedup across 48 grid points (`63.9 ms` vs `200.3 ms`) with identical summaries.
- **Sequenced order-book reconstruction**: Transactional book sync, VPIN, rolling Kyle lambda, and order-flow imbalance exports.

## Build from source

```sh
cargo build --release
cargo test
```
