FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY bindings/python ./bindings/python

RUN cargo build --release --locked

RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir "maturin>=1.7,<2.0" && \
    cd bindings/python && \
    /opt/venv/bin/maturin build --release --out /wheels

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/toxicflow /usr/local/bin/toxicflow
COPY --from=builder /wheels/*.whl /tmp/
RUN pip3 install --no-cache-dir --break-system-packages /tmp/*.whl && rm -f /tmp/*.whl

ENTRYPOINT ["toxicflow"]
CMD ["--help"]
