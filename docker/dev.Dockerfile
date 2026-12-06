# Development and verification image for Vexa (see docs/DECISIONS.md D001).
FROM rust:1-bookworm
RUN rustup component add rustfmt clippy \
 && cargo install --locked cargo-deny cargo-audit \
 && rm -rf /usr/local/cargo/registry
WORKDIR /work
# Cross-check the NEON kernels (aarch64) and run Miri on the unsafe modules (nightly only).
RUN rustup target add aarch64-unknown-linux-gnu \
 && rustup toolchain install nightly --profile minimal --component miri,rust-src \
 && cargo +nightly miri setup >/dev/null 2>&1 || true
