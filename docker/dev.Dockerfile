# Development and verification image for Vexa (see docs/DECISIONS.md D001).
FROM rust:1-bookworm
RUN rustup component add rustfmt clippy \
 && cargo install --locked cargo-deny cargo-audit \
 && rm -rf /usr/local/cargo/registry
WORKDIR /work
