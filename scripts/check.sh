#!/usr/bin/env bash
# Quality gate (PLAN.md / engineering rule 6). Run inside the dev container or on CI.
#   scripts/check.sh          fmt, clippy, test, doc
#   scripts/check.sh --full   plus cargo deny and cargo audit
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$*"; }

step "cargo fmt --check"
cargo fmt --all -- --check
step "cargo clippy (-D warnings)"
cargo clippy --workspace --all-targets --locked -- -D warnings
step "cargo test"
cargo test --workspace --locked
step "shuttle schedule tests (engine locks swapped for shuttle's)"
cargo clippy -p vexa-engine --features shuttle --all-targets --locked -- -D warnings
cargo test -p vexa-engine --features shuttle --test shuttle --release --locked
step "cargo doc (warnings are errors)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

if [[ "${1:-}" == "--full" ]]; then
  step "cargo deny"
  cargo deny --all-features check
  step "cargo audit"
  cargo audit
fi
printf '\nquality gate: OK\n'
