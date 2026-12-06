#!/usr/bin/env bash
# Miri over the modules that contain unsafe code (D002). Run inside the dev container.
# AVX2/FMA are enabled at compile time so Miri executes (and checks) the x86 intrinsic path too.
set -euo pipefail
cd "$(dirname "$0")/.."
export MIRIFLAGS="${MIRIFLAGS:-}"
# Keep the Miri sysroot cache in target/ (a persistent volume in the dev container): built once.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PWD/target/.cache}"
echo "==> miri: vexa-core (baseline target features)"
cargo +nightly miri test -p vexa-core --lib -- simd:: vectors::
echo "==> miri: vexa-core (+avx2,+fma)"
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo +nightly miri test -p vexa-core --lib --target-dir target/miri-avx2 -- simd:: vectors::
