# M1: Distance kernels and flat index

## Goal

Correct and fast distance computation for `l2`, `cosine` and `dot`; exact top-k search as the
reference for everything that follows; dataset I/O and synthetic data so nothing needs downloads.

## Design

- **Metrics** (`vexa-core::metric`): internally a distance, smaller is closer: squared L2,
  `-dot`, `1 - dot` on unit vectors for cosine (vectors normalized at insert, norm in f64).
  Input validation (dimension, finite values) at the boundary (D007).
- **Kernels** (`vexa-core::simd`, the only unsafe module in the crate, D002):
  - `scalar`: one accumulator; the reference.
  - `autovec`: 8 independent accumulators over fixed-size chunks (`as_chunks::<8>`), which the
    compiler vectorizes for the baseline target (SSE2 / NEON).
  - `avx2-fma`: four 8-wide FMA accumulators (32 floats per iteration) to hide FMA latency, then
    single-register steps, then a scalar tail.
  - `neon` (aarch64): four 4-wide FMA accumulators, same structure.
  - Dispatch: `simd::best()` detects CPU features once (`OnceLock`) and returns a static
    `Kernels` table of function pointers, stored in `Distance`. The AVX2 table is reachable only
    through functions that check `is_x86_feature_detected!`; that is the safety invariant.
  - `prefetch(row)` hints the first two cache lines of the next candidate (used by HNSW).
- **Aligned rows** (`vexa-core::vectors`): rows padded to 16 floats and 64-byte aligned (D009),
  behind the `VectorView` trait so indexes run unchanged over mmap'd segments later.
- **Top-k** (`vexa-core::ord`): `OrdF32` total order, `Neighbor` (distance then id), bounded
  max-heap `TopK` with merge.
- **Flat index** (`vexa-index::flat`): `exact_top_k` scans with an optional filter; at
  32,768+ rows it splits across rayon with per-task `TopK`s merged at the end. Results are
  identical to the sequential scan (tested), because ties break by id.
- **Bench crate**: fvecs/ivecs/bvecs readers and writers, host metadata, a JSON+markdown report
  writer, `vexa-bench kernels` and `vexa-bench ground-truth`.

## Files

`crates/vexa-core/src/{lib,error,metric,ord,rng,vectors,synth}.rs`,
`crates/vexa-core/src/simd/{mod,scalar,autovec,x86,neon,tests}.rs`,
`crates/vexa-core/benches/kernels.rs`, `crates/vexa-index/src/{lib,flat,recall}.rs`,
`crates/vexa-bench/src/{lib,io,env,report,kernels}.rs`, `crates/vexa-bench/src/bin/vexa-bench.rs`,
`scripts/miri.sh`, `bench/get_datasets.sh`, `bench/hdf5_to_vecs.py`.

## Tests

- Differential property test: every runnable kernel set vs scalar, 256 random cases, dimensions
  1 to 2048, components mixing normal values, zeros, denormals and magnitudes up to 1e15, with
  the error-analysis tolerance of D008. Deterministic test of every dimension 0 to 130 (all tail
  lengths); known values; mismatched lengths; dispatch.
- Flat index vs an independent f64 brute force with full sort (exact id equality); parallel vs
  sequential exact equality above the parallel threshold; all kernel sets give the same ids;
  filters, `k = 0`, `k > n`, empty index, every metric.
- RNG determinism, moments of the Gaussian, shuffle is a permutation; aligned storage alignment
  and zero padding; fvecs/ivecs/bvecs round trips and malformed-file errors.
- **Miri** (`scripts/miri.sh`): `simd` and `vectors` tests under Miri twice, once with baseline
  target features and once with `+avx2,+fma` so the intrinsic path is interpreted too.
- **NEON**: `vexa-core` and `vexa-index` tests run under arm64 emulation
  (`docker run --platform linux/arm64`), plus `clippy --target aarch64-unknown-linux-gnu`.
  macOS CI (Apple Silicon) runs them natively.

## How to verify

```sh
scripts/dev.sh scripts/check.sh
scripts/dev.sh scripts/miri.sh
scripts/dev.sh bash -c 'cargo build --release -p vexa-bench && taskset -c 2 target/release/vexa-bench kernels'
```

## Measured results

From `bench/results/kernels.json` (i5-1240P, Docker Desktop on WSL2, pinned to one CPU, release
build). Speedup of `avx2-fma` over `scalar`, nanoseconds per distance call in parentheses:

See `bench/results/kernels.md` for the full table (both ops, all three kernel sets, both pools).
Summary written after the final run is in PLAN.md.

## Known limitations

- AVX-512 kernels are not implemented (optional in the spec; the development CPU has no AVX-512,
  so they could not be measured).
- The scalar reference is latency-bound by design (one accumulator), so "speedup vs scalar"
  overstates the gain over a sensible non-SIMD loop; `autovec` is that sensible loop and is
  reported alongside.
- Numbers come from a VM on a hybrid (P/E core) laptop CPU and are noisy; see D011.
