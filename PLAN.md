# Vexa: Plan

Standalone vector database in Rust: embeddable library plus server, HNSW written from scratch, SIMD kernels,
mmap'd immutable segments, crash-safe WAL, filtered search with a query planner, and verified, measured results.

Status legend: `[ ]` todo, `[~]` in progress, `[x]` done. Measured results are recorded per milestone once runs exist.
No number goes here unless it came from a stored file under `bench/results/`.

## Environment

- Host: Windows 11. No Rust toolchain on the host and no general-purpose WSL distro (only `docker-desktop`).
- Build and verify inside the `vexa-dev` Docker image (`rust:1-bookworm` + rustfmt, clippy, cargo-deny, cargo-audit) via `scripts/dev.sh` / `scripts/dev.ps1` (D001).
- CI: GitHub Actions on Linux, macOS, Windows.

## Milestones

### M0 Workspace and CI (done)
- [x] `git init`, `.gitignore`, `rust-toolchain.toml`
- [x] Cargo workspace with 8 crates (`vexa-core`, `-index`, `-storage`, `-engine`, `-server`, `-cli`, `-bench`, `-sim`), empty stubs that compile
- [x] Shared `[workspace.lints]`: `unsafe_code = "deny"` + `#![forbid(unsafe_code)]` in 6 crate roots; opt-in only for `vexa-core::simd` and `vexa-storage::mmap` (D002)
- [x] `rustfmt.toml`, `clippy.toml`, `deny.toml`
- [x] Dev container (`docker/dev.Dockerfile`) and scripts (`scripts/dev.sh`, `dev.ps1`, `check.sh`)
- [x] `.github/workflows/ci.yml` (fmt, clippy, test, doc on 3 OSes; deny + audit) and `nightly.yml` skeleton
- [x] `README.md` skeleton, `docs/DECISIONS.md` (D001+), `docs/BUGS-CAUGHT.md`, `docs/M00-workspace.md`
- [x] Layering lint: `vexa-core`/`vexa-index` clippy.toml bans fs/net/clock (D003)
- [x] Quality gate green in container; commit `m0: ...`

### M1 Distance kernels and flat index (done)
- [x] `vexa-core`: `Metric` (l2 squared, dot, cosine via normalize-at-insert), error types, totally ordered `f32` wrapper
- [x] Kernels: scalar reference, chunked auto-vectorizable, explicit SIMD (AVX2+FMA, NEON) with one-time runtime dispatch (AVX-512: not done, see below)
- [x] 64-byte aligned row storage helper (padded dimension)
- [x] Differential proptests SIMD vs scalar (dims 1..=2048, zeros, denormals, large magnitudes), documented tolerance
- [x] `vexa-index::flat`: exact top-k with bounded max-heap, rayon for large scans
- [x] `vexa-bench`: fvecs/ivecs/bvecs readers, synthetic generators (uniform, clustered Gaussian), seeded
- [x] Criterion benches for dims 96/128/384/768/1536; scalar vs SIMD speedup stored in `bench/results/`
- [x] Miri on scalar/dispatch paths where supported; `docs/M01-kernels.md`; commit

### M2 HNSW in memory (sequential) (done)
- [x] Insert/search per Malkov & Yashunin with heuristic neighbour selection, seeded levels
- [x] Layer-0 contiguous slot array, sparse upper layers, epoch visited-set pool, own heaps
- [x] Invariant tests, recall vs flat, deterministic replay by seed
- [x] Borrowed `GraphRef` in the on-disk layout; search on it equals search on the in-memory graph
- [x] First recall vs `ef_search` curve (synthetic 100k x 128; SIFT1M deferred to M11: needs download)

### M3 Storage primitives and segment format (done)
- [x] `Fs` trait + `RealFs` + `fsutil`; CRC32C; bounds-checked codec
- [x] Sectioned container (aligned sections, per-section CRC, trailer written last)
- [x] Segment writer/reader with mmap (isolated unsafe) and in-memory regions
- [x] Zero-copy HNSW search on the mapped graph; `docs/FORMAT.md`
- [x] Exhaustive truncation and byte-flip detection tests; `vexa-cli verify` / `inspect`

### M4 WAL, manifest, crash-safe engine core (done)
- [x] WAL (rolling files, torn-tail handling) with group commit; fsync policies `Always` and `Never` (`Interval` moves to M6, D019)
- [x] Manifest protocol (atomic replace, replay floor), growing segment, seal/checkpoint, recovery with orphan cleanup (D015-D018)
- [x] Multiple collections, u64/string ids, JSON payloads, upsert-replaces, per-segment tombstone files (planned for M5, done here)
- [x] `vexa-sim` `SimFs` and crash-at-every-operation sweeps for both policies; mutation check of the tests
- [x] `docs/M04-wal-engine.md`, FORMAT (WAL, manifest, tombstones); B001 found and fixed

### M5 Full engine features (done)
- [x] Payload indexes (keyword incl. ranges, numeric, bool; durable `create_index`), filter language + parser (D020, D021)
- [x] Query planner with estimates (exact count, superset bound, sample): brute force vs widened filtered HNSW, fallback, explain output (D022)
- [x] Filtered-search tests against brute force at many selectivities; index-vs-evaluator property test; crash sweeps include indexes
- [x] Filtered benchmark (`vexa-bench filtered`); B002 and B003 found and fixed; `docs/M05-filters-planner.md`

### M6 Concurrency, background workers, compaction
- [x] Seal and compaction jobs built outside the locks (D023), sealer and compactor threads (D025), size-tiered compaction, deferred file deletion, backpressure, `Interval` fsync, shutdown
- [x] Crash sweeps with interleaved jobs, real-thread tests, shuttle schedule tests (D024); concurrent benchmark; `docs/M06-concurrency.md`

### Simplified finish (D026: the owner asked for a simple remaining scope)
- [x] REST server (`crates/vexa-server`, axum; JSON, no gRPC/metrics/tracing), endpoint tests, clean shutdown on SIGTERM
- [x] CLI (list, create, drop, index, insert, search, get, info, checkpoint, verify, inspect); data-directory lock shared with the server
- [x] `Dockerfile` (multi-stage, non-root) and `docker-compose.yml`; restart-and-persist smoke test passed
- [x] Movie-search demo (`demo/`): 68 movies, loader, stdlib web app, MiniLM embeddings offline or a built-in fallback
- [x] README, `docs/GUIDE.md`, `docs/INTERVIEW.md`, `docs/BENCHMARKS.md`

Dropped (D026): SQ8 quantization (M7), observability and gRPC (M8), fuzzing/Miri hardening (M9),
performance milestone (M10), public datasets and hnswlib comparison (M11).

### Stretch (in order)
- [ ] Hybrid BM25 + RRF
- [ ] PQ with ADC
- [ ] Async primary-replica replication (eventual, no failover)
- [ ] Sharding by collection with router
- [ ] Streaming upserts, multi-vector, sparse vectors

## Measured results

- M0: no performance-relevant code; nothing measured.
- M1 (`bench/results/kernels.json`, i5-1240P in Docker/WSL2, one pinned CPU): AVX2+FMA vs scalar
  reference, cache-hot rows: 4.7x-5.7x at dim 96, 6.6x-8.0x at 128, ~9.8x at 384, ~10.9x at 768,
  11.7x-12.2x at 1536; streaming a 16 MiB pool: 2.3x-3.6x (memory bound). Final numbers are
  re-measured on a quiet machine in M11.
- M2 (synthetic clustered 100k x 128, M=16, efc=200, machine under other load): build 30.5 s;
  recall@10 0.995 at ef=64 (6.1k QPS single thread, p99 256 us), 0.999 at ef=128.
- M4: crash sweeps, 200 seeds: 76,806 (`Always`) + 69,840 (`Never`) crash points, all passing
  (after fixing B001, which the 40-seed sweep found). No performance numbers (fsync
  throughput and recovery time are M11).
- M5 (`bench/results/filtered-100000x64.md`, 100k x 64, 2 segments, k=10, ef=64, one thread):
  unfiltered 5.1k QPS, recall@10 0.998; indexed filter at 0.1% selectivity 44.8k QPS and at 1%
  19.2k QPS, recall 1.0 (brute-force plans); at 50% 1.8k QPS, recall 1.0 (filtered HNSW);
  unindexed selective filters ~30 QPS (JSON parse per row).
- M6 (`bench/results/concurrent-50000x64.md`): background sealing writes 4.2k points/s vs 1.0k
  inline while 2 readers search; search p50 5.7 ms vs 0.39 ms (unsealed rows scanned exactly).
  Crash sweeps with interleaved jobs: 150 seeds per policy pass.

## Not done

- CI workflows have not run yet: nothing is pushed (rule 7). They run on the first push.
- AVX-512 kernels (optional): the development CPU has no AVX-512, so they could not be tested or
  measured.
