# Design decisions

Each entry: decision, alternatives considered, and why. Numbered in the order made.

## D001: Develop and verify in a Docker `rust:1-bookworm` container

- **Decision:** All builds, tests, Miri, fuzzing and benchmarks run in `vexa-dev`
  (`docker/dev.Dockerfile`: `rust:1-bookworm` + rustfmt, clippy, cargo-deny, cargo-audit),
  started through `scripts/dev.sh` / `scripts/dev.ps1`. `target/` and the cargo registry
  live in named Docker volumes, not the bind mount.
- **Alternatives:** an Ubuntu WSL2 distro; native Windows toolchain.
- **Why:** The host has Docker but no Rust toolchain and no general-purpose WSL distro. A
  container gives a reproducible Linux environment matching CI's Linux job. Keeping `target/`
  off the Windows bind mount avoids very slow builds and mixing Windows and Linux artifacts.
- **Cost:** Docker Desktop on Windows runs a VM. Benchmark results produced there are labelled
  as such; headline numbers should come from native Linux where possible.

## D002: Unsafe-code policy

- **Decision:** Workspace lint `unsafe_code = "deny"`. Every crate except `vexa-core` and
  `vexa-storage` also declares `#![forbid(unsafe_code)]` at its root, which cannot be
  overridden. In those two crates exactly one module each may opt in with
  `#[allow(unsafe_code)]`: `vexa-core::simd` (intrinsics behind runtime CPU detection) and
  `vexa-storage::mmap` (memory mapping). `clippy::undocumented_unsafe_blocks` and
  `clippy::multiple_unsafe_ops_per_block` are `deny`, so every unsafe operation sits in its own
  block with a `// SAFETY:` comment. `unsafe_op_in_unsafe_fn` is `deny`.
- **Alternatives:** `forbid` workspace-wide (then no module can opt in at all, because `forbid`
  cannot be relaxed by an inner `allow`); a separate tiny crate per unsafe module.
- **Why:** `deny` + module-level `allow` keeps the unsafe surface to two named modules that can be
  grepped, reviewed, differential-tested against safe code, and run under Miri. A reviewer can
  verify the policy with `grep -rn "allow(unsafe_code)" crates/`.

## D003: Layering enforced by clippy, not just convention

- **Decision:** `vexa-core` and `vexa-index` carry their own `clippy.toml` that disallows
  `std::fs`, `std::net` types and functions, and `SystemTime::now` / `Instant::now`.
- **Alternatives:** convention plus code review only.
- **Why:** The rule "core and index never do I/O, and core logic never reads the wall clock"
  is what makes the index deterministic and testable without a filesystem. A lint makes it a
  build failure instead of a review comment. (Clippy reads the `clippy.toml` nearest the crate,
  so those files repeat the workspace settings.)

## D004: Toolchain pin, edition, profiles

- **Decision:** `rust-toolchain.toml` pins `1.100.1` (the version in `rust:1-bookworm` at project
  start), edition 2024, resolver 3. Release profile: `lto = "thin"`, `codegen-units = 1`,
  `debug = "line-tables-only"` (symbols for flamegraphs without bloating the binary).
- **Alternatives:** floating `stable`.
- **Why:** Benchmarks and clippy results must be reproducible; a floating toolchain changes
  codegen and lints underneath stored results. Bumping is a deliberate commit.

## D005: No third-party dependencies in M0

- **Decision:** The M0 skeleton uses only path dependencies between workspace crates. Each external
  crate is added in the milestone that first needs it, after checking its latest version, and
  recorded here.
- **Why:** Rule 11 (few, well-known crates, each justified when added).

## D006: License

- **Decision:** MIT.
- **Why:** Simple and permissive for a portfolio project. Easy to change while there are no
  outside contributors.

## D007: Distances are "smaller is closer"; validation rejects NaN/inf; total order in heaps

- **Decision:** Internally every metric is a distance: squared L2, `-dot`, and `1 - dot` on
  normalized vectors for cosine. User-facing scores are derived (`Metric::score`). Every vector
  is validated (dimension, finite components) at insert and query time. Heaps order with
  `f32::total_cmp` through `OrdF32`, with ties broken by id.
- **Alternatives:** per-metric comparison direction; `partial_cmp().unwrap()`.
- **Why:** One direction means one heap type and one search routine. Rejecting non-finite input
  at the boundary means NaN can't reach a distance in the first place; the total order makes a
  NaN that slipped through harmless instead of a panic. Id tie-breaks make results deterministic,
  which the parallel-vs-sequential flat scan test depends on.

## D008: Kernel layers, dispatch and tolerance

- **Decision:** Three layers: `scalar` (reference, one accumulator), `autovec` (8 accumulators
  in fixed chunks, vectorized by the compiler for the baseline target), and explicit SIMD
  (`avx2-fma` with 4×8-wide accumulators; `neon` with 4×4-wide). The best set is chosen once
  (`OnceLock`) and stored as function pointers inside `Distance`. AVX-512 is not implemented (see
  "Not done" in PLAN.md). The differential test tolerance is `2(n+2)·ε·Σ|terms|` (computed in
  f64) plus `f32::MIN_POSITIVE`: the standard bound for two summation orders of the same terms.
- **Alternatives:** `std::simd` (still unstable); a SIMD crate such as `pulp` or `wide`;
  per-call feature detection; a fixed absolute/relative tolerance.
- **Why:** Hand-written intrinsics are part of the project's point and keep the unsafe surface
  small and reviewable. A runtime-detected function pointer lets one binary use AVX2 where
  available without compiling the whole crate for AVX2 (which would crash on older CPUs). A
  tolerance derived from floating-point error analysis neither hides real bugs (as a loose
  constant would) nor flakes on large dimensions (as a tight constant would).

## D009: Row layout: 64-byte aligned, stride padded to 16 floats

- **Decision:** `AlignedVectors` stores rows with a stride of `ceil(dim/16)*16` floats in a
  buffer of 64-byte aligned lines (`bytemuck`, no unsafe). Kernels read only `dim` floats.
- **Alternatives:** tight packing (`dim` stride); padding queries too and running kernels over
  the padded length.
- **Why:** Aligned row starts mean aligned loads and no row straddling an extra cache line. The
  same layout is used on disk, so mmap'd segments are searched without copying. Padding costs
  nothing for common dimensions (96, 128, 384, 768, 1536 are multiples of 16); for GloVe-100 it
  costs 12%. Using only `dim` floats avoids allocating a padded copy of every query.

## D010: Deterministic RNG and synthetic data live in `vexa-core`

- **Decision:** `SeededRng` wraps `rand_chacha::ChaCha8Rng` (only `rand_core` traits, no `rand`
  dependency). Uniform and clustered-Gaussian generators are in `vexa_core::synth`.
- **Why:** Index tests (in `vexa-index`, which may not depend on the bench crate) need data, and
  generating numbers is pure computation. ChaCha8 gives the same stream on every platform, so a
  failing seed reproduces anywhere.

## D011: Benchmark method for kernels

- **Decision:** `vexa-bench kernels` reports a *hot* pool (32 rows, L1/L2 resident: compute
  bound) and a *cold* pool (16 MiB: streaming). Kernel sets are interleaved within each round of
  31 timed passes; median reported; the run is pinned to one CPU with `taskset`.
- **Why:** The first, naive version (one kernel set at a time, one cold pool, unpinned) produced
  incoherent numbers (SIMD measured *slower* than scalar at dim 128) on this hybrid P/E-core CPU
  inside a VM. Interleaving cancels drift; pinning avoids migrations between core types; two
  pools separate "how fast is the kernel" from "how fast is memory", which matter for different
  questions (graph search touches scattered rows that are often cached; flat scans stream).

## D012: HNSW structure and search choices

- **Decision:** Layer 0 as one contiguous slot array (`M0 + 1` u32 per node), upper layers as
  small per-node arrays in memory and CSR on disk; levels as `u8`; search generic over a
  `GraphLinks` trait; epoch-stamped visited set in thread-local scratch; filters restrict
  results but not traversal; seeded shuffled insertion; `extend_candidates` and `keep_pruned`
  off by default.
- **Alternatives:** `Vec<Vec<u32>>` per node and level (one allocation and one pointer chase per
  neighbour list); a `HashSet` visited set (allocation and hashing per query); a pool of visited
  sets behind a mutex (contention); skipping non-matching nodes during traversal (disconnects
  the graph under selective filters).
- **Why:** Layer 0 holds all nodes and almost all search time, so it gets the cache-friendly
  layout; upper layers hold ~1/M of the nodes per level and are not worth the complexity. The
  trait lets the mmap'd graph use the same search code. Thread-local scratch has no contention
  and no per-query allocation. The paper's heuristic options are available but off, as in
  hnswlib, because recall without them already met the target (M02 doc).

## D013: Directory fsync on Windows

- **Decision:** `fsutil::sync_dir` is a no-op on Windows.
- **Why:** `std` cannot open a directory handle on Windows, and NTFS journals metadata, so a
  completed rename is durable once the file data is flushed. The crash simulator models POSIX
  semantics (the stricter case); Windows durability is documented as best effort.

## D014: Little-endian only

- **Decision:** On-disk formats are little-endian and read zero-copy by casting bytes to
  `&[f32]` / `&[u32]`; `vexa-core` refuses to compile on big-endian targets.
- **Why:** Every target in scope (x86-64 and aarch64 on Linux, macOS, Windows) is
  little-endian. Byte-swapping on read would defeat zero-copy search for no practical benefit.

## Dependencies added in M1

| Crate | Version | Used for |
|---|---|---|
| `bytemuck` | 1.25 | safe casts between aligned lines and `f32` slices |
| `rand_chacha` | 0.10 | seeded ChaCha8 RNG |
| `thiserror` | 2.0 | error enums |
| `rayon` | 1.12 | parallel flat scans |
| `serde`, `serde_json` | 1.0 | benchmark result files |
| `clap` | 4.6 | `vexa-bench` arguments |
| `proptest` (dev) | 1.12 | differential property tests |
| `criterion` (dev) | 0.8 | local kernel benchmarks |
| `tempfile` (dev) | 3.27 | I/O tests |
| `hdrhistogram` | 7.5 | latency percentiles (M2) |
| `memmap2` | 0.9 | read-only maps of sealed segments (M3) |
| `crc32c` | 0.6 | section, WAL and manifest checksums (M3) |

## D015: One WAL, global sequence numbers, group commit

- **Decision:** One log for the whole database. Every operation gets a global sequence number
  under the `wal` mutex, which also holds the catalog that writes are validated against. Under
  `FsyncPolicy::Always` a writer appends, then takes the `sync` mutex: the first one there
  fsyncs everything logged so far (outside the `wal` mutex) and applies all covered ops to the
  in-memory state in sequence order; writers its fsync covered find their sequence already
  durable and return. A write becomes visible only once it is durable.
- **Alternatives:** a WAL per collection (more files, more fsyncs, catalog ops need a second
  log); a dedicated fsync thread with a channel (one more thread and hand-off latency, same
  batching); applying before the fsync (readers could observe writes that a crash then loses).
- **Why:** One mutex hand-off gives batching without a thread. Applying in sequence order under
  `sync` keeps the in-memory state equal to a prefix of the log, which is what the crash tests
  check. Lock order is always `sync` -> `wal` -> `state`.

## D016: Checkpoint protocol and replay floor

- **Decision:** A checkpoint (seal) holds `sync` and `wal`, fsyncs the log, writes new segment
  files and changed tombstone files (each durable and renamed into place), then writes the
  manifest, then installs the new state, starts a new WAL file and deletes WAL files below
  `min(manifest.seq, min persisted_upto)`. Recovery opens what the manifest references,
  replays the WAL above that floor (skipping catalog ops `<= seq` and data ops `<=` their
  collection's `persisted_upto`), deletes unreferenced files, and starts a new WAL file.
- **Alternatives:** per-segment WAL ranges (the segment's `min_seq`/`max_seq` are kept in the
  file for diagnostics, but a collection-level watermark is simpler because tombstones change
  old segments); ARIES-style redo/undo (no in-place updates exist, so redo-only suffices).
- **Why:** The manifest rename is the single commit point; everything written before it is
  invisible until it lands and is garbage afterwards if it does not. Replay is idempotent, so a
  crash anywhere leaves a state that is a prefix of the log.

## D017: I/O errors poison the database

- **Decision:** Any failed append, fsync, segment, tombstone or manifest write marks the
  database read-only: later writes fail with `unavailable` until it is reopened (which runs
  recovery). Reads keep working.
- **Why:** After a failed fsync Linux may drop the dirty pages and report success on a retry
  ("fsyncgate", PostgreSQL 2018), so retrying can silently lose acknowledged data. After a
  failed manifest rename the on-disk state is unknown. Reopening re-derives the truth from
  disk.

## D018: Tombstones in per-segment files, ahead of the manifest

- **Decision:** Deletes and replacements of sealed points set a bit in an in-memory bitset per
  segment; checkpoints write changed bitsets to `seg-<id>.del` before the manifest. The
  manifest stores each segment's deleted count; at open the file must have at least that many.
- **Alternatives:** bitsets inside the manifest (rewritten in full on every checkpoint, so
  manifest size grows with deletions); delete records only in the WAL (the floor could never
  pass a delete of an old segment).
- **Why:** Segments stay immutable, a checkpoint rewrites only the bitsets that changed, and the
  ahead-but-never-behind rule makes the crash window between the two writes harmless.

## D019: Synchronous seal and no interval fsync in M4

- **Decision:** In M4 the seal (HNSW build plus file writes) runs on the writer that crosses the
  threshold, holding the write lock; searches continue. `FsyncPolicy` has `Always` and `Never`;
  a time-based policy needs a background thread and is deferred to M6 with the other workers.
- **Why:** Get the durability protocol right and tested before adding concurrency. M6 moves
  sealing to a background worker (writes continue into a new growing segment) and adds
  `Interval`.

## Dependencies added in M4

None. (`serde_json` and `rayon` were already workspace dependencies; the engine now uses them
for payloads.)

## D020: Filter language and semantics

- **Decision:** A small text syntax (`AND`/`OR`/`NOT`, comparisons, `IN [...]`, `EXISTS`,
  dotted paths) parsed by a hand-written recursive-descent parser into a `Filter` tree, which
  also has a canonical `Display` form (parse(display(f)) == f, property-tested). Comparisons on
  arrays match if any element matches; `a != v` is `NOT (a = v)` and so matches missing
  fields; numbers compare as `f64`; comparisons across types are false; booleans only support
  `=`/`!=`; `EXISTS` is false for null and empty arrays. Limits: 8 KiB of text, depth 32,
  1024 `IN` values.
- **Alternatives:** a JSON filter object only (verbose for humans and tests; the server can map
  JSON onto the same tree later); a parser generator (a dependency for a 300-line grammar);
  SQL-like three-valued logic for missing fields (surprising for `NOT`).
- **Why:** One evaluator defines the semantics, and indexes are tested against it: for random
  filters and payloads, an index's exact answer must equal the evaluator's and a superset
  answer must contain it.

## D021: Payload indexes in memory, rebuilt at open

- **Decision:** Keyword (B-tree map of string to rows), numeric (sorted `(f64, row)` pairs) and
  bool (two bitsets) indexes per sealed segment, built from the segment's payloads when it is
  sealed or opened and when an index is created. The growing segment keeps parsed payloads and
  is always scanned. Index definitions are catalog ops (WAL op 5, manifest v2).
- **Alternatives:** persist index sections in segment files (faster open, more format and
  verification work); a global index across segments (must be updated on seal and compaction).
- **Why:** Segment-local indexes follow the segment's lifecycle with no extra consistency
  protocol. Open cost is one JSON parse per row for collections with indexes; persisting them
  is a possible M10 optimization if open time matters.

## D022: Planner cost model and safety net

- **Decision:** Per sealed segment: count matches exactly from indexes when every part of the
  filter is indexed, take an index superset as an upper bound when only some `AND` parts are,
  and otherwise sample 256 rows chosen by a golden-ratio sequence. Brute force costs one
  distance per matching row plus a predicate check per examined row without an exact index; a
  filtered walk with beam `ef / selectivity` (capped at 4096) costs 12 node visits per unit of
  beam, at most the whole segment, at 4 units per visit plus the predicate. Constants come from
  M2 and the first M5 benchmark run. If a walk returns fewer than `k` results while more may
  exist, the segment is answered by brute force (`fallback`).
- **Alternatives:** a fixed selectivity threshold (ignores segment size and index exactness);
  ACORN-style filtered graph traversal (better for very selective unindexed filters, but a
  different graph build); evenly strided sampling (aliases with periodic data: a filter on
  `row % 10` sampled every 40 rows reads 100%, which the first version of the test caught).
- **Why:** The cost model is simple enough to show in `explain` output and is calibrated on
  measurements; the fallback means a wrong estimate costs time, never results.

## Dependencies added in M5

None new to the workspace; `vexa-engine` now uses `serde` (derive) for explain output, and
`vexa-bench` depends on `vexa-engine`, `vexa-storage` and `tempfile`.

## D023: Shared lock for reads, segment builds outside the locks (instead of arc-swap)

- **Decision:** Searches hold a shared read lock on the in-memory state for the length of a
  search. Writes take the write lock only to apply an operation (microseconds). Seal and
  compaction jobs do their expensive part (HNSW graph, segment file) holding no engine lock:
  they *begin* under the locks (freeze the growing rows, or snapshot segments and their
  tombstones), *build* outside them, and *install* under them, reconciling deletions made in
  between as tombstones of the new segment.
- **Alternatives:** arc-swap snapshots of immutable state (the M6 plan line). The growing
  segment and tombstones change on every write, so lock-free snapshots would need per-row
  insert/delete sequence numbers (MVCC) to keep upsert batches atomic for readers. That is a
  larger change than M6 justified.
- **Why:** Batch atomicity comes for free (an op applies under one write lock), and the long
  work no longer blocks anyone. Cost: a writer can wait for one in-flight search. Measured in
  `bench/results/concurrent-50000x64.md`.

## D024: Shuttle via a lock-type switch

- **Decision:** The engine imports its `Mutex`, `RwLock`, `Condvar` and `thread` from
  `crate::sync`, which re-exports std's or, under the `shuttle` feature, shuttle's. The
  schedule tests (`tests/shuttle.rs`) run writers, a reader, a checkpointing thread and the
  background threads on `SimFs` under random and PCT schedulers.
- **Alternatives:** loom (exhaustive but needs every primitive modelled and small state spaces);
  only real-thread stress tests (kept too, but they explore few interleavings).
- **Why:** Shuttle finds interleaving bugs probabilistically with no changes to engine logic. A
  planted remapping bug was found in under 300 iterations.

## D025: Separate sealer and compactor threads

- **Decision:** Two background threads. The sealer seals full growing segments (and runs the
  `Interval` fsync), the compactor merges segments. They use separate locks.
- **Alternatives:** one worker doing both (the first version).
- **Why:** The first concurrency benchmark showed a writer stalled 63 s: the single worker was
  rebuilding an 80k-row merged segment while the growing segment hit the backpressure limit.
  With separate threads a seal never waits for a merge.

## D026: Simpler scope from M7 on

- **Decision:** The owner asked for the rest of the project to stay simple. M0 to M6 stay as
  they are. The remaining work is a REST server (no gRPC, metrics or tracing), a small CLI, a
  Dockerfile, a movie-search demo with a loader script and one web page, one benchmark, and
  beginner-friendly docs. SQ8 quantization, fuzzing, Miri, the performance milestone, public
  benchmark datasets and the hnswlib comparison are dropped.
- **Why:** A finished, demonstrable project the owner can explain matters more than further
  depth.

## Dependencies added in M6

- `shuttle` 0.9 (optional, `vexa-engine` feature `shuttle`): schedule-exploration testing (D024).
- `vexa-sim` as a dev-dependency of `vexa-engine` (the shuttle tests run on `SimFs`).

## D027: REST server on axum, demo on the Python standard library

- **Decision:** `vexa-server` uses axum on tokio. Database calls run on tokio's blocking pool,
  because a write can wait for an fsync. The demo web app and Vexa client use only the Python
  standard library. Embeddings come from `sentence-transformers` when it and the model are
  already installed (loaded with `HF_HUB_OFFLINE=1`, so nothing is downloaded), with a
  built-in word-hashing fallback.
- **Alternatives:** a hand-written HTTP server (more code to get wrong); Flask or FastAPI for
  the demo (an extra install for a few dozen lines).
- **Why:** The smallest set of dependencies that still gives a correct, production-shaped
  server. The demo runs on any machine with Python.

## Dependencies added for the simplified finish

`axum` 0.8, `tokio` 1.54 (rt-multi-thread, macros, net, signal), and for tests `tower` 0.5
(util) and `http-body-util` 0.1; clap's `env` feature in `vexa-server`. Versions checked with
`cargo search`.
