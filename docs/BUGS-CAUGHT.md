# Bugs caught

Real bugs found during development, especially by the crash simulator, property tests, fuzzing
and Miri. Each entry: symptom, root cause, fix, and the test that now guards it.

## B001: Recovery refused to open after a crash while creating a WAL file (found in M4 by the crash simulator)

- **Symptom:** a 40-seed crash sweep (`VEXA_CRASH_SEEDS=40`) failed at seed 15, crash at
  filesystem op 8: `corrupt file /db/wal-0000000000000001.log: bad header`. The 6-seed default
  sweep had passed.
- **Root cause:** the crash hit the fsync of a new WAL file's header. The simulator kept a torn,
  garbled prefix of the unsynced header. Replay treated a short header in the last file as a
  torn write but a full-length garbled header as corruption, although both mean the same thing:
  the header is fsynced before any record is written, so no record in that file was ever
  acknowledged.
- **Fix:** replay removes the last WAL file when its header is short or invalid **and** no
  valid record follows it; a valid record after a bad header is still reported as corruption
  (bit rot, not a torn write). The file is removed rather than truncated to zero bytes, so a
  zero-length file can never end up in the middle of the log. (commit `m4: ...`)
- **Guarded by:** `wal::tests::header_only_and_torn_header` (both cases), and the crash sweeps
  in `crates/vexa-sim/tests/crash.rs`.

## B002: Every search on a sealed segment re-validated the whole graph (found in M5 by the filtered-search benchmark)

- **Symptom:** the first `vexa-bench filtered` run (100k x 64, two sealed segments) took
  1.27 ms median for a filter matching 0.1% of points through an index, although the plan
  computed only 112 distances; filters matching every point took about 2.5 ms. (Numbers from
  the console output of that run; its result file was overwritten by later runs.)
- **Root cause:** `Segment::graph()` built its zero-copy `GraphRef` with the validating
  constructor, which walks every node's level and every layer-0 neighbour count:
  O(nodes x M0) per call, and each segment search called it twice. The M2 and M3 benchmarks
  searched the in-memory graph, so they never exercised this path.
- **Fix:** the graph is validated once when the segment is opened; `graph()` rebuilds the view
  with `GraphRef::revalidated` in O(1) (safe code; malformed input could only panic). The same
  query now takes about 22 us median (`bench/results/filtered-100000x64.md`).
- **Guarded by:** the filtered benchmark (no automated timing test: timing assertions are flaky
  on a shared machine).

## B003: A no-op catalog call was not a durability barrier (found in M5 by the crash simulator)

- **Symptom:** the `Never`-policy crash sweep failed at seed 1, crash point 68: after
  recovery, writes acknowledged before a `create_index` call were missing.
- **Root cause:** `create_index` on an already-indexed field returned before logging, so it
  skipped the fsync that every other catalog call performs. The model (and the documented
  contract) treated every successful catalog call as making earlier writes durable.
- **Fix:** catalog calls that change nothing still fsync the log and apply pending writes.
- **Guarded by:** the crash sweeps (`CreateIndex` is now part of the workload).

## B004: A long merge starved sealing and stalled writers for 63 s (found in M6 by the concurrent benchmark)

- **Symptom:** with background sealing, the slowest upsert batch took 63 s, worse than sealing
  inline.
- **Root cause:** one worker thread ran seals and compactions in turn. While it rebuilt an 80k-row
  merged segment, the growing segment reached the backpressure limit and writers waited for the
  whole merge.
- **Fix:** separate sealer and compactor threads with separate locks (D025). Slowest batch
  dropped to 16 s, bounded by one seal's HNSW build.
- **Guarded by:** `vexa-bench concurrent` (`bench/results/concurrent-50000x64.md`).

<!-- Template
## B001: <short title> (found in Mnn by <test / tool>)
- **Symptom:**
- **Root cause:**
- **Fix:** (commit)
- **Guarded by:**
-->
