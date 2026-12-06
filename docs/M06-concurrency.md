# M6: Background sealing, compaction and concurrency

## Goal

Keep writes and searches running while segments are built and merged, bound memory when
writers outrun the builders, and prove the result correct under crashes and thread
interleavings.

## Design

- **Jobs** (`db/maintenance.rs`, D023). A seal or compaction runs in three steps:
  1. *begin*, under the locks and cheap: freeze the growing rows (they stay searchable as
     `Loc::Frozen`), or pick segments and copy their tombstones;
  2. *build*, with no engine lock: HNSW graph, segment file, payload indexes;
  3. *install*, under the locks: fsync the log, write tombstone files, replace the manifest
     (the commit point), then swap the new segment in. Rows deleted or replaced after *begin*
     become tombstones of the new segment.
- **Stable slots.** Segments live in `Vec<Option<SealedSegment>>`; a location names a slot, so a
  compaction that empties slots does not renumber the others.
- **Compaction policy** (`CompactionPolicy::plan`): rewrite segments with at least 30% of rows
  deleted (an empty one is just dropped), otherwise merge the 4 smallest segments of any size
  tier that holds 4 (tiers grow by 4x from the seal size), never above `max_segment_rows`.
- **Deferred deletion.** Replaced segment files are deleted only after the manifest commit and
  the in-memory swap; a crash before that leaves orphans the next open removes.
- **Background threads** (`db/worker.rs`, D025): a sealer and a compactor. With
  `background: false` everything runs inside the triggering call, which keeps the crash
  simulator deterministic.
- **Backpressure:** a writer whose collection holds `max_unsealed_rows` unsealed rows waits for
  the sealer.
- **`FsyncPolicy::Interval { millis }`:** acknowledged like `Never`, fsynced by the sealer on a
  timer.
- **Shutdown:** `Database::shutdown` stops the threads (finishing the job in progress), flushes,
  and refuses further writes. Dropping the last handle does the same.

## Tests

- Crash simulator: new actions begin seal and compaction jobs, interleave writes, drops and
  checkpoints, and finish the jobs later. 150 seeds per fsync policy pass. Two planted bugs
  (skipping the post-freeze tombstone file; skipping the log fsync before a compaction
  install) were both caught.
- `tests/concurrency.rs`: real threads (group writers, fillers with deletes, readers) check
  that a 10-point batch is never seen half-applied and no point is lost or duplicated, then
  shutdown and reopen. Plus a backpressure test and an `Interval` durability test.
- `tests/shuttle.rs` (D024): random and PCT schedules, 3,000 iterations clean; a planted
  remapping bug is found.
- Compaction policy unit tests (tiers, deleted-ratio rewrites, size cap).

## Measured

`bench/results/concurrent-50000x64.md`: 50k x 64 preloaded, then 100 batches of 1,000 points
while 2 readers search.

| sealing | points/s written | write p99 | search p50 |
|---|---|---|---|
| background | 4,245 | 6.6 s | 5.7 ms |
| inline | 1,033 | 24.6 s | 0.39 ms |

Background sealing writes 4x faster. Searches are slower meanwhile because up to 60k unsealed
rows are scanned exactly and the builders compete for the CPU. Write p99 is still seconds:
backpressure waits while a 20k-row HNSW build runs (about 3k rows/s single-threaded).

## Not done

- Lock-free (MVCC) snapshots for readers (D023).
- Parallel HNSW build, which would shorten backpressure waits (dropped with the M10 scope,
  D026).
