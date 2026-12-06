# M4: WAL, manifest, crash-safe engine core

## Goal

A database you can kill at any instant: every acknowledged write survives (under
`FsyncPolicy::Always`), nothing is ever half-applied, and recovery always succeeds. Proven by
crashing a simulated filesystem at every single mutating operation of randomized workloads.

## Design

- **WAL** (`vexa-storage::wal`): records `[len][crc32c][seq][op][payload]` in files named by
  their first sequence number. Rolls by size and at every checkpoint. Replay truncates a torn
  tail (or removes a torn new file, B001) only in the last file; damage anywhere else is
  corruption.
- **Ops** (`vexa-engine::ops`): create/drop collection, upsert batch, delete batch. Batches are
  one record, so they apply atomically. Vectors are logged already prepared, so replay is
  bit-exact.
- **Write path and group commit** (D015): sequence assignment, validation against the catalog
  and append happen under one mutex; the first writer to reach the `sync` mutex fsyncs
  everything appended so far and applies it in order; writers covered by that fsync return
  without their own. Writes are visible only once durable. `FsyncPolicy::Never` applies at
  append time and fsyncs on `flush`, checkpoints and catalog changes.
- **State:** per collection, a growing segment (append-only rows + deleted flags, searched
  exactly), sealed segments (M3 files, HNSW searched in place) with a tombstone bitset each, and
  an id map `PointId -> location`. Upsert of an existing id tombstones the old row.
- **Checkpoint / seal** (D016): fsync the log, write new segment files and changed tombstone
  files, then the manifest (the commit point), then install in memory, roll the WAL and delete
  files below the replay floor. Collections that were clean also advance their watermark, so
  an idle collection does not pin old WAL files. Auto-seal triggers at `seal_threshold` rows
  (synchronously in M4, D019).
- **Manifest** (`vexa-engine::manifest`): catalog, segment list with deleted counts,
  per-collection `persisted_upto`, catalog `seq`; replaced with write-temp, fsync, rename,
  fsync-dir.
- **Recovery:** load manifest (create one for a new directory; WAL without manifest is
  corruption), open referenced segments and tombstones (the tombstone file may be ahead of the
  manifest, never behind: D018), rebuild id maps (an id live in two segments is corruption),
  replay above the floor, write a manifest if the catalog changed, delete unreferenced files,
  start a new WAL file, delete obsolete WAL files.
- **Errors:** any write-path I/O error poisons the database for writes until reopened (D017).
- **`SimFs`** (`vexa-sim`): an in-memory `Fs` with POSIX-like durability (file data durable at
  `sync`; directory entries durable at `sync_dir`; at a crash a random prefix of unsynced
  directory operations survives; unsynced file tails survive as a random, possibly garbled
  prefix) and crash injection at the Nth mutating operation. All randomness seeded.

## Files

`crates/vexa-storage/src/{wal,fs}.rs`; `crates/vexa-engine/src/{options,ops,manifest,
tombstones,growing,collection,db}.rs`, payload sections in `segment.rs`;
`crates/vexa-engine/tests/engine.rs`; `crates/vexa-sim/src/{lib,simfs}.rs`,
`crates/vexa-sim/tests/crash.rs`; `docs/FORMAT.md` (WAL, manifest, tombstones).

## Tests

- **Crash sweep** (`vexa-sim/tests/crash.rs`): per seed, a 45-action random workload over two
  collections (create, drop, upserts of 1 to 4 points with u64 and string ids and optional
  payloads over a small id space so replacements are common, deletes, checkpoints, flushes)
  with tiny seal and WAL-roll thresholds so seals and rolls happen inside upserts. A clean run
  counts the filesystem operations; then the workload is rerun crashing at operation 1, 2, ...,
  N, alternating torn tails on and off. After each crash: recover, and check
  - the recovered state equals the model after the acknowledged actions, or that plus the
    action in flight (`Always`); for `Never`, any state from the last sync point onward, in
    order: a lost suffix, never a hole or reorder;
  - search with `k = count` returns exactly the live points;
  - no temp files, every segment and tombstone file is referenced by the manifest;
  - a second recovery gives the same state, and the database accepts and persists new writes.
- **Engine** (`vexa-engine/tests/engine.rs`): CRUD, validation errors, replacement, reopen via
  WAL replay, reopen after checkpoint with zero records to replay, drop removes files; 4,000
  cosine vectors over two auto-sealed HNSW segments plus growing rows with 10% deleted:
  recall@10 >= 0.95 against exact search and no deleted point returned; WAL files removed after
  checkpoint; `Never` policy durable after `close`; 8 threads x 50 upserts with group commit,
  all present after reopen.
- Unit: op encoding round trip, every truncation and trailing byte rejected; manifest and
  tombstone files reject every bit flip and truncation; torn vs rotten WAL headers.
- **Mutation check** (the crash tests catch real bugs): three bugs were planted one at a time
  and each made the sweep fail within seconds: (1) skipping the group-commit fsync (an
  acknowledged write lost at seed 0, crash point 18); (2) not deleting orphan files at open
  (temp segment file left); (3) advancing `persisted_upto` for every collection when sealing
  one (writes to the other collection lost at crash point 99). The code was restored after each.

## How to verify

```sh
scripts/dev.sh cargo test -p vexa-storage -p vexa-engine -p vexa-sim
scripts/dev.sh bash -c 'VEXA_CRASH_SEEDS=200 cargo test -p vexa-sim --test crash -- --nocapture'
```

## Measured results

- Crash sweep, 40 seeds per policy: 15,579 crash points (`Always`) and 13,714 (`Never`), all
  passing, 43 s in the container. 200 seeds per policy: 76,806 (`Always`) and 69,840 (`Never`)
  crash points, all passing, 127 s. The default (6 seeds) runs in about 6 s as part of the gate.
- Write throughput and recovery time are measured in M11 (fsync throughput and recovery-time
  benchmarks).

## Bugs found

B001 (`docs/BUGS-CAUGHT.md`): recovery refused to open after a crash during the fsync of a new
WAL file's header. Found by the 40-seed sweep after the 6-seed sweep passed.

## Known limitations

- Sealing runs synchronously on the writer that crosses the threshold and blocks other writers
  for the HNSW build (D019; M6 moves it to a background worker).
- No time-based fsync policy yet (M6).
- No compaction: segments accumulate and deleted rows stay in their segment until M6.
- Payloads are stored but cannot be filtered on yet (M5).
- One process per directory is assumed; a lock file comes with the server (M8).
- Windows directory fsync is a no-op (D013): the crash guarantees are verified for POSIX
  semantics.
