# M3: Storage primitives and segment format

## Goal

Durable I/O behind one trait, checksummed immutable segment files that are opened by memory
mapping and searched in place, with corruption always detected.

## Design

- **`Fs` trait** (`vexa-storage::fs`): create, open-append, read, map, truncate, rename,
  remove, create-dir, list, exists, sync-dir; `WritableFile` with `write_all` / `sync` / `len`.
  `RealFs` uses `std` plus `memmap2`. The durability contract (data durable after `sync`,
  directory entries durable after `sync_dir`, atomic rename) is documented on the trait; the
  simulator (M4) implements the same contract with crash injection. `write_atomic` is the
  write-temp, fsync, rename, fsync-directory helper.
- **`fsutil`**: the per-OS durability differences in one place (directory fsync is a no-op on
  Windows: D013).
- **`mmap`**: the crate's only unsafe module: one `Mmap::map` call with the immutability
  invariant spelled out (D002).
- **`Region`**: an `Arc`'d, 64-byte aligned byte view: a memory map or an aligned in-memory copy
  (`AlignedBytes`). Sections are cast to `&[f32]`/`&[u32]`/`&[u64]` with `bytemuck`, which
  checks alignment and size, so readers have no unsafe code.
- **`codec`**: bounds-checked little-endian encoder/decoder; every read returns an error on
  truncation instead of panicking.
- **Sectioned container** (`sectioned`): header, 64-byte aligned sections, section table with a
  CRC32C per section, trailer with the table checksum and an end magic written last.
- **Segment file** (`vexa-engine::segment`): META, VECTORS (aligned rows), HNSW sections
  (LEVELS, LAYER0, UPPER_OFFSETS, UPPER in CSR form) and the external id table.
  `Segment::search` runs the M2 search code directly on `RowsRef` and `GraphRef` views of the
  mapped bytes: no deserialization into heap structures.
- **Verification levels**: `Light` at open (everything except the vector checksum, plus all
  structural checks that guarantee in-bounds access); `Full` for `vexa-cli verify`.
- **`vexa-cli verify` / `inspect`** for segment files.

Layering: `vexa-storage` knows bytes and files, `vexa-index` knows graphs (including the
borrowed on-disk layout), and `vexa-engine` combines the two into the segment format, so neither
core crate gains I/O.

## Files

`crates/vexa-storage/src/{lib,error,checksum,codec,bytes,mmap,fsutil,fs,sectioned}.rs`,
`crates/vexa-core/src/{point,vectors}.rs`, `crates/vexa-index/src/hnsw/{frozen,graph}.rs`,
`crates/vexa-engine/src/{lib,error,segment}.rs`, `crates/vexa-engine/src/segment/tests.rs`,
`crates/vexa-cli/src/main.rs`, `docs/FORMAT.md`.

## Tests

- Sectioned container: round trip; 64-byte alignment of every section in the mapped file;
  **every truncation length rejected**; **every byte of the file flipped with three masks, every
  flip detected** (made possible by requiring zero reserved bytes and zero padding).
- Segment: write, map and search equals the in-memory graph's search, through both the mmap and
  the in-memory region; exact-search segments; empty segment; sampled flips over the whole file
  (>1000 positions): `Full` rejects all, `Light` rejects all outside the vectors section; sampled
  truncations; wrong file kind; file-name parsing.
- `GraphRef` rejects inconsistent sizes, offsets, counts above cap and bad entry points; the full
  check catches out-of-range links.
- Codec: every truncation of an encoded record fails; length limits enforced.
- `RealFs` basics including atomic write, rename-over, truncate, map.

## How to verify

```sh
scripts/dev.sh cargo test -p vexa-storage -p vexa-engine
scripts/dev.sh bash -c 'cargo run -q -p vexa-cli -- verify path/to/seg-*.vxs'
```

## Measured results

None specific to M3 (format only). Open (cold-start) time of large segments is measured in M11.

## Known limitations

- Miri cannot run the `mmap` module's test (Miri does not support file-backed `mmap`); the module
  is one call with a documented invariant, and every read through it is bounds-checked safe code.
- Vectors are not checksum-verified at open (by design, for fast open); a flipped bit in a vector
  changes distances but cannot cause out-of-bounds access. `vexa-cli verify` checks them.
