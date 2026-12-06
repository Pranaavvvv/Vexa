# On-disk formats

All integers are little-endian (D014). All checksums are CRC32C (Castagnoli). Every file starts
with an 8-byte magic and a `u32` version, and every byte of every file is covered by a magic,
a version, a bounds check, a zero-padding check or a checksum. A file that fails any check is
reported as corrupt with the file name and the reason; it is never silently misread.

## Sectioned container (`vexa-storage::sectioned`)

Used for immutable files (sealed segments).

```text
offset 0      header, 64 bytes
                [0..8)   magic       "VEXASEG\0"
                [8..12)  version     u32 = 1
                [12..16) file_kind   u32 (1 = segment)
                [16..64) reserved    must be zero
offset 64     section data, each section starting on a 64-byte boundary;
              gaps between sections are zero padding (checked)
table         section_count entries, 32 bytes each:
                kind u32 | reserved u32 (0) | offset u64 | len u64 | crc32c u32 | reserved u32 (0)
trailer       last 24 bytes of the file:
                table_offset u64 | section_count u32 | table_crc32c u32 | end magic "VEXAEND\0"
```

Rules checked at open: file at least 88 bytes; magic, version; reserved header bytes zero;
trailer end magic present (absent means the file was never finished: *incomplete*);
`table_offset + 32 * count == file_len - 24`; table checksum; each section 64-byte aligned,
in increasing order, non-overlapping, inside the data area, unique kind; padding zero.
Section checksums are verified when a section is read through `section_verified` and by
`verify_all`.

Writers stream sections, then write the table and trailer, then fsync. The trailer is the
completeness marker: it is written last.

## Segment file `seg-<id:016x>.vxs` (`vexa-engine::segment`)

A sectioned file with `file_kind = 1`. Internal ids are row numbers `0..count`.

| kind | name | content |
|---|---|---|
| 1 | META | see below |
| 2 | VECTORS | `count * stride` f32; row `i` at float offset `i * stride`; `stride = ceil(dim / 16) * 16`; padding floats are zero |
| 3 | LEVELS | `count` bytes, HNSW level of each node (≤ 15) |
| 4 | LAYER0 | `count * (M0 + 1)` u32; node `i` at slot `i * (M0 + 1)`: neighbour count, then up to `M0` neighbour ids |
| 5 | UPPER_OFFSETS | `count + 1` u32, CSR offsets into UPPER; node `i` owns `level_i * (M + 1)` slots |
| 6 | UPPER | u32 slots; node `i`'s slots for level `l ≥ 1` start at `UPPER_OFFSETS[i] + (l - 1) * (M + 1)`, same count-then-ids format |
| 7 | ID_OFFSETS | `count + 1` u64 offsets into ID_DATA (monotone, first 0, last = ID_DATA length) |
| 8 | ID_DATA | one encoded point id per row: tag u8 (0 = u64, 1 = string), then `u64`, or `u32` length + UTF-8 (1 to 256 bytes) |
| 9 | PAYLOAD_OFFSETS | `count + 1` u64 offsets into PAYLOAD_DATA (strictly increasing: every row has at least its tag byte) |
| 10 | PAYLOAD_DATA | per row: tag u8 (0 = no payload, 1 = payload), then the payload's JSON bytes |

Sections 3 to 6 are present only when the segment has a graph. Later milestones add payload
(M5), payload index (M5) and SQ8 (M7) sections; readers reject unknown *required* sections by
version and ignore unknown optional kinds.

META section:

```text
meta_version u32 = 1
segment_id   u64
dim          u32 (1..=65536)
stride       u32 (must equal ceil(dim/16)*16)
count        u64 (≤ u32::MAX)
metric       u8 (1 = l2, 2 = cosine, 3 = dot)
min_seq      u64   lowest WAL sequence of any write in the segment
max_seq      u64   highest WAL sequence
has_graph    u8 (0 or 1), and if 1:
  m u32 | m0 u32 | ef_construction u32 | seed u64 | entry u32 (0xFFFFFFFF = none)
```

Open-time checks (`Verify::Light`, the default): container rules above; checksum of every
section except VECTORS; META decodes fully with no trailing bytes and consistent dimension
and stride; vectors section size equals `count * stride * 4` and is 4-byte aligned; graph
sizes, CSR offsets and per-node level slot counts are consistent, every neighbour count is
within its cap, and the entry point is in range; id offsets are monotone and end at the data
length. Because the graph is checksummed and size-checked, no corrupted file can make a search
index out of bounds.

`Verify::Full` (`vexa-cli verify`) adds the VECTORS checksum, every graph link target
(in range, no self links, no duplicates, target present on the level, entry point on the top
level), and decodes every id.

Publishing: the writer creates `seg-<id>.vxs.tmp`, writes and fsyncs it, renames it to
`seg-<id>.vxs` and fsyncs the directory. A segment file becomes part of the database only
when the manifest (M4) references it; unreferenced segment files and `.tmp` files are removed at
recovery.

## Write-ahead log `wal-<first_seq:016x>.log` (`vexa-storage::wal`)

Header (16 bytes): magic `VEXAWAL\0`, version u32, reserved u32 (zero). Then records:

| Field | Type | Notes |
|---|---|---|
| len | u32 | bytes of `seq`, `op` and payload |
| crc | u32 | CRC32C of `len`, `seq`, `op` and payload |
| seq | u64 | strictly increasing across all files |
| op | u8 | engine op code (below) |
| payload | `len - 9` bytes | engine encoding (below) |

A file's name is the sequence number of its first record. Files roll at `wal_roll_bytes` (the
old file is fsynced first) and at every checkpoint. Recovery reads files in order: an invalid
or short record in the **last** file is a torn tail and is truncated away; anywhere else it is
corruption and opening fails.

Engine ops (`vexa-engine::ops`), all little-endian:

| Code | Op | Payload |
|---|---|---|
| 1 | create collection | id u64, name (u32 len + UTF-8), config |
| 2 | drop collection | id u64 |
| 3 | upsert | collection u64, dim u32, n u32, then n x (point id, dim x f32, payload tag u8 [+ u32 len + JSON]) |
| 4 | delete | collection u64, n u32, then n point ids |
| 5 | create payload index | collection u64, field (u32 len + UTF-8), kind u8 (1 keyword, 2 numeric, 3 bool) |

Config: dim u32, metric u8, M u32, M0 u32, ef_construction u32, seed u64, flags u8 (bit 0
shuffle insert, bit 1 extend candidates, bit 2 keep pruned), ef_search u32. Point id: as in the
segment id table. Vectors are logged already prepared (normalized for cosine), so replay is
bit-exact.

## Manifest `MANIFEST` (`vexa-engine::manifest`)

Replaced only by `write_atomic` (write `MANIFEST.tmp`, fsync, rename, fsync the directory).
Magic `VEXAMAN\0`, version u32 (= 2), generation u64, seq u64, next segment id u64, next
collection id u64, collection count u32, then per collection: id u64, name, config,
persisted_upto u64, segment count u32, per segment: id u64, rows u64, deleted u64, then index
count u32, per index: field (u32 len + UTF-8), kind u8. CRC32C u32 of all preceding bytes last.
Version 1 (M4, no indexes) was never released and is not readable.

- `seq`: every catalog op (create, drop, create index) with sequence `<= seq` is reflected.
- `persisted_upto`: every data op on that collection with sequence `<=` it is reflected in its
  segment and tombstone files.
- WAL replay starts after `min(seq, min(persisted_upto))`; files wholly below it are deleted.

## Tombstones `seg-<id:016x>.del` (`vexa-engine::tombstones`)

Magic `VEXADEL\0`, version u32, segment id u64, rows u64, deleted count u64,
`ceil(rows / 64)` u64 bitset words (bit `r % 64` of word `r / 64` set: row `r` deleted),
CRC32C u32. Written with `write_atomic` before the manifest that counts them, so the file may
be ahead of the manifest's `deleted` (the extra deletions are also in the WAL and replay is
idempotent) but never behind; behind is reported as corruption. Bits past the last row must be
zero. A missing file means no deletions.

## Directory

All files live in one directory: `MANIFEST`, `wal-*.log`, `seg-*.vxs`, `seg-*.del`. At open,
`*.tmp` files and segment or tombstone files the manifest does not reference are removed: they
are leftovers of a checkpoint or drop that did not finish.
