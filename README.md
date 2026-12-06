# Vexa

A from-scratch vector database in Rust: an embeddable library (`vexa-engine`) and a server
(`vexa-server`, gRPC + REST) with HNSW approximate nearest-neighbour search, SIMD distance
kernels, memory-mapped immutable segments, a crash-safe write-ahead log, and filtered search
with a small query planner.

> **Status:** early development (M0 of 12). See [PLAN.md](PLAN.md). Nothing below the
> "Planned" line works yet, and this README contains no performance numbers until they are
> produced by the benchmark scripts and stored under `bench/results/`.

## Planned

- Collections with fixed dimension and metric (`l2`, `cosine`, `dot`)
- Upsert / delete / get / search (top-k, optional payload filter) / count / stats / flush / compact
- HNSW written from scratch; SQ8 scalar quantization with f32 rescoring
- LSM-style segments: in-memory growing segment, immutable mmap'd sealed segments, background compaction
- Durability: WAL with group commit and configurable fsync, checksummed manifest, crash recovery
- Verification: deterministic crash simulation, model-based property tests, fuzzing, recall vs exact search

## Non-goals

No consensus, sharding or multi-node cluster in the core scope; no GPU; no auth or TLS; no SQL;
no embedding generation inside the database.

## Workspace

| Crate | Role |
|---|---|
| `vexa-core` | types, errors, distance metrics, SIMD kernels, quantization (no I/O) |
| `vexa-index` | flat index, HNSW, filtered-search hooks (no I/O) |
| `vexa-storage` | `Fs` trait, WAL, segments, manifest, mmap, checksums |
| `vexa-engine` | collections, payloads, filters, planner, background workers |
| `vexa-server` | gRPC + REST server |
| `vexa-cli` | admin and query CLI |
| `vexa-bench` | dataset loaders, recall, benchmark harness |
| `vexa-sim` | simulated filesystem and crash simulation |

## Development

Development and verification run in a Linux container (`rust:1-bookworm` plus rustfmt, clippy,
cargo-deny and cargo-audit); CI builds on Linux, macOS and Windows.

```sh
scripts/dev.sh scripts/check.sh          # quality gate (fmt, clippy, test, doc)
scripts/dev.sh scripts/check.sh --full   # plus cargo deny and cargo audit
```

On Windows PowerShell use `.\scripts\dev.ps1 scripts/check.sh`.

## License

MIT
