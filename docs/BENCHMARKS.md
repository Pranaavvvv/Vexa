# Benchmarks

Every number here comes from a result file in `bench/results/`. Each file records the
machine, Rust version, git commit and parameters it was produced with. All runs were on one
laptop (Intel i5-1240P, Docker Desktop on Windows / WSL2) with other programs running, so
treat them as indicative, not as a lab measurement. Rerun any of them with
`cargo run --release -p vexa-bench -- <name>`.

Data is synthetic (random clustered vectors), not a public dataset such as SIFT or GloVe.

## Distance kernels (`kernels.md`)

Time per distance computation, hand-written SIMD versus the plain reference loop.

| dim | AVX2 speed-up (data in cache) |
|---|---|
| 96 | about 4.7x to 5.7x |
| 128 | about 6.6x to 8.0x |
| 384 | about 9.8x |
| 1536 | about 12x |

When the data does not fit in cache the gain drops to 2.3x to 3.6x, because memory, not
arithmetic, becomes the limit.

## HNSW search (`ann-synthetic-clustered-100000x128.md`)

100,000 vectors x 128 dims, M=16, ef_construction=200, build took 30.5 s on one thread.

| ef | recall@10 | searches/s (1 thread) | p99 latency |
|---|---|---|---|
| 16 | 0.898 | 17,333 | 108 us |
| 32 | 0.966 | 10,312 | 178 us |
| 64 | 0.995 | 6,119 | 256 us |
| 128 | 0.999 | 3,870 | 414 us |

Recall is measured against exact brute-force search.

## Filtered search (`filtered-100000x64.md`)

100,000 vectors x 64 dims, filter on a field, indexed (`b`) or not (`u`).

| matches | indexed | recall@10 | searches/s | planner chose |
|---|---|---|---|---|
| all (no filter) | n/a | 0.998 | 5,125 | HNSW |
| 0.1% | yes | 1.000 | 44,813 | brute force |
| 1% | yes | 1.000 | 19,189 | brute force |
| 10% | yes | 1.000 | 1,854 | brute force |
| 0.1% | no | 1.000 | 29 | brute force |

With an index, selective filters are faster than unfiltered search because only the matching
rows are compared. Without an index, every row's JSON payload must be parsed, which is slow:
index the fields you filter on.

## Writes during searches (`concurrent-50000x64.md`)

50,000 vectors preloaded, then 100,000 more written in batches of 1,000 while two threads
search non-stop.

| sealing | points written/s | search median |
|---|---|---|
| background threads | 4,245 | 5.7 ms |
| inside the write call | 1,033 | 0.39 ms |

Background sealing lets writes run 4x faster. Searches get slower meanwhile because recent,
not-yet-sealed points are searched by brute force and the graph builds compete for the CPU.
Some writes still wait seconds (backpressure) because one HNSW build of 20,000 points takes
several seconds on one thread. That is the main thing to improve next (a parallel graph
build).

## Crash recovery

Not a speed number but the most important measurement. The crash simulator crashes the
database after every single file operation of a random workload and checks the recovered
state. In the final M6 run that meant 150 workloads per fsync mode, and every crash point
recovered correctly.
