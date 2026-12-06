# M2: HNSW in memory (sequential)

## Goal

A from-scratch HNSW index (Malkov & Yashunin) with the neighbour-selection heuristic,
deterministic construction, and recall verified against exact search.

## Design

- **Parameters** (`HnswParams`): `M = 16`, `M0 = 2M`, `ef_construction = 200`,
  `mL = 1/ln(M)`, seed, `shuffle_insert` (seeded random insertion order, default on),
  `extend_candidates` and `keep_pruned` (paper options, default off as in hnswlib).
- **Storage** (`HnswGraph`): dense `u32` node ids. Layer 0 is one contiguous slot array, node `i`
  owning `M0 + 1` slots (count then neighbours), so expanding a node reads one contiguous run.
  Upper layers hold ~1/M of the nodes per level, so each such node owns a small vector of
  `level * (M + 1)` slots. Levels are one `u8` per node.
- **Read trait** (`GraphLinks`): `neighbors(node, level)`, `level`, `entry_point`,
  `max_level`. Search is generic over it (and over `VectorView`), so M3's mmap'd graph reuses
  it unchanged.
- **Build** (`HnswGraph::build`): draw every node's level from the seeded RNG in id order
  (so levels depend only on the seed), create all nodes, then link them in a seeded shuffled
  order: greedy descent with beam 1 to the node's level, then for each level down to 0 a beam
  search with `ef_construction`, heuristic selection of `M` neighbours, bidirectional links,
  and heuristic shrinking of any neighbour list over its cap (`M0` on layer 0, `M` above).
- **Heuristic** (`select_neighbors`): walk candidates nearest-first; keep one only if it is closer
  to the base than to every neighbour already kept. Spreads links across directions so that
  clusters stay connected to each other.
- **Search** (`hnsw::search`): greedy descent to layer 1, beam search on layer 0 with
  `ef = max(ef_search, k)`, top-k. An optional filter closure restricts *results* but not
  *traversal* (rejected nodes are still expanded); tombstones (M4) and payload filters (M5) use it.
- **Hot-path structures**: candidate min-heap and result max-heap over `Neighbor` (total order,
  D007); epoch-stamped visited array (reset = increment, no memset, no allocation) in
  thread-local scratch reused across queries; the next neighbour's vector is prefetched while
  the current one is compared.
- **Stats**: `distance_computations` and `nodes_visited` per search.

## Tests (`crates/vexa-index/src/hnsw/tests.rs`)

- Structural invariants (`check_invariants`): storage sizes, entry point on the top level,
  degree caps, link ids in range, no self links, no duplicate links, every neighbour present on
  that level. Checked for M ∈ {2, 4, 16} × {plain, extend_candidates, keep_pruned} on uniform and
  clustered data, plus layer-0 reachability from the entry point.
- Recall vs exact flat search: uniform 10k×32 at ef=64 ≥ 0.95; clustered 10k×32 in-distribution
  at ef=64 ≥ 0.95 and out-of-distribution at ef=256 ≥ 0.95; cosine ≥ 0.95 and dot ≥ 0.80.
- Recall is non-decreasing in ef; deterministic rebuild by seed (byte-identical adjacency);
  a different seed gives a different graph; the level distribution matches `P(level ≥ 1) = 1/M`.
- Edge cases: empty graph, one node, `k = 0`, `k > n`, filters (all, none, one far node),
  300 identical vectors.
- `recall_100k` (ignored by default; nightly): 100k×64 clustered, recall@10 ≥ 0.95 at ef=64.

## Findings while testing

- **Out-of-distribution queries on clustered data need a wider beam.** The first recall test
  used uniform queries against 50 tight clusters and measured 0.90 at ef=64. Probing showed the
  graph was fully connected (10000/10000 nodes reachable on layer 0) and in-distribution
  queries reached 1.000 at ef=64; out-of-distribution recall was 0.676 / 0.903 / 0.995 / 1.000
  at ef = 16 / 64 / 256 / 1024. A query far from every cluster has true neighbours spread over
  several clusters, and a beam of 64 does not cover them. Not a bug; the tests now measure both
  cases explicitly. Shuffled insertion helped (0.903 vs 0.849 at ef=64 in id order).
- **Small M fragments the graph.** With the heuristic and no `keep_pruned`, M=2 left 1266 of
  2000 clustered nodes reachable on layer 0 and M=4 left 1982. M=16 reached all. This is a known
  property of the heuristic (hnswlib behaves the same); M ≥ 8 is recommended and is the
  documented supported range for recall claims.

## How to verify

```sh
scripts/dev.sh cargo test -p vexa-index
scripts/dev.sh bash -c 'cargo build --release -p vexa-bench && target/release/vexa-bench ann --n 100000 --dim 128'
```

## Measured results

Synthetic clustered data, 100,000 × 128 (100 clusters, σ = 0.1), 1,000 in-distribution
queries, k = 10, exact ground truth from the flat index, M = 16, ef_construction = 200.
Sequential build: 30.5 s. Run on the M2 code before it was committed (the result file reports
the parent commit `0816e56`; the benchmark now marks such runs `-dirty`), i5-1240P in Docker on
WSL2, **with another project's test suite running concurrently**, so throughput is a lower
bound and is re-measured on a quiet machine in M11. Recall is unaffected by load.

| ef | recall@1 | recall@10 | QPS 1 thread | p50 µs | p99 µs | distances/query |
|---|---|---|---|---|---|---|
| 10 | 0.972 | 0.837 | 23,161 | 40 | 117 | 311 |
| 32 | 0.997 | 0.966 | 10,312 | 92 | 178 | 575 |
| 64 | 1.000 | 0.995 | 6,119 | 157 | 256 | 789 |
| 128 | 1.000 | 0.999 | 3,870 | 247 | 414 | 973 |
| 512 | 1.000 | 1.000 | 1,761 | 558 | 819 | 1,128 |

Observation for M10: at ef = 64 a query costs ~157 µs for 789 distance evaluations, about
200 ns each, while the AVX2 kernel alone takes 22 to 74 ns at dimension 128 (M1). Most of the
time goes to search bookkeeping (heaps, visited set, per-layer allocation) and cache misses on
scattered rows, which is what M10 profiles first.

SIFT1M runs need the dataset download (M11).

## Known limitations

- Sequential build only (parallel build is M10).
- No repair pass for nodes stranded at small M.
- The `search_layer` result is returned as a freshly allocated `Vec` per layer (allocation on
  the hot path, to be measured and addressed in M10).
