# M5: Payload filters, indexes and the query planner

## Goal

Search restricted to points whose JSON payload matches a filter, with results as good as an
exact filtered scan, and a planner that picks the cheap strategy per segment and explains its
choice.

## Design

- **Filter language** (`vexa-engine::filter`, D020): `AND`/`OR`/`NOT`, `= != < <= > >=`,
  `IN [...]`, `EXISTS`, dotted paths into nested objects. Hand-written lexer and
  recursive-descent parser with byte-offset errors and limits (8 KiB, depth 32, 1024 `IN`
  values). One evaluator defines the semantics: arrays match if any element matches, `!=` is
  `NOT =`, numbers compare as `f64`, mixed types never match.
- **Payload indexes** (`payload_index`, D021): keyword (B-tree map, so string ranges work too),
  numeric (sorted `(value, row)`), bool (bitsets), each with a "present" bitset for `EXISTS`.
  Per sealed segment, in memory, built at seal or open or when the index is created
  (`create_index` is a durable catalog op). An index answers a filter **exactly** (equal to the
  evaluator), as a **superset** (an `AND` where only some branches are indexed), or not at all.
- **Planner** (`planner`, D022): per sealed segment, estimate live matches (exact count, superset
  bound, or a 256-row golden-ratio sample), then compare brute force over the matching rows with
  a filtered HNSW walk whose beam is widened to `ef / selectivity` (cap 4096). The walk only
  restricts which nodes enter the results, not which are traversed, so the graph stays
  connected. If the walk returns fewer than `k` while more may exist, the segment falls back to
  brute force. Growing rows are scanned exactly with pre-parsed payloads.
- **Explain**: `Database::search_explain` returns, per segment, the strategy, estimate, whether
  an index was used and the count was exact, distance evaluations, fallback and results.

## Files

`crates/vexa-engine/src/{filter,filter/tests,rowset,payload_index,planner,collection}.rs`, index
op and manifest v2 in `ops.rs`/`manifest.rs`, `tests/filtered.rs`;
`crates/vexa-bench/src/filtered.rs` and the `filtered` subcommand;
`GraphRef::revalidated` in `vexa-index` (B002).

## Tests

- Parser: accepted and rejected inputs, precedence, escapes, depth and size limits;
  property tests: `parse(display(f)) == f` for random filters, `NOT f` is the complement of
  `f`, evaluation on bytes equals evaluation on parsed JSON, the parser never panics on random
  printable input.
- Indexes (property test, 256 cases): for random payloads (missing fields, nulls, arrays, mixed
  types), random filters and random subsets of indexed fields, an exact index answer equals the
  evaluator's matching rows and a superset answer contains them all.
- Engine (`tests/filtered.rs`): 12,000 points over two sealed segments plus growing rows, with
  1 in 13 deleted, indexes created before and after sealing, reopened: 12 filters (0% to 100%,
  indexed, unindexed, partially indexed, nested, arrays, negations, missing fields) x 25
  queries each against brute force; every result matches and is live, the result count equals
  what exists, recall meets the floor, and the plan class is as expected. Explain counts are
  checked. A superset estimate that is far too high forces the fallback, which returns exactly
  the matching rows.
- Crash sweeps now include `create_index` and check filtered search against the model after
  every recovery (40 seeds: 14,932 `Always` + 13,548 `Never` crash points).

## How to verify

```sh
scripts/dev.sh cargo test -p vexa-engine
scripts/dev.sh bash -c 'cargo build --release -p vexa-bench && taskset -c 2 target/release/vexa-bench filtered'
```

## Measured results

`bench/results/filtered-100000x64.{json,md}` (commit 3da7af3, 100k x 64 synthetic clustered, two
sealed segments of 50k, k=10, ef=64, one pinned thread on an i5-1240P in Docker/WSL2 with other
load on the machine):

| filter | indexed | selectivity | recall@10 | QPS | p50 us | plan |
|---|---|---|---|---|---|---|
| none | | 1.0 | 0.998 | 5,125 | 183 | hnsw |
| `b < 1` | yes | 0.001 | 1.000 | 44,813 | 21 | brute force |
| `b < 10` | yes | 0.01 | 1.000 | 19,189 | 49 | brute force |
| `b < 100` | yes | 0.1 | 1.000 | 1,854 | 518 | brute force |
| `b < 500` | yes | 0.5 | 1.000 | 1,793 | 550 | filtered hnsw |
| `u < 1` | no | 0.001 | 1.000 | 29 | 33,145 | brute force |
| `u < 100` | no | 0.1 | 1.000 | 46 | 21,053 | filtered hnsw |
| `u < 500` | no | 0.5 | 1.000 | 901 | 1,098 | filtered hnsw |

What the numbers say:

- Selective indexed filters are much faster than unfiltered search, because brute force over a
  few hundred rows is cheaper than a graph walk, and exact.
- Unindexed selective filters are slow: every row's JSON payload is parsed (about 0.35 us
  each). Index fields you filter on. Faster unindexed predicates (no full parse) are an M10
  candidate.
- Broad indexed filters pay about 0.25 ms to materialize the candidate bitset from the index;
  also an M10 candidate.
- No fallback was needed in this run; it is exercised by a test.

## Bugs found

- B002: every sealed-segment search re-validated the whole graph: O(n) per query. Found
  because the first run showed 1.27 ms for a 112-distance plan. Fixed: 21 us.
- B003: a no-op `create_index` skipped the fsync every catalog call performs; found by the
  crash sweep under the `Never` policy.

## Known limitations

- Indexes are rebuilt at open (one JSON parse per row of indexed collections).
- No index drop, no full-text index, no geo filters.
- The planner's constants were calibrated on one machine and one dataset.
