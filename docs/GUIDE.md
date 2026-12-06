# Vexa explained, step by step

This guide explains every part of Vexa in plain language, in the order a request travels
through it. Each section ends with where the code lives, so you can read it next.

## 1. What problem does a vector database solve?

An AI model can turn a piece of text into a list of numbers, called a **vector** or
**embedding**. The model is trained so that texts with similar meaning get vectors that point
in similar directions. "A robot falls in love" and "an android's romance" share no words but
end up close together.

A vector database stores many such vectors and answers one question fast: **which stored
vectors are closest to this one?** That powers search by meaning, recommendations ("more like
this"), and chatbot memory (finding the right paragraphs to give an LLM).

## 2. Measuring "close": distance metrics

Vexa supports three ways to compare two vectors `a` and `b`:

- **L2 (Euclidean)**: the straight-line distance. Smaller is closer.
- **Dot product**: multiply matching numbers and add them up. Bigger is closer.
- **Cosine**: the dot product after scaling both vectors to length 1, so only the direction
  counts. Bigger is closer. Vexa normalizes cosine vectors once when they are stored, so
  cosine search is just a dot product.

These loops run billions of times, so Vexa has hand-written **SIMD** versions that process 8
numbers per CPU instruction (AVX2 on Intel/AMD, NEON on ARM), plus a plain version used as the
reference in tests.

Code: `crates/vexa-core/src/metric.rs`, `crates/vexa-core/src/simd/`.

## 3. Finding neighbours fast: HNSW

Comparing the query with every stored vector ("brute force") is exact but slow for millions
of points. **HNSW** (Hierarchical Navigable Small World) is a graph where every point is linked
to some of its nearest neighbours.

- **Layers.** A few points are also placed on higher layers, which have fewer points and longer
  links, like a highway system. Each point's top layer is chosen at random.
- **Searching.** Start at the top layer, greedily move to whichever neighbour is closer to the
  query, then drop down a layer and repeat. On the bottom layer, keep a list of the `ef` best
  candidates found so far (the "beam") and explore their neighbours until nothing better
  turns up.
- **Inserting.** Search for the new point's neighbours the same way, then link it to the best
  `M` of them, preferring neighbours in different directions (the "heuristic") so the graph
  stays well connected.

HNSW is **approximate**: it can miss a true neighbour. **Recall** measures how many of the true
top 10 it finds. Vexa reaches about 0.995 recall@10 on its benchmark at `ef=64`. A bigger `ef`
means better recall but slower search.

Code: `crates/vexa-index/src/hnsw/`.

## 4. Storing data safely: the write-ahead log

When you insert points, Vexa must not lose them if the power goes out a moment later.

1. The operation is encoded and **appended to the log** (`wal-*.log`) with a checksum
   (CRC32C) and a sequence number.
2. The log is **fsynced**: the operating system is told to really write it to the disk, not
   just keep it in memory.
3. Only then is the operation applied in memory and acknowledged.

If many clients write at once, one fsync covers all of them (**group commit**), which is much
faster than one fsync each.

After a crash, Vexa reads the log and **replays** every complete record. A record cut off in the
middle of the last file is detected by its checksum and ignored: that write was never
acknowledged, so nothing promised is lost.

Code: `crates/vexa-storage/src/wal.rs`, `crates/vexa-engine/src/db.rs` (write path).

## 5. Segments: growing and sealed

New points go into the **growing segment**: plain arrays in memory, searched by brute force.
When it reaches a size limit (50,000 points by default), Vexa **seals** it:

1. builds an HNSW graph for those points,
2. writes everything (vectors, graph, ids, payloads) into one immutable **segment file**
   (`seg-*.vxs`), with a checksum for every section,
3. opens the file with **mmap**, which lets the operating system load pages on demand instead
   of reading the whole file into memory.

Sealed segments never change. That makes them simple and safe: no half-updated files.

Code: `crates/vexa-engine/src/segment.rs`, `crates/vexa-storage/src/sectioned.rs`,
`crates/vexa-storage/src/mmap.rs`.

## 6. The manifest: which files are real?

Many files exist on disk, some possibly half-written by a crash. The **manifest** (`MANIFEST`)
is a small file listing the collections, their live segment files, and how far the log has
already been saved into segments.

It is replaced **atomically**: write `MANIFEST.tmp`, fsync it, rename it over the old one, and
fsync the directory. A rename is all-or-nothing, so after a crash you see either the old
manifest or the new one, never a mix. Writing the new manifest is the **commit point** of a
seal.

At startup Vexa:

1. loads the manifest,
2. opens the segment files it lists,
3. replays the log from where the manifest says the segments stop,
4. deletes files the manifest does not mention (leftovers of an interrupted seal).

Code: `crates/vexa-engine/src/manifest.rs`, `Database::open_with_report` in `db.rs`.

## 7. Deleting: tombstones

Segment files never change, so a delete cannot remove a row from one. Instead Vexa marks the
row as deleted in a small bitset, the **tombstones**, saved as `seg-*.del`. Searches skip marked
rows. Replacing a point (upsert with an existing id) marks the old row deleted and adds the
new version to the growing segment.

Code: `crates/vexa-engine/src/tombstones.rs`.

## 8. Background work and compaction

Building an HNSW graph takes seconds, so it should not freeze the database. Vexa splits a seal
into three steps:

1. **Begin** (quick, under a lock): move the full growing segment aside as "frozen". It is
   still searchable, and new writes go into a fresh growing segment.
2. **Build** (slow, no lock): build the graph and write the file.
3. **Install** (quick, under a lock): write the manifest and swap the new segment in. Points
   deleted or replaced during the build become tombstones of the new segment.

A **sealer** thread does this automatically. If writers get too far ahead, they wait
(**backpressure**) so memory stays bounded.

Over time you get many small segments and dead rows. A **compactor** thread merges segments of
similar size (4 at a time) and rewrites any segment with 30% or more deleted rows, so searches
stay fast and disk space is reclaimed.

Code: `crates/vexa-engine/src/db/maintenance.rs`, `crates/vexa-engine/src/db/worker.rs`.

## 9. Filters and the planner

Each point can carry a JSON payload, and a search can include a **filter**:

```
year >= 2000 AND genre = "comedy" AND NOT tags IN ["horror"]
```

A small hand-written parser turns the text into a tree, and one evaluator decides whether a
payload matches.

For a filtered search, each segment chooses one of two strategies:

- **Brute force**: when few points match, compare the query with just those points. Exact and
  fast.
- **Filtered HNSW**: when many points match, walk the graph as usual but only accept matching
  points, with a wider beam so enough matches are found.

To know how many points match, Vexa uses **payload indexes** if you create them (a sorted list
for numbers, a map for keywords): they give an exact count instantly. Without an index it
checks a sample of 256 rows. If the graph walk still comes back with too few results, the
segment falls back to brute force, so a bad guess costs time, never correctness.

Code: `crates/vexa-engine/src/filter.rs`, `payload_index.rs`, `planner.rs`, `collection.rs`.

## 10. The server, CLI and demo

- **Server** (`crates/vexa-server`): turns HTTP JSON requests into database calls. Database
  calls can wait for an fsync, so they run on a separate thread pool to keep the web server
  responsive. `docker stop` triggers a clean shutdown.
- **CLI** (`crates/vexa-cli`): the same operations from a terminal, plus `verify`, which checks
  every checksum. A lock file stops the CLI and server from opening the same data at once.
- **Demo** (`demo/`): `load.py` turns each movie plot into a 384-number vector with a small
  sentence model and loads it; `app.py` serves a web page, turns your query into a vector the
  same way, and asks Vexa for the nearest movies.

## 11. How do we know it works?

- **Unit tests** for each part (distance code against the plain version, the filter parser,
  file formats, and HNSW recall against brute force).
- **Crash simulator** (`crates/vexa-sim`): a fake filesystem that can "crash" after any single
  operation and throw away anything not fsynced. The test runs a random workload, crashes at
  operation 1, recovers and checks the data, then does the same for operation 2, 3, and so on
  for every operation. Bugs were planted on purpose to confirm the test catches them.
- **Concurrency tests**: real threads writing and reading at once, checking that a batch is
  never seen half-applied. **Shuttle** tests replay thousands of random thread orderings.
- **Benchmarks** with stored results, see [BENCHMARKS.md](BENCHMARKS.md).
