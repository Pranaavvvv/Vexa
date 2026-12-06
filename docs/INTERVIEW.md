# Interview questions about Vexa

Short answers to the questions people usually ask about this project. Each points to the part
of [GUIDE.md](GUIDE.md) that explains it in more detail.

### What is Vexa, in one sentence?
A vector database written from scratch in Rust: it stores embeddings, finds the nearest ones
with HNSW, supports payload filters, survives crashes, and has a REST API, a CLI and a
movie-search demo.

### Why build a vector database instead of using one?
To understand what is inside the tools AI apps depend on: approximate nearest-neighbour search,
durable storage, and concurrency. Each part is small enough to build and test properly.

### What is an embedding?
A list of numbers a model produces for a piece of data, arranged so that similar meanings are
close together. Vexa stores them; it does not create them (the demo's Python script does).

### Why HNSW and not brute force?
Brute force compares the query with every vector: exact, but its cost grows linearly. HNSW
visits only a few hundred to a few thousand nodes, about 790 distance computations per query
on 100k vectors in the benchmark, while keeping recall around 0.995. Vexa still uses brute
force where it is cheaper: small segments, and very selective filters.

### How does HNSW search work?
Greedy search from the top layer down to layer 0, then a beam search of width `ef` on the
bottom layer. See GUIDE section 3.

### What are M, ef_construction and ef?
`M` is the number of links per node (memory versus recall). `ef_construction` is the beam width
while building (build time versus graph quality). `ef` is the beam width while searching
(speed versus recall). It can be set per query.

### How do you guarantee no data loss?
Write-ahead log: append, fsync, then acknowledge. Each record has a checksum and a sequence
number. On restart the log is replayed, and a torn last record is detected and dropped. With
`--fsync always`, an acknowledged write is on disk. See GUIDE section 4.

### Isn't an fsync per write slow?
Yes, so concurrent writers share one fsync (group commit). Users who can lose the last moments
of data can choose `never` or a time interval instead.

### How do you make sure a crash in the middle of a seal doesn't corrupt anything?
Files are written in an order that is always safe: the segment file is completed and fsynced
first, the manifest is replaced atomically last (the commit point), and anything not listed in
the manifest is deleted at startup. A crash at any point leaves either the old state or the
new one.

### How did you test that?
With a simulated filesystem that crashes after a chosen operation and discards anything not
fsynced. The test runs a random workload and crashes at every single operation in turn, then
checks that the recovered data is a state the user could legitimately see. I planted bugs
(a skipped fsync, a skipped file write) to confirm the test catches them.

### Why are segment files immutable?
Immutable files never end up half-updated, need no locking for readers, can be memory-mapped,
and make recovery simple. Changes go to the log, the growing segment and the tombstones.

### How do deletes work if segments can't change?
A tombstone bitset per segment marks deleted rows, saved in its own small file. Searches skip
those rows, and compaction later rewrites segments that are mostly deleted.

### What is compaction for?
Merging many small segments (fewer to search) and removing deleted rows (less disk, faster
search). Vexa merges segments of similar size four at a time, so each point is rewritten only
a few times over its life.

### How do searches and writes run at the same time?
Searches take a shared read lock and writes take a short exclusive lock, only to apply an
operation. The slow part, building a segment, happens with no lock held: begin, build,
install. See GUIDE section 8.

### What is backpressure and why do you need it?
If writers insert faster than segments can be built, unsealed data grows without limit. Above a
threshold, writers wait for the sealer to catch up, so memory stays bounded.

### How do filtered searches stay correct?
Every candidate is checked against the filter, and if the graph walk returns fewer results
than requested while more might exist, the segment is answered by brute force over the
matching rows.

### What does the planner decide?
Per segment: brute force over the matching rows, or an HNSW walk with a wider beam. It uses an
estimate of how many rows match (exact from an index, or from a sample) and a simple cost model
calibrated on benchmarks.

### Why Rust?
Memory safety without a garbage collector: predictable latency and control over memory layout.
`unsafe` is allowed in only two modules (the SIMD code and mmap), and each `unsafe` block has a
written safety argument. The SIMD module's tests also run under Miri, an interpreter that
detects undefined behaviour. Miri cannot run file-backed mmap, so that module relies on its
safety argument and normal tests.

### What were the hardest bugs?
- A crash while creating a new log file left a file with a torn header, and recovery refused to
  start (B001 in [BUGS-CAUGHT.md](BUGS-CAUGHT.md)).
- Re-validating the whole HNSW graph on every search made filtered queries 60 times slower
  (B002).
- In M6, one background thread doing both sealing and compaction stalled writers for 63
  seconds during a large merge, which led to separate sealer and compactor threads (B004).

### What would you do next?
Build HNSW graphs on several threads (seals are the current bottleneck), add quantization to
cut memory, and replicate to a second node.

### What are the limits?
Single node, no auth or TLS. Filters on unindexed fields are slow on large collections. HNSW
build speed limits how fast you can write large volumes.
