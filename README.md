# Vexa

A vector database written from scratch in Rust. You give it vectors (lists of numbers that an AI
model produces from text, images and so on) and it finds the most similar ones fast, with
optional filters on extra data. It saves everything to disk and recovers after a crash.

It comes with a REST API, a command-line tool, a Docker image, and a **movie-search demo** where
you describe a film in plain English and get matching movies.

![Movie search demo: a query, filters and results with match scores](docs/demo.jpg)

## Features

- **Collections** with a fixed vector size and distance (`cosine`, `l2`, `dot`).
- **Points**: insert or replace, delete, and get by id (number or string), each with an optional
  JSON payload.
- **Fast search**: HNSW graph search written from scratch, with SIMD distance code (AVX2 / NEON)
  and an exact scan for small segments.
- **Filters**: `year >= 2000 AND genre = "comedy"`, `tags IN ["a", "b"]`, `NOT`, `OR`, nested
  fields. Optional payload indexes, and a small planner that picks the cheapest way to answer
  each filtered search.
- **"More like this"**: nearest neighbours of a stored point.
- **Durability**: every write goes to a checksummed write-ahead log first; data is sealed into
  immutable, memory-mapped segment files; an atomic manifest says which files are live. After a
  crash, Vexa replays the log and removes half-written files.
- **Background work**: segments are built and merged on background threads while reads and
  writes continue.
- **Tested hard**: a crash simulator that crashes the database at every single file operation
  and checks recovery, randomized thread-schedule tests, and recall tests against exact
  search.

## Quick start

You need Docker. Python 3 is needed only for the movie demo.

**1. Start the server**

```sh
docker compose up -d          # builds the image the first time; serves http://localhost:8080
```

**2. Try the API**

```sh
curl localhost:8080/health
curl -X POST localhost:8080/collections -H "content-type: application/json" \
     -d '{"name": "notes", "dim": 3, "metric": "cosine"}'
curl -X PUT localhost:8080/collections/notes/points -H "content-type: application/json" \
     -d '{"points": [{"id": 1, "vector": [0.9, 0.1, 0], "payload": {"text": "hello"}}]}'
curl -X POST localhost:8080/collections/notes/search -H "content-type: application/json" \
     -d '{"vector": [1, 0, 0], "k": 5}'
```

**3. Run the movie demo**

```sh
cd demo
python load.py      # embeds 68 movie plots and loads them into Vexa
python app.py       # open http://localhost:8000
```

**Bigger dataset (5,000 movies).** The bundled file has 68 movies. For a realistic demo,
download the [CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/) (48 MB, about
42,000 Wikipedia plot summaries) once and build a 5,000-movie file from it:

```sh
cd demo
mkdir data && cd data
curl -LO http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz
tar -xzf MovieSummaries.tar.gz && cd ..
python prepare.py data/MovieSummaries data/movies_large.json --count 5000
python load.py --file data/movies_large.json      # about 2-3 minutes on a laptop CPU
python app.py
```

`prepare.py` keeps the 5,000 highest-grossing movies that have a year, a plot and a known genre.
`demo/data/` is not committed. The plot summaries come from Wikipedia via the corpus by
David Bamman, Brendan O'Connor and Noah A. Smith (CMU), released under CC BY-SA.

`load.py` uses the `all-MiniLM-L6-v2` sentence model when `sentence-transformers` is installed
and the model is already on the machine (it never downloads by itself; see below). Otherwise it
falls back to a simple built-in word-matching embedder, which works with no dependencies but
only matches shared words.

To use the real model on a machine that does not have it yet, install it yourself:

```sh
pip install sentence-transformers
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
```

## REST API

| Method | Path | Body | Does |
|---|---|---|---|
| GET | `/health` | | liveness check |
| GET | `/collections` | | list collections |
| POST | `/collections` | `{name, dim, metric?, ef_search?, m?, ef_construction?}` | create |
| GET | `/collections/{name}` | | stats: points, segments, indexes |
| DELETE | `/collections/{name}` | | drop with all its files |
| POST | `/collections/{name}/indexes` | `{field, kind}` (`keyword`, `numeric`, `bool`) | index a payload field |
| PUT | `/collections/{name}/points` | `{points: [{id, vector, payload?}]}` | insert or replace (up to 10,000 per call) |
| POST | `/collections/{name}/points/delete` | `{ids: [...]}` | delete |
| GET | `/collections/{name}/points/{id}` | | fetch one point |
| POST | `/collections/{name}/search` | `{vector, k?, filter?, ef?, with_payload?, with_vector?}` | nearest neighbours |
| POST | `/collections/{name}/recommend` | `{id, k?, filter?}` | neighbours of a stored point |
| POST | `/checkpoint` | | seal everything to segment files |

Scores: cosine and dot return similarity (higher is closer); l2 returns squared distance
(lower is closer). Errors come back as `{"error": "not_found", "message": "..."}` with a
matching HTTP status.

Server settings (flags or environment variables): `--data-dir` / `VEXA_DATA_DIR`,
`--listen` / `VEXA_LISTEN`, and `--fsync` / `VEXA_FSYNC`: `always` (each write is on disk
before it is acknowledged, the default), `never` (on checkpoint only), or a number of
milliseconds (background fsync).

## Command-line tool

`vexa-cli` works on a data directory directly (stop the server first: a directory can only be
open in one process at a time).

```sh
vexa-cli --data-dir ./data create movies --dim 384
vexa-cli --data-dir ./data insert movies points.jsonl
vexa-cli --data-dir ./data search movies --vector 0.1,0.2,... --k 5 --filter "year > 2000"
vexa-cli --data-dir ./data info movies
vexa-cli --data-dir ./data verify      # check every file's checksums and structure
```

With Docker, stop the server (`docker compose stop`) and run
`docker compose run --rm vexa vexa-cli --data-dir /data info movies`.

## How it works (short version)

1. A write is appended to the **write-ahead log** and fsynced, then applied in memory.
2. New points sit in a **growing segment** (searched exactly).
3. When it is full, a background thread **seals** it: builds an HNSW graph and writes an
   immutable **segment file**, then records it in the **manifest**.
4. A **search** asks every segment (HNSW or exact scan, chosen by the planner when there is a
   filter) and merges the top results.
5. Deleted points are marked in **tombstone** files; a background **compactor** merges small
   segments and rewrites mostly-deleted ones.
6. On **startup**, Vexa loads the segments the manifest lists, replays the log after the last
   checkpoint, and deletes leftovers of interrupted writes.

For a longer, beginner-friendly walkthrough see [docs/GUIDE.md](docs/GUIDE.md).

## Project layout

| Path | What |
|---|---|
| `crates/vexa-core` | point ids, metrics, distance kernels (scalar, AVX2, NEON) |
| `crates/vexa-index` | exact search and the HNSW graph |
| `crates/vexa-storage` | filesystem layer, write-ahead log, file formats, checksums |
| `crates/vexa-engine` | the database: collections, segments, filters, planner, recovery, background work |
| `crates/vexa-server` | REST server |
| `crates/vexa-cli` | command-line tool |
| `crates/vexa-sim` | simulated filesystem and the crash simulator |
| `crates/vexa-bench` | benchmarks |
| `demo/` | movie search: loader, web app, data |
| `docs/` | guide, interview Q&A, benchmarks, design decisions, file formats, milestone notes |

## Tests and benchmarks

```sh
scripts/dev.sh scripts/check.sh     # format, lint, all tests, docs (PowerShell: .\scripts\dev.ps1 ...)
```

Measured on an i5-1240P laptop inside Docker (details and caveats in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

- 100k vectors x 128 dims: recall@10 0.995 at about 6,100 searches/s on one thread (ef=64).
- Filtered search with an index on 0.1% of the data: about 45,000 searches/s, exact results.
- Crash simulator: tens of thousands of crash points per run, every one recovered correctly.

## Docs

- [docs/GUIDE.md](docs/GUIDE.md): how Vexa works, explained step by step
- [docs/INTERVIEW.md](docs/INTERVIEW.md): common questions about the project, with answers
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): what was measured and what the numbers mean
- [docs/DECISIONS.md](docs/DECISIONS.md): every design choice with the alternatives considered
- [docs/FORMAT.md](docs/FORMAT.md): exact on-disk file formats
- [PLAN.md](PLAN.md): milestones and status

## Limits

Single node only (no replication or sharding), no authentication or TLS, payload filters on
unindexed fields are slow on big collections, and the database does not create embeddings
itself (your app or the demo's Python script does).

## License

MIT
