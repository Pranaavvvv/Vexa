<div align="center">

# Vexa

### Search by meaning. Built from scratch. Hard to break.

A vector database written in Rust, from the distance math up to the REST API.

[![CI](https://github.com/Pranaavvvv/Vexa/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranaavvvv/Vexa/actions/workflows/ci.yml)
![Rust 1.100](https://img.shields.io/badge/rust-1.100-orange?logo=rust)
![unsafe: 2 audited modules](https://img.shields.io/badge/unsafe-2%20audited%20modules-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Try it in 60 seconds](#-try-it-in-60-seconds) ·
[How it works](#-the-life-of-a-write-and-a-query) ·
[Proof it works](#-proof-it-works) ·
[API](#-use-it-from-your-own-app) ·
[Docs](#-read-more)

<br>

<img src="docs/demo.jpg" alt="Movie search demo: a plain-English query, filters, and matching movies with scores" width="900">

<sub><i>Type "a robot who wants to be human" and get <b>A.I. Artificial Intelligence</b> and <b>I, Robot</b>,
from the 5,000-movie dataset, even though the words don't match. That is search by meaning.</i></sub>

</div>

---

## 🧭 Why Vexa?

Keyword search finds **words**. Vexa finds **meaning**.

An AI model turns a sentence, an image or a song into a list of numbers (an *embedding*), so
that similar things end up close together. Vexa stores millions of those lists and answers one
question very fast: **"what is closest to this?"** That one question powers semantic search,
"more like this" recommendations, and the memory behind chatbots (RAG).

Most people use a vector database as a black box. Vexa opens the box: every layer is written
from scratch and tested on purpose:

- the SIMD distance kernels,
- the HNSW graph,
- the write-ahead log,
- the file formats,
- crash recovery,
- the background threads.

## 📊 By the numbers

<div align="center">

| | |
|:---:|:---|
| **0.995** | recall@10 at **6,100 searches/s** on one thread (100k vectors × 128 dims) |
| **0.994** | recall@10 on 5,000 real movie-plot embeddings |
| **44,800** | filtered searches/s when a filter matches 0.1% of the data, results exact |
| **12×** | faster distance math with hand-written AVX2 (1536 dims) |
| **42,000+** | simulated crashes in one test run, **zero** incorrect recoveries |
| **4×** | write throughput with background sealing vs. sealing inside each write |

</div>

<sub>Measured on an i5-1240P laptop inside Docker. Every figure comes from a stored result file;
method and caveats are in <a href="docs/BENCHMARKS.md">BENCHMARKS.md</a>.</sub>

## ⚡ Try it in 60 seconds

You need Docker, plus Python 3 for the demo.

```sh
git clone https://github.com/Pranaavvvv/Vexa.git && cd Vexa
docker compose up -d        # builds and starts Vexa on http://localhost:8080

cd demo
python load.py              # turns 68 movie plots into vectors and loads them
python app.py               # open http://localhost:8000 and describe a movie
```

Then try queries like these:

| You type | A movie it should find (no shared keywords needed) |
|---|---|
| *a heist inside someone's dreams* | Inception |
| *stranded alone on another planet* | The Martian |
| *a lonely robot falls in love* | WALL-E |
| *toys that come alive when nobody watches* | Toy Story |

Filter by **year** and **genre** as you search, or click **"More like this"** on any result.

## 🧠 What's inside

| | Feature | What it means |
|---|---|---|
| 🔎 | **HNSW search** | Graph-based approximate search, built from the 2016 paper with no libraries. |
| 🚀 | **SIMD kernels** | Hand-written AVX2 (Intel/AMD) and NEON (ARM) distance code, checked against a plain reference loop. |
| 🎯 | **Filters + planner** | `year >= 2000 AND genre = "comedy"`. For each segment, a cost model picks brute force or a filtered graph walk. |
| 🗂️ | **Payload indexes** | Sorted numeric and keyword indexes, so the planner gets exact match counts instantly. |
| 💾 | **Write-ahead log** | Every write is checksummed and fsynced before it is acknowledged. Group commit shares fsyncs between writers. |
| 🧊 | **Immutable segments** | Sealed into memory-mapped files with a checksum per section. Never half-updated. |
| 📜 | **Atomic manifest** | One atomic rename is the commit point. After a crash you see the old state or the new one, never a mix. |
| 🪦 | **Tombstones** | Deletes are a tiny bitset per segment. No rewriting files on every delete. |
| 🧵 | **Background sealing & compaction** | Separate sealer and compactor threads. Reads and writes keep flowing, with backpressure so memory stays bounded. |
| 🌐 | **REST API · CLI · Docker** | An axum server, a `vexa-cli` that can verify every checksum, and a one-line `docker compose up`. |

## 🔄 The life of a write and a query

```mermaid
flowchart LR
    App([Your app]) -->|PUT points| API[REST server]
    API --> WAL[(Write-ahead log<br/>checksum + fsync)]
    WAL --> G[Growing segment<br/>in memory]
    G -->|full| S{{Sealer thread}}
    S -->|build HNSW,<br/>write file| SEG[(Immutable segments<br/>mmap)]
    S -->|atomic rename| M[(MANIFEST<br/>commit point)]
    SEG <-->|merge, drop deleted| C{{Compactor thread}}

    App -->|search + filter| API
    API --> P[Planner]
    P -->|few matches| BF[Brute force]
    P -->|many matches| H[Filtered HNSW]
    BF --> K([Top-k results])
    H --> K
```

**A write:**

1. The write is logged and fsynced, then applied in memory and acknowledged.
2. When the growing segment fills up, a background thread builds an HNSW graph for it, writes
   an immutable file, and commits it with one atomic rename.

**A query:**

1. Every segment answers in the cheapest way: an exact scan for a few matching rows, a graph
   walk for many.
2. The best results from all segments are merged into the top k.

**After a crash:**

1. Vexa loads the segments the manifest lists.
2. It replays the log from where those segments end.
3. It deletes anything half-written.

👉 For the full beginner-friendly tour, read **[docs/GUIDE.md](docs/GUIDE.md)**.

## 🛡️ Proof it works

Writing a database is easy. **Trusting** one is the hard part. Vexa was tested to break:

- 💥 **Crash simulator.** A fake filesystem crashes the database after **every single file
  operation** of a random workload, throws away anything that wasn't fsynced, recovers, and
  checks the data. Bugs were planted on purpose (a skipped fsync, a skipped write) to prove the
  simulator catches them.
- 🔀 **Shuttle.** Thousands of randomized thread interleavings check that no batch is ever seen
  half-applied.
- 🎯 **Recall tests.** HNSW results are checked against exact brute-force search. SIMD results
  are checked against the plain loop, and the SIMD code also runs under Miri.
- 🐛 **Honest bug log.** Real bugs found along the way, and how each was caught:
  [BUGS-CAUGHT.md](docs/BUGS-CAUGHT.md). One of them: a single background thread once stalled
  writers for 63 seconds during a large merge.

```sh
scripts/dev.sh scripts/check.sh   # format, lint, every test, docs (Windows: .\scripts\dev.ps1 ...)
```

## 🎬 The movie demo

The bundled 68 movies make a quick start. For the real experience, build a **5,000-movie
dataset** from the [CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/)
(48 MB download, about 42,000 Wikipedia plot summaries):

```sh
cd demo && mkdir data && cd data
curl -LO http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz
tar -xzf MovieSummaries.tar.gz && cd ..
python prepare.py data/MovieSummaries data/movies_large.json --count 5000
python load.py --file data/movies_large.json      # about 2-3 minutes on a laptop CPU
python app.py
```

`prepare.py` keeps the 5,000 highest-grossing movies that have a year, a plot and a known genre.

The demo embeds text with the **all-MiniLM-L6-v2** sentence model (384 dims) when it is
installed. It never downloads the model by itself. Without the model, it falls back to a simple
word-matching embedder that needs no dependencies but only matches shared words. To install the
model:

```sh
pip install sentence-transformers
python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
```

## 🔌 Use it from your own app

Any language that speaks HTTP and JSON works.

```sh
# create a collection
curl -X POST localhost:8080/collections -H "content-type: application/json" \
     -d '{"name": "notes", "dim": 3, "metric": "cosine"}'

# add points (with any JSON payload)
curl -X PUT localhost:8080/collections/notes/points -H "content-type: application/json" \
     -d '{"points": [{"id": 1, "vector": [0.9, 0.1, 0], "payload": {"text": "hello", "year": 2024}}]}'

# search, with a filter
curl -X POST localhost:8080/collections/notes/search -H "content-type: application/json" \
     -d '{"vector": [1, 0, 0], "k": 5, "filter": "year >= 2020"}'
```

<details>
<summary><b>📖 Full REST API</b></summary>

<br>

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
| POST | `/collections/{name}/recommend` | `{id, k?, filter?}` | neighbours of a stored point ("more like this") |
| POST | `/checkpoint` | | seal everything to segment files |

- **Metrics:** `cosine`, `l2` and `dot`.
- **Scores:** cosine and dot return similarity (higher is closer). l2 returns squared distance
  (lower is closer).
- **Filters:** support `AND`, `OR`, `NOT`, `IN [...]`, comparisons and nested fields
  (`meta.lang = "en"`).
- **Errors:** come back as `{"error": "not_found", "message": "..."}` with a matching HTTP
  status.

**Server settings** (flags or environment variables):

- `--data-dir` / `VEXA_DATA_DIR`
- `--listen` / `VEXA_LISTEN`
- `--fsync` / `VEXA_FSYNC`, one of:
  - `always`: each write is on disk before it is acknowledged (the default)
  - `never`: fsync on checkpoint only
  - a number of milliseconds: background fsync on that interval

</details>

<details>
<summary><b>🛠️ Command-line tool</b></summary>

<br>

`vexa-cli` opens a data directory directly. Stop the server first, because a directory is
locked to one process at a time.

```sh
vexa-cli --data-dir ./data create movies --dim 384
vexa-cli --data-dir ./data index movies year numeric
vexa-cli --data-dir ./data insert movies points.jsonl
vexa-cli --data-dir ./data search movies --vector 0.1,0.2,... --k 5 --filter "year > 2000"
vexa-cli --data-dir ./data info movies
vexa-cli --data-dir ./data verify          # check every checksum in every file
vexa-cli inspect ./data/seg-<id>.vxs       # peek inside a segment file
```

With Docker: `docker compose stop`, then
`docker compose run --rm vexa vexa-cli --data-dir /data info movies`.

</details>

## 🗺️ Project map

```text
crates/
├── vexa-core      distance metrics + SIMD kernels (scalar · AVX2 · NEON)
├── vexa-index     exact search and the HNSW graph
├── vexa-storage   filesystem layer, write-ahead log, file formats, checksums
├── vexa-engine    the database: segments, filters, planner, recovery, background threads
├── vexa-server    REST API (axum)
├── vexa-cli       command-line tool
├── vexa-sim       simulated filesystem + crash simulator
└── vexa-bench     reproducible benchmarks
demo/              movie search: dataset prep, loader, web app
docs/              guide, interview Q&A, benchmarks, decisions, file formats
```

## 📚 Read more

| Doc | Read it to… |
|---|---|
| [GUIDE.md](docs/GUIDE.md) | understand every part, in plain language, in the order a request travels |
| [INTERVIEW.md](docs/INTERVIEW.md) | answer the questions people ask about this project |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | see what was measured, how, and what the numbers mean |
| [DECISIONS.md](docs/DECISIONS.md) | see every design choice and the alternatives considered |
| [BUGS-CAUGHT.md](docs/BUGS-CAUGHT.md) | read about real bugs and the tests that caught them |
| [FORMAT.md](docs/FORMAT.md) | read the exact on-disk file formats, byte by byte |
| [PLAN.md](PLAN.md) | follow the milestones, from the first kernel to the demo |

## 🚧 Honest limits

Vexa is a learning-grade database built with production habits, not a managed service:

- **Single node only.** No replication or sharding.
- **No security.** No authentication or TLS: keep it on a private network.
- **Unindexed filters are slow.** A filter on a field without an index is slow on large
  collections, so index the fields you filter on.
- **Slow bulk writes.** HNSW graphs are built on one thread, which limits bulk write speed. A
  parallel build is the next step.
- **No embedding model.** Vexa stores embeddings but doesn't create them. Your app does that, or
  the demo's Python script.

## 🙏 Credits

- **HNSW:** Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs* (2016).
- **Movie plots:** the CMU Movie Summary Corpus by David Bamman, Brendan O'Connor and Noah A.
  Smith, from Wikipedia, under CC BY-SA.
- **Sentence model:** all-MiniLM-L6-v2 from the sentence-transformers project.

## 📄 License

MIT. See [LICENSE](LICENSE).

<div align="center">
<sub>Built from scratch to understand what's inside the tools AI apps depend on.</sub>
</div>
