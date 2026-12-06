"""Loads movies into Vexa: embeds each plot and stores it with title, year and genre.

    python load.py                      # movies.json, best available embedder
    python load.py --embedder words     # force the built-in embedder
    python load.py --file my_movies.json --url http://localhost:8080
"""

import argparse
import json
import time

from embed import Embedder
from vexa_client import Vexa, VexaError

COLLECTION = "movies"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="movies.json")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--embedder", default="auto", choices=["auto", "minilm", "words"])
    args = ap.parse_args()

    movies = json.load(open(args.file, encoding="utf-8"))
    emb = Embedder(args.embedder)
    db = Vexa(args.url)
    print(f"embedder: {emb.name} ({emb.dim} numbers per movie)")

    # Start fresh so the vector size always matches the embedder.
    if COLLECTION in db.collections():
        db.drop(COLLECTION)
    db.create(COLLECTION, emb.dim, "cosine")
    db.index(COLLECTION, "year", "numeric")   # fast filters like year > 2000
    db.index(COLLECTION, "genre", "keyword")  # fast filters like genre = "comedy"

    t = time.time()
    batch = 256
    for i in range(0, len(movies), batch):
        chunk = movies[i:i + batch]
        # Embed title and plot together so a query can match either.
        vectors = emb.embed([f"{m['title']}. {m['plot']}" for m in chunk])
        points = [{"id": m["id"], "vector": v,
                   "payload": {"title": m["title"], "year": m["year"], "genre": m["genre"], "plot": m["plot"]}}
                  for m, v in zip(chunk, vectors)]
        db.upsert(COLLECTION, points)
    # Seal the points into a segment file with an HNSW graph (otherwise they wait in memory
    # until 50,000 rows arrive, and are searched by brute force meanwhile).
    db.checkpoint()
    info = db.info(COLLECTION)
    print(f"loaded {len(movies)} movies in {time.time() - t:.1f}s "
          f"({info['segments']} segment(s), {info['growing_rows']} rows unsealed)")
    # The web app must embed queries the same way.
    json.dump({"embedder": emb.name}, open(".embedder.json", "w"))


if __name__ == "__main__":
    try:
        main()
    except (VexaError, OSError) as e:
        raise SystemExit(f"error: {e} (is the Vexa server running?)")
