"""Builds a movie file for the demo from the CMU Movie Summary Corpus.

The corpus (about 42,000 Wikipedia plot summaries with metadata, CC BY-SA) is a one-time
download; see the README. This keeps the N highest-grossing movies that have a release year,
a plot and one of the demo's genres, and writes them in the same format as movies.json.

    python prepare.py data/MovieSummaries data/movies_large.json --count 5000
"""

import argparse
import json
import os
import re

# Corpus genre words -> the demo's genres, most specific first.
GENRES = [
    ("animation", ["animation", "animated"]),
    ("scifi", ["science fiction", "sci-fi"]),
    ("fantasy", ["fantasy"]),
    ("horror", ["horror"]),
    ("romance", ["romance", "romantic"]),
    ("comedy", ["comedy"]),
    ("thriller", ["thriller", "crime", "mystery"]),
    ("action", ["action", "adventure", "war film", "martial arts"]),
    ("drama", ["drama"]),
]


def main_genre(names):
    lower = [n.lower() for n in names]
    for genre, words in GENRES:
        if any(w in n for n in lower for w in words):
            return genre
    return None


def short_plot(text, limit=320):
    """The first sentences of a plot, up to about `limit` characters."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out = ""
    for s in sentences:
        if out and len(out) + len(s) > limit:
            break
        out = (out + " " + s).strip()
    return out[: limit + 80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus_dir")
    ap.add_argument("output")
    ap.add_argument("--count", type=int, default=5000)
    args = ap.parse_args()

    plots = {}
    with open(os.path.join(args.corpus_dir, "plot_summaries.txt"), encoding="utf-8") as f:
        for line in f:
            wiki_id, _, text = line.partition("\t")
            plots[wiki_id] = text.strip()

    movies = []
    with open(os.path.join(args.corpus_dir, "movie.metadata.tsv"), encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            wiki_id, _, title, date, revenue, _, _, _, genres = cols[:9]
            plot = plots.get(wiki_id)
            year = date[:4]
            if not plot or len(plot) < 80 or not year.isdigit() or not 1900 <= int(year) <= 2030:
                continue
            genre = main_genre(json.loads(genres).values())
            if genre is None:
                continue
            movies.append({
                "id": int(wiki_id),
                "title": title,
                "year": int(year),
                "genre": genre,
                "plot": short_plot(plot),
                "_revenue": float(revenue) if revenue else 0.0,
            })

    movies.sort(key=lambda m: m["_revenue"], reverse=True)
    movies = movies[: args.count]
    for m in movies:
        del m["_revenue"]
    movies.sort(key=lambda m: m["id"])
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(movies, f, ensure_ascii=False)
    counts = {}
    for m in movies:
        counts[m["genre"]] = counts.get(m["genre"], 0) + 1
    print(f"wrote {len(movies)} movies to {args.output}")
    print("by genre:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
