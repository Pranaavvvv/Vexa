"""The movie-search web app: serves index.html and a small JSON API that embeds the query and
asks Vexa. Standard library only.

    python app.py                    # http://localhost:8000
    python app.py --port 8001 --vexa http://localhost:8080
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from embed import Embedder
from vexa_client import Vexa, VexaError

HERE = os.path.dirname(os.path.abspath(__file__))
COLLECTION = "movies"


def build_filter(q):
    """Turns the page's dropdowns into a Vexa filter, e.g. genre = "comedy" AND year >= 2000."""
    parts = []
    genre = q.get("genre", [""])[0]
    if genre:
        parts.append('genre = "%s"' % genre.replace('"', ""))
    for key, op in (("from", ">="), ("to", "<=")):
        value = q.get(key, [""])[0]
        if value.isdigit():
            parts.append(f"year {op} {int(value)}")
    return " AND ".join(parts) or None


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path == "/":
                page = open(os.path.join(HERE, "index.html"), "rb").read()
                self.send_response(200)
                self.send_header("content-type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(page)
            elif url.path == "/api/search":
                text = q.get("q", [""])[0].strip()
                if not text:
                    return self.send_json(400, {"error": "type something to search"})
                vector = APP["embedder"].embed([text])[0]
                hits = APP["vexa"].search(COLLECTION, vector, k=10, filter=build_filter(q))
                self.send_json(200, {"hits": hits, "embedder": APP["embedder"].name})
            elif url.path == "/api/similar":
                movie_id = int(q.get("id", ["0"])[0])
                hits = APP["vexa"].recommend(COLLECTION, movie_id, k=6, filter=build_filter(q))
                self.send_json(200, {"hits": hits})
            elif url.path == "/api/info":
                self.send_json(200, {**APP["vexa"].info(COLLECTION), "embedder": APP["embedder"].name})
            else:
                self.send_json(404, {"error": "not found"})
        except VexaError as e:
            self.send_json(502, {"error": f"Vexa: {e}"})
        except (OSError, ValueError) as e:
            self.send_json(502, {"error": f"cannot reach Vexa ({e}); is the server running and loaded?"})

    def log_message(self, fmt, *args):  # keep the console quiet
        pass


APP = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vexa", default="http://localhost:8080")
    args = ap.parse_args()
    # Queries must be embedded the same way the movies were.
    kind = "auto"
    saved = os.path.join(HERE, ".embedder.json")
    if os.path.exists(saved):
        kind = json.load(open(saved))["embedder"]
    APP["embedder"] = Embedder(kind)
    APP["vexa"] = Vexa(args.vexa)
    print(f"movie search on http://localhost:{args.port} (embedder: {APP['embedder'].name}, vexa: {args.vexa})")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
