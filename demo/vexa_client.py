"""A minimal client for the Vexa REST API (standard library only)."""

import json
import urllib.error
import urllib.request


class VexaError(Exception):
    pass


class Vexa:
    def __init__(self, url="http://localhost:8080"):
        self.url = url.rstrip("/")

    def _call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as e:
            raise VexaError(json.loads(e.read()).get("message", str(e))) from None

    def collections(self):
        return self._call("GET", "/collections")["collections"]

    def create(self, name, dim, metric="cosine"):
        return self._call("POST", "/collections", {"name": name, "dim": dim, "metric": metric})

    def drop(self, name):
        return self._call("DELETE", f"/collections/{name}")

    def index(self, name, field, kind):
        return self._call("POST", f"/collections/{name}/indexes", {"field": field, "kind": kind})

    def upsert(self, name, points):
        return self._call("PUT", f"/collections/{name}/points", {"points": points})

    def search(self, name, vector, k=10, filter=None):
        body = {"vector": vector, "k": k}
        if filter:
            body["filter"] = filter
        return self._call("POST", f"/collections/{name}/search", body)["hits"]

    def recommend(self, name, id, k=10, filter=None):
        body = {"id": id, "k": k}
        if filter:
            body["filter"] = filter
        return self._call("POST", f"/collections/{name}/recommend", body)["hits"]

    def checkpoint(self):
        return self._call("POST", "/checkpoint")

    def info(self, name):
        return self._call("GET", f"/collections/{name}")
