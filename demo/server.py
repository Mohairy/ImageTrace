"""Local ImageTrace demo. Run from the repository root."""
import csv
import io
import json
import os
import sys
import tempfile
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".venv/imagetrace-deps"))

import pyarrow.parquet as pq
from PIL import Image, ImageOps
from imagetrace.exact_search import exact_search, load_search_features
from imagetrace.phash import compute_phash, search_phash

@lru_cache
def manifest():
    return {r["image_id"]: r for r in pq.read_table("data/manifests/images.parquet").to_pylist()}

@lru_cache
def references(method):
    if method == "phash":
        return pq.read_table("data/processed/phash_features.parquet", filters=[("role", "=", "reference")]).to_pylist()
    return load_search_features("data/processed/sscd_features.parquet", "test")[1]

@lru_cache
def extractor():
    from imagetrace.embeddings import SSCDExtractor
    return SSCDExtractor("models/sscd_disc_mixup.torchscript.pt")

@lru_cache
def thresholds():
    return json.loads(Path("results/metrics/thresholds.json").read_text())["thresholds"]

def result(method, ranked, count, elapsed):
    threshold = thresholds()[method]["threshold"]
    return {"method": method, "matches": ranked, "candidates": count,
            "elapsed": elapsed, "threshold": threshold,
            "accepted": bool(ranked and ranked[0]["score"] >= threshold)}

def search(method, content):
    if method not in ("phash", "sscd_exact"):
        raise ValueError("Choose pHash or SSCD exact for an uploaded image.")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "query.png"
        with Image.open(io.BytesIO(content)) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(path)
        refs = references(method)
        start = time.perf_counter()
        query = {"image_id": "upload", "split": "test"}
        if method == "phash":
            query["phash"] = compute_phash(path)
            ranked, status = search_phash([query], refs)
        else:
            query["embedding"] = extractor().extract([path], 1)[0]
            ranked, status = exact_search([query], refs)
        return result(method, ranked, status[0]["candidate_count"], time.perf_counter() - start)

@lru_cache
def examples():
    with open("data/manifests/ground_truth.csv", newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "test" and r["match_exists"] == "1"]
    return [next(r for r in rows if r["transformation"] == edit) for edit in ("crop", "resize", "rotate", "jpeg")]

def example(query_id, method):
    if method not in ("phash", "sscd_exact", "sscd_lsh") or query_id not in {r["query_id"] for r in examples()}:
        raise ValueError("Unknown example or method")
    folder = Path("results/predictions") / f"{method}_test"
    ranked = pq.read_table(folder / "ranked.parquet", filters=[("query_id", "=", query_id)]).to_pylist()
    status = pq.read_table(folder / "status.parquet", filters=[("query_id", "=", query_id)]).to_pylist()[0]
    return result(method, ranked, status["candidate_count"], None)

class Handler(BaseHTTPRequestHandler):
    def reply(self, payload, kind="application/json", code=200):
        if kind == "application/json":
            payload = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlparse(self.path)
        args = parse_qs(route.query)
        try:
            if route.path == "/":
                self.reply((ROOT / "demo/index.html").read_bytes(), "text/html; charset=utf-8")
            elif route.path == "/examples":
                self.reply(examples())
            elif route.path == "/example":
                self.reply(example(args["id"][0], args["method"][0]))
            elif route.path == "/image":
                row = manifest()[args["id"][0]]
                with Image.open(row["path"]) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    image.thumbnail((900, 900))
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=88)
                self.reply(buffer.getvalue(), "image/jpeg")
            else:
                self.reply({"error": "Not found"}, code=404)
        except Exception as error:
            self.reply({"error": str(error)}, code=400)

    def do_POST(self):
        try:
            route = urlparse(self.path)
            if route.path != "/search":
                raise ValueError("Unknown endpoint")
            method = parse_qs(route.query)["method"][0]
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 20 * 1024 * 1024:
                raise ValueError("Upload an image up to 20 MB.")
            self.reply(search(method, self.rfile.read(size)))
        except Exception as error:
            self.reply({"error": str(error)}, code=400)

if __name__ == "__main__":
    print("ImageTrace Studio: http://127.0.0.1:8501", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8501), Handler).serve_forever()
