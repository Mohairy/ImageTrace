"""Independent stress test with stronger combinations of image edits."""
import csv
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFilter, ImageOps

from imagetrace.config import load_config
from imagetrace.dataset import _write_parquet
from imagetrace.evaluation import evaluate_detection, evaluate_retrieval
from imagetrace.schemas import IMAGES_SCHEMA, GROUND_TRUTH_SCHEMA

DATA = Path("data/processed/challenge")
OUT = Path("results/predictions/challenge")
TYPES = ("severe_crop", "rotation_crop", "blur_compression", "combined")


def prepare():
    from imagetrace.embeddings import extract_sscd_features
    from imagetrace.phash import extract_phash_features
    from imagetrace.schemas import PHASH_FEATURES_SCHEMA

    DATA.mkdir(parents=True, exist_ok=True)
    images = Path("data/queries/challenge")
    images.mkdir(parents=True, exist_ok=True)
    manifest = pq.read_table("data/manifests/images.parquet").to_pylist()
    originals = {r["image_id"]: r for r in manifest if r["role"] != "query"}
    with open("data/manifests/ground_truth.csv", newline="", encoding="utf-8") as stream:
        old = list(csv.DictReader(stream))
    used = {r["source_id"] for r in old}
    negatives = sorted({r["source_id"] for r in old if r["split"] == "test" and r["match_exists"] == "0"})
    positives = sorted(k for k, r in originals.items() if r["role"] == "reference" and k not in used)
    rng = random.Random(1042)
    selected = rng.sample(positives, 100) + rng.sample(negatives, 100)
    queries, truth = [], []
    for i, source_id in enumerate(selected):
        kind = TYPES[i % 4]
        source = originals[source_id]
        query_id = f"CH{i+1:04d}"
        with Image.open(source["path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        if kind in ("severe_crop", "rotation_crop", "combined"):
            w, h = image.size
            cw, ch = max(1, round(w * .5)), max(1, round(h * .5))
            x, y = rng.randint(0, w-cw), rng.randint(0, h-ch)
            image = image.crop((x, y, x+cw, y+ch))
        if kind in ("rotation_crop", "combined"):
            image = image.rotate(rng.choice([-60, 60]), expand=True, resample=Image.Resampling.BICUBIC)
        image.thumbnail((320, 320))
        if kind in ("blur_compression", "combined"):
            image = image.filter(ImageFilter.GaussianBlur(3))
        path = images / (query_id + ".jpg")
        image.save(path, quality=12)
        positive = source["role"] == "reference"
        queries.append(dict(image_id=query_id, path=path.as_posix(), role="query", split="test", source_id=source_id))
        truth.append(dict(query_id=query_id, reference_id=source_id if positive else None, source_id=source_id, transformation=kind, match_exists=int(positive), split="test"))
    _write_parquet(queries, IMAGES_SCHEMA, DATA / "images.parquet")
    with (DATA / "ground_truth.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=GROUND_TRUTH_SCHEMA.names)
        writer.writeheader()
        writer.writerows(truth)
    config = load_config()
    report = extract_sscd_features(queries, config, DATA / "query_features")
    assert report["features"] == 200 and report["failures"] == 0
    hashes, errors = extract_phash_features(queries, config)
    assert len(hashes) == 200 and not errors
    for name, query_table in [
        ("sscd_features.parquet", pq.read_table(DATA / "query_features/sscd_features.parquet")),
        ("phash_features.parquet", pa.Table.from_pylist(hashes, schema=PHASH_FEATURES_SCHEMA))
    ]:
        refs = pq.read_table(Path("data/processed") / name, filters=[("role", "=", "reference")])
        pq.write_table(pa.concat_tables([refs, query_table]), DATA / name)
    print("Challenge: 100 new positive sources, 100 reused test-only negative sources; 200 features per method.", flush=True)


def evaluate():
    from imagetrace.detection import predict_matches
    with (DATA / "ground_truth.csv").open(encoding="utf-8") as stream:
        truth = list(csv.DictReader(stream))
    thresholds = json.loads(Path("results/metrics/thresholds.json").read_text())["thresholds"]
    reports = []
    for method in ("phash", "sscd_exact", "sscd_lsh"):
        folder = OUT / method
        ranked = pq.read_table(folder / "ranked.parquet").to_pylist()
        statuses = pq.read_table(folder / "status.parquet").to_pylist()
        assert len(statuses) == len(truth) and {r["query_id"] for r in statuses} == {r["query_id"] for r in truth}
        decisions = predict_matches(ranked, thresholds[method]["threshold"], statuses)
        for kind in ("all",) + TYPES:
            selected = truth if kind == "all" else [r for r in truth if r["transformation"] == kind]
            reports.append(dict(method=method, transformation=kind, queries=len(selected),
                                recall_at_1=evaluate_retrieval(ranked, selected, 1),
                                recall_at_5=evaluate_retrieval(ranked, selected, 5),
                                **evaluate_detection(decisions, selected)))
    with open("results/metrics/challenge.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    print(json.dumps([r for r in reports if r["transformation"] == "all"], indent=2))


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "evaluate":
        evaluate()
    else:
        raise ValueError("Use prepare or evaluate")
