"""64-bit perceptual hashes and Hamming-distance retrieval."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from imagetrace.dataset import _write_json, _write_parquet
from imagetrace.schemas import PHASH_FEATURES_SCHEMA, RANKED_SCHEMA, STATUS_SCHEMA


def compute_phash(image_path):
    """Return the 16-character hexadecimal ImageHash pHash."""
    import imagehash

    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return str(imagehash.phash(rgb, hash_size=8))


def _compute_feature(row):
    try:
        fingerprint = compute_phash(row["path"])
        feature = {"image_id": row["image_id"], "role": row["role"],
                   "split": row["split"], "phash": fingerprint}
        return feature, None
    except (OSError, ValueError) as error:
        return None, {"image_id": row["image_id"], "error": str(error)}


def extract_phash_features(validated_manifest, config):
    """Extract reference and query hashes, retaining a record of failed images."""
    if config["phash"]["hash_size"] != 8:
        raise ValueError("The shared pHash contract requires hash_size=8")
    images = []
    errors = []
    for row in validated_manifest:
        if row["role"] == "heldout":
            continue
        if not row.get("valid", True):
            errors.append({"image_id": row["image_id"], "error": "Invalid input image"})
            continue
        images.append(row)
    features = []
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as executor:
        for index, result in enumerate(executor.map(_compute_feature, images), 1):
            feature, error = result
            if error:
                errors.append(error)
            else:
                features.append(feature)
            if index % 5000 == 0:
                print(f"Hashed {index:,}/{len(images):,} images", flush=True)
    return features, errors


def search_phash(query_features, reference_features, top_k=5):
    """Return ranked candidates and one status per query."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    references = sorted(reference_features, key=lambda row: row["image_id"])
    reference_hashes = np.array([int(row["phash"], 16) for row in references],
                                dtype=np.uint64)
    # Look up the number of set bits in each byte of a 64-bit XOR value.
    bit_counts = np.array([number.bit_count() for number in range(256)], dtype=np.uint8)
    ranked = []
    statuses = []
    for query in query_features:
        query_hash = np.uint64(int(query["phash"], 16))
        xor_values = np.bitwise_xor(reference_hashes, query_hash)
        bytes_per_hash = xor_values.view(np.uint8).reshape(-1, 8)
        distances = bit_counts[bytes_per_hash].sum(axis=1)
        # References are sorted by ID, so stable sorting resolves equal distances.
        nearest = np.argsort(distances, kind="stable")[:top_k]
        for rank, index in enumerate(nearest, 1):
            distance = int(distances[index])
            ranked.append({"query_id": query["image_id"],
                           "reference_id": references[index]["image_id"],
                           "method": "phash", "rank": rank, "score": 1 - distance / 64,
                           "distance": distance, "reference_size": len(references)})
        status = {"query_id": query["image_id"], "method": "phash",
                  "split": query["split"], "status": "ok" if len(nearest) else "no_candidates",
                  "reason": None if len(nearest) else "No reference features",
                  "candidate_count": len(references)}
        statuses.append(status)
    return ranked, statuses


def run_phash_extraction(config, manifest_path, output_dir):
    import imagehash

    started = time.perf_counter()
    manifest = pq.read_table(manifest_path).to_pylist()
    features, errors = extract_phash_features(manifest, config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_parquet(features, PHASH_FEATURES_SCHEMA, output / "phash_features.parquet")
    _write_json(errors, output / "phash_errors.json")
    elapsed = time.perf_counter() - started
    report = {"features": len(features), "failures": len(errors),
              "elapsed_seconds": round(elapsed, 3),
              "images_per_second": round(len(features) / elapsed, 3),
              "imagehash_version": imagehash.__version__, "config": config}
    _write_json(report, output / "phash_extraction_report.json")
    return report


def run_phash_search(config, manifest_path, feature_path, split, output_dir):
    manifest = pq.read_table(manifest_path).to_pylist()
    features = pq.read_table(feature_path).to_pylist()
    references = []
    queries = []
    for feature in features:
        if feature["role"] == "reference":
            references.append(feature)
        elif feature["role"] == "query" and feature["split"] == split:
            queries.append(feature)
    started = time.perf_counter()
    ranked, statuses = search_phash(queries, references, config["search"]["top_k"])
    search_seconds = time.perf_counter() - started
    completed = {row["query_id"] for row in statuses}
    for row in manifest:
        if row["role"] == "query" and row["split"] == split and row["image_id"] not in completed:
            statuses.append({"query_id": row["image_id"], "method": "phash",
                             "split": split, "status": "error", "reason": "Missing query pHash",
                             "candidate_count": 0})
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_parquet(ranked, RANKED_SCHEMA, output / "ranked.parquet")
    _write_parquet(statuses, STATUS_SCHEMA, output / "status.parquet")
    report = {"method": "phash", "split": split, "reference_size": len(references),
              "query_count": len(statuses), "ranked_rows": len(ranked),
              "search_seconds": round(search_seconds, 3),
              "mean_ms_per_query": round(1000 * search_seconds / max(1, len(queries)), 3),
              "config": config}
    _write_json(report, output / "search_report.json")
    return report
