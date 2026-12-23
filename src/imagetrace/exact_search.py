"""Exact SSCD cosine search using bounded NumPy batches."""

import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from imagetrace.dataset import _write_json, _write_parquet
from imagetrace.schemas import EMBEDDING_DIM, RANKED_SCHEMA, STATUS_SCHEMA


def embedding_matrix(features):
    if not features:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    matrix = np.array([row["embedding"] for row in features], dtype=np.float32)
    if matrix.shape != (len(features), EMBEDDING_DIM):
        raise ValueError("Expected 512-dimensional SSCD embeddings")
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
        raise ValueError("Embeddings must be finite and normalized")
    return matrix


def rank_scores(query_id, reference_ids, scores, top_k, method, reference_size):
    scores = np.clip(scores, -1, 1)
    nearest = np.argsort(-scores, kind="stable")[:top_k]
    rows = []
    for rank, index in enumerate(nearest, 1):
        score = float(scores[index])
        rows.append({"query_id": query_id, "reference_id": reference_ids[index],
                     "method": method, "rank": rank, "score": score,
                     "distance": math.sqrt(max(0, 2 - 2 * score)),
                     "reference_size": reference_size})
    return rows


def query_status(query, method, candidate_count):
    return {"query_id": query["image_id"], "method": method, "split": query["split"],
            "status": "ok" if candidate_count else "no_candidates",
            "reason": None if candidate_count else "No candidates",
            "candidate_count": candidate_count}


def exact_search(query_vectors, reference_vectors, top_k=5, batch_size=64):
    if top_k < 1 or batch_size < 1:
        raise ValueError("top_k and batch_size must be positive")
    references = sorted(reference_vectors, key=lambda row: row["image_id"])
    reference_ids = [row["image_id"] for row in references]
    reference_matrix = embedding_matrix(references)
    ranked = []
    statuses = []
    for offset in range(0, len(query_vectors), batch_size):
        batch = query_vectors[offset:offset + batch_size]
        scores = embedding_matrix(batch) @ reference_matrix.T
        for position, query in enumerate(batch):
            ranked.extend(rank_scores(query["image_id"], reference_ids, scores[position],
                                      top_k, "sscd_exact", len(references)))
            statuses.append(query_status(query, "sscd_exact", len(references)))
    return ranked, statuses


def load_search_features(feature_path, split, reference_ids=None):
    table = pq.read_table(feature_path)
    matrix = table["embedding"].combine_chunks().values.to_numpy().reshape(-1, EMBEDDING_DIM)
    features = table.drop(["embedding"]).to_pylist()
    references = []
    queries = []
    for index, row in enumerate(features):
        row["embedding"] = matrix[index]
        if row["role"] == "reference" and (reference_ids is None or row["image_id"] in reference_ids):
            references.append(row)
        elif row["role"] == "query" and row["split"] == split:
            queries.append(row)
    model_ids = {row["model_id"] for row in references + queries}
    if len(model_ids) > 1:
        raise ValueError("Search requires a single compatible SSCD model")
    return queries, references


def save_search_results(ranked, statuses, manifest_path, split, method, output_dir, report):
    completed = {row["query_id"] for row in statuses}
    manifest = pq.read_table(manifest_path).to_pylist()
    for row in manifest:
        if row["role"] == "query" and row["split"] == split and row["image_id"] not in completed:
            statuses.append({"query_id": row["image_id"], "method": method, "split": split,
                             "status": "error", "reason": "Missing query embedding",
                             "candidate_count": 0})
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_parquet(ranked, RANKED_SCHEMA, output / "ranked.parquet")
    _write_parquet(statuses, STATUS_SCHEMA, output / "status.parquet")
    report["query_count"] = len(statuses)
    report["ranked_rows"] = len(ranked)
    report["candidate_count"] = sum(row["candidate_count"] for row in statuses)
    _write_json(report, output / "search_report.json")
    return report


def run_exact_search(config, manifest_path, feature_path, split, output_dir):
    queries, references = load_search_features(feature_path, split)
    start = time.perf_counter()
    ranked, statuses = exact_search(queries, references, config["search"]["top_k"],
                                   config["search"]["exact_batch_size"])
    elapsed = time.perf_counter() - start
    report = {"method": "sscd_exact", "split": split, "reference_size": len(references),
              "search_seconds": round(elapsed, 3), "index_seconds": 0,
              "mean_ms_per_query": round(1000 * elapsed / max(1, len(queries)), 3),
              "config": config}
    return save_search_results(ranked, statuses, manifest_path, split, "sscd_exact", output_dir, report)
