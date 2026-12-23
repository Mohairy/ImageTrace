"""Repeatable retrieval benchmarks and report figures."""

import csv
import hashlib
import json
import platform
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from imagetrace.evaluation import evaluate_retrieval, load_truth
from imagetrace.exact_search import exact_search, load_search_features
from imagetrace.schemas import METHODS


def fixed_query_sample(truth, count, seed):
    if count >= len(truth):
        return truth
    groups = defaultdict(list)
    for row in truth:
        groups[(row["match_exists"], row["transformation"])].append(row)
    rng = random.Random(seed)
    selected = []
    per_group = max(1, count // len(groups))
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda row: row["query_id"])
        selected.extend(rng.sample(group, min(per_group, len(group))))
    return selected[:count]


def run_experiment(config, method, dataset_size, manifest_dir="data/manifests",
                   processed_dir="data/processed", sample_queries=200, repetitions=None,
                   spark=None, features=None, repeat_start=1):
    manifest_dir = Path(manifest_dir)
    truth = fixed_query_sample(load_truth(manifest_dir / "ground_truth.csv", "test"),
                               sample_queries, config["project"]["seed"])
    query_ids = {row["query_id"] for row in truth}
    subsets = json.loads((manifest_dir / "reference_subsets.json").read_text())
    reference_ids = set(subsets[str(dataset_size)])
    if features is None:
        filename = "phash_features.parquet" if method == "phash" else "sscd_features.parquet"
        if method == "phash":
            features = pq.read_table(Path(processed_dir) / filename).to_pylist()
        else:
            feature_queries, feature_refs = load_search_features(Path(processed_dir) / filename, "test")
            features = feature_refs + feature_queries
    references = [row for row in features if row["image_id"] in reference_ids]
    queries = [row for row in features if row["image_id"] in query_ids]
    repetitions = repetitions or config["experiments"]["repetitions"]
    reports = []
    for repeat in range(repeat_start, repeat_start + repetitions):
        index_seconds = 0
        if method == "phash":
            from imagetrace.phash import search_phash

            start = time.perf_counter()
            ranked, statuses = search_phash(queries, references, config["search"]["top_k"])
            elapsed = time.perf_counter() - start
        elif method == "sscd_exact":
            start = time.perf_counter()
            ranked, statuses = exact_search(queries, references, config["search"]["top_k"],
                                           config["search"]["exact_batch_size"])
            elapsed = time.perf_counter() - start
        else:
            from imagetrace.lsh_search import build_lsh_index, close_lsh_index, lsh_search

            start = time.perf_counter()
            index = build_lsh_index(spark, references, config,
                                    config["search"].get("spark_feature_path"))
            index_seconds = time.perf_counter() - start
            try:
                start = time.perf_counter()
                ranked, statuses = lsh_search(index, queries, references, config["search"]["top_k"])
                elapsed = time.perf_counter() - start
            finally:
                close_lsh_index(index)
        reports.append({"method": method, "reference_size": len(references),
                        "query_count": len(truth), "split": "test", "repetition": repeat,
                        "seed": config["project"]["seed"], "index_seconds": index_seconds,
                        "search_seconds": elapsed, "candidate_count": sum(row["candidate_count"] for row in statuses),
                        "recall_at_1": evaluate_retrieval(ranked, truth, 1),
                        "recall_at_5": evaluate_retrieval(ranked, truth, 5),
                        "queries_per_second": len(truth) / max(elapsed, 0.001),
                        "hardware": platform.machine(), "status": "ok"})
        print(f"{method}: {dataset_size:,} references, repeat {repeat}, {elapsed:.2f}s", flush=True)
    return reports


def run_scalability(config, manifest_dir, processed_dir, output_path, methods=METHODS,
                    sizes=None, sample_queries=200, repetitions=None, resume=False):
    sizes = sizes or config["experiments"]["reference_sizes"]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    repetitions = repetitions or config["experiments"]["repetitions"]
    manifest_dir = Path(manifest_dir)
    context = {"seed": config["project"]["seed"], "sample_queries": sample_queries,
               "search": config["search"], "spark": config["spark"],
               "truth_sha256": hashlib.sha256((manifest_dir / "ground_truth.csv").read_bytes()).hexdigest(),
               "subsets_sha256": hashlib.sha256((manifest_dir / "reference_subsets.json").read_bytes()).hexdigest()}
    context_path = output.with_suffix(".context.json")
    reports = []
    if resume and output.exists():
        if not context_path.exists() or json.loads(context_path.read_text(encoding="utf-8")) != context:
            raise ValueError("Existing scalability trials use a different experiment configuration")
        reports = _read_csv(output)
    else:
        context_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
    for method in methods:
        filename = "phash_features.parquet" if method == "phash" else "sscd_features.parquet"
        if method == "phash":
            features = pq.read_table(Path(processed_dir) / filename).to_pylist()
        else:
            feature_queries, feature_refs = load_search_features(Path(processed_dir) / filename, "test")
            features = feature_refs + feature_queries
        spark = None
        if method == "sscd_lsh":
            from imagetrace.preprocessing import create_spark_session

            spark = create_spark_session(config)
        try:
            for size in sizes:
                completed = {int(row["repetition"]) for row in reports
                             if row["method"] == method and int(row["reference_size"]) == size
                             and row["status"] == "ok"}
                for repeat in range(1, repetitions + 1):
                    if repeat in completed:
                        continue
                    reports.extend(run_experiment(config, method, size, manifest_dir, processed_dir,
                                                  sample_queries, 1, spark, features, repeat))
                    with output.open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
                        writer.writeheader()
                        writer.writerows(reports)
        finally:
            if spark:
                spark.stop()
    return reports


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_scalability(results_path):
    """Summarize repeated measurements and compare against exact SSCD search."""
    results = Path(results_path)
    groups = defaultdict(list)
    for row in _read_csv(results / "scalability.csv"):
        if row["status"] == "ok":
            groups[(row["method"], int(row["reference_size"]))].append(row)
    summary = []
    for (method, size), rows in sorted(groups.items()):
        times = [float(row["search_seconds"]) for row in rows]
        median = statistics.median(times)
        baseline = groups.get(("sscd_exact", size), [])
        speedup = None
        if baseline:
            baseline_times = [float(row["search_seconds"]) for row in baseline]
            speedup = statistics.median(baseline_times) / median
        query_count = int(rows[0]["query_count"])
        summary.append({"method": method, "reference_size": size, "repetitions": len(rows),
                        "query_count": query_count, "median_search_seconds": median,
                        "min_search_seconds": min(times), "max_search_seconds": max(times),
                        "median_index_seconds": statistics.median(float(row["index_seconds"]) for row in rows),
                        "median_latency_ms": 1000 * median / query_count,
                        "queries_per_second": query_count / median,
                        "speedup_over_exact": speedup,
                        "recall_at_5": statistics.median(float(row["recall_at_5"]) for row in rows),
                        "candidate_count": statistics.median(int(row["candidate_count"]) for row in rows)})
    if summary:
        with (results / "scalability_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return summary


def generate_figures(results_path, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    results = Path(results_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    accuracy_file = results / "accuracy.csv"
    if accuracy_file.exists():
        rows = _read_csv(accuracy_file)
        overall = [row for row in rows if row["transformation"] == "all"]
        methods = [row["method"] for row in overall]
        x = np.arange(len(methods))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - .18, [float(row["recall_at_1"]) for row in overall], .36, label="Recall@1")
        ax.bar(x + .18, [float(row["recall_at_5"]) for row in overall], .36, label="Recall@5")
        ax.set_xticks(x, methods)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.set_ylabel("Recall")
        fig.tight_layout()
        fig.savefig(output / "retrieval_recall.png", dpi=180)
        plt.close(fig)
        edits = ["crop", "resize", "rotate", "jpeg"]
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(edits))
        width = .8 / max(1, len(methods))
        for index, method in enumerate(methods):
            by_edit = {row["transformation"]: float(row["recall_at_5"])
                       for row in rows if row["method"] == method}
            ax.bar(x + index * width, [by_edit[edit] for edit in edits], width, label=method)
        ax.set_xticks(x + width * (len(methods) - 1) / 2, edits)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Recall@5")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "recall_by_transformation.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(1, len(overall), figsize=(4 * len(overall), 4), squeeze=False)
        for ax, row in zip(axes[0], overall):
            matrix = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"]) ]])
            ax.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
            ax.set_xticks([0, 1], ["No match", "Match"])
            ax.set_yticks([0, 1], ["No match", "Match"])
            ax.set_title(row["method"])
            ax.set_xlabel("Predicted")
        axes[0][0].set_ylabel("Actual")
        fig.tight_layout()
        fig.savefig(output / "confusion_matrices.png", dpi=180)
        plt.close(fig)
    if (results / "scalability.csv").exists():
        summarize_scalability(results)
        rows = _read_csv(results / "scalability.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in sorted({row["method"] for row in rows}):
            grouped = defaultdict(list)
            for row in rows:
                if row["method"] == method:
                    grouped[int(row["reference_size"])].append(float(row["search_seconds"]))
            sizes = sorted(grouped)
            ax.plot(sizes, [statistics.median(grouped[size]) for size in sizes], "o-", label=method)
        ax.set_xlabel("Reference images")
        ax.set_ylabel("Median search time (s)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "search_scalability.png", dpi=180)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in sorted({row["method"] for row in rows}):
            selected = [row for row in rows if row["method"] == method]
            ax.scatter([float(row["search_seconds"]) for row in selected],
                       [float(row["recall_at_5"]) for row in selected], label=method)
        ax.set_xlabel("Search time (s)")
        ax.set_ylabel("Recall@5")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "recall_time_tradeoff.png", dpi=180)
        plt.close(fig)
    if (results / "preprocessing.csv").exists():
        rows = _read_csv(results / "preprocessing.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        sizes = sorted({int(row["size"]) for row in rows})
        for size in sizes:
            selected = [row for row in rows if int(row["size"]) == size and row.get("status", "ok") == "ok"]
            ax.plot([row["mode"] for row in selected],
                    [float(row["speedup"]) for row in selected], "o-", label=f"{size:,} images")
        ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel("Speedup over sequential")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "preprocessing_speedup.png", dpi=180)
        plt.close(fig)
