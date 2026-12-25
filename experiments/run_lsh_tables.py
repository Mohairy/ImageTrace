"""Compare 8 and 16 Spark LSH tables on the full validation split.

This checks the paper's collision model for 16 tables. It does not change the frozen
settings in lsh_settings.json and does not use the test split:
    python experiments/run_lsh_tables.py
"""

import argparse
import csv
import os
import platform
import time
from pathlib import Path

from predict_lsh import candidate_probability

from imagetrace.config import load_config
from imagetrace.evaluation import evaluate_retrieval, load_truth
from imagetrace.exact_search import load_search_features
from imagetrace.lsh_search import build_lsh_index, close_lsh_index, lsh_search
from imagetrace.preprocessing import create_spark_session

EDITS = ("crop", "resize", "rotate", "jpeg")


def read_validation_cosines(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return {row["transformation"]: float(row["mean_cosine"]) for row in csv.DictReader(stream)
                if row["split"] == "validation" and row["pair_type"] == "matching"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--features", default="data/processed/sscd_features.parquet")
    parser.add_argument("--spark-features", help="HDFS URI or local path; default: --features")
    parser.add_argument("--truth", default="data/manifests/ground_truth.csv")
    parser.add_argument("--similarity", default="results/metrics/sscd_similarity.csv")
    parser.add_argument("--output", default="results/metrics/lsh_tables.csv")
    parser.add_argument("--tables", nargs="+", type=int, default=[8, 16])
    # 16 tables collide too often for the default batch of 128 queries.
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    config = load_config(args.config)
    queries, references = load_search_features(args.features, "validation")
    truth = load_truth(args.truth, "validation")
    cosines = read_validation_cosines(args.similarity)
    bucket_length = 0.01
    rows = []
    spark = create_spark_session(config)
    try:
        for tables in args.tables:
            settings = dict(config, search=dict(config["search"], lsh_bucket_length=bucket_length,
                                                lsh_num_hash_tables=tables))
            started = time.perf_counter()
            index = build_lsh_index(spark, references, settings, args.spark_features or args.features)
            index_seconds = time.perf_counter() - started
            try:
                started = time.perf_counter()
                ranked, statuses = lsh_search(index, queries, references,
                                              config["search"]["top_k"], args.batch_size)
                search_seconds = time.perf_counter() - started
            finally:
                close_lsh_index(index)
            candidates = sum(row["candidate_count"] for row in statuses)
            for edit in ("all", *EDITS):
                selected = [row for row in truth if edit in ("all", row["transformation"])]
                predicted = [candidate_probability(cosines[name], bucket_length, tables)
                             for name in (EDITS if edit == "all" else (edit,))]
                rows.append({
                    "split": "validation", "bucket_length": bucket_length,
                    "num_hash_tables": tables, "transformation": edit,
                    "query_count": len(selected), "reference_size": len(references),
                    "recall_at_5": evaluate_retrieval(ranked, selected, 5),
                    "predicted_recall": round(sum(predicted) / len(predicted), 4),
                    "candidate_count": candidates if edit == "all" else "",
                    "candidate_fraction": round(candidates / (len(queries) * len(references)), 4)
                    if edit == "all" else "",
                    "predicted_fraction": round(candidate_probability(0, bucket_length, tables), 4)
                    if edit == "all" else "",
                    "index_seconds": round(index_seconds, 3) if edit == "all" else "",
                    "search_seconds": round(search_seconds, 3) if edit == "all" else "",
                    "batch_size": args.batch_size, "spark_master": config["spark"]["master"],
                    "logical_cpus": os.cpu_count(), "processor": platform.processor()})
                print(rows[-1], flush=True)
    finally:
        spark.stop()
    with Path(args.output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
