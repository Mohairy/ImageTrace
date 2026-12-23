"""Spark BRP-LSH candidate retrieval, followed by exact cosine reranking."""

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from imagetrace.dataset import _write_json
from imagetrace.exact_search import (
    embedding_matrix, load_search_features, query_status, rank_scores, save_search_results,
)
from imagetrace.preprocessing import create_spark_session


def _spark_path(path):
    if str(path).startswith("hdfs://"):
        return str(path)
    return Path(path).absolute().as_posix()


def _vectors(spark, features, feature_path=None):
    from pyspark.ml.functions import array_to_vector
    from pyspark.sql import functions as F

    if feature_path is None:
        rows = [(row["image_id"], list(map(float, row["embedding"]))) for row in features]
        frame = spark.createDataFrame(rows, "image_id string, embedding array<float>")
    else:
        # Read the Parquet vectors in Spark; transfer only selected IDs.
        import pandas as pd

        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
        ids = pd.DataFrame({"image_id": [row["image_id"] for row in features]})
        ids = spark.createDataFrame(ids, "image_id string")
        frame = spark.read.parquet(_spark_path(feature_path))
        frame = frame.select("image_id", "embedding").join(F.broadcast(ids), "image_id")
    return frame.withColumn("features", array_to_vector("embedding")).drop("embedding")


def _signatures(model, vectors, id_column):
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    hashes = model.transform(vectors)
    signatures = hashes.select(F.col("image_id").alias(id_column),
                               F.posexplode("hashes").alias("table_index", "hash"))
    return signatures.select(id_column, "table_index",
                             vector_to_array("hash")[0].cast("long").alias("bucket"))


def build_lsh_index(spark, reference_features, config, feature_path=None):
    from pyspark.ml.feature import BucketedRandomProjectionLSH
    from pyspark.sql import functions as F

    settings = config["search"]
    vectors = _vectors(spark, reference_features, feature_path)
    algorithm = BucketedRandomProjectionLSH(
        inputCol="features", outputCol="hashes",
        bucketLength=settings.get("lsh_bucket_length", 0.01),
        numHashTables=settings.get("lsh_num_hash_tables", 8),
        seed=settings["lsh_seed"],
    )
    model = algorithm.fit(vectors)
    # Group reference IDs into bucket lists before joining query signatures.
    # This avoids shuffling a separate row for every colliding pair.
    signatures = _signatures(model, vectors, "reference_id")
    buckets = signatures.groupBy("table_index", "bucket").agg(
        F.collect_list("reference_id").alias("members")).cache()
    buckets.count()
    counts = buckets.select("table_index", "bucket", F.size("members").alias("count"))
    return {"spark": spark, "model": model, "buckets": buckets,
            "bucket_counts": counts, "feature_path": feature_path}


def close_lsh_index(index):
    index["buckets"].unpersist()


def lsh_search(lsh_model, query_features, reference_features, top_k=5, batch_size=128,
               checkpoint_dir=None):
    from pyspark.sql import functions as F

    spark = lsh_model["spark"]
    refs = sorted(reference_features, key=lambda row: row["image_id"])
    reference_ids = [row["image_id"] for row in refs]
    matrix = embedding_matrix(refs)
    ref_positions = {image_id: index for index, image_id in enumerate(reference_ids)}
    ranked = []
    statuses = []
    if not query_features:
        return ranked, statuses
    vectors = _vectors(spark, query_features, lsh_model["feature_path"])
    query_signatures = _signatures(lsh_model["model"], vectors, "query_id").cache()
    try:
        # The estimate counts bucket collisions before deduplication.
        estimates = query_signatures.join(lsh_model["bucket_counts"], ["table_index", "bucket"])
        estimates = estimates.groupBy("query_id").agg(F.sum("count").alias("pairs"))
        pair_counts = {row.query_id: row.pairs for row in estimates.collect()}
        for offset in range(0, len(query_features), batch_size):
            batch = query_features[offset:offset + batch_size]
            checkpoint = None
            if checkpoint_dir is not None:
                checkpoint = Path(checkpoint_dir) / f"batch_{offset:06d}.json"
                if checkpoint.exists():
                    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                    ranked.extend(saved["ranked"])
                    statuses.extend(saved["statuses"])
                    continue
            started = time.perf_counter()
            batch_ranked = []
            batch_statuses = []
            ids = [row["image_id"] for row in batch]
            estimated_pairs = sum(pair_counts.get(image_id, 0) for image_id in ids)
            if estimated_pairs > 5_000_000:
                raise RuntimeError("LSH batch has too many bucket collisions; reduce batch size")
            signatures = query_signatures.filter(F.col("query_id").isin(ids))
            pairs = lsh_model["buckets"].join(
                F.broadcast(signatures), ["table_index", "bucket"])
            groups = pairs.groupBy("query_id").agg(
                F.array_distinct(F.flatten(F.collect_list("members"))).alias("candidates"))
            queries_by_id = {query["image_id"]: query for query in batch}
            matched = set()
            # Stream grouped candidates rather than retaining every query's list in RAM.
            for group in groups.coalesce(spark.sparkContext.defaultParallelism).toLocalIterator():
                query = queries_by_id[group.query_id]
                candidate_ids = sorted(group.candidates)
                positions = [ref_positions[image_id] for image_id in candidate_ids]
                query_vector = np.asarray(query["embedding"], dtype=np.float32)
                scores = np.empty(len(positions), dtype=np.float32)
                for start in range(0, len(positions), 4096):
                    end = min(start + 4096, len(positions))
                    scores[start:end] = matrix[positions[start:end]] @ query_vector
                batch_ranked.extend(rank_scores(query["image_id"], candidate_ids, scores, top_k,
                                                "sscd_lsh", len(refs)))
                batch_statuses.append(query_status(query, "sscd_lsh", len(candidate_ids)))
                matched.add(query["image_id"])
            for query in batch:
                if query["image_id"] not in matched:
                    batch_statuses.append(query_status(query, "sscd_lsh", 0))
            batch_ranked.sort(key=lambda row: (row["query_id"], row["rank"]))
            batch_statuses.sort(key=lambda row: row["query_id"])
            ranked.extend(batch_ranked)
            statuses.extend(batch_statuses)
            if checkpoint is not None:
                _write_json({"ranked": batch_ranked, "statuses": batch_statuses,
                             "elapsed_seconds": time.perf_counter() - started}, checkpoint)
            print(f"LSH searched {min(offset + batch_size, len(query_features)):,}/{len(query_features):,} queries",
                  flush=True)
    finally:
        query_signatures.unpersist()
    return ranked, statuses


def tune_lsh(validation_queries, references, config, truth_path, output_dir, feature_path=None):
    from imagetrace.evaluation import evaluate_retrieval

    if any(row["split"] != "validation" for row in validation_queries):
        raise ValueError("LSH tuning accepts validation queries only")
    with Path(truth_path).open(encoding="utf-8", newline="") as stream:
        truth = [row for row in csv.DictReader(stream) if row["split"] == "validation"]
    ids = {row["image_id"] for row in validation_queries}
    truth = [row for row in truth if row["query_id"] in ids]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    progress = output / "lsh_tuning_progress.json"
    fingerprint = hashlib.sha256(json.dumps({
        "queries": sorted(ids), "references": sorted(row["image_id"] for row in references),
        "source": str(feature_path), "seed": config["search"]["lsh_seed"],
    }, sort_keys=True).encode()).hexdigest()
    reports = []
    if progress.exists():
        saved = json.loads(progress.read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Existing LSH tuning results belong to a different sample")
        reports = saved["reports"]
    spark = create_spark_session(config)
    try:
        for bucket_length in (0.005, 0.010):
            for tables in (4, 8):
                if any(row["bucket_length"] == bucket_length and row["num_hash_tables"] == tables
                       for row in reports):
                    continue
                settings = dict(config)
                settings["search"] = dict(config["search"], lsh_bucket_length=bucket_length,
                                          lsh_num_hash_tables=tables)
                start = time.perf_counter()
                index = build_lsh_index(spark, references, settings, feature_path)
                index_seconds = time.perf_counter() - start
                try:
                    start = time.perf_counter()
                    ranked, statuses = lsh_search(index, validation_queries, references)
                    search_seconds = time.perf_counter() - start
                finally:
                    close_lsh_index(index)
                reports.append({"bucket_length": bucket_length, "num_hash_tables": tables,
                                "recall_at_5": evaluate_retrieval(ranked, truth, 5),
                                "index_seconds": index_seconds, "search_seconds": search_seconds,
                                "reference_size": len(references), "query_count": len(validation_queries),
                                "candidate_count": sum(row["candidate_count"] for row in statuses)})
                _write_json({"fingerprint": fingerprint, "reports": reports}, progress)
                print(f"Tuned bucket={bucket_length}, tables={tables}, recall@5={reports[-1]['recall_at_5']:.3f}",
                      flush=True)
    finally:
        spark.stop()
    best = max(reports, key=lambda row: (row["recall_at_5"], -row["search_seconds"]))
    with (output / "lsh_tuning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    _write_json(best, output / "lsh_settings.json")
    return best


def run_lsh_search(config, manifest_path, feature_path, split, output_dir, spark_feature_path=None):
    queries, references = load_search_features(feature_path, split)
    spark_feature_path = spark_feature_path or config["search"].get("spark_feature_path") or feature_path
    output = Path(output_dir)
    chunks = output / "search_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    checkpoint = chunks / "checkpoint.json"
    parameters = {
        "split": split, "query_ids": [row["image_id"] for row in queries],
        "reference_ids": [row["image_id"] for row in references],
        "model_id": references[0]["model_id"] if references else None,
        "search": config["search"], "spark_feature_path": str(spark_feature_path),
    }
    fingerprint = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
    if checkpoint.exists():
        if json.loads(checkpoint.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
            raise ValueError("Existing LSH search chunks belong to a different run")
    else:
        _write_json({"fingerprint": fingerprint}, checkpoint)
    resumed_queries = 0
    previous_seconds = 0
    for path in chunks.glob("batch_*.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        resumed_queries += len(saved["statuses"])
        previous_seconds += saved["elapsed_seconds"]
    report_path = output / "search_report.json"
    if (resumed_queries == len(queries) and report_path.exists()
            and (output / "ranked.parquet").exists() and (output / "status.parquet").exists()):
        return dict(json.loads(report_path.read_text(encoding="utf-8")), already_complete=True)
    spark = create_spark_session(config)
    try:
        started = time.perf_counter()
        index = build_lsh_index(spark, references, config, spark_feature_path)
        index_seconds = time.perf_counter() - started
        try:
            started = time.perf_counter()
            ranked, statuses = lsh_search(index, queries, references,
                                         config["search"]["top_k"],
                                         config["search"].get("lsh_batch_size", 128), chunks)
            elapsed = time.perf_counter() - started
        finally:
            close_lsh_index(index)
        report = {"method": "sscd_lsh", "split": split, "reference_size": len(references),
                  "search_seconds": round(elapsed + previous_seconds, 3),
                  "index_seconds": round(index_seconds, 3),
                  "mean_ms_per_query": round(1000 * (elapsed + previous_seconds) / max(1, len(queries)), 3),
                  "resumed_queries": resumed_queries,
                  "spark_version": spark.version,
                  "hadoop_client_version": spark._jvm.org.apache.hadoop.util.VersionInfo.getVersion(),
                  "spark_feature_path": str(spark_feature_path),
                  "config": config}
        return save_search_results(ranked, statuses, manifest_path, split, "sscd_lsh", output_dir, report)
    finally:
        spark.stop()
