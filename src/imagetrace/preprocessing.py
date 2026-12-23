"""Spark binary-file ingestion and image validation."""

import csv
import hashlib
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from imagetrace.schemas import IMAGE_METADATA_SCHEMA, IMAGES_SCHEMA
from imagetrace.storage import spark_schema, write_features


def create_spark_session(config):
    import pyspark
    from pyspark.sql import SparkSession

    settings = config["spark"]
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.setdefault("SPARK_HOME", str(Path(pyspark.__file__).parent))
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (
        SparkSession.builder.appName(settings.get("app_name", "ImageTrace"))
        .master(settings["master"])
        .config("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
        .config("spark.driver.memory", settings.get("driver_memory", "2g"))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.files.openCostInBytes", 65536)
        .config("spark.sql.sources.parallelPartitionDiscovery.threshold", 1000)
        .config("spark.sql.sources.parallelPartitionDiscovery.parallelism", 64)
        .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def ingest_images(spark, input_path):
    if isinstance(input_path, list):
        paths = input_path
    elif Path(input_path).is_dir():
        paths = [path for path in Path(input_path).rglob("*") if path.is_file()]
    else:
        paths = [input_path]
    absolute_paths = [Path(path).absolute().as_posix() for path in paths]
    return spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(absolute_paths)


def _relative_uri(uri, root):
    path = unquote(urlparse(uri).path)
    if os.name == "nt" and path.startswith("/") and path[2:3] == ":":
        path = path[1:]
    return Path(path).relative_to(Path(root)).as_posix()


def decode_image(content, file_size):
    result = {"width": None, "height": None, "format": None,
              "file_size_bytes": file_size, "valid": False, "error_message": None}
    try:
        with Image.open(io.BytesIO(content)) as original:
            result["format"] = original.format
            image = ImageOps.exif_transpose(original)
            image.load()
            result["width"], result["height"] = image.size
            result["valid"] = image.width > 0 and image.height > 0
            if not result["valid"]:
                result["error_message"] = "Invalid image dimensions"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        result["error_message"] = type(error).__name__
    return result


def _decode_partition(rows):
    root = str(Path.cwd())
    for row in rows:
        result = decode_image(bytes(row.content), row.length)
        result["path"] = _relative_uri(row.path, root)
        yield result


def validate_images(image_df, manifest_df):
    from pyspark.sql import functions as F

    spark = image_df.sparkSession
    # Decode inside Spark workers. Only compact metadata is joined with the manifest.
    fields = [field for field in IMAGE_METADATA_SCHEMA
              if field.name not in ("image_id", "role", "split")]
    decoded = spark.createDataFrame(
        image_df.select("path", "length", "content").rdd.mapPartitions(_decode_partition),
        spark_schema(pa.schema(fields)),
    )
    keys = ["image_id", "path", "role", "split"]
    # Keep manifest rows even when their source file is missing.
    metadata = manifest_df.select(*keys).join(decoded, "path", "left")
    metadata = metadata.withColumn("error_message", F.when(
        F.col("valid").isNull(), F.lit("Missing input image")).otherwise(F.col("error_message")))
    metadata = metadata.withColumn("valid", F.coalesce("valid", F.lit(False)))
    metadata = metadata.withColumn("file_size_bytes", F.coalesce("file_size_bytes", F.lit(0).cast("long")))
    return metadata.select(*IMAGE_METADATA_SCHEMA.names)


def sequential_validate(manifest):
    results = []
    for row in manifest:
        identity = {key: row[key] for key in ("image_id", "path", "role", "split")}
        try:
            content = Path(row["path"]).read_bytes()
            identity.update(decode_image(content, len(content)))
            results.append(identity)
        except OSError:
            identity.update(width=None, height=None, format=None, file_size_bytes=0,
                            valid=False, error_message="Missing input image")
            results.append(identity)
    return results


def _spark_validate(spark, manifest, paths):
    manifest_df = spark.createDataFrame(manifest, spark_schema(IMAGES_SCHEMA))
    image_df = ingest_images(spark, paths)
    return validate_images(image_df, manifest_df)


def run_preprocessing(config, manifest_path, output_dir):
    manifest = pq.read_table(manifest_path).to_pylist()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    chunks = output / "metadata_chunks"
    chunks.mkdir(exist_ok=True)
    chunk_size = config["spark"].get("validation_chunk_size", 5000)
    checkpoint = chunks / "checkpoint.json"
    fingerprint = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    parameters = {"manifest_sha256": fingerprint, "chunk_size": chunk_size,
                  "master": config["spark"]["master"], "python": sys.version.split()[0]}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        for key in ("manifest_sha256", "chunk_size", "python"):
            if saved[key] != parameters[key]:
                raise ValueError("Existing metadata chunks belong to another manifest or configuration")
    else:
        checkpoint.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    final_path = output / "image_metadata.parquet"
    report_path = output / "preprocessing_report.json"
    if final_path.exists() and report_path.exists():
        expected_chunks = [chunks / f"chunk_{offset:06d}.parquet"
                           for offset in range(0, len(manifest), chunk_size)]
        if all(path.exists() for path in expected_chunks):
            if pq.read_metadata(final_path).num_rows != len(manifest):
                raise ValueError("Completed metadata row count differs from the manifest")
            return json.loads(report_path.read_text(encoding="utf-8"))
    spark = create_spark_session(config)
    try:
        started = time.perf_counter()
        completed = 0
        resumed = 0
        for offset in range(0, len(manifest), chunk_size):
            sample = manifest[offset:offset + chunk_size]
            path = chunks / f"chunk_{offset:06d}.parquet"
            if path.exists():
                resumed += len(sample)
            else:
                paths = [row["path"] for row in sample if Path(row["path"]).is_file()]
                metadata = _spark_validate(spark, sample, paths)
                write_features(metadata, path, IMAGE_METADATA_SCHEMA)
            completed += len(sample)
            print(f"Validated {completed:,}/{len(manifest):,} images", flush=True)
        tables = []
        for offset in range(0, len(manifest), chunk_size):
            tables.append(pq.read_table(chunks / f"chunk_{offset:06d}.parquet"))
        write_features(pa.concat_tables(tables), final_path, IMAGE_METADATA_SCHEMA)
        elapsed = time.perf_counter() - started
        result = pq.read_table(output / "image_metadata.parquet").to_pylist()
        valid = sum(row["valid"] for row in result)
        errors = Counter(row["error_message"] for row in result if not row["valid"])
        report = {"images": len(result), "valid": valid, "invalid": len(result) - valid,
                  "bytes": sum(row["file_size_bytes"] for row in result),
                  "master": spark.sparkContext.master, "spark_version": spark.version,
                  "python_version": sys.version.split()[0],
                  "java_version": spark._jvm.java.lang.System.getProperty("java.version"),
                  "shuffle_partitions": config["spark"]["shuffle_partitions"],
                  "cores": spark.sparkContext.defaultParallelism,
                  "cache_policy": "No explicit caching",
                  "error_reasons": dict(errors),
                  "elapsed_seconds": round(elapsed, 3),
                  "resumed_images": resumed,
                  "chunks": len(tables),
                  "files_per_second": round((len(result) - resumed) / elapsed, 3)}
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        spark.stop()


def benchmark_preprocessing(config, dataset_sizes, manifest_path, output_path, resume=False):
    manifest = pq.read_table(manifest_path).to_pylist()
    reports = []
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume and path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            reports = list(csv.DictReader(stream))
    for size in dataset_sizes:
        sample = manifest[:size]
        completed = {row["mode"]: row for row in reports
                     if int(row["size"]) == len(sample) and row.get("status") == "ok"}
        if all(mode in completed for mode in ("sequential", "local[1]", "local[2]", "local[4]", "local[*]")):
            continue
        start = time.perf_counter()
        expected = sequential_validate(sample)
        baseline = time.perf_counter() - start
        if "sequential" in completed:
            baseline = float(completed["sequential"]["seconds"])
        else:
            reports.append({"mode": "sequential", "size": len(sample), "seconds": baseline,
                            "bytes": sum(row["file_size_bytes"] for row in expected),
                            "failures": sum(not row["valid"] for row in expected), "speedup": 1,
                            "files_per_second": len(sample) / baseline, "cores": 1,
                            "partitions": 1, "cache_policy": "OS cache not cleared", "status": "ok"})
            _write_benchmark_csv(reports, path)
        for master in ("local[1]", "local[2]", "local[4]", "local[*]"):
            if master in completed:
                continue
            settings = dict(config)
            settings["spark"] = dict(config["spark"], master=master.replace("]", ",4]"))
            spark = create_spark_session(settings)
            try:
                start = time.perf_counter()
                paths = [row["path"] for row in sample if Path(row["path"]).is_file()]
                df = _spark_validate(spark, sample, paths)
                actual = [row.asDict() for row in df.collect()]
                elapsed = time.perf_counter() - start
                assert sorted(actual, key=lambda row: row["image_id"]) == sorted(
                    expected, key=lambda row: row["image_id"])
                reports.append({"mode": master, "size": len(sample), "seconds": elapsed,
                                "bytes": sum(row["file_size_bytes"] for row in actual),
                                "failures": sum(not row["valid"] for row in actual),
                                "speedup": baseline / elapsed,
                                "files_per_second": len(sample) / elapsed,
                                "cores": spark.sparkContext.defaultParallelism,
                                "partitions": df.rdd.getNumPartitions(),
                                "cache_policy": "OS cache not cleared; no Spark cache",
                                "status": "ok"})
                _write_benchmark_csv(reports, path)
                print(f"{master}: {len(sample)} images in {elapsed:.2f}s", flush=True)
            finally:
                spark.stop()
    return reports


def _write_benchmark_csv(reports, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
