"""Profile image sizes with Spark and count IQR outliers.

Reads the validated metadata written by the preprocess command:
    python experiments/profile_images.py data/processed/image_metadata.parquet
Only original images (reference and held-out) are profiled when a role column exists.
"""

import csv
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

COLUMNS = ["width", "height", "aspect_ratio", "file_kb"]


def profile(metadata):
    if "role" in metadata.columns:
        metadata = metadata.filter(F.col("role") != "query")
    if "valid" in metadata.columns:
        metadata = metadata.filter("valid")
    images = (metadata
              .withColumn("aspect_ratio", F.col("width") / F.col("height"))
              .withColumn("file_kb", F.col("file_size_bytes") / 1000)
              .cache())
    total = images.count()
    # relativeError=0 asks Spark for exact quantiles.
    quantiles = images.approxQuantile(COLUMNS, [0.0, 0.25, 0.5, 0.75, 1.0], 0.0)
    rows = []
    for name, (low, q1, median, q3, high) in zip(COLUMNS, quantiles):
        spread = q3 - q1
        lower, upper = q1 - 1.5 * spread, q3 + 1.5 * spread
        outliers = images.filter((F.col(name) < lower) | (F.col(name) > upper)).count()
        rows.append({"column": name, "images": total, "min": low, "q1": q1,
                     "median": median, "q3": q3, "max": high,
                     "iqr_outliers": outliers, "outlier_percent": 100 * outliers / total})
    images.unpersist()
    return rows


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "data/processed/image_metadata.parquet"
    output = sys.argv[2] if len(sys.argv) > 2 else "results/metrics/image_profile.csv"
    spark = SparkSession.builder.appName("ImageProfile").master("local[4]").getOrCreate()
    try:
        if source.endswith(".csv"):
            frame = spark.read.csv(source, header=True, inferSchema=True)
        else:
            frame = spark.read.parquet(source)
        result = profile(frame)
    finally:
        spark.stop()
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        print(row)
