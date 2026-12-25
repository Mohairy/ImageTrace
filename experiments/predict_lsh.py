"""Predict LSH candidate volume and recall from the collision model in the paper.

Compares the predictions with the measured tuning and test results:
    python experiments/predict_lsh.py
"""

import csv
import math
from pathlib import Path

DIMENSIONS = 512
METRICS = Path("results/metrics")
OUTPUT = METRICS / "lsh_prediction.csv"


def candidate_probability(cosine, bucket_length, tables):
    """Probability that two unit vectors share a bucket in at least one table."""
    distance = math.sqrt(max(0.0, 2 - 2 * cosine))
    if distance == 0:
        return 1.0
    c = bucket_length * math.sqrt(DIMENSIONS) / distance
    # erf(c / sqrt(2)) equals 2 * Phi(c) - 1 for the standard normal distribution.
    one_table = (math.erf(c / math.sqrt(2))
                 - 2 / (math.sqrt(2 * math.pi) * c) * (1 - math.exp(-c * c / 2)))
    return 1 - (1 - one_table) ** tables


def read_rows(name):
    with (METRICS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def predict():
    rows = []

    def add(quantity, group, bucket_length, tables, cosine, measured):
        rows.append({"quantity": quantity, "group": group, "bucket_length": bucket_length,
                     "num_hash_tables": tables, "mean_cosine": cosine,
                     "predicted": round(candidate_probability(cosine, bucket_length, tables), 4),
                     "measured": measured})

    # Unrelated images have a mean cosine similarity close to zero.
    for row in read_rows("lsh_tuning.csv"):
        pairs = int(row["reference_size"]) * int(row["query_count"])
        add("candidate_fraction", "unrelated", float(row["bucket_length"]),
            int(row["num_hash_tables"]), 0.0, round(int(row["candidate_count"]) / pairs, 4))

    measured = {row["transformation"]: float(row["recall_at_5"])
                for row in read_rows("accuracy.csv") if row["method"] == "sscd_lsh"}
    cosines = {row["transformation"]: float(row["mean_cosine"])
               for row in read_rows("sscd_similarity.csv")
               if row["split"] == "test" and row["pair_type"] == "matching"}
    for edit in ("crop", "resize", "rotate", "jpeg"):
        add("recall_at_5", edit, 0.01, 8, cosines[edit], measured[edit])

    # The 16-table check used the validation split, so it needs validation cosines.
    cosines = {row["transformation"]: float(row["mean_cosine"])
               for row in read_rows("sscd_similarity.csv")
               if row["split"] == "validation" and row["pair_type"] == "matching"}
    for row in read_rows("lsh_tables.csv"):
        if row["num_hash_tables"] != "16":
            continue
        if row["transformation"] == "all":
            add("candidate_fraction", "unrelated", 0.01, 16, 0.0, float(row["candidate_fraction"]))
        else:
            edit = row["transformation"]
            add("recall_at_5", edit, 0.01, 16, cosines[edit], float(row["recall_at_5"]))
    return rows


if __name__ == "__main__":
    result = predict()
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for row in result:
        print(row)
