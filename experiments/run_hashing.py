"""Time the full pHash extraction and publish the report as CSV.

Each trial hashes every valid reference and query image again:
    python experiments/run_hashing.py --machine "CPU name, RAM"
"""

import argparse
import csv
import os
from datetime import datetime, timezone
from pathlib import Path

from imagetrace.config import load_config
from imagetrace.phash import run_phash_extraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/processed/image_metadata.parquet")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output", default="results/metrics/phash_extraction.csv")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--machine", required=True, help="Readable processor and memory description")
    args = parser.parse_args()

    config = load_config(args.config)
    rows = []
    for trial in range(1, args.repetitions + 1):
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report = run_phash_extraction(config, args.manifest, args.processed_dir)
        rows.append({"trial": trial, "started_utc": started, "features": report["features"],
                     "failures": report["failures"], "elapsed_seconds": report["elapsed_seconds"],
                     "images_per_second": report["images_per_second"],
                     "threads": min(8, os.cpu_count() or 1), "logical_cpus": os.cpu_count(),
                     "imagehash_version": report["imagehash_version"], "machine": args.machine})
        print(rows[-1], flush=True)
    with Path(args.output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
