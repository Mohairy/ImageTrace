"""Run the configured reference-size scalability experiment."""

import json
from pathlib import Path

from imagetrace.benchmarking import generate_figures, run_scalability
from imagetrace.config import load_config


def main():
    config = load_config()
    settings = json.loads(Path("results/metrics/lsh_settings.json").read_text())
    config["search"]["lsh_bucket_length"] = settings["bucket_length"]
    config["search"]["lsh_num_hash_tables"] = settings["num_hash_tables"]
    run_scalability(config, "data/manifests", "data/processed", "results/metrics/scalability.csv")
    generate_figures("results/metrics", "results/figures")


if __name__ == "__main__":
    main()
