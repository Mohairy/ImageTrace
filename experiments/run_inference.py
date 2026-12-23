"""Measure SSCD extraction on the same images using CPU and GPU."""

import argparse

from imagetrace.config import load_config
from imagetrace.embeddings import benchmark_inference, compare_query_similarities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="data/processed/image_metadata.parquet")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--output", default="results/metrics/inference.csv")
    parser.add_argument("--features", default="data/processed/sscd_features.parquet")
    parser.add_argument("--truth", default="data/manifests/ground_truth.csv")
    parser.add_argument("--similarity-output", default="results/metrics/sscd_similarity.csv")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = load_config(args.config)
    for row in benchmark_inference(config, args.manifest, args.output, args.count):
        print(row)
    compare_query_similarities(args.features, args.truth, args.similarity_output, config["project"]["seed"])


if __name__ == "__main__":
    main()
