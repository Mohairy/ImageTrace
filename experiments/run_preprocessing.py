"""Compare sequential and Spark image validation."""

import argparse

from imagetrace.config import load_config
from imagetrace.preprocessing import benchmark_preprocessing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--manifest", default="data/manifests/pilot/images.parquet")
    parser.add_argument("--sizes", type=int, nargs="+", default=[500])
    parser.add_argument("--output", default="results/metrics/preprocessing.csv")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    benchmark_preprocessing(load_config(args.config), args.sizes, args.manifest, args.output, args.resume)


if __name__ == "__main__":
    main()
