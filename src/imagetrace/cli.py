"""Command-line entry points for the ImageTrace pipeline."""

import argparse
import json
from pathlib import Path

from imagetrace.config import load_config
from imagetrace.schemas import METHODS


def build_parser():
    parser = argparse.ArgumentParser(prog="imagetrace")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-data", "generate-queries", "preprocess", "extract", "tune-lsh", "calibrate", "search",
                 "evaluate", "benchmark", "check-config"):
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/default.yaml")
        if name == "prepare-data":
            command.add_argument("--output-dir", default="data/manifests")
        if name == "generate-queries":
            command.add_argument("--manifest-dir", default="data/manifests")
            command.add_argument("--query-dir")
        if name == "preprocess":
            command.add_argument("--manifest", default="data/manifests/images.parquet")
            command.add_argument("--output-dir", default="data/processed")
        if name == "extract":
            command.add_argument("--method", choices=("phash", "sscd"), required=True)
            command.add_argument("--manifest", default="data/manifests/images.parquet")
            command.add_argument("--output-dir", default="data/processed")
        if name == "search":
            command.add_argument("--method", choices=METHODS, required=True)
            command.add_argument("--manifest", default="data/manifests/images.parquet")
            command.add_argument("--features")
            command.add_argument("--output-dir")
            command.add_argument("--lsh-settings", default="results/metrics/lsh_settings.json")
            command.add_argument("--spark-features", help="Optional HDFS Parquet URI for Spark LSH")
        if name == "tune-lsh":
            command.add_argument("--features", default="data/processed/sscd_features.parquet")
            command.add_argument("--truth", default="data/manifests/ground_truth.csv")
            command.add_argument("--output-dir", default="results/metrics")
            command.add_argument("--sample-queries", type=int, default=200)
            command.add_argument("--spark-features", help="Optional HDFS Parquet URI for Spark LSH")
        if name in ("calibrate", "evaluate"):
            command.add_argument("--truth", default="data/manifests/ground_truth.csv")
            command.add_argument("--prediction-dir", default="results/predictions")
            command.add_argument("--thresholds", default="results/metrics/thresholds.json")
            command.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
        if name == "evaluate":
            command.add_argument("--output", default="results/metrics/accuracy.csv")
        if name == "benchmark":
            command.add_argument("--manifest-dir", default="data/manifests")
            command.add_argument("--processed-dir", default="data/processed")
            command.add_argument("--output", default="results/metrics/scalability.csv")
            command.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
            command.add_argument("--sizes", nargs="+", type=int)
            command.add_argument("--sample-queries", type=int, default=200)
            command.add_argument("--repetitions", type=int)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--lsh-settings", default="results/metrics/lsh_settings.json")
        if name in ("calibrate", "search", "evaluate"):
            splits = ("validation",) if name == "calibrate" else ("validation", "test")
            command.add_argument("--split", choices=splits, required=True)
    return parser


def _apply_lsh_settings(config, path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    config["search"]["lsh_bucket_length"] = settings["bucket_length"]
    config["search"]["lsh_num_hash_tables"] = settings["num_hash_tables"]


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.command == "check-config":
        print(f"Loaded {args.config}: {config['dataset']['reference_count']} reference sources, "
              f"{config['dataset']['heldout_count']} held-out sources")
        return 0
    if args.command == "prepare-data":
        from imagetrace.dataset import prepare_dataset

        try:
            report = prepare_dataset(config, args.output_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "generate-queries":
        import pyarrow.parquet as pq
        from imagetrace.dataset import generate_queries

        manifest = pq.read_table(Path(args.manifest_dir) / "images.parquet").to_pylist()
        report = generate_queries(manifest, config, args.manifest_dir, args.query_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "preprocess":
        from imagetrace.preprocessing import run_preprocessing

        report = run_preprocessing(config, args.manifest, args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "extract" and args.method == "phash":
        from imagetrace.phash import run_phash_extraction

        report = run_phash_extraction(config, args.manifest, args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "extract" and args.method == "sscd":
        from imagetrace.embeddings import run_sscd_extraction

        report = run_sscd_extraction(config, args.manifest, args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "search" and args.method == "phash":
        from imagetrace.phash import run_phash_search

        output = args.output_dir or f"results/predictions/phash_{args.split}"
        features = args.features or "data/processed/phash_features.parquet"
        report = run_phash_search(config, args.manifest, features, args.split, output)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "search":
        features = args.features or "data/processed/sscd_features.parquet"
        output = args.output_dir or f"results/predictions/{args.method}_{args.split}"
        if args.method == "sscd_exact":
            from imagetrace.exact_search import run_exact_search

            report = run_exact_search(config, args.manifest, features, args.split, output)
        else:
            from imagetrace.lsh_search import run_lsh_search

            _apply_lsh_settings(config, args.lsh_settings)
            report = run_lsh_search(config, args.manifest, features, args.split, output,
                                    args.spark_features)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "tune-lsh":
        from imagetrace.benchmarking import fixed_query_sample
        from imagetrace.evaluation import load_truth
        from imagetrace.exact_search import load_search_features
        from imagetrace.lsh_search import tune_lsh

        queries, references = load_search_features(args.features, "validation")
        truth = fixed_query_sample(load_truth(args.truth, "validation"), args.sample_queries,
                                   config["project"]["seed"])
        ids = {row["query_id"] for row in truth}
        sample = [row for row in queries if row["image_id"] in ids]
        report = tune_lsh(sample, references, config, args.truth, args.output_dir,
                          args.spark_features or config["search"].get("spark_feature_path") or args.features)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "calibrate":
        from imagetrace.evaluation import run_calibration

        report = run_calibration(args.truth, args.prediction_dir, args.thresholds, args.methods)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "evaluate":
        from imagetrace.evaluation import run_evaluation

        report = run_evaluation(args.truth, args.prediction_dir, args.thresholds,
                                args.output, args.split, args.methods)
        print(json.dumps([row for row in report if row["transformation"] == "all"], indent=2))
        return 0
    if args.command == "benchmark":
        from imagetrace.benchmarking import run_scalability

        if "sscd_lsh" in args.methods:
            _apply_lsh_settings(config, args.lsh_settings)
        run_scalability(config, args.manifest_dir, args.processed_dir, args.output,
                        args.methods, args.sizes, args.sample_queries, args.repetitions, args.resume)
        return 0
    parser.error(f"{args.command} is reserved for pipeline integration and is not implemented yet")


if __name__ == "__main__":
    raise SystemExit(main())
