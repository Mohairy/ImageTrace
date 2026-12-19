"""Shared command-line contract for the upcoming pipeline stages."""

import argparse

from imagetrace.config import load_config
from imagetrace.schemas import METHODS


def build_parser():
    parser = argparse.ArgumentParser(prog="imagetrace")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-data", "preprocess", "extract", "calibrate", "search",
                 "evaluate", "benchmark", "check-config"):
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/default.yaml")
        if name == "extract":
            command.add_argument("--method", choices=("phash", "sscd"), required=True)
        if name == "search":
            command.add_argument("--method", choices=METHODS, required=True)
        if name in ("calibrate", "search", "evaluate"):
            splits = ("validation",) if name == "calibrate" else ("validation", "test")
            command.add_argument("--split", choices=splits, required=True)
    return parser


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
    parser.error(f"{args.command} is reserved for pipeline integration and is not implemented yet")


if __name__ == "__main__":
    raise SystemExit(main())
