#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/hdfs_env.sh"
mkdir -p "$runtime/staging/challenge"
cp "$repo_root/data/processed/challenge/sscd_features.parquet" "$runtime/staging/challenge/"
hdfs dfs -mkdir -p /imagetrace/processed/challenge
hdfs dfs -put -f "$runtime/staging/challenge/sscd_features.parquet" /imagetrace/processed/challenge/
hdfs dfs -ls /imagetrace/processed/challenge
