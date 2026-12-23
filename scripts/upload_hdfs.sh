#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/hdfs_env.sh"

stage="$runtime/staging"
if [ "$#" -eq 0 ]; then
    set -- pilot full
fi
for scope in "$@"; do
    case "$scope" in
        pilot) suffix="/pilot" ;;
        full) suffix="" ;;
        *) echo "Usage: upload_hdfs.sh [pilot|full]" >&2; exit 1 ;;
    esac
    processed="processed$suffix"
    manifests="manifests$suffix"
    mkdir -p "$stage/$processed" "$stage/$manifests"
    for name in image_metadata.parquet phash_features.parquet sscd_features.parquet; do
        cp "$repo_root/data/$processed/$name" "$stage/$processed/$name"
    done
    for name in images.parquet ground_truth.csv; do
        cp "$repo_root/data/$manifests/$name" "$stage/$manifests/$name"
    done
    hdfs dfs -mkdir -p "/imagetrace/$processed" "/imagetrace/$manifests"
    hdfs dfs -put -f "$stage/$processed/"*.parquet "/imagetrace/$processed/"
    hdfs dfs -put -f "$stage/$manifests/images.parquet" \
        "$stage/$manifests/ground_truth.csv" "/imagetrace/$manifests/"
    local_checksum="$(sha256sum "$repo_root/data/$processed/sscd_features.parquet" | cut -d' ' -f1)"
    hdfs_checksum="$(hdfs dfs -cat "/imagetrace/$processed/sscd_features.parquet" | sha256sum | cut -d' ' -f1)"
    if [ "$local_checksum" != "$hdfs_checksum" ]; then
        echo "HDFS SSCD feature checksum differs from the original." >&2
        exit 1
    fi
    echo "Verified $scope HDFS SSCD SHA-256: $hdfs_checksum"
done
hdfs dfs -ls -R /imagetrace
hdfs fsck /imagetrace/processed -files -blocks
