#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/hdfs_env.sh"
for name in datanode namenode; do
    pid_file="$HADOOP_PID_DIR/$name.pid"
    if [ -f "$pid_file" ]; then
        pid="$(cat "$pid_file")"
        if ps -p "$pid" -o args= | grep -q "hadoop.*$name"; then
            kill "$pid"
        fi
    fi
done
