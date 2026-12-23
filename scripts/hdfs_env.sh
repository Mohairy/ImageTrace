#!/usr/bin/env bash
# Shared environment for the project-local HDFS service in Ubuntu WSL.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="$HOME/.local/share/imagetrace-hdfs"
mkdir -p "$runtime"

export HADOOP_HOME="$runtime/hadoop-3.4.3"
export JAVA_HOME="$(find "$runtime" -maxdepth 1 -type d -name 'amazon-corretto-11*' -print -quit)"
export HADOOP_CONF_DIR="$runtime/conf"
export HADOOP_LOG_DIR="$runtime/logs"
export HADOOP_PID_DIR="$runtime/pids"
export HADOOP_HEAPSIZE_MAX=1024
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$PATH"
mkdir -p "$HADOOP_CONF_DIR" "$HADOOP_LOG_DIR" "$HADOOP_PID_DIR"
