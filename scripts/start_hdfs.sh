#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
runtime="$HOME/.local/share/imagetrace-hdfs"
mkdir -p "$runtime"
if [ ! -f "$runtime/hadoop-3.4.3/etc/hadoop/core-site.xml" ]; then
    archive="$repo_root/.venv/hadoop-3.4.3.tar.gz"
    printf '%s  %s\n' 'e25be7e57b4d3c5bfe83895844321a21d6cf7331266d524d8983c27cf484e576c3d79b3b60d590f8cddecf16229d0e232de2491b1b61b362ee7d67072c7290e1' "$archive" | sha512sum -c -
    tar -xzf "$archive" --exclude='hadoop-3.4.3/share/doc' -C "$runtime"
fi
if ! find "$runtime" -maxdepth 1 -type d -name 'amazon-corretto-11*' | grep -q .; then
    tar -xzf "$repo_root/.venv/hdfs-jdk11.tar.gz" -C "$runtime"
fi
source "$repo_root/scripts/hdfs_env.sh"
cp -n "$HADOOP_HOME/etc/hadoop/"*.properties "$HADOOP_CONF_DIR/" 2>/dev/null || true

cat > "$HADOOP_CONF_DIR/core-site.xml" <<EOF
<configuration>
  <property><name>fs.defaultFS</name><value>hdfs://localhost:9000</value></property>
  <property><name>hadoop.tmp.dir</name><value>$runtime/tmp</value></property>
</configuration>
EOF

cat > "$HADOOP_CONF_DIR/hdfs-site.xml" <<EOF
<configuration>
  <property><name>dfs.replication</name><value>1</value></property>
  <property><name>dfs.namenode.name.dir</name><value>file://$runtime/name</value></property>
  <property><name>dfs.datanode.data.dir</name><value>file://$runtime/data</value></property>
  <property><name>dfs.namenode.rpc-bind-host</name><value>127.0.0.1</value></property>
  <property><name>dfs.namenode.http-address</name><value>127.0.0.1:9870</value></property>
  <property><name>dfs.datanode.address</name><value>127.0.0.1:9866</value></property>
  <property><name>dfs.datanode.ipc.address</name><value>127.0.0.1:9867</value></property>
  <property><name>dfs.datanode.http.address</name><value>127.0.0.1:9864</value></property>
  <property><name>dfs.datanode.hostname</name><value>localhost</value></property>
  <property><name>dfs.client.use.datanode.hostname</name><value>true</value></property>
</configuration>
EOF

if [ ! -f "$runtime/name/current/VERSION" ]; then
    hdfs namenode -format -nonInteractive
fi
start_daemon() {
    name="$1"
    pid_file="$HADOOP_PID_DIR/$name.pid"
    if [ -f "$pid_file" ] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
        return
    fi
    nohup hdfs "$name" > "$HADOOP_LOG_DIR/$name-console.log" 2>&1 </dev/null &
    echo "$!" > "$pid_file"
}
start_daemon namenode
start_daemon datanode
for attempt in $(seq 1 40); do
    if hdfs dfsadmin -report 2>/dev/null | grep -q 'Live datanodes (1)'; then
        hdfs dfsadmin -safemode wait
        hdfs version
        hdfs dfsadmin -report
        exit 0
    fi
    sleep 2
done
echo "HDFS did not register a DataNode. Check $HADOOP_LOG_DIR." >&2
tail -n 20 "$HADOOP_LOG_DIR/namenode-console.log" "$HADOOP_LOG_DIR/datanode-console.log"
exit 1
