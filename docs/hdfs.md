# Hadoop HDFS and Apache Spark

ImageTrace uses Hadoop HDFS to store the shared manifest, metadata and
feature tables. The Spark LSH implementation reads the SSCD Parquet
directly from HDFS, constructs random projection hash buckets, joins
query signatures to reference buckets, and reranks candidates by cosine
similarity.

```
Dataset and query preparation
          |
Spark image validation and SSCD extraction
          |
Hadoop HDFS: manifests, metadata and features
          |
Spark ML: BRP-LSH index and bucket join
          |
Ranked results and evaluation
```

The HDFS service runs Apache Hadoop 3.4.3 in Ubuntu WSL on this laptop.
It has one NameNode, one DataNode, and replication factor 1. Spark runs
in local mode on Windows and connects to HDFS over the loopback network.
The original image archive and extracted images are stored locally.
Spark 3.5.4 successfully read the pilot HDFS Parquet using its bundled
Hadoop 3.3.4 client. Both pilot validation and test retrieval completed.

## Start and upload

The official [Hadoop binary](https://hadoop.apache.org/release/3.4.3.html)
and Java 11 Linux runtime are downloaded into the ignored `.venv` folder.
The startup script verifies the Hadoop SHA-512 before extraction and
initializes the HDFS namespace only on the first run.

From the repository root in Windows PowerShell:

```powershell
curl.exe -L -o .venv/hadoop-3.4.3.tar.gz https://downloads.apache.org/hadoop/common/hadoop-3.4.3/hadoop-3.4.3.tar.gz
curl.exe -L -o .venv/hdfs-jdk11.tar.gz https://corretto.aws/downloads/latest/amazon-corretto-11-x64-linux-jdk.tar.gz
wsl -d Ubuntu -- bash scripts/start_hdfs.sh
wsl -d Ubuntu -- bash scripts/upload_hdfs.sh pilot
wsl -d Ubuntu -- bash scripts/upload_hdfs.sh full
```

If WSL does not inherit the repository working directory, pass the full
Linux path to each script. The runtime and HDFS blocks are stored in
the Ubuntu user's `.local/share/imagetrace-hdfs` directory. The upload
script stages files on the Linux filesystem to handle the Windows
project path containing spaces.
Upload the pilot after pilot feature extraction, and upload the full
data after full feature extraction. Omitting the argument uploads both.

The HDFS NameNode web UI is available at
[http://localhost:9870](http://localhost:9870). The client URI is
`hdfs://localhost:9000`. The service uses local loopback ports.

## Measured storage evidence

HDFS reported one live DataNode and healthy storage. The full
`sscd_features.parquet` file contains 163,575,251 bytes in two HDFS
blocks. The six full and pilot processed Parquet files total 167,921,569
bytes across seven blocks. HDFS fsck reported zero missing or corrupt
blocks.

The stored full SSCD file's streamed SHA-256 matches the local file:
`863e29cdcee7c88640609d5b9787385d09bcb4b8808b54836b701cf6ef10bf18`.
The actual startup and filesystem checks are saved in
`results/metrics/hdfs_start_retry.log` and
`results/metrics/hdfs_storage.log`.

## Spark LSH

The full Spark feature source in `configs/default.yaml` is
`hdfs://localhost:9000/imagetrace/processed/sscd_features.parquet`.
The pilot configuration points at the pilot HDFS file. The
`--spark-features` option accepts an explicit URI.

To stop the project HDFS processes while retaining their data:

```powershell
wsl -d Ubuntu -- bash scripts/stop_hdfs.sh
```

See the official [Hadoop single-node setup guide](https://hadoop.apache.org/docs/r3.4.3/hadoop-project-dist/hadoop-common/SingleCluster.html)
for background on the NameNode and DataNode.
