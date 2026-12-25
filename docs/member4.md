# Member 4 — Similarity search

Member 4 receives the normalized 512-dimensional SSCD vectors from
Member 3. For each query, it produces the five most promising reference
image IDs and their similarity scores.

## Exact search

The exact method compares a query against all reference vectors. It
uses batched NumPy matrix multiplication. Since the vectors have unit
length, their dot product equals cosine similarity. Larger scores
indicate more similar images.

## Spark LSH search

1. Read the SSCD Parquet from Hadoop HDFS into Spark.
2. Fit Spark's BucketedRandomProjectionLSH model to reference vectors.
3. Place reference and query vectors into random projection hash buckets.
4. Join query signatures to reference bucket members in Spark and
   deduplicate candidate IDs.
5. Calculate exact cosine scores only for those candidates and return
   the best five. Every query receives a status row.

The index is built from references. Ground-truth labels are used after
retrieval to measure validation recall and select the LSH settings.
The same selected settings are applied to test queries.

## Run the searches

Start and populate [HDFS](hdfs.md) first. On the provisioned laptop,
the following PowerShell commands use the Python 3.11 Spark environment:

```powershell
$env:JAVA_HOME = (Resolve-Path '.venv/java17/jdk17.0.21_1').Path
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
& .venv/python311/python.exe -m imagetrace.cli search --method sscd_exact --split validation
& .venv/python311/python.exe -m imagetrace.cli tune-lsh
& .venv/python311/python.exe -m imagetrace.cli search --method sscd_lsh --split validation
& .venv/python311/python.exe -m imagetrace.cli search --method sscd_exact --split test
& .venv/python311/python.exe -m imagetrace.cli search --method sscd_lsh --split test
```

Each run saves ranked candidates, query statuses and timing reports
under `results/predictions/`. LSH tuning records its four validation
trials under `results/metrics/`. The selected bucket length and number
of hash tables are saved in `lsh_settings.json`. LSH search batches
are checkpointed locally so interrupted runs can resume.

## Validation results

All full searches use the same 48,000 references. Validation and test
each contain 2,000 queries, including 1,000 matching queries. The LSH
settings were chosen using a fixed 200-query validation sample.

| Bucket length | Hash tables | Sample Recall@5 | Candidates |
| ---: | ---: | ---: | ---: |
| 0.005 | 4 | 54% | 1,178,302 |
| 0.005 | 8 | 69% | 2,199,868 |
| 0.010 | 4 | 62% | 2,242,087 |
| 0.010 | 8 | 79% | 3,938,529 |

The selected settings are bucket length 0.010 and eight hash tables.
The complete validation search recovered 808 of 1,000 true matches
at rank 1 and rank 5. Exact search recovered all 1,000 matches.
Spark LSH examined 39,212,861 distinct query-reference pairs, compared
with 96,000,000 pairs for exact search.

After the test, 8 and 16 tables were compared on the complete validation split
on a second computer (`python experiments/run_lsh_tables.py`). The selected
settings were not changed.

| Hash tables | Recall@5 | Rotation Recall@5 | Candidate fraction | Search (s) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 80.8% | 57.2% | 40.8% | 78.8 |
| 16 | 93.6% | 81.6% | 65.0% | 109.0 |

## Full retrieval results

| Method | Split | Recall@1 and @5 | Distinct candidates | Search (s) | Index (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact SSCD | Validation | 100% | 96,000,000 | 36.982 | 0 |
| Spark LSH | Validation | 80.8% | 39,212,861 | 763.560 | 73.686 |
| Exact SSCD | Test | 100% | 96,000,000 | 71.676 | 0 |
| Spark LSH | Test | 84.2% | 39,299,614 | 262.277 | 50.893 |

Both methods produced exactly five ranked rows per query and a status for
every query. Independent cosine-score checks agreed within 0.000001.
LSH reduced candidate comparisons by approximately 59% on the test set.
The measured local Spark search was slower than NumPy exact search.
Validation and test wall times varied with laptop load and the test run
used streamed candidate groups. Both LSH runs loaded the same features
from Hadoop HDFS using Spark 3.5.4. The verified totals are saved in
`results/metrics/sscd_retrieval.csv`.
