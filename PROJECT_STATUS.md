# ImageTrace AI — Final project status

Updated December 25, 2026.

## Implementation

| Member | Responsibility | Status |
| --- | --- | --- |
| 1 | Dataset, query generation, pHash | Complete |
| 2 | Spark validation and preprocessing | Complete |
| 3 | SSCD feature extraction | Complete |
| 4 | Exact and Spark LSH search | Complete |
| 5 | Threshold calibration, evaluation, benchmarks and plots | Complete |

The real 500-image pilot and full DISC21 experiment have completed.
The full archive contained 50,000 valid originals, zero corrupt images and
zero exact SHA-256 duplicate files. There are 48,000 references, 2,000 held-out
originals and 4,000 generated queries. Spark validated all 54,000 files.
Both feature methods produced 52,000 descriptors without extraction failures.

Apache Spark 3.5.4 and Hadoop HDFS 3.4.3 run locally. Spark LSH reads feature
Parquet from HDFS. The full and pilot processed files occupy seven healthy
HDFS blocks, with zero missing or corrupt blocks. The full Spark configuration
uses four local worker threads.

## Measured test results

| Method | Recall@1 | Recall@5 | Detection F1 |
| --- | ---: | ---: | ---: |
| pHash | 52.2% | 54.1% | 68.4% |
| SSCD exact | 100% | 100% | 99.7% |
| SSCD Spark LSH | 84.2% | 84.2% | 91.2% |

The test split contains 2,000 queries. Spark LSH reduced distinct candidate
comparisons by 59.1%, from 96 million to 39,299,614. Exact SSCD was faster
on the tested laptop. All 45 scalability trials completed across five index
sizes, three methods and three repetitions. Six figures were generated.

An additional [robustness experiment](docs/challenge.md) tested 200 more
heavily edited queries without changing parameters or thresholds. Recall@5
was 25% for pHash, 94% for exact SSCD, and 49% for Spark LSH. The new positives
use previously unused reference source IDs. The new negatives reuse held-out
test sources. Frozen detection thresholds reduced recall on the harder edits.

## Verification and deliverables

- All 29 unit and integration tests passed in one new Python 3.11.9 environment
  with Java 17 and every pinned package, on a second Windows computer.
- The full test was repeated on that computer. pHash and exact SSCD gave the same
  accuracy. Spark LSH found 843 matches instead of 842. See
  `results/metrics/accuracy_rerun.csv`.
- With 16 hash tables, validation Recall@5 rose from 80.8% to 93.6% and the
  candidate fraction from 40.8% to 65.0%, as the collision model predicted.
- GitHub Actions runs the test suite on every push to `main` and pull request.
- Full and pilot prediction outputs and the 45 unique benchmark trials were verified.
- See [README](README.md) for commands and [HDFS setup](docs/hdfs.md) for storage.
- See [retrieval](docs/member4.md) and [evaluation](docs/member5.md) for measured results.
- IEEE manuscript sources are in [paper](paper/README.md).
- Measured CSV tables, frozen settings and six result figures are published
  under `results/metrics/` and `results/figures/` for paper preparation.
  Detailed predictions remain local.
- ImageTrace Studio (`python demo/server.py`) provides a local interactive demo
  with tested image uploads for pHash and exact SSCD, plus recorded Spark LSH
  test examples. See http://127.0.0.1:8501 while the server is running.

## Submission items

The technical implementation and experiments are complete. The manuscript
names all authors with their university email addresses and is compiled with
the official IEEEtran class. The paper follows the course layout, and the Gantt
chart shows dates from 20 to 25 December 2026. The code is released under the MIT License.
External deployment remains a separate submission task. Teammates need the
locally generated features, reference images, model weights and results to
run the demonstration with the full dataset, or must reproduce them using
the README commands. The existing results are documented in the member notes.
The original Spark runs used Python 3.11 and Java 17, while the original GPU
extraction used Python 3.13 and a CUDA-enabled PyTorch installation.

Raw images, generated datasets, model weights, detailed predictions and runtime
logs are excluded from Git. The README explains how to reproduce the results.
