# Member 5 – Evaluation and experiments

Member 5 uses the ranked results from all three search methods to decide
whether a query matches an indexed image. A method accepts its top-ranked
candidate when the score is at least its own threshold. A query with no
candidate is rejected.

## Experiment protocol

1. Use the 2,000 validation queries to choose each threshold by maximum F1.
2. Save the thresholds in `results/metrics/thresholds.json`.
3. Apply those thresholds to the 2,000 independent test queries.
4. Compute binary detection metrics and correct source identification.
5. Benchmark the three methods using the same fixed 200 test queries and
   nested reference subsets, with three trials at each size.

Each test split has 1,000 matching and 1,000 nonmatching queries. Recall@K
measures true reference retrieval for matching queries. Binary precision,
recall and F1 measure match detection. Correct identity rate requires both
an accepted match and the correct reference ID. Undefined ratios are zero.

## Full test results

| Method | Recall@1 | Recall@5 | Precision | Detection recall | F1 | Correct identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pHash | 52.2% | 54.1% | 74.0% | 63.5% | 68.4% | 51.8% |
| SSCD exact | 100% | 100% | 99.3% | 100% | 99.7% | 100% |
| SSCD Spark LSH | 84.2% | 84.2% | 99.4% | 84.2% | 91.2% | 84.2% |

| Method | True positive | False positive | True negative | False negative | Frozen threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| pHash | 635 | 223 | 777 | 365 | 0.8125 |
| SSCD exact | 1,000 | 7 | 993 | 0 | 0.4491904974 |
| SSCD Spark LSH | 842 | 5 | 995 | 158 | 0.4491904080 |

| Transformation | pHash Recall@5 | Exact SSCD Recall@5 | Spark LSH Recall@5 |
| --- | ---: | ---: | ---: |
| Crop | 16.0% | 100% | 75.6% |
| Resize | 100% | 100% | 100% |
| Rotate | 0.4% | 100% | 64.4% |
| JPEG | 100% | 100% | 96.8% |

The test contains 250 positive and 250 negative queries per transformation.
Exact SSCD recovered every matching reference in this generated-query
experiment. LSH reduced the pair comparisons by 59.1%, but lost some true
matches, especially rotations. Local Spark processing was slower than
exact search on this laptop.

## Scalability measurements

45 trials completed using 200 fixed test queries per trial. Each method
was tested three times at each index size. Search time excludes model
inference and records LSH index construction separately.

| References | pHash median (s) | Exact SSCD median (s) | Spark LSH median (s) |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.041 | 0.171 | 84.534 |
| 5,000 | 0.151 | 0.365 | 21.963 |
| 10,000 | 0.321 | 0.985 | 7.613 |
| 25,000 | 0.820 | 7.370 | 13.402 |
| 48,000 | 1.827 | 2.058 | 13.775 |

At 48,000 references, exact SSCD examined 9.6 million pairs and achieved
100% Recall@5 on the sample. Spark LSH examined 3,946,537 pairs and
achieved 89% Recall@5. Its median index time was 3.673 seconds; its
median search time was 13.775 seconds, compared with 2.058 for exact SSCD.
The full-index search ranges were 1.742–13.039 seconds for pHash,
1.853–9.951 seconds for exact SSCD, and 13.618–30.741 seconds for LSH.
Small-index Spark timings were unstable: the three trials at 1,000 references
took 20.2, 103.0 and 84.5 seconds. The first was the fastest, so JVM warmup
does not explain the slow median, and the cause was not recorded. Report the median and range when
discussing scalability.

The raw trial data are in `results/metrics/scalability.csv`. Median,
minimum, maximum, throughput, latency and speedup compared with SSCD exact
are in `results/metrics/scalability_summary.csv`.

## Reproduce

```powershell
python -m imagetrace.cli calibrate --split validation
python -m imagetrace.cli evaluate --split test
python -m imagetrace.cli benchmark --sample-queries 200 --repetitions 3 --resume
python experiments/run_accuracy.py
```

The accuracy runner writes figures under `results/figures/`. Detailed
predictions, decisions and per-query CSV files are under `results/predictions/`.
Per-transformation metrics are in `results/metrics/accuracy.csv`.
