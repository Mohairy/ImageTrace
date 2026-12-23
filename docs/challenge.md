# Additional robustness experiment

This test measures performance under more severe image edits with the original
48,000-reference index, pretrained model, LSH parameters and frozen thresholds.
It uses seed 1042, 100 previously unused reference sources and 100 held-out
sources from the original test split. Every held-out source was previously
assigned to validation or test, so negative sources are reused from test only.
No validation query source is included. The challenge contains 200 new images,
25 positives and 25 negatives for each of four transformation groups.

All images are resized to fit within 320 pixels and encoded at JPEG quality 12.
The groups add a crop retaining approximately 25% of area, crop plus a 60-degree
rotation, Gaussian blur of radius 3, or all three effects combined. All 200
features were extracted successfully for both pHash and SSCD.

| Method | Recall@1 | Recall@5 | Detection F1 | Correct identity | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| pHash | 25% | 25% | 51.2% | 25% | 22/100 |
| SSCD exact | 89% | 94% | 56.1% | 39% | 0/100 |
| Spark LSH | 47% | 49% | 31.9% | 19% | 0/100 |

| Transformation | pHash Recall@5 | Exact SSCD Recall@5 | LSH Recall@5 |
| --- | ---: | ---: | ---: |
| Severe crop | 0% | 100% | 64% |
| Rotation + crop | 0% | 100% | 40% |
| Blur + compression | 100% | 96% | 44% |
| Combined | 0% | 80% | 48% |

Spark LSH accessed the challenge feature table in Hadoop HDFS and examined
3,858,902 candidates out of 9.6 million possible pairs. The measured search
time was 39.944 seconds and index time 14.210 seconds. Exact SSCD and pHash
search times were 3.800 and 3.777 seconds respectively.

The existing validation thresholds reject many heavily transformed matching
images. Exact SSCD retrieves 94 of 100 true sources within the top five, but
accepts only 39 correct matches at the frozen threshold. The original results
remain valid for their less severe test distribution. This follow-up exposes
the limits of generalization and threshold transfer. With 100 positive queries
and reused test negative sources, it is a small robustness experiment.

## Reproduce

```powershell
python experiments/run_challenge.py prepare
python -m imagetrace.cli search --method phash --split test --manifest data/processed/challenge/images.parquet --features data/processed/challenge/phash_features.parquet --output-dir results/predictions/challenge/phash
python -m imagetrace.cli search --method sscd_exact --split test --manifest data/processed/challenge/images.parquet --features data/processed/challenge/sscd_features.parquet --output-dir results/predictions/challenge/sscd_exact
wsl -d Ubuntu -- bash scripts/upload_challenge.sh
python -m imagetrace.cli search --method sscd_lsh --split test --manifest data/processed/challenge/images.parquet --features data/processed/challenge/sscd_features.parquet --spark-features hdfs://localhost:9000/imagetrace/processed/challenge/sscd_features.parquet --output-dir results/predictions/challenge/sscd_lsh
python experiments/run_challenge.py evaluate
```

The local output `results/metrics/challenge.csv` includes detection metrics
and retrieval recall for every transformation group.
