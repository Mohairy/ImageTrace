# Member 2 — Spark preprocessing

Member 1 creates a manifest containing one row per original or query image.
Member 2 reads the actual image data and verifies that each file is usable
before the feature extraction stages.

## Pipeline

1. Read image files using Spark's binaryFile data source.
2. Distribute image decoding across Spark partitions using Pillow.
3. Match each decoded file path to its image ID in `data/manifests/images.parquet`.
4. Record width, height, format, byte size, validation status and error reason.
5. Save the compact metadata in `data/processed/image_metadata.parquet`.

The reference, held-out and query IDs stay exactly as Member 1 assigned them.
Invalid or missing files retain their IDs and error records. Original image
files remain intact. Member 3 uses the valid reference and query metadata to
extract SSCD embeddings.

## Performance experiment

Run the same validation operation on the same images with sequential Python
and Spark local modes using one, two, four and all available logical cores.
Time file reading, image decoding and materialization of the metadata. Compute
speedup as sequential time divided by Spark time. Spark runs on one laptop
using local parallel processing.
The benchmark excludes Spark session startup and leaves the operating system
file cache in its normal state.

Run the preprocessing test and pilot before the full dataset:

```powershell
python -m pytest tests/test_preprocessing.py -v
python -m imagetrace.cli preprocess --config configs/pilot.yaml --manifest data/manifests/pilot/images.parquet --output-dir data/processed/pilot
python -m imagetrace.cli preprocess --config configs/default.yaml
python experiments/run_preprocessing.py --sizes 500
```

The shared Parquet schema is defined in `src/imagetrace/schemas.py`.
The Spark code is in `src/imagetrace/preprocessing.py` and the Parquet read/write
helpers are in `src/imagetrace/storage.py`.

The full run processes batches of manifest entries and saves completed metadata
chunks. If Spark is interrupted, the same command resumes from the completed
chunks. Explicit manifest paths also avoid the Windows Hadoop native directory
listing dependency.

## Verified local run

The real pilot contained 500 original images and 100 queries. All 600 Spark
rows matched sequential validation. The full manifest contained 48,000
references, 2,000 held-out originals and 4,000 queries. Spark validated all
54,000 files, including 10,927,550,984 bytes, with zero invalid images.

The successful full run used Python 3.11.9, Java 17.0.21.1 and Spark 3.5.4.
It used four local worker threads, with up to four task attempts
(`local[4,4]`), and 11 metadata chunks. Recorded elapsed time was 764.148
seconds, including file discovery, validation and Parquet materialization.

The current laptop has a portable Python and Java installation in the ignored
`.venv` directory. To use it in PowerShell from the repository root:

```powershell
$env:JAVA_HOME = (Resolve-Path '.venv/java17/jdk17.0.21_1').Path
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
& .venv/python311/python.exe -m imagetrace.cli preprocess --config configs/default.yaml
```

The full metadata is stored at `data/processed/image_metadata.parquet`.
The quality and timing report is `data/processed/preprocessing_report.json`.
The Spark execution log is `results/metrics/spark_full_chunked.log`.

## Measured preprocessing benchmark

| Execution mode | 500 images (seconds) | 1,000 images (seconds) |
| --- | ---: | ---: |
| Sequential Python | 7.02 | 24.99 |
| Spark local[1] | 30.63 | 35.55 |
| Spark local[2] | 16.38 | 22.88 |
| Spark local[4] | 16.12 | 38.59 |
| Spark local[*] (20 logical cores) | 55.61 | 58.99 |

Every successful trial produced the same metadata as sequential Python.
The two-core Spark run was about 1.09 times as fast as sequential validation
at 1,000 images. The small samples show significant Spark scheduling and worker
overhead. These are individual measured trials. The final two trials were
resumed after an interrupted benchmark, so timing variability should be
considered when interpreting the results.

The measurements are in `results/metrics/preprocessing.csv`, and the speedup
plot is in `results/figures/preprocessing_speedup.png`.
