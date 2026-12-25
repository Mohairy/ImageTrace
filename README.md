# ImageTrace AI

CSCI461 Introduction to Big Data project. ImageTrace detects near-duplicate images
using pHash with Hamming distance, pretrained SSCD with exact cosine search, and
SSCD with Spark BucketedRandomProjectionLSH. The benchmark uses a custom
subset of DISC21 and measures retrieval quality, match detection and scalability.

## Setup

Use Python 3.11 and Java 17 (set JAVA_HOME and put its bin directory on PATH).
Run from the repository root. On Windows PowerShell with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest tests/ -v
.venv\Scripts\python.exe -m imagetrace.cli check-config --config configs/pilot.yaml
```

The requirements pin direct dependencies for the intended Python 3.11 runtime.
The recorded Spark runs used portable Python 3.11.9, Java 17, and Spark 3.5.4.
The recorded CUDA SSCD feature extraction used Python 3.13 and PyTorch 2.11
on the RTX 3050. The whole pinned dependency set was later installed in one new
Python 3.11.9 environment on a second Windows computer, where all 29 tests
passed and the test results were reproduced.

The default Windows PyTorch package runs on the CPU. For an NVIDIA GPU, install
the CUDA build of the same versions:

```powershell
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

On Windows, Spark cannot start when the project path contains parentheses.
Clone the project into a simple path such as `D:\ImageTrace`.

## Data and configuration

Place the DISC21 [references_0.zip](https://sites.google.com/view/isc2021/dataset)
archive at `data/raw/references_0.zip`.
Obtain the official
[SSCD TorchScript checkpoint](https://github.com/facebookresearch/sscd-copy-detection)
at `models/sscd_disc_mixup.torchscript.pt`. Reserve at least 25 GB of disk
space for data and outputs. Raw data, weights, generated features and detailed
predictions are ignored by Git. Measured CSV tables and paper figures are
published in `results/metrics/` and `results/figures/`.

`configs/default.yaml` preserves the full experiment settings.
`configs/pilot.yaml` recursively overrides defaults for 500 original sources.
The tracked full configuration uses four local Spark threads and up to four
task attempts, matching the completed full runs. Adjust the master for other
hardware as needed.
`imagetrace.config.load_config` returns the effective configuration.
The synthetic fixtures in `tests/fixtures/` are independent of DISC21 and the
SSCD model. See their README for contents.

## Repository layout

```text
configs/          Default and pilot YAML
data/             Raw archive, queries, manifests, processed features
models/           Local pretrained weights
src/imagetrace/    Shared configuration, schemas, CLI and member modules
experiments/      Experiment entry points
tests/            Foundation tests and synthetic fixtures
results/          Metrics, predictions and figures
paper/            IEEE manuscript sources
docs/             Data contracts and ownership
```

See [shared data contracts](docs/contracts.md) for schemas, conventions and
member ownership. Use local Spark modes and compare all methods on the same
held-out queries, tuning only on validation.

Start and populate [Hadoop HDFS](docs/hdfs.md) before LSH tuning, search
and scalability experiments. Spark reads the feature Parquet directly
from the configured HDFS URI.

## Code style

Keep the Python code straightforward across all member modules. Use descriptive
variable names, small functions, ordinary loops and readable conditionals.
Avoid dense one-line expressions and unnecessary abstractions. Use established
libraries and NumPy vector operations when they make the implementation simpler
and faster.

## Pipeline commands

Dataset preparation extracts and audits originals, detects exact SHA-256
duplicates, and writes reference and held-out manifests. Query generation,
Spark validation, feature extraction, retrieval and evaluation have separate
commands so intermediate results can be reused.

Run the pilot independently before the full preparation:

```shell
python -m imagetrace.cli prepare-data --config configs/pilot.yaml --output-dir data/manifests/pilot
python -m imagetrace.cli prepare-data --config configs/default.yaml
```

Each output directory contains `images.parquet`, `source_audit.parquet`
and `dataset_report.json`. The audit contains every inspected image's archive
path, repository-relative extracted path, SHA-256, dimensions, format, validity,
error and duplicate representative. The report records actual counts and elapsed
time. Archive directory structure is preserved inside the configured raw directory.
The full run checks all supported image entries, while the pilot inspects a seeded
sample until it has enough unique valid sources. Existing extracted files are
verified against archive bytes on reruns. Pilot and full manifests are independent
splits, so use the matching manifest for each subsequent experiment.

After the pilot originals have been prepared, generate the pilot queries,
validate the files, extract features, and run the three retrieval methods:

```shell
python -m imagetrace.cli generate-queries --config configs/pilot.yaml --manifest-dir data/manifests/pilot --query-dir data/queries/pilot
python -m imagetrace.cli preprocess --config configs/pilot.yaml --manifest data/manifests/pilot/images.parquet --output-dir data/processed/pilot
python -m imagetrace.cli extract --method phash --config configs/pilot.yaml --manifest data/processed/pilot/image_metadata.parquet --output-dir data/processed/pilot
python -m imagetrace.cli extract --method sscd --config configs/pilot.yaml --manifest data/processed/pilot/image_metadata.parquet --output-dir data/processed/pilot
wsl -d Ubuntu -- bash scripts/start_hdfs.sh
wsl -d Ubuntu -- bash scripts/upload_hdfs.sh pilot
python -m imagetrace.cli tune-lsh --config configs/pilot.yaml --features data/processed/pilot/sscd_features.parquet --truth data/manifests/pilot/ground_truth.csv --output-dir results/metrics/pilot --sample-queries 50
```

Run the pilot search on both splits in PowerShell:

```powershell
foreach ($split in @('validation', 'test')) {
    python -m imagetrace.cli search --method phash --split $split --config configs/pilot.yaml --manifest data/manifests/pilot/images.parquet --features data/processed/pilot/phash_features.parquet --output-dir "results/predictions/pilot/phash_$split"
    python -m imagetrace.cli search --method sscd_exact --split $split --config configs/pilot.yaml --manifest data/manifests/pilot/images.parquet --features data/processed/pilot/sscd_features.parquet --output-dir "results/predictions/pilot/sscd_exact_$split"
    python -m imagetrace.cli search --method sscd_lsh --split $split --config configs/pilot.yaml --manifest data/manifests/pilot/images.parquet --features data/processed/pilot/sscd_features.parquet --lsh-settings results/metrics/pilot/lsh_settings.json --output-dir "results/predictions/pilot/sscd_lsh_$split"
}
python -m imagetrace.cli calibrate --split validation --config configs/pilot.yaml --truth data/manifests/pilot/ground_truth.csv --prediction-dir results/predictions/pilot --thresholds results/metrics/pilot/thresholds.json
python -m imagetrace.cli evaluate --split test --config configs/pilot.yaml --truth data/manifests/pilot/ground_truth.csv --prediction-dir results/predictions/pilot --thresholds results/metrics/pilot/thresholds.json --output results/metrics/pilot/accuracy.csv
```

Query generation adds query rows to the source manifest, writes
`ground_truth.csv`, `query_params.json`, `reference_subsets.json` and
`query_report.json`. Keep validation and test source IDs disjoint. Reference
subsets include all matching reference sources. pHash extraction uses the
audited manifest or a validated metadata manifest supplied with `--manifest`.
It hashes reference and query images, writes feature and failure reports, and
searches by Hamming distance. Ranked candidates and complete query statuses
are saved in the specified run directory.

```shell
python -m imagetrace.cli prepare-data --config configs/default.yaml
python -m imagetrace.cli generate-queries --config configs/default.yaml
python -m imagetrace.cli preprocess --config configs/default.yaml
python -m imagetrace.cli extract --method phash --manifest data/processed/image_metadata.parquet
python -m imagetrace.cli extract --method sscd --manifest data/processed/image_metadata.parquet
python experiments/run_inference.py
wsl -d Ubuntu -- bash scripts/start_hdfs.sh
wsl -d Ubuntu -- bash scripts/upload_hdfs.sh full
python -m imagetrace.cli search --method phash --split validation
python -m imagetrace.cli search --method sscd_exact --split validation
python -m imagetrace.cli tune-lsh --sample-queries 200
python -m imagetrace.cli search --method sscd_lsh --split validation
python -m imagetrace.cli calibrate --split validation
python -m imagetrace.cli search --method phash --split test
python -m imagetrace.cli search --method sscd_exact --split test
python -m imagetrace.cli search --method sscd_lsh --split test
python -m imagetrace.cli evaluate --split test
python -m imagetrace.cli benchmark --config configs/default.yaml
python experiments/run_preprocessing.py --sizes 500
python experiments/run_accuracy.py
```

Two scripts repeat measurements from the local images and features. The first
times pHash extraction and the second compares 8 and 16 LSH tables on the
validation split. The LSH script reads the local feature file and does not need HDFS:

```shell
python experiments/run_hashing.py --machine "CPU, cores, memory"
python experiments/run_lsh_tables.py
```

They write `results/metrics/phash_extraction.csv` and `results/metrics/lsh_tables.csv`.
`results/metrics/accuracy_rerun.csv` holds the test results from the second computer.

Three scripts rebuild the paper's supporting evidence from saved data:

```shell
python experiments/profile_images.py data/processed/image_metadata.parquet
python experiments/predict_lsh.py
python experiments/make_paper_figures.py
```

They write `results/metrics/image_profile.csv` (size outliers),
`results/metrics/lsh_prediction.csv` (expected LSH recall and candidate volume)
and the charts in `paper/figures/`. The last two need only the published CSV files.
The published size profile was recomputed with Spark 3.0.0 on Java 8 from sizes
read directly from the 50,000 images.

Start integrated pipeline runs with the pilot config for every stage. Run
tests and review pilot output before merging member work.

SSCD extraction resumes from compatible Parquet chunks in
`data/processed/sscd_chunks/`. The model checksum and input manifest identify
the checkpoint. Use the same manifest to resume an interrupted run.
See [model details](docs/model.md) for provenance and preprocessing.
See [Member 3's workflow](docs/member3.md) for feature extraction,
the inference benchmark, and cosine similarity analysis.
See [Member 4's workflow](docs/member4.md) for exact and approximate retrieval
and [Member 5's workflow](docs/member5.md) for detection and evaluation.
The IEEE manuscript starts at [paper/main.tex](paper/main.tex). See
[how to build it](paper/README.md).

The calibration command selects a separate threshold for each method using
validation F1. Search uses only image features and IDs. Test evaluation applies
the frozen thresholds, includes every query, and counts correct source identity
separately from binary match detection. Zero-denominator metrics are reported as
zero. Results and plots are generated locally under `results/`.

The scalability runner uses one fixed stratified test-query sample (200 queries
by default), the nested reference subsets, and three trials per size. Index
construction is measured separately from search. Spark uses local processes on
one machine.

## Measured full-dataset results

To open the local ImageTrace Studio demo, run `python demo/server.py` and
visit http://127.0.0.1:8501. Upload an image for live pHash or exact SSCD
retrieval, or choose a test example to inspect the recorded results of all
three methods, including Spark LSH. The demo uses the existing local data,
features, model and evaluation outputs.

The archive contained 50,000 valid original images, with zero corrupt files
and zero exact SHA-256 duplicates. Spark validated all 54,000 original and
query files. Both feature extraction methods produced 52,000 descriptors.
The reference index contains 48,000 images, and each query split contains
1,000 matching and 1,000 unrelated queries.

| Method | Test Recall@5 | Test F1 | Candidate comparisons |
| --- | ---: | ---: | ---: |
| pHash | 54.1% | 68.4% | 96,000,000 |
| SSCD exact | 100% | 99.7% | 96,000,000 |
| SSCD Spark LSH | 84.2% | 91.2% | 39,299,614 |

Spark LSH reduced candidate comparisons by 59.1% on the full test set.
Local Spark search took longer than NumPy exact search on the tested laptop.
See `results/metrics/accuracy.csv` and `results/metrics/sscd_retrieval.csv`
for detailed results after running the experiments.

## License

The code is released under the [MIT License](LICENSE). It does not cover the
DISC21 images or the SSCD weights, which keep their publishers' own terms.
