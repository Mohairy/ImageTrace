# ImageTrace AI

CSCI461 Introduction to Big Data project. ImageTrace detects near-duplicate images
using pHash with Hamming distance, pretrained SSCD with exact cosine search, and
SSCD with Spark BucketedRandomProjectionLSH. The benchmark will use a custom
subset of DISC21 and measure retrieval quality, match detection and scalability.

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

The requirements pin direct dependencies for the planned runtime. The complete
dependency set still needs a clean Python 3.11/Java 17 installation and Spark
smoke test. CUDA-specific PyTorch installation can be selected by M3 if needed.

## Data and configuration

Place the DISC21 [references_0.zip](https://sites.google.com/view/isc2021/dataset)
archive at `data/raw/references_0.zip` when it finishes downloading.
The SSCD owner will acquire the official
[SSCD TorchScript checkpoint](https://github.com/facebookresearch/sscd-copy-detection)
at `models/sscd_disc_mixup.torchscript.pt`. Reserve at least 25 GB of disk
space for data and outputs. Raw data, weights and generated outputs are ignored
by Git.

`configs/default.yaml` preserves the full experiment settings.
`configs/pilot.yaml` recursively overrides defaults for 500 original sources.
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

## Pipeline commands

The command-line interface is reserved for integration. The help and
check-config commands work now. Member-owned stages will be connected as
they are implemented.

```shell
python -m imagetrace.cli prepare-data --config configs/default.yaml
python -m imagetrace.cli preprocess --config configs/default.yaml
python -m imagetrace.cli extract --method phash
python -m imagetrace.cli extract --method sscd
python -m imagetrace.cli calibrate --split validation
python -m imagetrace.cli search --method phash --split test
python -m imagetrace.cli search --method sscd_exact --split test
python -m imagetrace.cli search --method sscd_lsh --split test
python -m imagetrace.cli evaluate --split test
python -m imagetrace.cli benchmark --config configs/default.yaml
```

Start integrated pipeline runs with the pilot config for every stage. Run
tests and review pilot output before merging member work.
