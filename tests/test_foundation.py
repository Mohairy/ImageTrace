import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, UnidentifiedImageError

from imagetrace.cli import main
from imagetrace.config import load_config
from imagetrace.schemas import (
    EMBEDDING_DIM, GROUND_TRUTH_SCHEMA, IMAGES_SCHEMA, QUERY_PARAMS_FIELDS,
    SCHEMAS, SSCD_FEATURES_SCHEMA, TRANSFORMATIONS,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def test_default_and_pilot_config():
    default = load_config()
    pilot = load_config("configs/pilot.yaml")
    assert default["dataset"]["reference_count"] == 48000
    assert default["dataset"]["heldout_count"] == 2000
    assert pilot["dataset"]["reference_count"] + pilot["dataset"]["heldout_count"] == 500
    assert pilot["dataset"]["archive"] == default["dataset"]["archive"]
    assert pilot["sscd"]["embedding_dim"] == EMBEDDING_DIM
    assert pilot["sscd"]["batch_size"] < default["sscd"]["batch_size"]
    for config in (default, pilot):
        assert 2 * config["queries"]["positive_sources_per_split"] <= config["dataset"]["reference_count"]
        assert 2 * config["queries"]["negative_sources_per_split"] <= config["dataset"]["heldout_count"]
        assert max(config["experiments"]["reference_sizes"]) == config["dataset"]["reference_count"]
        assert tuple(config["queries"]["transformations"]) == TRANSFORMATIONS


@pytest.mark.parametrize("schema", list(SCHEMAS.values()))
def test_shared_schema_roundtrip(schema, tmp_path):
    table = pa.Table.from_pylist([], schema=schema)
    path = tmp_path / "schema.parquet"
    pq.write_table(table, path)
    assert pq.read_table(path).schema.equals(schema)


def test_embedding_representation(tmp_path):
    table = pa.Table.from_pylist([{
        "image_id": "R001", "role": "reference", "split": "reference",
        "embedding": [1.0] + [0.0] * (EMBEDDING_DIM - 1), "model_id": "synthetic",
    }], schema=SSCD_FEATURES_SCHEMA)
    path = tmp_path / "embeddings.parquet"
    pq.write_table(table, path)
    result = pq.read_table(path)
    assert result.schema.field("embedding").type.value_type == pa.float32()
    assert len(result["embedding"][0].as_py()) == EMBEDDING_DIM


def test_fixture_contracts():
    manifest = pq.read_table(FIXTURES / "images.parquet")
    assert manifest.schema.equals(IMAGES_SCHEMA)
    images = {row["image_id"]: row for row in manifest.to_pylist()}
    assert len(images) == manifest.num_rows == 14
    with (FIXTURES / "ground_truth.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == GROUND_TRUTH_SCHEMA.names
        truth = list(reader)
    params = {row["query_id"]: row for row in json.loads(
        (FIXTURES / "query_params.json").read_text(encoding="utf-8"))}
    assert len(truth) == len(params) == 10
    assert set(params) == {key for key, row in images.items() if row["role"] == "query"}
    assert len({row["query_id"] for row in truth}) == len(truth)
    assert {row["source_id"] for row in truth if row["split"] == "validation"}.isdisjoint(
        {row["source_id"] for row in truth if row["split"] == "test"})
    for row in truth:
        query = images[row["query_id"]]
        assert query["source_id"] == row["source_id"]
        assert query["split"] == row["split"]
        assert set(params[row["query_id"]]) == set(QUERY_PARAMS_FIELDS)
        assert params[row["query_id"]]["transformation"] == row["transformation"]
        if row["match_exists"] == "1":
            assert row["reference_id"] == row["source_id"]
            assert images[row["reference_id"]]["role"] == "reference"
        else:
            assert row["match_exists"] == "0" and not row["reference_id"]
            assert images[row["source_id"]]["role"] == "heldout"
    for row in images.values():
        with Image.open(ROOT / row["path"]) as image:
            image.load()
    with pytest.raises(UnidentifiedImageError):
        Image.open(FIXTURES / "images/corrupt.png")


def test_cli_contract(capsys):
    assert main(["check-config", "--config", "configs/pilot.yaml"]) == 0
    assert "480 reference sources" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["search", "--method", "sscd_exact", "--split", "test"])
    assert error.value.code != 0
    assert "not implemented yet" in capsys.readouterr().err
