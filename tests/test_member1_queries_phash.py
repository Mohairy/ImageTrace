import csv
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from imagetrace.dataset import generate_queries
from imagetrace.phash import compute_phash, search_phash
from imagetrace.schemas import IMAGES_SCHEMA, TRANSFORMATIONS
from imagetrace.transformations import apply_transformation

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_transformations_are_deterministic():
    with Image.open(FIXTURES / "images/R001.png") as image:
        for transformation in TRANSFORMATIONS:
            first, params = apply_transformation(image, transformation, 42)
            second, second_params = apply_transformation(image, transformation, 42)
            assert params == second_params
            assert first.tobytes() == second.tobytes()
            if transformation == "crop":
                assert 0.6 <= params["retained_area"] <= 0.8
            if transformation == "resize":
                assert 0.4 <= params["scale"] <= 0.7
            if transformation == "rotate":
                assert 15 <= abs(params["angle"]) <= 45
            if transformation == "jpeg":
                assert 20 <= params["quality"] <= 50


def test_query_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    originals = []
    for row in pq.read_table(FIXTURES / "images.parquet").to_pylist():
        if row["role"] != "query":
            original = FIXTURES / "images" / Path(row["path"]).name
            target = Path(original.name)
            shutil.copyfile(original, target)
            row["path"] = target.as_posix()
            originals.append(row)
    config = {"project": {"seed": 42}, "dataset": {"query_dir": "queries"},
              "queries": {"positive_sources_per_split": 1, "negative_sources_per_split": 1,
                          "transformations": list(TRANSFORMATIONS)},
              "experiments": {"reference_sizes": [2]}}
    report = generate_queries(originals, config, "manifests")
    assert report["query_count"] == 10
    manifest = pq.read_table("manifests/images.parquet")
    assert manifest.schema.equals(IMAGES_SCHEMA)
    assert manifest.num_rows == 14
    with Path("manifests/ground_truth.csv").open(newline="", encoding="utf-8") as stream:
        truth = list(csv.DictReader(stream))
    validation = {row["source_id"] for row in truth if row["split"] == "validation"}
    test = {row["source_id"] for row in truth if row["split"] == "test"}
    assert validation.isdisjoint(test)
    assert len(truth) == 10
    assert sum(row["match_exists"] == "1" for row in truth) == 8
    params = json.loads(Path("manifests/query_params.json").read_text())
    assert len(params) == len(truth)
    images = {path.name: path.read_bytes() for path in Path("queries").iterdir()}
    generate_queries(manifest.to_pylist(), config, "manifests")
    assert pq.read_table("manifests/images.parquet").equals(manifest)
    assert images == {path.name: path.read_bytes() for path in Path("queries").iterdir()}


def test_phash_identical_image():
    path = FIXTURES / "images/R001.png"
    fingerprint = compute_phash(path)
    assert len(fingerprint) == 16
    assert fingerprint == compute_phash(path)
    int(fingerprint, 16)


def test_phash_known_distances_and_ties():
    references = [
        {"image_id": "R003", "phash": "0000000000000001"},
        {"image_id": "R001", "phash": "0000000000000000"},
        {"image_id": "R002", "phash": "0000000000000002"},
    ]
    queries = [{"image_id": "Q001", "phash": "0000000000000000", "split": "test"}]
    ranked, status = search_phash(queries, references, 3)
    assert [row["reference_id"] for row in ranked] == ["R001", "R002", "R003"]
    assert [row["distance"] for row in ranked] == [0, 1, 1]
    assert ranked[0]["score"] == 1
    assert status[0]["candidate_count"] == 3
    ranked, status = search_phash(queries, [])
    assert ranked == []
    assert status[0]["status"] == "no_candidates"
