import hashlib
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from imagetrace.dataset import (
    AUDIT_SCHEMA, build_image_manifest, create_dataset_splits, prepare_dataset,
)
from imagetrace.schemas import IMAGES_SCHEMA

FIXTURES = Path(__file__).resolve().parent / "fixtures/images"


def _config(reference_count=3, heldout_count=1):
    return {
        "project": {"seed": 42},
        "dataset": {
            "archive": "data/raw/references_0.zip",
            "raw_dir": "data/raw/images",
            "reference_count": reference_count,
            "heldout_count": heldout_count,
        },
    }


def _archive():
    path = Path("data/raw/references_0.zip")
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("R001.png", "R002.png", "H001.png", "H002.png", "corrupt.png"):
            archive.write(FIXTURES / name, f"nested/{name}")
        archive.write(FIXTURES / "R001.png", "another/duplicate.PNG")
        archive.writestr("README.txt", "not an image")
    return path


def test_prepare_dataset_audit_and_splits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _archive()
    config = _config(4, 2)
    report = prepare_dataset(config)
    output = Path("data/manifests")
    audit_table = pq.read_table(output / "source_audit.parquet")
    manifest_table = pq.read_table(output / "images.parquet")
    assert audit_table.schema.equals(AUDIT_SCHEMA)
    assert manifest_table.schema.equals(IMAGES_SCHEMA)
    assert report["archive_entries"] == 7
    assert report["archive_images"] == report["inspected_images"] == 6
    assert report["extracted_images"] == 6
    assert report["valid_images"] == 5
    assert report["corrupted_images"] == report["exact_duplicates"] == 1
    assert report["unique_valid_images"] == 4
    assert report["reference_count"] == 3
    assert report["heldout_count"] == 1
    audit = audit_table.to_pylist()
    corrupt = next(row for row in audit if not row["valid"])
    duplicate = next(row for row in audit if row["duplicate_of"])
    representative = next(row for row in audit if row["path"] == duplicate["duplicate_of"])
    assert corrupt["error_message"]
    assert duplicate["sha256"] == representative["sha256"]
    assert all(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"]
               for row in audit)
    manifest = manifest_table.to_pylist()
    assert len({row["image_id"] for row in manifest}) == len(manifest)
    assert all(row["source_id"] == row["image_id"] for row in manifest)
    assert {row["path"] for row in manifest}.isdisjoint({corrupt["path"], duplicate["path"]})
    assert create_dataset_splits(list(reversed(audit)), config) == manifest
    assert not (output / "ground_truth.csv").exists()
    assert not (output / "query_params.json").exists()
    prepare_dataset(config)
    assert pq.read_table(output / "images.parquet").equals(manifest_table)
    assert pq.read_table(output / "source_audit.parquet").equals(audit_table)


def test_pilot_extracts_only_required_unique_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _archive()
    config = _config(2, 1)
    audit = build_image_manifest(config)
    assert sum(row["valid"] and row["duplicate_of"] is None for row in audit) == 3
    assert len(list(Path("data/raw/images").rglob("*.png"))) <= len(audit)
    assert build_image_manifest(config) == audit
    assert len(create_dataset_splits(audit, config)) == 3


@pytest.mark.parametrize("name", ["../escape.png", "nested/../../escape.png",
                                  "/escape.png", "C:/escape.png", "nested\\escape.png"])
def test_reject_unsafe_archives(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    path = _archive()
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(name, b"bad")
    if "\\" in name:
        # Windows zipfile normalizes separators when writing; restore the raw
        # member name in both ZIP headers to exercise a foreign archive.
        path.write_bytes(path.read_bytes().replace(name.replace("\\", "/").encode(), name.encode()))
    with pytest.raises(ValueError, match="Unsafe archive member"):
        build_image_manifest(_config())
    assert not Path("data/raw/images").exists()
