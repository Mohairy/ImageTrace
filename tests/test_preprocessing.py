from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from imagetrace.preprocessing import sequential_validate
from imagetrace.schemas import IMAGE_METADATA_SCHEMA
from imagetrace.storage import write_features


def test_sequential_validation_and_storage(tmp_path):
    fixtures = Path("tests/fixtures/images")
    manifest = [
        {"image_id": "R001", "path": str(fixtures / "R001.png"),
         "role": "reference", "split": "reference"},
        {"image_id": "R002", "path": str(fixtures / "corrupt.png"),
         "role": "reference", "split": "reference"},
    ]
    rows = sequential_validate(manifest)
    assert rows[0]["valid"] and rows[0]["width"] == 80
    assert not rows[1]["valid"] and rows[1]["error_message"]
    table = pa.Table.from_pylist(rows, schema=IMAGE_METADATA_SCHEMA)
    path = tmp_path / "image_metadata.parquet"
    write_features(table, path)
    assert pq.read_table(path).equals(table)


def test_spark_validation_matches_sequential(tmp_path):
    pytest.importorskip("pyspark")
    from imagetrace.preprocessing import create_spark_session, _spark_validate
    from imagetrace.storage import read_features

    fixtures = Path("tests/fixtures/images")
    manifest = [
        {"image_id": "R001", "path": (fixtures / "R001.png").as_posix(),
         "role": "reference", "split": "reference", "source_id": "R001"},
        {"image_id": "R002", "path": (fixtures / "corrupt.png").as_posix(),
         "role": "reference", "split": "reference", "source_id": "R002"},
        {"image_id": "R003", "path": (fixtures / "missing.png").as_posix(),
         "role": "reference", "split": "reference", "source_id": "R003"},
    ]
    spark = create_spark_session({"spark": {"master": "local[2]", "shuffle_partitions": 2}})
    try:
        dataframe = _spark_validate(spark, manifest, [row["path"] for row in manifest[:2]])
        actual = sorted([row.asDict() for row in dataframe.collect()], key=lambda row: row["image_id"])
        assert actual == sequential_validate(manifest)
        output = tmp_path / "image_metadata.parquet"
        write_features(dataframe, output)
        assert pq.read_table(output).schema.equals(IMAGE_METADATA_SCHEMA)
        round_trip = read_features(spark, output).collect()
        assert sorted([row.asDict() for row in round_trip], key=lambda row: row["image_id"]) == actual
    finally:
        spark.stop()
