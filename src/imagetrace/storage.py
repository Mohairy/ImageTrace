"""Shared Parquet storage for compact image metadata and features."""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from imagetrace.schemas import SCHEMAS


def spark_schema(schema):
    from pyspark.sql import types

    data_types = {
        pa.string(): types.StringType(),
        pa.int32(): types.IntegerType(),
        pa.int64(): types.LongType(),
        pa.float32(): types.FloatType(),
        pa.bool_(): types.BooleanType(),
    }
    fields = []
    for field in schema:
        if pa.types.is_list(field.type):
            data_type = types.ArrayType(types.FloatType(), containsNull=False)
        else:
            data_type = data_types[field.type]
        fields.append(types.StructField(field.name, data_type, field.nullable))
    return types.StructType(fields)


def write_features(df, output_path, schema=None):
    """Write compact rows incrementally to a shared Parquet file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if schema is None:
        for artifact, contract in SCHEMAS.items():
            if Path(artifact).name == path.name:
                schema = contract
                break
    if schema is None:
        raise ValueError(f"No shared schema for {path.name}")
    temporary = path.with_suffix(".parquet.part")
    with pq.ParquetWriter(temporary, schema) as writer:
        if isinstance(df, pa.Table):
            writer.write_table(df.cast(schema))
        else:
            batch = []
            for row in df.toLocalIterator():
                batch.append(row.asDict(recursive=True))
                if len(batch) == 1024:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch = []
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    os.replace(temporary, path)


def read_features(spark, input_path):
    return spark.read.parquet(Path(input_path).absolute().as_posix())
