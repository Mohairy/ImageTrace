"""Shared Arrow schemas for Parquet and CSV interchange."""

import pyarrow as pa

METHODS = ("phash", "sscd_exact", "sscd_lsh")
ROLES = ("reference", "query", "heldout")
SPLITS = ("reference", "validation", "test", "heldout")
TRANSFORMATIONS = ("crop", "resize", "rotate", "jpeg")
EMBEDDING_DIM = 512


def _field(name, data_type=pa.string(), nullable=False):
    return pa.field(name, data_type, nullable=nullable)


_IDENTITY = [_field("image_id"), _field("role"), _field("split")]

IMAGES_SCHEMA = pa.schema([
    _field("image_id"), _field("path"), _field("role"),
    _field("split"), _field("source_id"),
])
GROUND_TRUTH_SCHEMA = pa.schema([
    _field("query_id"), _field("reference_id", nullable=True),
    _field("source_id"), _field("transformation"),
    _field("match_exists", pa.int32()), _field("split"),
])
IMAGE_METADATA_SCHEMA = pa.schema([
    _field("image_id"), _field("path"), _field("role"), _field("split"),
    _field("width", pa.int32(), nullable=True),
    _field("height", pa.int32(), nullable=True),
    _field("format", nullable=True), _field("file_size_bytes", pa.int64()),
    _field("valid", pa.bool_()), _field("error_message", nullable=True),
])
PHASH_FEATURES_SCHEMA = pa.schema(_IDENTITY + [_field("phash")])
SSCD_FEATURES_SCHEMA = pa.schema(_IDENTITY + [
    _field("embedding", pa.list_(pa.field("element", pa.float32(), nullable=False))),
    _field("model_id"),
])
RANKED_SCHEMA = pa.schema([
    _field("query_id"), _field("reference_id"), _field("method"),
    _field("rank", pa.int32()), _field("score", pa.float32()),
    _field("distance", pa.float32()), _field("reference_size", pa.int32()),
])
STATUS_SCHEMA = pa.schema([
    _field("query_id"), _field("method"), _field("split"), _field("status"),
    _field("reason", nullable=True), _field("candidate_count", pa.int32()),
])
DECISIONS_SCHEMA = pa.schema([
    _field("query_id"), _field("predicted_reference_id", nullable=True),
    _field("match_predicted", pa.int32()),
    _field("confidence_score", pa.float32(), nullable=True),
    _field("threshold", pa.float32()), _field("method"),
])

SCHEMAS = {
    "data/manifests/images.parquet": IMAGES_SCHEMA,
    "data/manifests/ground_truth.csv": GROUND_TRUTH_SCHEMA,
    "data/processed/image_metadata.parquet": IMAGE_METADATA_SCHEMA,
    "data/processed/phash_features.parquet": PHASH_FEATURES_SCHEMA,
    "data/processed/sscd_features.parquet": SSCD_FEATURES_SCHEMA,
    "results/predictions/<run>/ranked.parquet": RANKED_SCHEMA,
    "results/predictions/<run>/status.parquet": STATUS_SCHEMA,
    "results/predictions/<run>/decisions.parquet": DECISIONS_SCHEMA,
}

# query_params.json is an array containing one record per generated query.
QUERY_PARAMS_FIELDS = ("query_id", "source_id", "transformation", "seed", "parameters")
