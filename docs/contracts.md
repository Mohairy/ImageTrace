# Shared data contracts

All paths are POSIX-style and relative to the repository root. The authoritative
physical field definitions are in `imagetrace.schemas`. Use UTF-8 CSV with
headers, an empty field for nullable IDs, and Parquet for tabular binary data.
Use int32 for integers, int64 for file sizes, and float32 for scores and embeddings.

| Artifact | Contract |
| --- | --- |
| data/manifests/images.parquet | One row per unique image ID. Roles: reference, query, heldout. Splits: reference, validation, test, heldout. Source IDs identify original images. |
| data/manifests/ground_truth.csv | One row per query ID. Positive labels have match_exists=1 and the indexed reference ID. Negative labels have match_exists=0 and a null reference ID. |
| data/manifests/query_params.json | JSON array of records with query_id, source_id, transformation, integer seed and parameters object holding exact edit parameters. |
| data/processed/image_metadata.parquet | One row per manifest image. Invalid images retain valid=false and an error message. Width, height and format can be null if decoding fails. |
| data/processed/phash_features.parquet | One row per unique feature image ID, 16 hexadecimal characters per hash. |
| data/processed/sscd_features.parquet | One row per unique feature image ID, 512 finite, L2-normalized float32 values and a model ID. Parquet uses a variable-length list for Spark interoperability. Producers must enforce length 512. |
| results/predictions/&lt;run&gt;/ranked.parquet | Ranked candidates for phash, sscd_exact, sscd_lsh. Rank starts at 1. Higher scores and lower distances are better. Break ties by reference ID. |
| results/predictions/&lt;run&gt;/status.parquet | One row for every query and method in a run, including errors and queries with zero candidates. Reason can be null for successful searches. Candidate count is nonnegative. |
| results/predictions/&lt;run&gt;/decisions.parquet | One row per query and method. match_predicted is 0 or 1. No candidate means null confidence and predicted reference ID. |

Each run has a dedicated directory for a fixed method, split and reference size.
Record configuration, seed, model checksum and software versions. Reconcile
ground truth with valid indexed references before freezing a benchmark.
Validation and test source IDs must be disjoint. Held-out sources are excluded
from the search index. Retrieval receives features and image IDs only.

Query transformation names are crop, resize, rotate and jpeg. Persist actual
crop coordinates (left, top, right, bottom), resize dimensions and scale,
rotation angle, canvas expansion and fill, or JPEG quality, as applicable.

The default configuration uses the specified 48,000/2,000 source split.
The pilot overrides sizes to 480/20, with 10 positive sources and 10 negative
sources per split (50 queries per split). Negative transformations are distributed
as evenly as possible across the four edits (counts differ by at most one).

## Ownership

| Member | Responsible | Branch | Modules |
| --- | --- | --- | --- |
| M1 | Mohanad Hesham Elbehairy | feature/dataset-phash | dataset, transformations, phash |
| M2 | Omar Tamer Helal | feature/spark-pipeline | preprocessing, storage |
| M3 | Ahmed Shaban Mohamed | feature/deep-embeddings | embeddings |
| M4 | Youssef Amir Salem | feature/similarity-search | exact_search, lsh_search |
| M5 | Jana Mohamed Farouk | feature/detection-evaluation | detection, evaluation, benchmarking, experiment scripts |

Shared configuration, schemas and CLI changes require team coordination.
