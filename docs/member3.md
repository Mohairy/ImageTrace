# Member 3 — SSCD embeddings

Member 3 converts each validated reference and query image into a
512-number vector. These vectors are called embeddings. Images that are
edited copies of the same source should have similar vectors.

## Pipeline

1. Read the valid image paths and preserve the IDs from Members 1 and 2.
2. Apply EXIF orientation, convert to RGB, and resize to 320 by 320.
3. Normalize the pixels with the model's expected mean and standard deviation.
4. Run the pretrained SSCD model in batches on the GPU when available.
5. Normalize each 512-dimensional output to unit length and save it as float32
   in Parquet.

The SSCD checkpoint is already trained for image copy detection. Its weights
remain frozen. See [model details](model.md) for its source and checksum.

Member 4 compares the stored vectors using cosine similarity. Each row
retains its original image ID, role, split and model identifier.

## Run the extraction

```powershell
$env:PYTHONPATH='src;.venv/imagetrace-deps'
python -m imagetrace.cli extract --method sscd --manifest data/manifests/images.parquet
python experiments/run_inference.py
```

The extraction saves compatible chunks in `data/processed/sscd_chunks/`.
If interrupted, rerun using the same manifest and model configuration to
resume. The full run on this laptop was started with the original image
manifest, so continuation uses `data/manifests/images.parquet`. Its paths,
identities and valid status were reconciled against Member 2's complete
metadata before resuming.
GPU inference uses four image-preparation threads and one PyTorch CPU thread.
The preparation workers preserve image order. Recomputing sample descriptors
from the saved checkpoint produced identical values.

The inference benchmark uses the same deterministically selected reference
images on CPU and GPU with batch sizes 4 and 16. The similarity analysis
compares each matching query with its known source and each unrelated query
with a seeded random reference. This is a descriptive embedding-quality
check. Member 4 performs retrieval across the reference index.

## Verified results

| Metric | Value |
| --- | ---: |
| Reference embeddings | 48,000 |
| Validation query embeddings | 2,000 |
| Test query embeddings | 2,000 |
| Total embeddings | 52,000 |
| Invalid or missing embeddings | 0 |
| Elements per embedding | 512 |

Every vector is finite, float32, and normalized to unit length. The final
Parquet file is 163,575,251 bytes. Its image IDs, roles and splits agree
with Member 2's validated metadata.

The extraction used PyTorch 2.11.0 with CUDA 12.8 on an RTX 3050 6 GB GPU
under Python 3.13.13. The final resumed run processed 27,424 images in
599.007 seconds (45.782 images per second). The earlier 24,576 embeddings
were reused from checkpoints, so this time measures the final resumed
segment.

### CPU and GPU benchmark

The same 64 reference images were processed on each device, after a short
warmup. Each table entry is one measured trial.

| Device | Batch size | Time (seconds) | Images / second |
| --- | ---: | ---: | ---: |
| CPU | 4 | 32.45 | 1.97 |
| CPU | 16 | 28.59 | 2.24 |
| RTX 3050 GPU | 4 | 2.30 | 27.88 |
| RTX 3050 GPU | 16 | 1.47 | 43.52 |

At batch size 16, GPU extraction was about 19.4 times as fast as CPU
extraction in this sample. Both used the same preprocessing and model.

### Test-set cosine similarity

Each row contains 250 matching and 250 random unrelated image pairs.

| Transformation | Matching mean cosine | Unrelated mean cosine |
| --- | ---: | ---: |
| Crop | 0.844 | 0.000 |
| Resize | 0.999 | 0.007 |
| Rotate | 0.647 | -0.002 |
| JPEG | 0.969 | -0.001 |

The matching descriptors retain substantially greater cosine similarity
than randomly paired images. Rotation lowers similarity more than the other
tested edits. Retrieval accuracy and threshold selection are evaluated in
Members 4 and 5.

Outputs include `data/processed/sscd_features.parquet`,
`data/processed/sscd_quality_report.json`,
`data/processed/sscd_inference_report.json`,
`results/metrics/inference.csv`, and `results/metrics/sscd_similarity.csv`.
