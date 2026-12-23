"""Pretrained SSCD feature extraction with resumable Parquet chunks."""

import csv
import hashlib
import json
import platform
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from imagetrace.dataset import _write_json, _write_parquet
from imagetrace.schemas import EMBEDDING_DIM, SSCD_FEATURES_SCHEMA

MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"


class SSCDExtractor:
    def __init__(self, model_path, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, path):
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return self.transform(rgb)

    def extract(self, image_paths, batch_size=16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        vectors = []
        position = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            while position < len(image_paths):
                paths = image_paths[position:position + batch_size]
                if self.device.type == "cuda":
                    # Prepare images in parallel while preserving their order.
                    inputs = list(pool.map(self.preprocess, paths))
                else:
                    inputs = [self.preprocess(path) for path in paths]
                batch = torch.stack(inputs)
                try:
                    with torch.inference_mode():
                        output = self.model(batch.to(self.device)).float()
                        if output.shape != (len(paths), EMBEDDING_DIM):
                            raise ValueError(f"Unexpected SSCD shape: {output.shape}")
                        norms = torch.linalg.vector_norm(output, dim=1, keepdim=True)
                        if not torch.isfinite(output).all() or torch.any(norms == 0):
                            raise ValueError("SSCD returned a nonfinite or zero vector")
                        vectors.append((output / norms).cpu().numpy())
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()
                    continue
                position += len(paths)
        if not vectors:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return np.concatenate(vectors, axis=0)


def _feature_rows(extractor, images, model_id, batch_size):
    rows = []
    errors = []
    try:
        vectors = extractor.extract([row["path"] for row in images], batch_size)
        for image, vector in zip(images, vectors):
            rows.append({"image_id": image["image_id"], "role": image["role"],
                         "split": image["split"], "embedding": vector.tolist(),
                         "model_id": model_id})
    except (OSError, ValueError, RuntimeError) as error:
        if len(images) == 1:
            errors.append({"image_id": images[0]["image_id"], "error": str(error)})
        else:
            # Isolate an individual image failure without losing the rest of the batch.
            for image in images:
                good, bad = _feature_rows(extractor, [image], model_id, 1)
                rows.extend(good)
                errors.extend(bad)
    return rows, errors


def extract_sscd_features(validated_manifest, config, output_dir="data/processed"):
    settings = config["sscd"]
    if settings["embedding_dim"] != EMBEDDING_DIM or settings["image_size"] != 320:
        raise ValueError("SSCD requires 512 dimensions and 320x320 input")
    model_path = Path(settings["model_path"])
    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model_id = f"sscd_disc_mixup:{checksum}"
    images = []
    errors = []
    for row in validated_manifest:
        if row["role"] == "heldout":
            continue
        if not row.get("valid", True):
            errors.append({"image_id": row["image_id"], "error": "Invalid input image"})
        else:
            images.append(row)
    images.sort(key=lambda row: row["image_id"])
    output = Path(output_dir)
    chunks = output / "sscd_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    manifest_hash = hashlib.sha256(json.dumps(images, sort_keys=True).encode()).hexdigest()
    metadata = {"model_id": model_id, "model_url": MODEL_URL, "sha256": checksum,
                "image_size": 320, "manifest_sha256": manifest_hash}
    checkpoint = chunks / "checkpoint.json"
    if checkpoint.exists():
        if json.loads(checkpoint.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Existing SSCD chunks use a different model or manifest")
    else:
        _write_json(metadata, checkpoint)
    completed = set()
    for path in sorted(chunks.glob("*.parquet")):
        for row in pq.read_table(path, columns=["image_id", "model_id"]).to_pylist():
            if row["model_id"] != model_id or row["image_id"] in completed:
                raise ValueError("Incompatible or duplicate SSCD checkpoint")
            completed.add(row["image_id"])
    remaining = [image for image in images if image["image_id"] not in completed]
    feature_path = output / "sscd_features.parquet"
    report_path = output / "sscd_inference_report.json"
    if not remaining and feature_path.exists() and report_path.exists():
        saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        if saved_report["features"] == len(completed) == pq.read_metadata(feature_path).num_rows:
            return dict(saved_report, resumed_images=len(completed), already_complete=True)
    extractor = SSCDExtractor(model_path, settings["device"])
    cpu_threads = 1 if extractor.device.type == "cuda" else settings.get("cpu_threads", 4)
    torch.set_num_threads(cpu_threads)
    started = time.perf_counter()
    count = len(completed)
    for offset in range(0, len(remaining), 256):
        batch = remaining[offset:offset + 256]
        rows, failures = _feature_rows(extractor, batch, model_id, settings["batch_size"])
        errors.extend(failures)
        if rows:
            name = "chunk_" + rows[0]["image_id"] + ".parquet"
            _write_parquet(rows, SSCD_FEATURES_SCHEMA, chunks / name)
        count += len(rows)
        _write_json(errors, output / "sscd_errors.json")
        print(f"Embedded {count:,}/{len(images):,} images", flush=True)
    inference_seconds = time.perf_counter() - started
    temp = output / "sscd_features.parquet.part"
    with pq.ParquetWriter(temp, SSCD_FEATURES_SCHEMA) as writer:
        for path in sorted(chunks.glob("*.parquet")):
            writer.write_table(pq.read_table(path, schema=SSCD_FEATURES_SCHEMA))
    temp.replace(feature_path)
    report = dict(metadata, features=count, failures=len(errors),
                  resumed_images=len(completed), device=str(extractor.device),
                  batch_size=settings["batch_size"], seconds=round(inference_seconds, 3),
                  cpu_threads=cpu_threads,
                  preprocessing_workers=4 if extractor.device.type == "cuda" else 1,
                  images_per_second=round((count - len(completed)) / max(inference_seconds, 0.001), 3),
                  torch_version=torch.__version__)
    _write_json(errors, output / "sscd_errors.json")
    _write_json(report, report_path)
    return report


def run_sscd_extraction(config, manifest_path, output_dir):
    return extract_sscd_features(pq.read_table(manifest_path).to_pylist(), config, output_dir)


def benchmark_inference(config, manifest_path, output_path, count=64):
    rows = pq.read_table(manifest_path).to_pylist()
    references = [row for row in rows if row["role"] == "reference" and row.get("valid", True)]
    references.sort(key=lambda row: row["image_id"])
    sample = references[:count]
    paths = [row["path"] for row in sample]
    if not paths:
        raise ValueError("No valid reference images for the inference benchmark")
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    reports = []
    for device in devices:
        cpu_threads = 1 if device == "cuda" else config["sscd"].get("cpu_threads", 4)
        torch.set_num_threads(cpu_threads)
        extractor = SSCDExtractor(config["sscd"]["model_path"], device)
        extractor.extract(paths[:4], 4)  # Warm up before measuring.
        for batch_size in (4, 16):
            start = time.perf_counter()
            vectors = extractor.extract(paths, batch_size)
            elapsed = time.perf_counter() - start
            reports.append({"device": device, "batch_size": batch_size, "images": len(vectors),
                            "seconds": elapsed, "images_per_second": len(vectors) / elapsed,
                            "failures": len(paths) - len(vectors),
                            "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                            "cpu_threads": cpu_threads,
                            "preprocessing_workers": 4 if device == "cuda" else 1,
                            "first_image_id": sample[0]["image_id"],
                            "last_image_id": sample[-1]["image_id"],
                            "torch_version": torch.__version__})
        del extractor
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    return reports


def compare_query_similarities(feature_path, truth_path, output_path, seed=42):
    """Compare known copies with randomly paired nonmatching queries."""
    table = pq.read_table(feature_path, columns=["image_id", "role", "embedding"])
    image_ids = table["image_id"].to_pylist()
    roles = table["role"].to_pylist()
    vectors = table["embedding"].combine_chunks().values.to_numpy().reshape(-1, EMBEDDING_DIM)
    positions = {image_id: index for index, image_id in enumerate(image_ids)}
    references = sorted(image_id for image_id, role in zip(image_ids, roles) if role == "reference")
    rng = random.Random(seed)
    groups = defaultdict(list)
    with Path(truth_path).open(encoding="utf-8", newline="") as stream:
        truth = sorted(csv.DictReader(stream), key=lambda row: row["query_id"])
    for row in truth:
        if int(row["match_exists"]) == 1:
            reference_id = row["reference_id"]
            pair_type = "matching"
        else:
            reference_id = rng.choice(references)
            pair_type = "unrelated"
        query = vectors[positions[row["query_id"]]]
        reference = vectors[positions[reference_id]]
        score = float(np.dot(query, reference))
        groups[(row["split"], row["transformation"], pair_type)].append(score)
    reports = []
    for (split, transformation, pair_type), scores in sorted(groups.items()):
        reports.append({"split": split, "transformation": transformation,
                        "pair_type": pair_type, "pairs": len(scores),
                        "mean_cosine": float(np.mean(scores)),
                        "std_cosine": float(np.std(scores)), "seed": seed})
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    return reports
