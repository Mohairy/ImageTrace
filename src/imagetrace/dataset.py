"""Extract, audit, deduplicate and split original DISC21 images."""

import csv
import hashlib
import io
import json
import os
import random
import stat
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps, UnidentifiedImageError

from imagetrace.schemas import GROUND_TRUTH_SCHEMA, IMAGES_SCHEMA, TRANSFORMATIONS
from imagetrace.transformations import apply_transformation

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
AUDIT_SCHEMA = pa.schema([
    ("archive_path", pa.string()), ("path", pa.string()),
    ("file_size_bytes", pa.int64()), ("sha256", pa.string()),
    ("width", pa.int32()), ("height", pa.int32()), ("format", pa.string()),
    ("valid", pa.bool_()), ("error_message", pa.string()),
    ("duplicate_of", pa.string()),
])


def _resolved(path):
    resolved = str(Path(path).resolve())
    if os.name == "nt" and resolved.startswith("\\\\?\\"):
        resolved = resolved[4:]
    return Path(resolved)


def _repo_path(path):
    return _resolved(path).relative_to(_resolved(Path.cwd())).as_posix()


def _reserved_name(part):
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def _archive_entries(archive):
    """Check all member names before creating any extracted files."""
    seen = {}
    images = []
    for info in archive.infolist():
        name = info.orig_filename
        path = PurePosixPath(name)
        windows_path = PureWindowsPath(name)
        unsafe_path = (not path.parts or path.is_absolute() or windows_path.drive
                       or windows_path.root or "\\" in name or "\x00" in name
                       or ".." in path.parts)
        unsafe_component = False
        for part in path.parts:
            if part.endswith((".", " ")) or ":" in part or _reserved_name(part):
                unsafe_component = True
                break
        is_symlink = stat.S_ISLNK(info.external_attr >> 16)
        if unsafe_path or unsafe_component or is_symlink:
            raise ValueError(f"Unsafe archive member: {name}")
        key = path.as_posix().casefold()
        if key in seen:
            raise ValueError(f"Duplicate archive path: {name}")
        seen[key] = info.is_dir()
        if not info.is_dir() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            images.append(info)
    for key in seen:
        if any(seen.get(parent.as_posix()) is False for parent in PurePosixPath(key).parents):
            raise ValueError(f"Archive file conflicts with a directory: {key}")
    return sorted(images, key=lambda info: info.filename)


def _destination(raw_dir, name):
    path = raw_dir.joinpath(*PurePosixPath(name).parts)
    if not _resolved(path).is_relative_to(_resolved(raw_dir)):
        raise ValueError(f"Extraction would escape raw directory: {name}")
    return path


def _audit_image(archive, info, raw_dir):
    destination = _destination(raw_dir, info.filename)
    row = dict(archive_path=info.filename, path=_repo_path(destination),
               file_size_bytes=info.file_size, sha256=None, width=None, height=None,
               format=None, valid=False, error_message=None, duplicate_of=None)
    try:
        content = archive.read(info)
    except (zipfile.BadZipFile, EOFError) as error:
        row["error_message"] = f"{type(error).__name__}: {error}"
        return row
    row["sha256"] = hashlib.sha256(content).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != content:
            raise ValueError(f"Existing extracted file differs from archive: {destination}")
    else:
        temporary = destination.with_name(destination.name + ".part")
        if temporary.is_symlink():
            raise ValueError(f"Unsafe temporary extraction path: {temporary}")
        temporary.write_bytes(content)
        os.replace(temporary, destination)
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            row.update(width=image.width, height=image.height, format=image.format)
            if image.width < 1 or image.height < 1:
                raise ValueError("Invalid image dimensions")
        row["valid"] = True
    except UnidentifiedImageError:
        row["error_message"] = "UnidentifiedImageError: cannot identify image file"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        row["error_message"] = f"{type(error).__name__}: {error}"
    return row


def build_image_manifest(config):
    """Return one audit row per inspected archive image, including exclusions."""
    dataset = config["dataset"]
    raw_dir = Path(dataset["raw_dir"])
    _repo_path(raw_dir)
    target = dataset["reference_count"] + dataset["heldout_count"]
    if target <= 0:
        raise ValueError("Dataset target must be positive")
    rows = []
    representatives = {}
    with zipfile.ZipFile(dataset["archive"]) as archive:
        entries = _archive_entries(archive)
        random.Random(config["project"]["seed"]).shuffle(entries)
        full = target >= len(entries)
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as executor:
            position = 0
            while position < len(entries):
                remaining = len(entries) - position if full else target - len(representatives)
                if remaining <= 0:
                    break
                batch = entries[position:position + min(64, remaining)]
                jobs = []
                for info in batch:
                    jobs.append(executor.submit(_audit_image, archive, info, raw_dir))
                for job in jobs:
                    row = job.result()
                    if row["valid"]:
                        digest = row["sha256"]
                        row["duplicate_of"] = representatives.get(digest)
                        if row["duplicate_of"] is None:
                            representatives[digest] = row["path"]
                    rows.append(row)
                position += len(batch)
                if position // 1000 != (position - len(batch)) // 1000:
                    print(f"Audited {position:,}/{len(entries):,} archive images", flush=True)
    return rows


def create_dataset_splits(manifest, config):
    """Select unique valid sources and return rows conforming to IMAGES_SCHEMA."""
    dataset = config["dataset"]
    reference_target = dataset["reference_count"]
    heldout_target = dataset["heldout_count"]
    if reference_target < 0 or heldout_target < 0:
        raise ValueError("Split sizes must be nonnegative")
    target = reference_target + heldout_target
    if target == 0:
        raise ValueError("Dataset target must be positive")
    sources = sorted((row for row in manifest if row["valid"] and not row["duplicate_of"]),
                     key=lambda row: row["path"])
    random.Random(config["project"]["seed"]).shuffle(sources)
    total = min(len(sources), target)
    heldout_count = round(total * heldout_target / target)
    reference_count = total - heldout_count
    rows = []
    for role, prefix, selected in (
        ("reference", "R", sources[:reference_count]),
        ("heldout", "H", sources[reference_count:total]),
    ):
        for index, source in enumerate(selected, 1):
            image_id = f"{prefix}{index:06d}"
            rows.append(dict(image_id=image_id, path=source["path"], role=role,
                             split=role, source_id=image_id))
    return rows


def _write_parquet(rows, schema, path):
    temporary = path.with_suffix(".parquet.part")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), temporary)
    os.replace(temporary, path)


def prepare_dataset(config, output_dir="data/manifests"):
    """Prepare original sources only; write the manifest, audit and measured counts."""
    started = time.perf_counter()
    audit = build_image_manifest(config)
    split = create_dataset_splits(audit, config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_parquet(audit, AUDIT_SCHEMA, output / "source_audit.parquet")
    _write_parquet(split, IMAGES_SCHEMA, output / "images.parquet")
    valid = sum(row["valid"] for row in audit)
    duplicates = sum(row["duplicate_of"] is not None for row in audit)
    reference = sum(row["role"] == "reference" for row in split)
    with zipfile.ZipFile(config["dataset"]["archive"]) as archive:
        archive_images = len(_archive_entries(archive))
        archive_entries = len(archive.infolist())
    report = {
        "archive": config["dataset"]["archive"],
        "seed": config["project"]["seed"],
        "archive_entries": archive_entries,
        "archive_images": archive_images,
        "inspected_images": len(audit),
        "extracted_images": sum(row["sha256"] is not None for row in audit),
        "valid_images": valid,
        "corrupted_images": len(audit) - valid,
        "exact_duplicates": duplicates,
        "unique_valid_images": valid - duplicates,
        "reference_count": reference,
        "heldout_count": len(split) - reference,
        "target_reference_count": config["dataset"]["reference_count"],
        "target_heldout_count": config["dataset"]["heldout_count"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    temporary = output / "dataset_report.json.part"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output / "dataset_report.json")
    return report


def _write_json(data, path):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _make_query(source, split, transformation, query_id, seed, query_dir):
    with Image.open(source["path"]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        edited, parameters = apply_transformation(image, transformation, seed)
    if transformation == "jpeg":
        path = query_dir / (query_id + ".jpg")
        edited.save(path, format="JPEG", quality=parameters["quality"])
    else:
        path = query_dir / (query_id + ".png")
        edited.save(path, format="PNG")
    source_id = source["image_id"]
    positive = source["role"] == "reference"
    manifest_row = {"image_id": query_id, "path": _repo_path(path), "role": "query",
                    "split": split, "source_id": source_id}
    truth_row = {"query_id": query_id, "reference_id": source_id if positive else None,
                 "source_id": source_id, "transformation": transformation,
                 "match_exists": int(positive), "split": split}
    params_row = {"query_id": query_id, "source_id": source_id,
                  "transformation": transformation, "seed": seed, "parameters": parameters}
    return manifest_row, truth_row, params_row


def _reference_subsets(references, truth, sizes, seed):
    positive_ids = set()
    for row in truth:
        if row["match_exists"]:
            positive_ids.add(row["reference_id"])
    other_ids = sorted(row["image_id"] for row in references
                       if row["image_id"] not in positive_ids)
    random.Random(seed).shuffle(other_ids)
    ordered_ids = sorted(positive_ids) + other_ids
    subsets = {}
    for size in sizes:
        if size < len(positive_ids) or size > len(ordered_ids):
            raise ValueError(f"Reference subset size {size} cannot include every positive source")
        subsets[str(size)] = ordered_ids[:size]
    return subsets


def generate_queries(manifest, config, output_dir="data/manifests", query_dir=None):
    """Generate disjoint validation/test queries and persist their true source identities."""
    started = time.perf_counter()
    output = Path(output_dir)
    query_dir = Path(query_dir or config["dataset"]["query_dir"])
    _repo_path(query_dir)
    settings = config["queries"]
    transformations = settings["transformations"]
    if tuple(transformations) != TRANSFORMATIONS:
        raise ValueError("Expected crop, resize, rotate and jpeg transformations")
    seed = config["project"]["seed"]
    rng = random.Random(seed)
    references = sorted((row for row in manifest if row["role"] == "reference"),
                        key=lambda row: row["image_id"])
    heldout = sorted((row for row in manifest if row["role"] == "heldout"),
                     key=lambda row: row["image_id"])
    positive_count = settings["positive_sources_per_split"]
    negative_count = settings["negative_sources_per_split"]
    if len(references) < 2 * positive_count or len(heldout) < 2 * negative_count:
        raise ValueError("Not enough disjoint sources for the requested query counts")
    selected_refs = rng.sample(references, 2 * positive_count)
    selected_heldout = rng.sample(heldout, 2 * negative_count)
    query_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    query_rows = []
    truth = []
    params = []
    for index, split in enumerate(("validation", "test")):
        positives = selected_refs[index * positive_count:(index + 1) * positive_count]
        negatives = selected_heldout[index * negative_count:(index + 1) * negative_count]
        jobs = []
        for source in positives:
            for transformation in transformations:
                jobs.append((source, transformation))
        for position, source in enumerate(negatives):
            jobs.append((source, transformations[position % len(transformations)]))
        for source, transformation in jobs:
            query_id = f"Q{len(truth) + 1:06d}"
            query_seed = rng.randrange(2**32)
            query_row, truth_row, params_row = _make_query(
                source, split, transformation, query_id, query_seed, query_dir)
            query_rows.append(query_row)
            truth.append(truth_row)
            params.append(params_row)
            if len(truth) % 500 == 0:
                print(f"Generated {len(truth):,} queries", flush=True)
    subsets = _reference_subsets(references, truth, config["experiments"]["reference_sizes"], seed)
    temporary = output / "ground_truth.csv.part"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=GROUND_TRUTH_SCHEMA.names)
        writer.writeheader()
        writer.writerows(truth)
    os.replace(temporary, output / "ground_truth.csv")
    _write_json(params, output / "query_params.json")
    _write_json(subsets, output / "reference_subsets.json")
    _write_parquet(references + heldout + query_rows, IMAGES_SCHEMA, output / "images.parquet")
    report = {"reference_count": len(references), "heldout_count": len(heldout),
              "query_count": len(truth), "positive_per_split": positive_count * len(transformations),
              "negative_per_split": negative_count, "seed": seed,
              "elapsed_seconds": round(time.perf_counter() - started, 3)}
    _write_json(report, output / "query_report.json")
    return report
