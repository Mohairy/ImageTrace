"""Regenerate tiny deterministic, wholly synthetic contract fixtures."""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
import pyarrow as pa
import pyarrow.parquet as pq

from imagetrace.schemas import GROUND_TRUTH_SCHEMA, IMAGES_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent


def main():
    images_dir = FIXTURES / "images"
    images_dir.mkdir(exist_ok=True)
    manifest, truth, params = [], [], []

    def save(image, image_id, role, split, source_id, **options):
        extension = ".jpg" if "quality" in options else ".png"
        path = images_dir / (image_id + extension)
        image.save(path, **options)
        manifest.append(dict(image_id=image_id, path=path.relative_to(ROOT).as_posix(),
                             role=role, split=split, source_id=source_id))

    def query(image, source_id, split, edit, parameters, positive, **options):
        query_id = f"Q{len(truth)+1:03d}"
        save(image, query_id, "query", split, source_id, **options)
        truth.append(dict(query_id=query_id, reference_id=source_id if positive else None,
                          source_id=source_id, transformation=edit,
                          match_exists=int(positive), split=split))
        params.append(dict(query_id=query_id, source_id=source_id, transformation=edit,
                           seed=42, parameters=parameters))

    for index, split in enumerate(("validation", "test"), start=1):
        source_id = f"R{index:03d}"
        image = Image.new("RGB", (80, 60), (35 * index, 100, 170))
        draw = ImageDraw.Draw(image)
        draw.rectangle((5, 8, 40, 42), fill=(220, 30 * index, 50))
        draw.ellipse((30, 15, 70, 50), fill=(30, 230, 55 * index))
        save(image, source_id, "reference", "reference", source_id)
        query(image.crop((5, 5, 75, 55)), source_id, split, "crop",
              {"left": 5, "top": 5, "right": 75, "bottom": 55}, True)
        query(image.resize((40, 30), Image.Resampling.NEAREST), source_id, split, "resize",
              {"width": 40, "height": 30, "scale": 0.5, "resampling": "nearest"}, True)
        query(image.rotate(30, expand=True, fillcolor=(0, 0, 0)), source_id, split, "rotate",
              {"angle": 30, "expand": True, "fill": [0, 0, 0]}, True)
        query(image, source_id, split, "jpeg", {"quality": 35}, True, quality=35)

        heldout_id = f"H{index:03d}"
        heldout = Image.new("RGB", (80, 60), (240, 220, 180))
        draw = ImageDraw.Draw(heldout)
        for x in range(0, 80, 8):
            draw.line((x, 0, 80 - x, 59), fill=(20, 20 * index, 100), width=3)
        save(heldout, heldout_id, "heldout", "heldout", heldout_id)
        query(heldout, heldout_id, split, "jpeg", {"quality": 35}, False, quality=35)

    # Deliberately invalid input for M2's future decoding tests.
    (images_dir / "corrupt.png").write_bytes(b"synthetic invalid image\n")
    pq.write_table(pa.Table.from_pylist(manifest, schema=IMAGES_SCHEMA),
                   FIXTURES / "images.parquet")
    with (FIXTURES / "ground_truth.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=GROUND_TRUTH_SCHEMA.names)
        writer.writeheader()
        writer.writerows(truth)
    (FIXTURES / "query_params.json").write_text(
        json.dumps(params, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
