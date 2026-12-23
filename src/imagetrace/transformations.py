"""The four deterministic image edits used in the benchmark."""

import math
import random

from PIL import Image


def apply_transformation(image, transformation, seed):
    """Return an edited RGB image and the actual edit parameters."""
    rng = random.Random(seed)
    width, height = image.size

    if transformation == "crop":
        widths = list(range(max(1, math.ceil(width * 0.60)), width + 1))
        rng.shuffle(widths)
        for crop_width in widths:
            min_height = math.ceil(0.60 * width * height / crop_width)
            max_height = min(height, math.floor(0.80 * width * height / crop_width))
            if min_height <= max_height:
                crop_height = rng.randint(min_height, max_height)
                break
        else:
            raise ValueError("Image too small for the requested crop range")
        actual_area = crop_width * crop_height / (width * height)
        left = rng.randint(0, width - crop_width)
        top = rng.randint(0, height - crop_height)
        right = left + crop_width
        bottom = top + crop_height
        params = {"left": left, "top": top, "right": right, "bottom": bottom,
                  "retained_area": actual_area}
        return image.crop((left, top, right, bottom)), params

    if transformation == "resize":
        scale = rng.uniform(0.40, 0.70)
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        params = {"scale": scale, "width": new_width, "height": new_height,
                  "resampling": "lanczos"}
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS), params

    if transformation == "rotate":
        angle = rng.randint(15, 45) * rng.choice([-1, 1])
        params = {"angle": angle, "expand": True, "fill": [0, 0, 0],
                  "resampling": "bicubic"}
        edited = image.rotate(angle, resample=Image.Resampling.BICUBIC,
                              expand=True, fillcolor=(0, 0, 0))
        return edited, params

    if transformation == "jpeg":
        return image, {"quality": rng.randint(20, 50)}

    raise ValueError(f"Unknown transformation: {transformation}")
