"""Composites for the mask head: real cutouts on hard backgrounds, with exact labels.

``composite`` puts a cutout on an off-white gradient, a yellow banner, a baked-in
checkerboard or plain white. The car's pixels are only moved, never scaled, so its alpha is
the exact label. A ground shadow changes the background, never the label.

``synthesize`` publishes composites of a frozen mask dataset's ``real_alpha`` images; the
other clean alphas include a ground shadow of their own. Each split uses only its own images
and its own ``VARIANTS``, so validation measures unseen colours, texts and patterns. Plain
white is the exception: there is only one.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .background import decode_full
from .background_eval import _new_id, write_sheets
from .mask_data import (
    SPLITS,
    VEHICLE,
    MaskDataset,
    _checked,
    _json_bytes,
    _open_mask,
    _read,
    load_mask_dataset,
)
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_synthetic import _fit_text, _gradient

SYNTHETIC_ROOT = "data/vehicles/mask/synthetic"
SHEET_ITEMS = 16  # per split and background

VARIANTS = {
    "train": {
        "gradients": (("#ffffff", "#e4e4e4"), ("#fafafa", "#d6d6d6"), ("#f7f5f0", "#e6e2da")),
        "yellows": ("#ffd100", "#ffc800", "#fcd616"),
        "texts": ("PREMIUM", "DREAM COLLECTION", "TOP DEAL"),
        "fonts": ("DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"),
        "plates": ("#d2d2d2", "#1e1e1e"),
        "tones": (("#ffffff", "#cccccc"), ("#ffffff", "#ececec"), ("#fdfdfd", "#dedede")),
        "cells": (5, 8, 12, 20),  # px
        "fades": ((0.06, 0.03), (0.1, 0.04), (0.16, 0.07)),  # x, y; shares of the car's height
    },
    "validation": {
        "gradients": (("#fdfdfd", "#dcdcdc"), ("#f2f5f8", "#dde3ea")),
        "yellows": ("#ffcd0a", "#f7c600"),
        "texts": ("SELECTION", "WINTER TYRES"),
        "fonts": ("STIXGeneralBol.ttf", "DejaVuSerif.ttf"),
        "plates": ("#f0f0f0", "#006b3c"),
        "tones": (("#ffffff", "#d4d4d4"), ("#fafafa", "#e6e6e6")),
        "cells": (6, 10, 16),
        "fades": ((0.08, 0.035), (0.13, 0.055)),
    },
}


# --- backgrounds: (rng, size, variant) -> (RGB image, params) -------------------------------


def _off_white(rng, size, variant):
    colours = rng.sample(rng.choice(variant["gradients"]), 2)  # either end may be the light one
    horizontal = rng.random() < 0.5
    return _gradient(size, colours, horizontal), {"colours": colours, "horizontal": horizontal}


def _yellow_banner(rng, size, variant):
    """Yellow all over, with a slanted text badge in the top left corner."""
    colour, plate = rng.choice(variant["yellows"]), rng.choice(variant["plates"])
    text, font_name = rng.choice(variant["texts"]), rng.choice(variant["fonts"])
    image = Image.new("RGB", size, colour)
    draw = ImageDraw.Draw(image)
    width, height = size[0] * rng.uniform(0.3, 0.4), size[1] * 0.09
    x, y, slant = size[0] * 0.05, size[1] * 0.05, height / 4
    corners = ((x + slant, y), (x + width, y), (x + width - slant, y + height), (x, y + height))
    draw.polygon(corners, fill=plate)
    face, _ = _fit_text(draw, text, font_name, width - 4 * slant, max(8, int(height * 0.8)))
    ink = "white" if Image.new("L", (1, 1), plate).getpixel((0, 0)) < VEHICLE else "black"
    draw.text((x + width / 2, y + height / 2), text, font=face, fill=ink, anchor="mm")
    return image, {"colour": colour, "plate": plate, "text": text, "font": font_name}


def _checkerboard(rng, size, variant):
    tones, cell = rng.choice(variant["tones"]), rng.choice(variant["cells"])
    rows, columns = np.indices((size[1], size[0])) // cell
    odd = Image.fromarray(((rows + columns) % 2 * 255).astype(np.uint8))
    image = Image.new("RGB", size, tones[0])
    image.paste(tones[1], mask=odd)
    return image, {"tones": list(tones), "cell": cell}


def _white(rng, size, variant):
    return Image.new("RGB", size, "white"), {}


BACKGROUNDS = {
    "off_white": _off_white,
    "yellow_banner": _yellow_banner,
    "checkerboard": _checkerboard,
    "white": _white,
}

# --- ground shadow --------------------------------------------------------------------------

MAX_RISE = 0.5  # steeper than this, the outline climbs from a tyre to a bumper
SHADOW_LIFT = 0.15  # share of the car's height; covers the gap between ground and underbody
SOLID = 4  # opacity gain after the blur: solid black up to the tyres, also at the ends


def _ground(label: Image.Image) -> list[tuple[int, int]]:
    """The line the car stands on: the outline's lower hull, from the lowest point outwards
    for as long as it rises gently. It runs from tyre to tyre, also in a slanted view."""
    vehicle = np.asarray(label) >= VEHICLE
    columns = np.flatnonzero(vehicle.any(axis=0))
    bottoms = vehicle.shape[0] - 1 - vehicle[::-1].argmax(axis=0)
    lowest = columns[bottoms[columns].argmax()]
    line = [lowest]
    for side in (columns[columns < lowest][::-1], columns[columns > lowest]):
        x = lowest
        while side.size:
            rise = (bottoms[x] - bottoms[side]) / np.abs(side - x)
            flattest = np.flatnonzero(rise == rise.min())[-1]
            if rise[flattest] > MAX_RISE:
                break
            x = side[flattest]
            line.append(x)
            side = side[flattest + 1 :]
    return [(int(x), int(bottoms[x])) for x in sorted(line)]


def _shadow(label: Image.Image, height: int, fade: tuple[float, float]) -> Image.Image:
    """Shadow opacity: solid on the ground line and under the car, fading outwards."""
    line, lift = _ground(label), height * SHADOW_LIFT
    core = Image.new("L", label.size, 0)
    ImageDraw.Draw(core).polygon(line + [(x, y - lift) for x, y in reversed(line)], fill=255)
    blurred = core.filter(ImageFilter.GaussianBlur([share * height for share in fade]))
    return blurred.point(lambda value: min(255, SOLID * value))


# --- composites -----------------------------------------------------------------------------


def composite(
    rng: random.Random, car: Image.Image, background: str, variant: dict, *, shadow: bool
) -> tuple[Image.Image, Image.Image, dict]:
    """The RGBA cutout ``car`` on a background: RGB image, label and what was drawn.

    The random choices don't depend on ``shadow``: with the same ``rng`` state, it is the only
    difference between two composites.
    """
    car = car.crop(car.getchannel("A").getbbox())
    left, right = (round(car.width * rng.uniform(0.04, 0.2)) + 1 for _ in range(2))
    above = round(car.height * rng.uniform(0.1, 0.45)) + 1
    below = round(car.height * rng.uniform(0.1, 0.3)) + 1
    size = (left + car.width + right, above + car.height + below)
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.paste(car, (left, above))
    label = layer.getchannel("A")
    image, drawn = BACKGROUNDS[background](rng, size, variant)
    fade = rng.choice(variant["fades"]) if shadow else None  # the last draw, see above
    if shadow:
        image.paste("black", mask=_shadow(label, car.height, fade))
    params = {
        "size": list(size),
        "box": [left, above, left + car.width, above + car.height],
        "background": drawn,
        "shadow": {"fade": list(fade)} if shadow else None,
    }
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB"), label, params


def synthesize(
    dataset: str | Path,
    *,
    per_background: int = 500,
    validation_per_background: int = 100,
    seed: int = 42,
    output_root: str | Path = SYNTHETIC_ROOT,
) -> Path:
    """Publish composites for both splits of a frozen mask dataset; the dataset is only read.

    Publishes ``items.json`` (per composite: split, background, source image, what was drawn),
    ``images/``, ``labels/``, sample ``sheets/`` and a manifest. Every second composite has a
    ground shadow. Every source is used once per background before any is used again. An
    item depends only on the seed, its split, its background and its index.
    """
    counts = {"train": per_background, "validation": validation_per_background}
    if min(counts.values()) < 1:
        raise ValueError("the numbers of composites per background must be positive")
    data, root = load_mask_dataset(dataset), _safe_absolute(output_root)
    for other in (data.path, data.snapshot):
        if root == other or root in other.parents or other in root.parents:
            raise ValueError(f"input and output trees overlap: {other}")
    sources = {split: [] for split in SPLITS}
    for row in sorted(data.examples, key=lambda row: row["sha256"]):
        if row["label_source"] == "real_alpha":
            sources[row["split"]].append(row)
    for split in SPLITS:
        if not sources[split]:
            raise ValueError(f"no real alpha in {split}: {data.path}")

    created, synthetic_id = _new_id()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synthesize-", dir=root) as temporary:
        staged = Path(temporary) / "synthetic"
        for name in ("images", "labels"):
            (staged / name).mkdir(parents=True)
        items = []
        for split in SPLITS:
            for background in BACKGROUNDS:
                key = f"{seed}:{split}:{background}"
                order = random.Random(key).sample(sources[split], len(sources[split]))
                shown = []
                for index in range(counts[split]):
                    row = order[index % len(order)]
                    car = decode_full(data.image(row))
                    car.putalpha(data.label(row))
                    image, label, params = composite(
                        random.Random(f"{key}:{index}"),
                        car,
                        background,
                        VARIANTS[split],
                        shadow=index % 2 == 1,
                    )
                    item = {
                        "id": f"{split}-{background}-{index:05}",
                        "split": split,
                        "background": background,
                        "source": row["sha256"],
                        "params": params,
                    }
                    for kind, picture in (("image", image), ("label", label)):
                        file = f"{kind}s/{item['id']}.png"
                        picture.save(staged / file)
                        item |= {kind: file, f"{kind}_sha256": _sha256(staged / file)}
                    items.append(item)
                    if index < SHEET_ITEMS:
                        note = "  shadow" if params["shadow"] else ""
                        text = f"{index}  {row['name']}  {image.width}x{image.height}{note}"
                        shown.append((text, image, label))
                write_sheets(shown, staged / "sheets" / split / background)
        (staged / "items.json").write_bytes(_json_bytes(items))
        totals = {split: {} for split in SPLITS}
        for split in SPLITS:
            for background in BACKGROUNDS:
                part = [i for i in items if (i["split"], i["background"]) == (split, background)]
                totals[split][background] = {
                    "images": len(part),
                    "shadow": sum(item["params"]["shadow"] is not None for item in part),
                }
        (staged / "manifest.json").write_bytes(
            _json_bytes(
                {
                    "format_version": 1,
                    "kind": "mask-synthetic",
                    "synthetic_id": synthetic_id,
                    "created_at": created.isoformat(),
                    "dataset": str(data.path),
                    "dataset_id": data.manifest["dataset_id"],
                    "dataset_manifest_sha256": _sha256(data.path / "manifest.json"),
                    "snapshot": str(data.snapshot),
                    "snapshot_manifest_sha256": data.manifest["snapshot_manifest_sha256"],
                    "seed": seed,
                    "variants": VARIANTS,
                    "sources": {split: len(rows) for split, rows in sources.items()},
                    "counts": totals,
                    "file_sha256": {"items.json": _sha256(staged / "items.json")},
                    **_code_provenance(),
                }
            )
        )
        destination = root / synthetic_id
        _publish(staged, destination)
    return destination


@dataclass(frozen=True)
class MaskComposites:
    """Published composites. Every read is verified."""

    path: Path
    manifest: dict
    items: list[dict]

    def image(self, item: dict) -> bytes:
        return _checked(self.path, item["image"], item["image_sha256"]).read_bytes()

    def label(self, item: dict) -> Image.Image:
        return _open_mask(_checked(self.path, item["label"], item["label_sha256"]))


def load_composites(path: str | Path, dataset: MaskDataset) -> MaskComposites:
    """Published composites, which must have been made from ``dataset``."""
    path = _safe_absolute(path)
    manifest = _read(path / "manifest.json")
    if manifest.get("kind") != "mask-synthetic":
        raise ValueError(f"not mask composites: {path}")
    if manifest["dataset_manifest_sha256"] != _sha256(dataset.path / "manifest.json"):
        raise ValueError(f"composites of another dataset: {path}")
    items = _read(_checked(path, "items.json", manifest["file_sha256"]["items.json"]))
    return MaskComposites(path, manifest, items)
