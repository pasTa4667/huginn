"""Composites for the mask head: real cutouts on hard backgrounds, with exact labels.

``composite`` puts a cutout on an off-white gradient, a yellow banner, a baked-in
checkerboard, plain white, a drawn studio or a photo (``mask_backgrounds``). The car's pixels
are only moved, never scaled, so its alpha is the exact label. A ground shadow changes the
background, never the label.

Real cars with panels as white as their background are rare, and the mask gets holes there. So
the ``BRIGHT`` backgrounds show light cars with more exposure (``brighten``); their labels stay
the same.

``synthesize`` publishes composites of a frozen mask dataset's ``real_alpha`` images; the
other clean alphas include a ground shadow of their own. Each split uses only its own images
and its own ``VARIANTS`` and places, so validation measures unseen colours, texts, patterns
and photos. Plain white is the exception: there is only one. Half of the studio, photo and
``BRIGHT`` composites are saved as JPEG, as real photos are; their labels never are.
"""

import math
import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .background import decode_full
from .background_eval import _new_id, write_sheets
from .mask_backgrounds import load_backgrounds
from .mask_data import (
    SOLID_ALPHA,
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
BRIGHT = ("bright_white", "bright_off_white", "bright_studio")  # with brightened cars
AS_JPEG = ("studio", "photo", *BRIGHT)  # half of these composites
JPEG_QUALITY = (70, 95)  # most of the real JPEGs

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
        "walls": ((8, 40), (75, 125), (165, 215)),  # brightness
        "tints": ((1, 1, 1), (0.94, 1, 1.06), (1.03, 1, 0.95), (0.8, 0.95, 1.15)),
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
        "walls": ((45, 70), (130, 160)),
        "tints": ((0.98, 1, 1.01), (0.9, 1.02, 1.04), (0.85, 0.95, 1.1)),
    },
}


# --- brightened cars ------------------------------------------------------------------------

NEAR_WHITE = 240  # every channel at least this: as white as a white background
BRIGHT_SHARE = (0.2, 0.35)  # of the solid body that becomes near-white
MAX_GAIN = 1.4  # with more, whole outlines disappear on white, and the label would be a guess
KNEE = 235  # brighter values are squeezed below 255, so panels keep a trace of their shading


def _gain(car: Image.Image, share: float) -> float:
    """The exposure that makes ``share`` of the car's solid body near-white; at least 1."""
    pixels = np.asarray(car)
    body = pixels[pixels[:, :, 3] >= SOLID_ALPHA][:, :3].min(axis=1)
    if not body.size:
        return math.inf
    room = 255 - KNEE
    exposed = KNEE - room * math.log1p((KNEE - NEAR_WHITE) / room)  # NEAR_WHITE once squeezed
    level = np.percentile(body, 100 * (1 - share))
    return 1.0 if level >= NEAR_WHITE else float(exposed / max(level, 1))


def is_light(car: Image.Image) -> bool:
    """Whether ``MAX_GAIN`` is enough for the largest near-white share."""
    return _gain(car, BRIGHT_SHARE[1]) <= MAX_GAIN


def brighten(car: Image.Image, share: float) -> tuple[Image.Image, float]:
    """The RGBA cutout with ``share`` of its solid body near-white, and the exposure used. No
    pixel gets darker, and the alpha stays."""
    gain, pixels = _gain(car, share), np.asarray(car).copy()
    colours = pixels[:, :, :3].astype(float)
    exposed, room = colours * gain, 255 - KNEE
    squeezed = KNEE + room * (1 - np.exp(-np.maximum(exposed - KNEE, 0) / room))
    exposed = np.maximum(np.where(exposed > KNEE, squeezed, exposed), colours)
    pixels[:, :, :3] = np.rint(exposed)
    return Image.fromarray(pixels), gain


# --- backgrounds: (rng, size, variant, car) -> (RGB image, params) --------------------------


def _off_white(rng, size, variant, car):
    colours = rng.sample(rng.choice(variant["gradients"]), 2)  # either end may be the light one
    horizontal = rng.random() < 0.5
    return _gradient(size, colours, horizontal), {"colours": colours, "horizontal": horizontal}


def _yellow_banner(rng, size, variant, car):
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


def _checkerboard(rng, size, variant, car):
    tones, cell = rng.choice(variant["tones"]), rng.choice(variant["cells"])
    rows, columns = np.indices((size[1], size[0])) // cell
    odd = Image.fromarray(((rows + columns) % 2 * 255).astype(np.uint8))
    image = Image.new("RGB", size, tones[0])
    image.paste(tones[1], mask=odd)
    return image, {"tones": list(tones), "cell": cell}


def _white(rng, size, variant, car):
    return Image.new("RGB", size, "white"), {}


def _studio(rng, size, variant, car, like_car=1 / 3):
    """A wall and a floor with a soft horizon, a light spot and darker corners. A share of
    ``like_car`` has the car's own brightness, where its outline is hardest to see."""
    pixels = np.asarray(car)
    own = float(np.median(np.asarray(car.convert("L"))[pixels[:, :, 3] >= VEHICLE]))
    like_car, wall = rng.random() < like_car, rng.uniform(*rng.choice(variant["walls"]))
    wall = max(own, 5.0) if like_car else wall
    tint, horizon = rng.choice(variant["tints"]), rng.uniform(0.35, 0.7)
    floor, softness = rng.uniform(0.7, 1.25), rng.uniform(0.02, 0.1)
    spot, spot_x, spot_y = rng.uniform(0.1, 0.6), rng.uniform(0.25, 0.75), rng.uniform(0.2, 0.6)
    corners = rng.uniform(0.1, 0.5)
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    x, y = (x + 0.5) / size[0], (y + 0.5) / size[1]
    light = 1 + (floor - 1) / (1 + np.exp((horizon - y) / softness))
    light *= 1 + spot * np.exp(-((x - spot_x) ** 2 + (y - spot_y) ** 2) / 0.12)
    light *= 1 - corners * 2 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)
    tones = np.clip(wall * light[..., None] * tint, 0, 255)
    drawn = {"wall": wall, "like_car": like_car, "tint": list(tint), "horizon": horizon}
    drawn |= {"floor": floor, "softness": softness, "corners": corners}
    drawn |= {"spot": [spot, spot_x, spot_y]}
    return Image.fromarray(np.rint(tones).astype(np.uint8)), drawn


def _photo(rng, size, variant, car):
    """A photo without vehicles, cropped to fit. Its horizon stays where the view has it."""
    across = rng.random()
    crop = ImageOps.fit(variant["photo"], size, Image.Resampling.LANCZOS, centering=(across, 0.5))
    return crop.convert("RGB"), {"across": across}


BACKGROUNDS = {
    "off_white": _off_white,
    "yellow_banner": _yellow_banner,
    "checkerboard": _checkerboard,
    "white": _white,
    "studio": _studio,
    "photo": _photo,
    "bright_white": _white,
    "bright_off_white": _off_white,
    "bright_studio": partial(_studio, like_car=1),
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
    """The RGBA cutout ``car`` on a background: RGB image, label and what was drawn. On the
    ``BRIGHT`` backgrounds the car is brightened first.

    The random choices don't depend on ``shadow``: with the same ``rng`` state, it is the only
    difference between two composites. ``photo`` needs its view as ``variant["photo"]``.
    """
    car, bright = car.crop(car.getchannel("A").getbbox()), None
    if background in BRIGHT:
        share = rng.uniform(*BRIGHT_SHARE)
        car, gain = brighten(car, share)
        bright = {"share": share, "gain": gain}
    left, right = (round(car.width * rng.uniform(0.04, 0.2)) + 1 for _ in range(2))
    above = round(car.height * rng.uniform(0.1, 0.45)) + 1
    below = round(car.height * rng.uniform(0.1, 0.3)) + 1
    size = (left + car.width + right, above + car.height + below)
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.paste(car, (left, above))
    label = layer.getchannel("A")
    image, drawn = BACKGROUNDS[background](rng, size, variant, car)
    fade = rng.choice(variant["fades"]) if shadow else None  # the last draw, see above
    if shadow:
        image.paste("black", mask=_shadow(label, car.height, fade))
    params = {
        "size": list(size),
        "box": [left, above, left + car.width, above + car.height],
        "background": drawn,
        "shadow": {"fade": list(fade)} if shadow else None,
    }
    if bright:
        params["bright"] = bright
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB"), label, params


def _cutout(data: MaskDataset, row: dict) -> Image.Image:
    car = decode_full(data.image(row))
    car.putalpha(data.label(row))
    return car


def synthesize(
    dataset: str | Path,
    *,
    backgrounds: str | Path,
    per_background: int = 500,
    validation_per_background: int = 100,
    seed: int = 42,
    output_root: str | Path = SYNTHETIC_ROOT,
) -> Path:
    """Publish composites for both splits of a frozen mask dataset; the dataset is only read.

    Publishes ``items.json`` (per composite: split, background, source image, what was drawn),
    ``images/``, ``labels/``, sample ``sheets/`` and a manifest. Every second composite has a
    ground shadow. Every source and every photo is used once per background before any is used
    again; the ``BRIGHT`` backgrounds only use the light cars (``is_light``). An item depends
    only on the seed, its split, its background and its index.

    ``backgrounds`` are published photo views (``mask_backgrounds``), checked by a person.
    """
    counts = {"train": per_background, "validation": validation_per_background}
    if min(counts.values()) < 1:
        raise ValueError("the numbers of composites per background must be positive")
    data, root = load_mask_dataset(dataset), _safe_absolute(output_root)
    photos = _safe_absolute(backgrounds)
    for other in (data.path, data.snapshot, photos):
        if root == other or root in other.parents or other in root.parents:
            raise ValueError(f"input and output trees overlap: {other}")
    sources = {split: [] for split in SPLITS}
    for row in sorted(data.examples, key=lambda row: row["sha256"]):
        if row["label_source"] == "real_alpha":
            sources[row["split"]].append(row)
    for split in SPLITS:
        if not sources[split]:
            raise ValueError(f"no real alpha in {split}: {data.path}")
    light = {s: [row for row in sources[s] if is_light(_cutout(data, row))] for s in SPLITS}
    for split in SPLITS:
        if not light[split]:
            raise ValueError(f"no light car in {split}: {data.path}")
    photos_manifest, accepted = load_backgrounds(photos)
    views = {split: [row for row in accepted if row["split"] == split] for split in SPLITS}
    for split in SPLITS:
        if not views[split]:
            raise ValueError(f"no accepted photo in {split}: {photos}")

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
                cars = (light if background in BRIGHT else sources)[split]
                order = random.Random(key).sample(cars, len(cars))
                pool = random.Random(f"{key}:photos").sample(views[split], len(views[split]))
                shown = []
                for index in range(counts[split]):
                    row = order[index % len(order)]
                    car = _cutout(data, row)
                    rng, variant = random.Random(f"{key}:{index}"), VARIANTS[split]
                    if background == "photo":
                        photo = pool[index % len(pool)]
                        file = _checked(photos / "images", photo["name"], photo["image_sha256"])
                        with Image.open(file) as opened:
                            variant = {**variant, "photo": opened.convert("RGB")}
                    image, label, params = composite(
                        rng, car, background, variant, shadow=index % 2 == 1
                    )
                    if background == "photo":
                        params["background"] |= {"name": photo["name"], "series": photo["series"]}
                    as_jpeg = background in AS_JPEG and index % 4 >= 2  # with and without shadow
                    quality = rng.randint(*JPEG_QUALITY) if as_jpeg else None
                    item = {
                        "id": f"{split}-{background}-{index:05}",
                        "split": split,
                        "background": background,
                        "source": row["sha256"],
                        "params": params,
                    }
                    if background in AS_JPEG:
                        item["jpeg_quality"] = quality
                    for kind, picture in (("image", image), ("label", label)):
                        jpeg = kind == "image" and as_jpeg
                        file = f"{kind}s/{item['id']}.{'jpg' if jpeg else 'png'}"
                        picture.save(staged / file, **({"quality": quality} if jpeg else {}))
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
                    "backgrounds": str(photos),
                    "backgrounds_id": photos_manifest["backgrounds_id"],
                    "backgrounds_manifest_sha256": _sha256(photos / "manifest.json"),
                    "backgrounds_review_sha256": _sha256(photos / "review.csv"),
                    "seed": seed,
                    "variants": VARIANTS,
                    "sources": {split: len(rows) for split, rows in sources.items()},
                    "bright": {
                        "near_white": NEAR_WHITE,
                        "share": list(BRIGHT_SHARE),
                        "max_gain": MAX_GAIN,
                        "knee": KNEE,
                        "sources": {split: len(rows) for split, rows in light.items()},
                    },
                    "photos": {split: len(rows) for split, rows in views.items()},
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
