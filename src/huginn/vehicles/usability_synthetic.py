"""Seeded synthetic unusable examples for vehicle image usability.

Each recipe is ``(rng, sources, variant) -> (image, reasons, params)``. ``sources`` are
usable images of one split only; ``params`` records everything needed to explain the
item, including ``sources`` (the SHA-256 of every source image used). Training uses the
``train`` variants; validation and test use the disjoint ``heldout`` variants, so
evaluation measures generalisation to unseen texts, fonts, colours and canvases.
"""

import functools
import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .background import decode_full
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_data import SPLITS, _json, write_grid_sheets

VARIANTS = {
    "train": {
        "texts": (
            "COMING SOON",
            "PHOTO TO FOLLOW",
            "MANAGER'S SPECIAL",
            "IMAGE NOT AVAILABLE",
            "MYSTERY CAR",
        ),
        "fonts": ("DejaVuSans-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf"),
        "canvas": ("#ffffff", "#f0f0f0", "#ffd200"),
        "ink": ("#000000", "#3a3a3a", "#c8102e"),
        "greys": ("#8c8c8c", "#a0a0a0", "#b4b4b4"),
        "gradients": (("#ffffff", "#c8c8c8"), ("#ffd200", "#ffb000")),
        "sizes": ((640, 360), (220, 128), (600, 400)),
    },
    "heldout": {
        "texts": ("NO PICTURE YET", "VEHICLE IMAGE PENDING", "OR SIMILAR", "PICTURE UNAVAILABLE"),
        "fonts": ("STIXGeneralBol.ttf", "STIXGeneral.ttf", "STIXGeneralItalic.ttf"),
        "canvas": ("#e6eef7", "#fff5e1", "#d4d4d4"),
        "ink": ("#1f3a93", "#5b2c00", "#006b3c"),
        "greys": ("#7a7a7a", "#969696", "#aaaaaa"),
        "gradients": (("#e6eef7", "#9db4d0"), ("#fff5e1", "#e0c89a")),
        "sizes": ((480, 360), (300, 200), (260, 150)),
    },
}
MAX_BOX_FILL = 0.9  # real cutouts fill ~0.7-0.8 of their alpha bounds
MIN_VISIBLE = 0.4  # share of each car's pixels that must stay visible in multi-vehicle layouts


def split_variant(split: str) -> str:
    return "train" if split == "train" else "heldout"


@dataclass(frozen=True)
class Source:
    name: str
    sha256: str
    image: Image.Image  # RGBA

    @functools.cached_property
    def clean_alpha(self) -> bool:
        """A real cutout: both top corners of the alpha bounds are transparent (a roof is
        narrower than the body) and the vehicle fills at most MAX_BOX_FILL of its bounds
        (a boxed, feathered or opaque image fills nearly all of it)."""
        alpha = self.image.getchannel("A")
        if alpha.getextrema()[0] >= 255:
            return False
        box = alpha.point(lambda v: 255 if v > 128 else 0).getbbox()
        if box is None:
            return False
        left, top, right, _ = box
        if alpha.getpixel((left, top)) > 128 or alpha.getpixel((right - 1, top)) > 128:
            return False
        opaque = np.asarray(alpha.crop(box)) > 128
        return float(opaque.mean()) <= MAX_BOX_FILL


@functools.cache
def _font_path(name: str) -> str:
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """A font bundled with matplotlib (a main dependency), so output is machine-independent."""
    return ImageFont.truetype(_font_path(name), size)


def _cutout(source: Source) -> Image.Image:
    """The source cropped to its alpha bounds (alpha > 128)."""
    mask = source.image.getchannel("A").point(lambda v: 255 if v > 128 else 0)
    return source.image.crop(mask.getbbox() or (0, 0, *source.image.size))


def _scaled(image: Image.Image, width: float, max_height: float) -> Image.Image:
    scale = min(width / image.width, max_height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _positions(rng, cars, layout, width, height):
    """Top-left corner per car for ``layout``; every car stays fully inside the canvas."""
    n = len(cars)
    if layout == "side_by_side":
        gap = (width - sum(c.width for c in cars)) / (n + 1)
        xs, x = [], gap
        for car in cars:
            xs.append(x)
            x += car.width + gap
    elif layout == "overlapping":
        steps = [c.width * rng.uniform(0.6, 0.8) for c in cars[:-1]]
        start = (width - (sum(steps) + cars[-1].width)) / 2
        xs = [start + sum(steps[:i]) for i in range(n)]
    else:  # staggered: smaller cars further back, higher up, shifted sideways
        front = cars[-1]
        x_front = (width - front.width) / 2 + rng.uniform(-0.1, 0.1) * width
        xs = []
        for i in range(n - 1):
            side = -1 if i % 2 == 0 else 1
            xs.append(x_front + side * front.width * rng.uniform(0.45, 0.65))
        xs.append(x_front)
    bottom = height * rng.uniform(0.82, 0.96)
    ys = []
    for i, car in enumerate(cars):
        if layout == "staggered" and i < n - 1:
            lift = height * rng.uniform(0.1, 0.22)
        else:
            lift = height * rng.uniform(0.0, 0.03)
        ys.append(bottom - lift - car.height)
    return [
        (int(min(max(0, x), width - c.width)), int(min(max(0, y), height - c.height)))
        for x, y, c in zip(xs, ys, cars, strict=True)
    ]


def _visible(cars, positions, size) -> list[float]:
    """Share of each car's alpha pixels not covered by cars pasted after it."""
    owner = np.full((size[1], size[0]), -1)
    for index, (car, (x, y)) in enumerate(zip(cars, positions, strict=True)):
        mask = np.asarray(car.getchannel("A")) > 128
        region = owner[y : y + car.height, x : x + car.width]
        region[mask] = index
    return [
        float((owner == i).sum()) / max(1, int((np.asarray(c.getchannel("A")) > 128).sum()))
        for i, c in enumerate(cars)
    ]


def multiple_vehicles(rng: random.Random, sources: list[Source], variant: dict):
    """2-3 alpha cutouts side by side, overlapping or staggered; each clearly visible."""
    cutouts = [s for s in sources if s.clean_alpha]
    if len(cutouts) < 3:
        raise ValueError("multiple_vehicles needs at least 3 alpha sources")
    size = rng.choice(variant["sizes"])
    width, height = size
    canvas_colour = rng.choice(variant["canvas"])
    layout = rng.choice(("side_by_side", "overlapping", "staggered"))
    n = rng.choice((2, 3))
    picks = rng.sample(cutouts, n)
    for _attempt in range(20):
        if layout == "side_by_side":
            widths = [width * rng.uniform(0.8, 0.95) / n] * n
        elif layout == "overlapping":
            share = rng.uniform(0.42, 0.52) if n == 2 else rng.uniform(0.32, 0.38)
            widths = [width * share] * n
        else:
            front = width * rng.uniform(0.45, 0.6)
            widths = [front * rng.uniform(0.7, 0.85)] * (n - 1) + [front]
        cars = [_scaled(_cutout(s), w, height * 0.9) for s, w in zip(picks, widths, strict=True)]
        positions = _positions(rng, cars, layout, width, height)
        visible = _visible(cars, positions, size)
        if min(visible) >= MIN_VISIBLE:
            break
    else:
        raise ValueError("could not place the vehicles visibly")  # pragma: no cover
    image = Image.new("RGBA", size, canvas_colour)
    for car, position in zip(cars, positions, strict=True):
        image.alpha_composite(car, position)
    params = {
        "layout": layout,
        "size": list(size),
        "canvas": canvas_colour,
        "cars": [
            {
                "source": s.sha256,
                "box": [x, y, x + c.width, y + c.height],
                "pixels": int((np.asarray(c.getchannel("A")) > 128).sum()),
                "visible": round(v, 3),
            }
            for s, c, (x, y), v in zip(picks, cars, positions, visible, strict=True)
        ],
        "sources": [s.sha256 for s in picks],
    }
    return image.convert("RGB"), ["multiple_vehicles"], params


def _fit_text(draw, text, font_name, max_width, max_size):
    size = max_size
    while size > 8:
        face = font(font_name, size)
        left, top, right, bottom = draw.multiline_textbbox((0, 0), text, font=face, align="center")
        if right - left <= max_width:
            return face, (left, top, right, bottom)
        size -= 2
    face = font(font_name, size)
    return face, draw.multiline_textbbox((0, 0), text, font=face, align="center")


def _gradient(size, colours, horizontal):
    a, b = (np.array(Image.new("RGB", (1, 1), c).getpixel((0, 0)), float) for c in colours)
    steps = np.linspace(0, 1, size[0] if horizontal else size[1])[:, None]
    line = (a + (b - a) * steps).round().astype(np.uint8)
    if horizontal:
        pixels = np.broadcast_to(line[None, :, :], (size[1], size[0], 3))
    else:
        pixels = np.broadcast_to(line[:, None, :], (size[1], size[0], 3))
    return Image.fromarray(np.ascontiguousarray(pixels), "RGB")


def no_vehicle(rng: random.Random, sources: list[Source], variant: dict):
    """A grey silhouette (alpha only, ± "?"), a text card, or a blank/gradient canvas.

    No source RGB pixel is ever copied: silhouettes use only the thresholded alpha.
    """
    size = rng.choice(variant["sizes"])
    width, height = size
    canvas_colour = rng.choice(variant["canvas"])
    cutouts = [s for s in sources if s.clean_alpha]
    roll = rng.random()
    if roll < 0.4 and cutouts:
        kind = "silhouette"
    elif roll < 0.75:
        kind = "text_card"
    elif roll < 0.875:
        kind = "blank"
    else:
        kind = "gradient"
    params = {"kind": kind, "size": list(size), "sources": []}
    if kind == "gradient":
        colours = rng.choice(variant["gradients"])
        horizontal = rng.random() < 0.5
        params |= {"colours": list(colours), "horizontal": horizontal}
        return _gradient(size, colours, horizontal), ["no_vehicle"], params
    image = Image.new("RGB", size, canvas_colour)
    params["canvas"] = canvas_colour
    draw = ImageDraw.Draw(image)
    if kind == "silhouette":
        source = rng.choice(cutouts)
        alpha = _scaled(_cutout(source), width * rng.uniform(0.6, 0.85), height * 0.85)
        mask = alpha.getchannel("A").point(lambda v: 255 if v > 128 else 0)
        grey = rng.choice(variant["greys"])
        x, y = (width - mask.width) // 2, (height - mask.height) // 2
        image.paste(grey, (x, y, x + mask.width, y + mask.height), mask)
        question = rng.random() < 0.5
        params |= {"sources": [source.sha256], "grey": grey, "question": question}
        if question:
            font_name, ink = rng.choice(variant["fonts"]), rng.choice(variant["ink"])
            face = font(font_name, max(10, int(mask.height * 0.7)))
            centre = (x + mask.width / 2, y + mask.height / 2)
            draw.text(centre, "?", font=face, fill=ink, anchor="mm")
            params |= {"font": font_name, "ink": ink}
    elif kind == "text_card":
        text = rng.choice(variant["texts"])
        font_name, ink = rng.choice(variant["fonts"]), rng.choice(variant["ink"])
        wrapped = text.replace(" ", "\n", 1) if rng.random() < 0.5 else text
        face, box = _fit_text(draw, wrapped, font_name, width * 0.85, int(height * 0.3))
        x = (width - (box[2] - box[0])) / 2 - box[0]
        y = (height - (box[3] - box[1])) / 2 - box[1]
        draw.multiline_text((x, y), wrapped, font=face, fill=ink, align="center")
        params |= {"text": text, "font": font_name, "ink": ink, "font_size": face.size}
    return image, ["no_vehicle"], params


RECIPES = {"multiple_vehicles": multiple_vehicles, "no_vehicle": no_vehicle}
SHEET_ITEMS = 48  # sample sheet: first items per split and reason


def _describe(item: dict) -> str:
    params = item["params"]
    detail = params.get("layout") or params.get("kind") or ""
    return f"{item['id'].rsplit('-', 1)[-1]} {detail}"


def synthesize(
    dataset: str | Path,
    *,
    per_reason: int = 500,
    eval_per_reason: int = 60,
    minimum_eval: int = 50,
    seed: int = 42,
    output_root: str | Path = "data/vehicles/usability/synthetic",
) -> Path:
    """Publish synthetic unusable items for every split of a frozen usability dataset.

    train gets ``per_reason`` items per recipe from training variants; validation and test
    get ``eval_per_reason`` each from held-out variants. Each split's items use only that
    split's usable images. Item randomness is keyed by (seed, split, reason, index).
    """
    if per_reason < 1 or eval_per_reason < 1:
        raise ValueError("per-reason counts must be positive")
    if eval_per_reason < minimum_eval:
        raise ValueError(f"validation/test need at least {minimum_eval} items per reason")
    dataset, root = _safe_absolute(dataset), _safe_absolute(output_root)
    if root == dataset or root in dataset.parents or dataset in root.parents:
        raise ValueError(f"input and output trees overlap: {dataset}")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if _sha256(dataset / "examples.json") != manifest["examples_sha256"]:
        raise ValueError("examples.json checksum mismatch")
    examples = json.loads((dataset / "examples.json").read_text(encoding="utf-8"))
    sources: dict[str, list[Source]] = {split: [] for split in SPLITS}
    for example in sorted(examples, key=lambda e: e["name"]):
        if example["label"] != "usable":
            continue
        path = dataset / "images" / example["name"]
        if _sha256(path) != example["sha256"]:
            raise ValueError(f"image checksum mismatch: {example['name']}")
        image = decode_full(path.read_bytes()).convert("RGBA")
        sources[example["split"]].append(Source(example["name"], example["sha256"], image))

    created = datetime.now(UTC)
    synthetic_id = f"{created:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synthesize-", dir=root) as temporary:
        staged = Path(temporary) / "synthetic"
        items, sheets = [], {}
        for split in SPLITS:
            count = per_reason if split == "train" else eval_per_reason
            variant = split_variant(split)
            (staged / "images" / split).mkdir(parents=True)
            for reason, recipe in RECIPES.items():
                for index in range(count):
                    rng = random.Random(f"{seed}:{split}:{reason}:{index}")
                    image, reasons, params = recipe(rng, sources[split], VARIANTS[variant])
                    item_id = f"{split}-{reason}-{index:05}"
                    file = f"images/{split}/{item_id}.png"
                    image.save(staged / file, format="PNG")
                    item = {
                        "id": item_id,
                        "split": split,
                        "reason": reason,
                        "reasons": reasons,
                        "recipe": reason,
                        "variant": variant,
                        "sources": params.pop("sources"),
                        "params": params,
                        "file": file,
                        "sha256": _sha256(staged / file),
                    }
                    items.append(item)
                    if index < SHEET_ITEMS:
                        sheets.setdefault((split, reason), []).append((_describe(item), image))
        for (split, reason), chunk in sheets.items():
            write_grid_sheets(chunk, staged / "sheets" / split / reason)
        _json(staged / "items.json", items)
        counts = {
            split: {
                r: sum(i["split"] == split and i["reason"] == r for i in items) for r in RECIPES
            }
            for split in SPLITS
        }
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "usability-synthetic",
                "synthetic_id": synthetic_id,
                "created_at": created.isoformat(),
                "dataset_path": str(dataset),
                "dataset_id": manifest["dataset_id"],
                "examples_sha256": manifest["examples_sha256"],
                "seed": seed,
                "per_reason": per_reason,
                "eval_per_reason": eval_per_reason,
                "split_variants": {split: split_variant(split) for split in SPLITS},
                "variants": VARIANTS,
                "sources_per_split": {
                    split: {"usable": len(s), "clean_alpha": sum(x.clean_alpha for x in s)}
                    for split, s in sources.items()
                },
                "counts": counts,
                "items_sha256": _sha256(staged / "items.json"),
                **_code_provenance(),
            },
        )
        destination = root / synthetic_id
        _publish(staged, destination)
    return destination
