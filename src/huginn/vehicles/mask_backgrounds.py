"""Photo backgrounds for the mask composites: views cut from Poly Haven's 360° photos (CC0).

``collect`` picks places by category, downloads one tone-mapped panorama at a time, cuts
``VIEWS`` views at a car photo's height and angle and keeps only those. A COCO detector drops
every view with a vehicle, since the label of a composite would miss it. It can be stopped and
started again.

Places never cross splits, and neither do series: places with the same name but for a number,
within ``SAME_PLACE_KM``, or by the same photographers on the same day belong together.

A person then checks every view left (review.csv), and only accepted ones are used.
"""

import csv
import hashlib
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .background_eval import _new_id, _write_csv
from .mask_data import SPLITS, STATUSES, _checked, _json_bytes, _read
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .usability_data import check_human

BACKGROUNDS_ROOT = "data/vehicles/mask/backgrounds"
UNFINISHED = ".unfinished"
API = "https://api.polyhaven.com"
AGENT = "huginn/0.1 (backgrounds for vehicle mask training)"  # their terms ask for a name
TRIES = 5

UNSUITABLE = {"indoor", "night", "studio", "pure skies"}
KINDS = {  # Poly Haven categories, half of the places each
    "town": (
        "Streets & Town/Parking/",
        "Streets & Town/Streets & Alleys/",
        "Streets & Town/Squares & Plazas/",
        "Streets & Town/Bridges & Underpasses/",
        "Industrial/",
        "Abandoned & Ruins/Industrial/",
    ),
    "landscape": (
        "Fields & Countryside/",
        "Coast & Water/Beaches/",
        "Coast & Water/Harbours & Piers/Promenades",
        "Mountains & Hills/",
        "Desert & Arid/",
        "Parks & Gardens/Parks/",
        "Forest & Woodland/Woodland Paths/",
        "Forest & Woodland/Clearings/",
    ),
}
SAME_PLACE_KM = 2
SAME_DAY = 12 * 3600  # seconds
PER_SERIES = {"town": 4, "landscape": 2}  # places used, so that big series don't dominate
VALIDATION_SHARE = 1 / 6  # as for the composites

VIEWS = 4  # per place, a quarter turn apart
VIEW_SIZE = (1024, 768)
TURN = 15  # ± degrees around the quarter turns
TILTS = (-12, -3)  # degrees; puts the horizon near the car's roof
ANGLES = (40, 60)  # horizontal field of view, degrees
SEEN = 0.3  # detector score from which a view counts as showing a vehicle
VEHICLES = {  # COCO category ids
    **{2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane"},
    **{6: "bus", 7: "train", 8: "truck", 9: "boat"},
}
REVIEW_FIELDS = ("name", "status", "checked_by", "checked_at")
SHEET = (4, 6)  # columns, rows
THUMBNAIL = (400, 300)

Fetch = Callable[[str], bytes]
Detector = Callable[[Image.Image], list[dict]]


# --- places ---------------------------------------------------------------------------------


def _kind(asset: dict) -> str | None:
    categories = set(asset["categories"])
    if "outdoor" not in categories or categories & UNSUITABLE:
        return None
    path = f"{asset.get('category') or ''}/"
    return next((kind for kind, starts in KINDS.items() if path.startswith(starts)), None)


def _kilometres(a: list[float], b: list[float]) -> float:
    (south, west), (north, east) = ([math.radians(value) for value in point] for point in (a, b))
    chord = math.sin((north - south) / 2) ** 2
    chord += math.cos(south) * math.cos(north) * math.sin((east - west) / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1, chord)))


def _same_series(names: tuple[str, str], one: dict, other: dict) -> bool:
    stems = {re.sub(r"(_?\d+)?(_[a-z])?$", "", name) for name in names}
    if len(stems) == 1:
        return True
    if one.get("coords") and other.get("coords"):
        if _kilometres(one["coords"], other["coords"]) <= SAME_PLACE_KM:
            return True
    return (
        one["authors"].keys() == other["authors"].keys()
        and abs(one["date_taken"] - other["date_taken"]) < SAME_DAY
    )


def series(assets: dict[str, dict]) -> list[list[str]]:
    """The places that belong together, as sorted lists of names."""
    names, group = sorted(assets), {name: name for name in assets}
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            if group[name] != group[other] and _same_series(
                (name, other), assets[name], assets[other]
            ):
                old, new = group[other], group[name]
                group = {key: new if value == old else value for key, value in group.items()}
    return [[n for n in names if group[n] == first] for first in sorted(set(group.values()))]


def choose_places(assets: dict[str, dict], count: int, seed: int) -> list[dict]:
    """``count`` suitable places, half of each kind, whole series in one split."""
    kinds = {name: kind for name, asset in assets.items() if (kind := _kind(asset))}
    wanted = {}
    for kind, total in zip(KINDS, (count - count // 2, count // 2), strict=True):
        held_out = round(total * VALIDATION_SHARE)
        wanted[kind] = {"train": total - held_out, "validation": held_out}
    rng = random.Random(seed)
    groups = series({name: assets[name] for name in kinds})
    rng.shuffle(groups)
    places = []
    for group in groups:
        shuffled = rng.sample(group, len(group))
        names = [
            name
            for kind, most in PER_SERIES.items()
            for name in [name for name in shuffled if kinds[name] == kind][:most]
        ]
        need = Counter(kinds[name] for name in names)
        fits = all(wanted[kind]["validation"] >= number for kind, number in need.items())
        split = SPLITS[fits]
        for name in names:
            if wanted[kinds[name]][split]:
                wanted[kinds[name]][split] -= 1
                row = {"place": name, "series": group[0], "kind": kinds[name], "split": split}
                places.append({**row, "category": assets[name]["category"]})
    if len(places) < count:
        raise ValueError(f"only {len(places)} of {count} suitable places")
    return places


# --- views ----------------------------------------------------------------------------------


def view(
    panorama: np.ndarray, size: tuple[int, int], turn: float, tilt: float, angle: float
) -> Image.Image:
    """What a camera sees in a 360° photo (equirectangular RGB), bilinear. All in degrees.

    ``turn`` 0 looks at the photo's centre, positive to the right; ``tilt`` is up; ``angle`` is
    the horizontal field of view.
    """
    height, width = panorama.shape[:2]
    reach = math.tan(math.radians(angle) / 2)
    right = ((np.arange(size[0]) + 0.5) / size[0] * 2 - 1) * reach
    up = (1 - (np.arange(size[1]) + 0.5) / size[1] * 2) * reach * size[1] / size[0]
    right, up = np.meshgrid(right, up)
    sine, cosine = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    forward, up = cosine - up * sine, sine + up * cosine
    longitude = np.arctan2(right, forward) + math.radians(turn)
    latitude = np.arctan2(up, np.hypot(right, forward))
    x = (longitude / (2 * math.pi) + 0.5) * width - 0.5
    y = np.clip((0.5 - latitude / math.pi) * height - 0.5, 0, height - 1)
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    across, down = (x - left)[..., None], (y - top)[..., None]
    bottom = np.minimum(top + 1, height - 1)
    rows = [
        panorama[row, left % width] * (1 - across) + panorama[row, (left + 1) % width] * across
        for row in (top, bottom)
    ]
    return Image.fromarray(np.rint(rows[0] * (1 - down) + rows[1] * down).astype(np.uint8))


def _cameras(rng: random.Random) -> list[dict]:
    start = rng.uniform(0, 360)
    return [
        {
            "turn": round((start + index * 360 / VIEWS + rng.uniform(-TURN, TURN)) % 360, 2),
            "tilt": round(rng.uniform(*TILTS), 2),
            "angle": round(rng.uniform(*ANGLES), 2),
        }
        for index in range(VIEWS)
    ]


def coco_detector() -> Detector:
    """Every kind of vehicle that COCO knows, from a score of ``SEEN``."""
    import torch
    from torchvision.models import detection
    from torchvision.transforms.functional import to_tensor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = detection.fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(device)

    def detect(image: Image.Image) -> list[dict]:
        with torch.inference_mode():
            found = model([to_tensor(image).to(device)])[0]
        return [
            {"label": VEHICLES[label], "score": round(score, 3)}
            for label, score in zip(found["labels"].tolist(), found["scores"].tolist(), strict=True)
            if label in VEHICLES and score >= SEEN
        ]

    return detect


# --- collecting -----------------------------------------------------------------------------


def fetch(url: str) -> bytes:
    """The body of a URL. The connection to Poly Haven drops now and then, so it tries again."""
    for attempt in range(1, TRIES + 1):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == TRIES:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _collect_place(place: dict, work: Path, seed: int, fetch: Fetch, detect: Detector) -> dict:
    """One place's views on disk, and its row: where it came from and what was dropped."""
    source = json.loads(fetch(f"{API}/files/{place['place']}"))["tonemapped"]
    raw = fetch(source["url"])
    if hashlib.md5(raw).hexdigest() != source["md5"]:
        raise ValueError(f"checksum mismatch: {source['url']}")
    with Image.open(BytesIO(raw)) as image:
        panorama = np.asarray(image.convert("RGB"))
    if panorama.shape[1] != 2 * panorama.shape[0]:
        raise ValueError(f"not a 360° photo: {source['url']}")
    row = {
        **place,
        "url": source["url"],
        "md5": source["md5"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "views": [],
        "dropped": [],
    }
    for index, camera in enumerate(_cameras(random.Random(f"{seed}:{place['place']}"))):
        shown = view(panorama, VIEW_SIZE, **camera)
        vehicles = detect(shown)
        if vehicles:
            row["dropped"].append({"camera": camera, "vehicles": vehicles})
            continue
        name = f"{place['place']}-{index}.jpg"
        shown.save(work / "images" / name, quality=95)
        checksum = _sha256(work / "images" / name)
        row["views"].append({"name": name, "camera": camera, "image_sha256": checksum})
    return row


def _write_sheets(views: list[dict], images: Path, directory: Path) -> None:
    """Numbered sheets of thumbnails, large enough to spot a parked car."""
    directory.mkdir()
    (columns, lines), (width, height) = SHEET, THUMBNAIL
    for start in range(0, len(views), columns * lines):
        page = Image.new("RGB", (columns * width, lines * (height + 18)))
        draw = ImageDraw.Draw(page)
        for offset, row in enumerate(views[start : start + columns * lines]):
            x, y = offset % columns * width, offset // columns * (height + 18)
            with Image.open(images / row["name"]) as image:
                page.paste(ImageOps.fit(image, (width - 4, height)), (x + 2, y + 18))
            text = f"{start + offset + 1} {row['name'].removesuffix('.jpg')}"
            draw.text((x + 4, y + 3), text, fill=(255, 220, 0))
        page.save(directory / f"{start // (columns * lines) + 1:03}.jpg", quality=90)


def collect(
    *,
    places: int = 200,
    seed: int = 42,
    output_root: str | Path = BACKGROUNDS_ROOT,
    fetch: Fetch = fetch,
    detector: Callable[[], Detector] = coco_detector,
    report: Callable[[str], None] = lambda line: None,
) -> Path:
    """Publish the views of ``places`` places, with sheets and a blank review.csv.

    The choice of places and every finished place are kept in ``.unfinished``, so a second call
    with the same settings goes on where the first stopped.
    """
    if places < 12:
        raise ValueError("at least 12 places are needed, for both kinds in both splits")
    root = _safe_absolute(output_root)
    work = root / UNFINISHED
    settings = {"places": places, "seed": seed}
    if (work / "config.json").exists():
        config = _read(work / "config.json")
        if config["settings"] != settings:
            raise ValueError(f"unfinished with other settings: {config['settings']} in {work}")
    else:
        assets = json.loads(fetch(f"{API}/assets?t=hdris"))
        config = {"settings": settings, "places": choose_places(assets, places, seed)}
        shutil.rmtree(work, ignore_errors=True)
        for name in ("images", "places"):
            (work / name).mkdir(parents=True)
        staged = work / ".config.json.tmp"
        staged.write_bytes(_json_bytes(config))
        staged.replace(work / "config.json")

    detect, rows = None, []
    for number, place in enumerate(config["places"], start=1):
        done = work / "places" / f"{place['place']}.json"
        if not done.exists():
            detect = detect or detector()
            row = _collect_place(place, work, seed, fetch, detect)
            staged = done.with_suffix(".tmp")
            staged.write_bytes(_json_bytes(row))
            staged.replace(done)
            report(f"{number}/{places} {place['place']}: {len(row['views'])} views")
        rows.append(_read(done))

    context = ("place", "series", "kind", "split")
    views = [{**v, **{key: row[key] for key in context}} for row in rows for v in row["views"]]
    created, batch_id = _new_id()
    (work / "views.json").write_bytes(_json_bytes(views))
    (work / "places.json").write_bytes(_json_bytes(rows))
    blank = dict.fromkeys(REVIEW_FIELDS, "")
    (work / "review.csv").unlink(missing_ok=True)
    _write_csv(work / "review.csv", REVIEW_FIELDS, [{**blank, "name": v["name"]} for v in views])
    shutil.rmtree(work / "sheets", ignore_errors=True)
    _write_sheets(views, work / "images", work / "sheets")
    manifest = {
        "format_version": 1,
        "kind": "mask-backgrounds",
        "backgrounds_id": batch_id,
        "created_at": created.isoformat(),
        "source": "https://polyhaven.com (HDRIs, tone-mapped JPEG)",
        "licence": "CC0-1.0",
        **settings,
        "rules": {
            "series": f"same name but for a number, within {SAME_PLACE_KM} km, or the same "
            f"photographers within {SAME_DAY // 3600} hours",
            "places_per_series": PER_SERIES,
            "vehicles": f"torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1, score >= {SEEN}: "
            + ", ".join(VEHICLES.values()),
        },
        "counts": {
            split: {
                "places": sum(row["split"] == split for row in rows),
                "views": sum(v["split"] == split for v in views),
                "dropped": sum(len(row["dropped"]) for row in rows if row["split"] == split),
            }
            for split in SPLITS
        },
        "file_sha256": {name: _sha256(work / name) for name in ("views.json", "places.json")},
        **_code_provenance(),
    }
    (work / "manifest.json").write_bytes(_json_bytes(manifest))
    shutil.rmtree(work / "places")
    (work / "config.json").unlink()
    destination = root / batch_id
    _publish(work, destination)
    return destination


# --- review ---------------------------------------------------------------------------------


def load_backgrounds(path: str | Path) -> tuple[dict, list[dict]]:
    """The manifest and the accepted views, if a person has checked every view."""
    path = _safe_absolute(path)
    manifest = _read(path / "manifest.json")
    if manifest.get("kind") != "mask-backgrounds":
        raise ValueError(f"not mask backgrounds: {path}")
    views = _read(_checked(path, "views.json", manifest["file_sha256"]["views.json"]))
    with (path / "review.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, restval="")
        if tuple(reader.fieldnames or ()) != REVIEW_FIELDS:
            raise ValueError(f"review.csv must have the columns {', '.join(REVIEW_FIELDS)}")
        review = list(reader)
    if [row["name"] for row in review] != [row["name"] for row in views]:
        raise ValueError("review.csv has missing, unknown or moved names")
    for row in review:
        check_human(row)
        if row["status"] not in STATUSES:
            raise ValueError(f"{row['name']}: unknown status {row['status']!r}")
    accepted = {row["name"] for row in review if row["status"] == "accepted"}
    return manifest, [row for row in views if row["name"] in accepted]
