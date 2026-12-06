"""Offline contracts for vehicle image usability: taxonomy, signals, review, model."""

import csv
import hashlib
import io
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter
from torchvision.models import resnet18

from huginn.vehicles import source
from huginn.vehicles import usability_data as data
from huginn.vehicles import usability_model as model
from huginn.vehicles import usability_synthetic as synthetic


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


def _scene(size=(300, 160)) -> Image.Image:
    """A vehicle-like opaque drawing with sharp edges on white."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 50, 260, 120), fill=(180, 20, 20))
    draw.ellipse((60, 100, 110, 150), fill="black")
    draw.ellipse((190, 100, 240, 150), fill="black")
    for x in range(50, 250, 12):
        draw.line((x, 55, x + 6, 115), fill=(250, 250, 250), width=2)
    return image


def test_taxonomy():
    assert data.REASONS == ("multiple_vehicles", "no_vehicle", "cut_off", "too_small", "artifacts")
    assert data.OUTPUTS == (*data.REASONS, "unusable")
    assert data.REVIEW_REASONS == (*data.REASONS, "other")
    assert data.LABELS == ("usable", "unusable")


def test_edge_touch_left_right_only():
    assert data.edge_touch([0.5, 10, 100, 50], (200, 80)) == ("left",)
    assert data.edge_touch([20, 10, 199, 50], (200, 80)) == ("right",)
    assert data.edge_touch([1, 0, 199, 80], (200, 80)) == ("left", "right")
    assert data.edge_touch([20, 0, 150, 80], (200, 80)) == ()  # top/bottom do not count


def test_edge_contact_measures_body_on_the_touched_edge():
    sliced = Image.new("RGB", (100, 60), "white")
    ImageDraw.Draw(sliced).rectangle((0, 10, 70, 49), fill="red")  # body cut by the left edge
    assert data.edge_contact(sliced, [0, 10, 70, 50]) == pytest.approx(1.0)
    tight = Image.new("RGB", (100, 60), "white")
    ImageDraw.Draw(tight).rectangle((0, 40, 3, 43), fill="red")  # only a bumper tip touches
    ImageDraw.Draw(tight).rectangle((4, 10, 70, 49), fill="red")
    assert data.edge_contact(tight, [0, 10, 70, 50]) == pytest.approx(0.1)
    transparent = Image.new("RGBA", (100, 60), (200, 0, 0, 0))
    assert data.edge_contact(transparent, [0, 10, 70, 50]) == 0.0
    assert data.edge_contact(sliced, [20, 10, 70, 50]) == 0.0  # no side touched


@pytest.mark.parametrize(
    ("width", "height", "small"),
    [(300, 39.9, True), (60, 40, False), (300, 120, False)],  # height decides, not width
)
def test_too_small(width, height, small):
    assert data.too_small([10, 10, 10 + width, 10 + height]) is small


def test_jpeg_quality_estimate():
    image = _scene()
    low, high = data.jpeg_quality(_jpeg(image, 10)), data.jpeg_quality(_jpeg(image, 90))
    assert low == pytest.approx(10, abs=2)
    assert high == pytest.approx(90, abs=2)
    assert data.jpeg_quality(image) is None


def test_blur_score_drops_when_blurred():
    image = _scene()
    sharp = data.blur_score(image)
    blurred = data.blur_score(image.filter(ImageFilter.GaussianBlur(4)))
    assert blurred < data.BLUR_THRESHOLD < sharp
    assert data.blur_score(image, [40, 50, 260, 150]) > data.blur_score(image)  # box crop
    assert data.blur_score(Image.new("RGB", (50, 50), "white")) == 0.0


def test_mining_flags():
    box = [0, 10, 200, 90]
    sharp = dict(contact=0.0, quality=90, blur=1000.0)
    assert data.mining_flags((400, 100), box, **sharp) == []
    assert data.mining_flags((400, 100), box, **{**sharp, "contact": 0.5}) == ["cut_off"]
    assert data.mining_flags((400, 100), [0, 0, 300, 30], **sharp) == ["too_small"]
    assert data.mining_flags((400, 100), [0, 0, 100, 50], **sharp) == []  # narrow is fine
    assert data.mining_flags((100, 30), None, **sharp) == ["too_small"]  # tiny source
    assert data.mining_flags((100, 60), None, **sharp) == []
    assert data.mining_flags((400, 100), box, **{**sharp, "quality": 20}) == ["artifacts"]
    assert data.mining_flags((400, 100), box, **{**sharp, "blur": 10.0}) == ["artifacts"]
    assert data.mining_flags((400, 100), None, contact=0.0, quality=None, blur=1000.0) == []


# --- prepare ---------------------------------------------------------------------------


def _digests(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def sources(tmp_path):
    """Snapshot of 14 generated images (one broken, one duplicate), mining run, orientation set."""
    original = tmp_path / "original"
    original.mkdir()
    for index in range(12):
        image = _scene((200 + 10 * index, 120))
        ImageDraw.Draw(image).text((5, 5), str(index), fill="black")
        image.save(original / f"{index:02}.png")
    (original / "dup.png").write_bytes((original / "03.png").read_bytes())
    (original / "broken.jpg").write_bytes(b"not an image")
    snapshot = source.import_snapshot(original, output_root=tmp_path / "sources")
    inventory = {
        r["path"]: r["sha256"] for r in json.loads((snapshot / "inventory.json").read_text())
    }
    mining = tmp_path / "mining" / "run"
    mining.mkdir(parents=True)
    flags = {"00.png": ["multiple_vehicles"], "01.png": ["cut_off", "artifacts"],
             "broken.jpg": ["undecodable"]}  # fmt: skip
    lines = [
        {"path": path, "sha256": sha, "flags": flags.get(path, []), "blur": 900.0}
        for path, sha in sorted(inventory.items())
        if path != "dup.png"
    ]
    (mining / "detections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    orientation = tmp_path / "orientation"
    orientation.mkdir()
    examples = [
        {"image_id": f"id{i}", "sha256": inventory[f"0{i}.png"]} for i in (1, 2, 3)
    ]  # 01 is also mined
    (orientation / "examples.json").write_text(json.dumps(examples))
    splits = {"train": ["id1", "id2"], "validation": ["id3"], "test": []}
    (orientation / "splits.json").write_text(json.dumps(splits))
    (orientation / "manifest.json").write_text("{}")
    guide = tmp_path / "guide.md"
    guide.write_text("# guide\n")
    return SimpleNamespace(
        snapshot=snapshot, mining=mining, orientation=orientation, guide=guide,
        inventory=inventory, root=tmp_path,
    )  # fmt: skip


def _prepare(sources, **kwargs):
    return data.prepare_batch(
        sources.snapshot,
        mining=sources.mining,
        orientation_dataset=sources.orientation,
        guide=sources.guide,
        **{"random_count": 4, "seed": 42, "output_root": sources.root / "labeling", **kwargs},
    )


def test_prepare_pool_review_and_isolation(sources):
    inputs = {
        root: _digests(root) for root in (sources.snapshot, sources.mining, sources.orientation)
    }
    first, second = _prepare(sources), _prepare(sources)
    assert first != second
    assert (first / "pool.json").read_bytes() == (second / "pool.json").read_bytes()
    pool = json.loads((first / "pool.json").read_text())
    hashes = [r["sha256"] for r in pool]
    assert len(hashes) == len(set(hashes)) == 2 + 2 + 4  # mined, orientation-only, random
    by_path = {r["path"]: r for r in pool}
    assert by_path["01.png"]["origins"] == ["mining", "orientation"]
    assert by_path["01.png"]["orientation_split"] == "train"
    assert by_path["03.png"]["orientation_split"] == "validation"
    assert sum("random" in r["origins"] for r in pool) == 4
    assert [r["sheet_row"] for r in pool] == list(range(1, 9))
    assert [r["path"] for r in pool[:2]] == ["00.png", "01.png"]  # flagged first, by flag order
    assert "broken.jpg" not in by_path
    with (first / "review.csv").open(newline="") as stream:
        review = list(csv.DictReader(stream))
    assert tuple(review[0]) == data.REVIEW_FIELDS
    assert [r["name"] for r in review] == [r["name"] for r in pool]
    assert all(not r[k] for r in review for k in ("label", "reasons", "agent_label", "checked_by"))
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["origin_counts"] == {"mining": 2, "orientation": 3, "random": 4}
    assert manifest["guide_sha256"] == hashlib.sha256(b"# guide\n").hexdigest()
    assert manifest["pool_sha256"] == hashlib.sha256((first / "pool.json").read_bytes()).hexdigest()
    assert len(list((first / "sheets").glob("*.jpg"))) == 2  # one large page, one grid page
    assert {root: _digests(root) for root in inputs} == inputs


def test_prepare_seed_changes_random_draw_and_rejects_bad_input(sources):
    pool = lambda path: {r["sha256"] for r in json.loads((path / "pool.json").read_text())}  # noqa: E731
    assert pool(_prepare(sources, seed=1)) != pool(_prepare(sources, seed=2))
    with pytest.raises(ValueError, match="random images are decodable"):
        _prepare(sources, random_count=50)
    with pytest.raises(ValueError, match="overlap"):
        _prepare(sources, output_root=sources.mining / "out")
    with (sources.mining / "detections.jsonl").open("a") as stream:
        stream.write(json.dumps({"sha256": "f" * 64, "flags": ["no_vehicle"]}) + "\n")
    with pytest.raises(ValueError, match="not in the snapshot"):
        _prepare(sources)


def test_prepare_cli(sources, capsys):
    from huginn.cli import main

    args = ["vehicles", "usability", "prepare", str(sources.snapshot), "--mining",
            str(sources.mining), "--random", "2", "--orientation-dataset",
            str(sources.orientation), "--output-root", str(sources.root / "cli")]  # fmt: skip
    assert main(args) == 0  # copies the repository's labeling guide
    assert "pool: 6 unique images" in capsys.readouterr().out
    assert main([*args[:-1], str(sources.mining / "x")]) == 1


# --- agent review ----------------------------------------------------------------------


def _review(batch):
    with (batch / "review.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_agent_review_fills_agent_columns_only(sources):
    batch = _prepare(sources)
    rows = _review(batch)
    decisions = {row["name"]: {"label": "usable"} for row in rows}
    first, second = rows[0]["name"], rows[1]["name"]
    decisions[first] = {"label": "unusable", "reasons": ["multiple_vehicles"]}
    decisions[second] = {"label": "unusable", "reasons": ["other"], "note": "odd crop"}
    counts = data.apply_agent_review(batch, decisions)
    assert counts["unusable"] == 2 and counts["reasons"]["other"] == 1
    after = _review(batch)
    assert [r["name"] for r in after] == [r["name"] for r in rows]
    assert after[0]["label"] == after[0]["agent_label"] == "unusable"
    assert after[0]["reasons"] == after[0]["agent_reasons"] == "multiple_vehicles"
    assert after[1]["note"] == "odd crop"
    assert all(r["annotator"] == "agent" and not r["checked_by"] for r in after)
    assert len(list((batch / "agent-sheets").glob("*.jpg"))) == 1

    after[0]["checked_by"] = "felix"  # a human started checking: the agent must not overwrite
    (batch / "review.csv").unlink()
    data._write_csv(batch / "review.csv", data.REVIEW_FIELDS, after)
    with pytest.raises(ValueError, match="human-checked"):
        data.apply_agent_review(batch, decisions)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"label": "maybe"}, "unknown label"),
        ({"label": "unusable", "reasons": ["blurry"]}, "unknown reasons"),
        ({"label": "unusable"}, "at least one reason"),
        ({"label": "usable", "reasons": ["cut_off"]}, "cannot have reasons"),
        ({"label": "unusable", "reasons": ["other"]}, "needs a note"),
        ({"label": "usable", "checked_by": "agent"}, "may only set"),
    ],
)
def test_agent_review_rejects_bad_decisions(sources, change, message):
    batch = _prepare(sources)
    decisions = {row["name"]: {"label": "usable"} for row in _review(batch)}
    decisions[next(iter(decisions))] = change
    with pytest.raises(ValueError, match=message):
        data.apply_agent_review(batch, decisions)
    assert not any(r["label"] for r in _review(batch))


def test_agent_review_rejects_unknown_and_missing_names(sources):
    batch = _prepare(sources)
    decisions = {row["name"]: {"label": "usable"} for row in _review(batch)}
    with pytest.raises(ValueError, match="unknown names"):
        data.apply_agent_review(batch, {**decisions, "nope.png": {"label": "usable"}})
    decisions.popitem()
    with pytest.raises(ValueError, match="no agent decision"):
        data.apply_agent_review(batch, decisions)


# --- freeze ----------------------------------------------------------------------------

CHECKED = {"checked_by": "felix", "checked_at": "2026-12-06T10:00:00+00:00"}


def _write_review(batch, rows):
    (batch / "review.csv").unlink()
    data._write_csv(batch / "review.csv", data.REVIEW_FIELDS, rows)


def _checked_batch(sources):
    """A prepared batch whose agent review the human checked: row 1 unusable, rest usable."""
    batch = _prepare(sources)
    decisions = {row["name"]: {"label": "usable"} for row in _review(batch)}
    decisions[_review(batch)[0]["name"]] = {"label": "unusable", "reasons": ["too_small"]}
    data.apply_agent_review(batch, decisions)
    rows = [{**row, **CHECKED} for row in _review(batch)]
    rows[1] |= {"label": "unusable", "reasons": "other cut_off", "note": "sticker"}
    _write_review(batch, rows)
    return batch


def _freeze(batch, sources, **kwargs):
    kwargs = {"approve_review": True, "output_root": sources.root / "datasets", **kwargs}
    return data.freeze_dataset(batch, **kwargs)


def test_freeze_publishes_dataset(sources):
    batch = _checked_batch(sources)
    before = {root: _digests(root) for root in (batch, sources.snapshot)}
    first, second = _freeze(batch, sources), _freeze(batch, sources)
    assert first != second  # never overwrites
    for name in ("examples.json", "splits.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()  # deterministic
    assert {root: _digests(root) for root in before} == before  # inputs unchanged

    examples = json.loads((first / "examples.json").read_text())
    splits = json.loads((first / "splits.json").read_text())
    pool = {r["name"]: r for r in json.loads((batch / "pool.json").read_text())}
    assert [e["name"] for e in examples] == list(pool)
    assert sorted(sum(splits.values(), [])) == sorted(pool)
    split_of = {name: split for split, names in splits.items() for name in names}
    for example in examples:
        raw = (first / "images" / example["name"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == example["sha256"]
        assert example["split"] == split_of[example["name"]]
        if example["orientation_split"]:
            assert example["split"] == example["orientation_split"]  # kept
    assert examples[1]["reasons"] == ["other", "cut_off"] and examples[1]["note"] == "sticker"
    assert examples[1]["agent_label"] == "usable" and examples[0]["agent_reasons"] == ["too_small"]
    assert (first / "review.csv").read_bytes() == (batch / "review.csv").read_bytes()

    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["kind"] == "usability-dataset"
    assert manifest["counts"]["all"] == {
        "rows": 8, "usable": 6, "unusable": 2,
        "reasons": {**dict.fromkeys(data.REVIEW_REASONS, 0), "too_small": 1, "cut_off": 1,
                    "other": 1},
    }  # fmt: skip
    assert sum(manifest["counts"][s]["rows"] for s in data.SPLITS) == 8
    assert manifest["agreement"]["label"] == {"agree": 7, "rows": 8}
    assert manifest["agreement"]["confusion"] == {
        "usable->usable": 6, "usable->unusable": 1, "unusable->usable": 0,
        "unusable->unusable": 1,
    }  # fmt: skip
    assert manifest["agreement"]["reasons_exact"] == {"agree": 1, "rows": 1}
    assert any("usable" in w for w in manifest["warnings"])  # far below the spec minimums
    assert (
        manifest["review_sha256"] == hashlib.sha256((batch / "review.csv").read_bytes()).hexdigest()
    )


def _bad(edit):
    return lambda rows: rows[2].update(edit)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_bad({"checked_by": ""}), "not checked"),
        (_bad({"checked_at": ""}), "not checked"),
        (_bad({"checked_at": "2026-12-06T10:00:00+01:00"}), "UTC"),
        (_bad({"checked_at": "yesterday"}), "checked_at"),
        (_bad({"label": "maybe"}), "unknown label"),
        (_bad({"label": "unusable", "reasons": "blurry"}), "unknown reasons"),
        (_bad({"label": "usable", "reasons": "cut_off"}), "cannot have reasons"),
        (_bad({"label": "unusable", "reasons": "other"}), "needs a note"),
        (_bad({"sha256": "0" * 64}), "hash"),
        (lambda rows: rows.pop(), "names"),
        (lambda rows: rows.append(dict(rows[0])), "names"),
    ],
)
def test_freeze_rejects_bad_review(sources, edit, message):
    batch = _checked_batch(sources)
    rows = _review(batch)
    edit(rows)
    _write_review(batch, rows)
    with pytest.raises(ValueError, match=message):
        _freeze(batch, sources)
    assert not (sources.root / "datasets").exists() or not any(
        p for p in (sources.root / "datasets").iterdir() if not p.name.startswith(".")
    )


def test_freeze_requires_approval(sources):
    with pytest.raises(ValueError, match="approve-review"):
        _freeze(_checked_batch(sources), sources, approve_review=False)


def _row(name, label="usable", pixel=None, orientation=None):
    return {"name": name, "sha256": name * 4, "pixel_sha256": pixel or f"p{name}",
            "label": label, "orientation_split": orientation}  # fmt: skip


def test_assign_splits_groups_pins_and_stratifies():
    rows = [_row(f"u{i:03}") for i in range(300)]
    rows += [_row(f"x{i:02}", "unusable") for i in range(60)]
    rows += [_row("o1", orientation="test"), _row("o2", orientation="train")]
    rows += [_row("d1", pixel="po1"), _row("d2", "unusable", pixel="po1")]  # dup of o1
    rows += [_row("e1", pixel="same"), _row("e2", pixel="same")]
    splits, groups = data.assign_splits(rows)
    assert splits == data.assign_splits(list(reversed(rows)))[0]  # input order irrelevant
    split_of = {n: s for s, names in splits.items() for n in names}
    assert split_of["o1"] == split_of["d1"] == split_of["d2"] == "test"  # pinned group
    assert split_of["o2"] == "train"
    assert split_of["e1"] == split_of["e2"] and groups["e1"] == groups["e2"]
    assert groups["o1"] == groups["d2"] != groups["u000"]
    for split, fraction in data.SPLIT_FRACTIONS.items():
        unusable = sum(split_of[r["name"]] == split for r in rows if r["label"] == "unusable")
        assert unusable == pytest.approx(61 * fraction, abs=2)
        assert len(splits[split]) == pytest.approx(len(rows) * fraction, abs=3)


def test_assign_splits_rejects_group_across_orientation_splits():
    rows = [
        _row("a", pixel="same", orientation="train"),
        _row("b", pixel="same", orientation="test"),
    ]
    with pytest.raises(ValueError, match="orientation splits"):
        data.assign_splits(rows)


def test_freeze_cli(sources, capsys):
    from huginn.cli import main

    batch = _checked_batch(sources)
    args = ["vehicles", "usability", "freeze", str(batch), "--output-root",
            str(sources.root / "cli")]  # fmt: skip
    assert main(args) == 1  # no --approve-review
    assert "approve-review" in capsys.readouterr().err
    assert main([*args, "--approve-review"]) == 0
    out = capsys.readouterr().out
    assert "usability dataset:" in out and "warning:" in out and "agreement" in out


# --- synthetic -------------------------------------------------------------------------

# Saturated colours that no canvas, ink, grey or text antialiasing blend can produce.
CAR_COLOURS = [(13, 200, 77), (200, 30, 160), (30, 200, 220), (150, 40, 240), (20, 160, 160)]


def _cutout(colour, size=(300, 150)) -> Image.Image:
    """A car-like solid-colour body with wheels on a transparent canvas."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    w, h = size
    draw.rounded_rectangle((10, h * 0.3, w - 10, h * 0.8), radius=12, fill=(*colour, 255))
    draw.polygon([(w * 0.3, h * 0.3), (w * 0.4, 10), (w * 0.7, 10), (w * 0.8, h * 0.3)],
                 fill=(*colour, 255))  # fmt: skip
    for x in (w * 0.25, w * 0.75):
        draw.ellipse((x - 22, h - 46, x + 22, h - 2), fill=(*colour, 255))
    return image


def _sources(n=5, alpha=True):
    out = []
    for i in range(n):
        image = _cutout(CAR_COLOURS[i % len(CAR_COLOURS)])
        if not alpha:
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        out.append(synthetic.Source(f"s{i}.png", f"{i:064x}", image))
    return out


def _near(image, colour, tolerance=12):
    import numpy as np

    pixels = np.asarray(image.convert("RGB")).astype(int)
    return (np.abs(pixels - np.array(colour)).max(axis=2) <= tolerance).sum()


def test_variants_share_nothing_between_train_and_heldout():
    train, held = synthetic.VARIANTS["train"], synthetic.VARIANTS["heldout"]
    assert set(train) == set(held)
    for key in train:
        assert not set(train[key]) & set(held[key]), key
    for name in (*train["fonts"], *held["fonts"]):
        assert synthetic.font(name, 20).getbbox("A")  # every font loads
    assert synthetic.split_variant("train") == "train"
    assert synthetic.split_variant("validation") == synthetic.split_variant("test") == "heldout"


@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_multiple_vehicles_shows_each_car(variant):
    import random

    sources = _sources()
    layouts = set()
    for seed in range(30):
        image, reasons, params = synthetic.multiple_vehicles(
            random.Random(seed), sources, synthetic.VARIANTS[variant]
        )
        assert reasons == ["multiple_vehicles"]
        assert tuple(image.size) in synthetic.VARIANTS[variant]["sizes"]
        assert 2 <= len(params["cars"]) <= 3
        layouts.add(params["layout"])
        colours = {s.sha256: CAR_COLOURS[i] for i, s in enumerate(sources)}
        for car in params["cars"]:
            x0, y0, x1, y1 = car["box"]
            assert 0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height  # fully in frame
            visible = _near(image.crop(car["box"]), colours[car["source"]])
            assert visible >= 0.3 * car["pixels"], (seed, car)  # a separate, visible vehicle
        assert len({c["source"] for c in params["cars"]}) == len(params["cars"])
    assert layouts == {"side_by_side", "overlapping", "staggered"}


def _boxed(colour=(13, 200, 77)) -> Image.Image:
    """A car pasted on an opaque white rectangle inside a transparent canvas."""
    image = Image.new("RGBA", (340, 190), (0, 0, 0, 0))
    image.paste((255, 255, 255, 255), (20, 20, 320, 170))
    image.alpha_composite(_cutout(colour), (20, 20))
    return image


def test_clean_alpha_rejects_boxed_cutouts():
    assert synthetic.Source("a", "0" * 64, _cutout((13, 200, 77))).clean_alpha
    assert not synthetic.Source("b", "1" * 64, _boxed()).clean_alpha
    feathered = _boxed()
    for corner in ((20, 20), (319, 20)):  # soft top corners (alpha 100) on a full rectangle
        feathered.putpixel(corner, (255, 255, 255, 100))
    assert not synthetic.Source("f", "3" * 64, feathered).clean_alpha
    opaque = Image.alpha_composite(Image.new("RGBA", (300, 150), "white"), _cutout((1, 2, 3)))
    assert not synthetic.Source("c", "2" * 64, opaque).clean_alpha


def test_recipes_never_use_boxed_cutouts():
    import random

    boxed = synthetic.Source("boxed.png", "f" * 64, _boxed())
    sources = [*_sources(), boxed]
    for seed in range(30):
        for recipe in (synthetic.multiple_vehicles, synthetic.no_vehicle):
            _, _, params = recipe(random.Random(seed), sources, synthetic.VARIANTS["train"])
            assert boxed.sha256 not in params["sources"]


def test_multiple_vehicles_needs_alpha_sources():
    import random

    with pytest.raises(ValueError, match="alpha"):
        synthetic.multiple_vehicles(
            random.Random(0), _sources(alpha=False), synthetic.VARIANTS["train"]
        )


@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_no_vehicle_contains_no_source_pixels(variant):
    import random

    sources = _sources()
    kinds = set()
    for seed in range(40):
        image, reasons, params = synthetic.no_vehicle(
            random.Random(seed), sources, synthetic.VARIANTS[variant]
        )
        assert reasons == ["no_vehicle"]
        kinds.add(params["kind"])
        for colour in CAR_COLOURS:
            assert _near(image, colour, tolerance=20) == 0, (seed, params)
        if params["kind"] == "text_card":
            assert params["text"] in synthetic.VARIANTS[variant]["texts"]
            assert params["sources"] == []
        if params["kind"] == "silhouette":
            assert len(params["sources"]) == 1
    assert kinds == {"silhouette", "text_card", "blank", "gradient"}


def _extent(image, colour, tolerance=40):
    """Bounding box (x0, y0, x1, y1) of pixels near ``colour``, or None."""
    import numpy as np

    pixels = np.asarray(image.convert("RGB")).astype(int)
    mask = np.abs(pixels - np.array(colour)).max(axis=2) <= tolerance
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _photo(size=(300, 150)) -> Image.Image:
    """A car on a noisy photo-like background: no reliable bounds."""
    import numpy as np

    noise = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(noise).convert("RGBA")
    image.alpha_composite(_cutout(CAR_COLOURS[0], size))
    return image


def test_vehicle_bounds():
    cutout = _cutout(CAR_COLOURS[0])
    expected = cutout.getchannel("A").point(lambda v: 255 if v > 128 else 0).getbbox()
    alpha = synthetic.Source("a", "0" * 64, cutout)
    white = synthetic.Source("w", "1" * 64, _sources(1, alpha=False)[0].image)
    assert synthetic.vehicle_bounds(alpha) == expected
    assert synthetic.vehicle_bounds(white) == pytest.approx(expected, abs=1)
    assert synthetic.vehicle_bounds(synthetic.Source("p", "2" * 64, _photo())) is None


def _mixed_sources():
    return [*_sources(3), *_sources(5, alpha=False)[3:]]  # alpha and white-background cars


@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_cut_off_crosses_the_frame_edge(variant):
    import random

    sources, sides = _mixed_sources(), set()
    colours = {s.sha256: CAR_COLOURS[i] for i, s in enumerate(sources)}
    for seed in range(40):
        image, reasons, params = synthetic.cut_off(
            random.Random(seed), sources, synthetic.VARIANTS[variant]
        )
        assert reasons == ["cut_off"]
        side, fraction = params["kind"], params["fraction"]
        sides.add(side)
        assert fraction in synthetic.VARIANTS[variant]["cut_fractions"]
        x0, y0, x1, y1 = params["vehicle_box"]
        outside = {"left": -x0 / (x1 - x0), "right": (x1 - image.width) / (x1 - x0),
                   "top": -y0 / (y1 - y0)}[side]  # fmt: skip
        assert outside == pytest.approx(fraction, abs=0.03)
        seen = _extent(image, colours[params["sources"][0]])  # the body reaches the cut edge
        edge = {"left": seen[0] == 0, "right": seen[2] == image.width, "top": seen[1] == 0}
        assert edge[side], (seed, side, seen)
    assert sides == {"left", "right", "top"}


@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_too_small_vehicle_is_under_40_px(variant):
    import random

    sources, kinds = _mixed_sources(), set()
    colours = {s.sha256: CAR_COLOURS[i] for i, s in enumerate(sources)}
    for seed in range(40):
        image, reasons, params = synthetic.too_small(
            random.Random(seed), sources, synthetic.VARIANTS[variant]
        )
        assert reasons == ["too_small"]
        kinds.add(params["kind"])
        height = params["vehicle_height"]
        assert height in synthetic.VARIANTS[variant]["small_heights"]
        assert height < data.MIN_VEHICLE_HEIGHT
        x0, y0, x1, y1 = _extent(image, colours[params["sources"][0]])
        assert 0.6 * height <= y1 - y0 < data.MIN_VEHICLE_HEIGHT, (seed, params)
    assert kinds == {"resized", "on_canvas"}


@pytest.mark.parametrize("variant", ["train", "heldout"])
def test_artifacts_recipes(variant):
    import random

    sources, kinds = _mixed_sources(), set()
    settings = synthetic.VARIANTS[variant]
    for seed in range(60):
        image, reasons, params = synthetic.artifacts(random.Random(seed), sources, settings)
        assert reasons == ["artifacts"]
        kinds.add(params["kind"])
        raw, extension = synthetic.encode(image, params)
        if params["kind"] == "jpeg":
            assert extension == "jpg" and params["quality"] in settings["jpeg_qualities"]
            estimated = data.jpeg_quality(data.open_raw(raw))
            assert estimated == pytest.approx(params["quality"], abs=1)
        else:
            assert extension == "png"
        if params["kind"] == "banner":
            assert params["colour"] in settings["banners"]
            assert params["coverage"] in settings["banner_coverages"]
            box = params["banner_box"]
            colour = Image.new("RGB", (1, 1), params["colour"]).getpixel((0, 0))
            area = (box[2] - box[0]) * (box[3] - box[1])
            assert _near(image.crop(box), colour, tolerance=3) >= 0.95 * area
            body = params["vehicle_box"]
            share = (box[3] - box[1]) / (body[3] - body[1])
            assert share == pytest.approx(params["coverage"], abs=0.03)
        if params["kind"] == "text":
            assert params["text"] in settings["overlay_texts"]
            assert params["font"] in settings["fonts"]
        if params["kind"] == "updown":  # relative, so small sources degrade as much as large
            assert params["down_factor"] in settings["down_factors"]
            assert params["down_width"] == max(8, round(image.width / params["down_factor"]))
        if params["kind"] == "blur":
            assert params["radius"] in settings["blur_radii"]
    assert kinds == {"jpeg", "updown", "blur", "text", "banner"}


def test_bounds_recipes_skip_photo_backgrounds():
    import random

    photo = synthetic.Source("photo.png", "e" * 64, _photo())
    sources = [*_mixed_sources(), photo]
    for seed in range(20):
        for recipe in (synthetic.cut_off, synthetic.too_small, synthetic.artifacts):
            _, _, params = recipe(random.Random(seed), sources, synthetic.VARIANTS["train"])
            assert photo.sha256 not in params["sources"]


@pytest.fixture
def frozen(tmp_path):
    """A minimal frozen usability dataset: per split 4 alpha + 1 opaque usable, 1 unusable."""
    root = tmp_path / "dataset"
    (root / "images").mkdir(parents=True)
    examples, index = [], 0
    for split in data.SPLITS:
        for kind in ("alpha",) * 4 + ("opaque", "unusable"):
            image = _cutout(CAR_COLOURS[index % len(CAR_COLOURS)], (300 + index, 150))  # unique
            if kind == "opaque":
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
            raw = _png_bytes(image)
            name = f"{split}-{index}.png"
            (root / "images" / name).write_bytes(raw)
            examples.append({
                "name": name, "sha256": hashlib.sha256(raw).hexdigest(), "split": split,
                "label": "unusable" if kind == "unusable" else "usable",
                "reasons": ["too_small"] if kind == "unusable" else [],
                # Detector-rule baseline: one false rejection and one hit per split;
                # review-only flags ("…_uncertain") never reject.
                "mining_flags": {"unusable": ["too_small"], "opaque": ["cut_off"]}.get(
                    kind, ["multiple_vehicles_uncertain"]
                ),
            })  # fmt: skip
            index += 1
    data._json(root / "examples.json", examples)
    data._json(
        root / "manifest.json",
        {"kind": "usability-dataset", "dataset_id": "ds",
         "examples_sha256": data._sha256(root / "examples.json")},
    )  # fmt: skip
    return root


def _synthesize(frozen, **kwargs):
    kwargs = {"per_reason": 6, "eval_per_reason": 4, "seed": 7, "minimum_eval": 0,
              "output_root": frozen.parent / "synthetic", **kwargs}  # fmt: skip
    return synthetic.synthesize(frozen, **kwargs)


def test_synthesize_publishes_split_safe_items(frozen):
    before = _digests(frozen)
    first, second = _synthesize(frozen), _synthesize(frozen)
    assert first != second
    assert (first / "items.json").read_bytes() == (second / "items.json").read_bytes()
    assert _digests(frozen) == before

    examples = json.loads((frozen / "examples.json").read_text())
    split_of = {e["sha256"]: e["split"] for e in examples if e["label"] == "usable"}
    items = json.loads((first / "items.json").read_text())
    counts = {}
    for item in items:
        counts[(item["split"], item["reason"])] = counts.get((item["split"], item["reason"]), 0) + 1
        assert item["variant"] == synthetic.split_variant(item["split"])
        assert item["reasons"] == [item["reason"]] and item["recipe"] == item["reason"]
        assert all(split_of[s] == item["split"] for s in item["sources"])  # own split only
        raw = (first / item["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        if item["params"].get("kind") == "jpeg":
            assert item["file"].endswith(".jpg")
            quality = data.jpeg_quality(data.open_raw(raw))
            assert quality == pytest.approx(item["params"]["quality"], abs=1)
        assert "params" in item
    expected = {"train": 6, "validation": 4, "test": 4}
    assert counts == {(s, r): expected[s] for s in data.SPLITS for r in synthetic.RECIPES}
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["kind"] == "usability-synthetic"
    assert manifest["dataset_id"] == "ds" and manifest["seed"] == 7
    assert manifest["variants"] == json.loads(json.dumps(synthetic.VARIANTS))
    assert (
        manifest["items_sha256"] == hashlib.sha256((first / "items.json").read_bytes()).hexdigest()
    )
    for split in data.SPLITS:
        for reason in synthetic.RECIPES:
            assert list((first / "sheets" / split / reason).glob("*.jpg"))


def test_synthesize_seed_and_checks(frozen):
    items = lambda path: (path / "items.json").read_bytes()  # noqa: E731
    assert items(_synthesize(frozen, seed=1)) != items(_synthesize(frozen, seed=2))
    with pytest.raises(ValueError, match="at least 50"):
        _synthesize(frozen, eval_per_reason=4, minimum_eval=50)
    with pytest.raises(ValueError, match="overlap"):
        _synthesize(frozen, output_root=frozen / "out")
    (frozen / "examples.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        _synthesize(frozen)


def test_synthesize_cli(frozen, capsys):
    from huginn.cli import main

    args = ["vehicles", "usability", "synthesize", str(frozen), "--per-reason", "3",
            "--eval-per-reason", "2", "--minimum-eval", "0", "--output-root",
            str(frozen.parent / "cli")]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "synthetic set:" in out and "train" in out
    assert main([*args[:3], str(frozen / "missing"), *args[4:]]) == 1


# --- model -----------------------------------------------------------------------------


def _png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def encoder():
    torch.manual_seed(0)
    return resnet18(weights=None, num_classes=2).eval()


def test_one_pass_keeps_orientation_logits_bit_identical(encoder):
    x = torch.randn(3, 3, 224, 224)
    with torch.inference_mode():
        expected = encoder(x)
        layer4, logits = model.encode(encoder, x)
        orientation, usability = model.UsabilityModel(encoder, model.UsabilityHead())(
            x, torch.tensor([[300, 200]] * 3)
        )
    assert torch.equal(logits, expected) and torch.equal(orientation, expected)
    assert layer4.shape == (3, *model.LAYER4)
    assert usability.shape == (3, len(data.OUTPUTS))


def test_head_training_leaves_encoder_unchanged(encoder):
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    with torch.inference_mode():
        layer4, _ = model.encode(model.freeze(encoder), torch.randn(4, 3, 224, 224))
    labels = torch.tensor([model.targets("usable", []), model.targets("unusable", ["cut_off"])] * 2)
    model.fit_head(layer4.clone(), torch.tensor([[300, 200]] * 4), labels, epochs=1)
    after = encoder.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert not any(p.requires_grad for p in encoder.parameters())


def test_head_learns_a_separable_toy_set():
    generator = torch.Generator().manual_seed(1)
    features = torch.rand(200, 8, 7, 7, generator=generator)
    unusable = torch.arange(200) % 2 == 1
    features[unusable, 0] += 1.0  # channel 0 marks unusable images
    labels = torch.stack(
        [
            torch.tensor(model.targets("unusable" if u else "usable", ["artifacts"] if u else []))
            for u in unusable
        ]  # fmt: skip
    )
    sizes = torch.full((200, 2), 300)
    head, history = model.fit_head(
        features, sizes, labels, epochs=40, validation=(features, sizes, labels)
    )
    predicted = model.scores(head, features, sizes)[:, -1] >= 0.5
    assert (predicted == unusable).float().mean() > 0.95
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_feature_cache_matches_fresh_pass_and_is_keyed(encoder, tmp_path, monkeypatch):
    raws = [_png_bytes(_scene((200 + 40 * i, 120))) for i in range(3)]
    items = [(hashlib.sha256(raw).hexdigest(), raw) for raw in raws]
    cache = model.FeatureCache(tmp_path / "cache", encoder, "ab" * 32)
    features, sizes = cache.features(items)
    with torch.inference_mode():
        fresh, _ = model.encode(encoder, torch.stack([model.image_input(r)[0] for r in raws]))
    assert torch.equal(features, fresh.half())
    assert sizes.tolist() == [[200, 120], [240, 120], [280, 120]]
    assert cache.path(items[0][0]) == (
        tmp_path / "cache" / f"{'ab' * 8}-p{model.PREPROCESSING_VERSION}" / f"{items[0][0]}.npz"
    )
    monkeypatch.setattr(model, "encode", lambda *_: pytest.fail("cache miss"))
    again, _ = cache.features([(sha, None) for sha, _ in items])
    assert torch.equal(again, features)


def test_source_size_follows_exif_orientation():
    image = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90°: displayed portrait
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert model.source_size(buffer.getvalue()) == (20, 40)
    assert model.source_size(_png_bytes(image)) == (40, 20)


def test_targets():
    assert model.targets("usable", []) == [0, 0, 0, 0, 0, 0]
    assert model.targets("unusable", ["cut_off", "artifacts"]) == [0, 0, 1, 0, 1, 1]
    assert model.targets("unusable", ["other"]) == [0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize(
    "values,usable,bound,expected_rejected",
    [([], [], 0.005, 0), ([0.9], [False], 0.005, 0),
     ([0.8] * 200, [True] * 200, 0.005, 0),
     ([i / 200 for i in range(200)], [True] * 200, 0.005, 1),
     ([i / 199 for i in range(199)], [True] * 199, 0.005, 0),
     ([0.2, 0.8, 1.0], [True, True, False], 0, 0),
     ([1.0], [True], 0, 0), ([0.2, 0.8], [True, True], 1, 2)],
)  # fmt: skip
def test_choose_threshold_edges(values, usable, bound, expected_rejected):
    threshold = model.choose_threshold(values, usable, bound)
    assert sum(s >= threshold for s, ok in zip(values, usable, strict=True) if ok) == (
        expected_rejected
    )
    if not any(usable):
        assert threshold == 0.5


@pytest.mark.parametrize("bound", [-0.1, 1.1, float("nan")])
def test_choose_threshold_rejects_invalid_bound(bound):
    with pytest.raises(ValueError, match="rejection"):
        model.choose_threshold([0.2], [True], bound)


def test_fit_head_restores_best_validation_epoch(monkeypatch):
    features, sizes = torch.ones(8, 2, 2, 2), torch.full((8, 2), 256)
    labels = torch.ones(8, len(data.OUTPUTS))
    states = []

    def validation_loss(head, *_):
        states.append({k: v.clone() for k, v in head.state_dict().items()})
        return [0.2, 0.1, 0.3][len(states) - 1]

    monkeypatch.setattr(model, "loss_of", validation_loss)
    head, history = model.fit_head(
        features, sizes, labels, epochs=3, validation=(features, sizes, labels)
    )
    assert [h["validation_loss"] for h in history] == [0.2, 0.1, 0.3]
    assert all(torch.equal(v, states[1][k]) for k, v in head.state_dict().items())
    assert not torch.equal(states[1]["out.weight"], states[2]["out.weight"])


@pytest.fixture
def training_inputs(frozen, encoder, monkeypatch):
    from huginn.vehicles import training

    syn = _synthesize(frozen, per_reason=1, eval_per_reason=1)
    orientation = frozen.parent / "orientation"
    orientation.mkdir()
    torch.save(encoder.state_dict(), orientation / "model.pt")
    manifest = {
        "run_id": "orientation-id",
        "file_sha256": {"model.pt": data._sha256(orientation / "model.pt")},
    }
    data._json(orientation / "manifest.json", manifest)  # fmt: skip
    monkeypatch.setattr(training, "load_run", lambda _: (encoder, manifest))
    return dict(dataset=frozen, synthetic=syn, orientation_run=orientation,
                cache_root=frozen.parent / "features", output_root=frozen.parent / "runs",
                epochs=3, batch_size=8)  # fmt: skip


def test_train_head_publishes_reproducible_validation_selected_run(training_inputs, monkeypatch):
    inputs = training_inputs
    before = {name: _digests(inputs[name]) for name in ("dataset", "synthetic", "orientation_run")}
    read_bytes = model._read_bytes

    def no_test_reads(root, name, *args):
        assert not name.startswith(("images/test-", "images/test/")), "test image read"
        return read_bytes(root, name, *args)

    monkeypatch.setattr(model, "_read_bytes", no_test_reads)
    first = model.train_head(**inputs)
    manifest = json.loads((first / "manifest.json").read_text())
    config = json.loads((first / "config.json").read_text())
    history = json.loads((first / "history.json").read_text())
    assert manifest["kind"] == "usability-run"
    assert manifest["selected_epoch"] == min(history, key=lambda h: h["validation_loss"])["epoch"]
    assert config["outputs"] == list(data.OUTPUTS)
    assert config["preprocessing"] == model.CONFIG["preprocessing"]
    assert config["orientation_run_id"] == "orientation-id"
    assert (
        config["orientation_model_sha256"]
        == before["orientation_run"][inputs["orientation_run"] / "model.pt"]
    )
    assert manifest["settings"]["device"] == "cpu"
    assert manifest["counts"]["train"] == {"real": 6, "synthetic": 5}
    assert manifest["counts"]["validation"] == {"real": 6, "synthetic": 5}
    metrics = manifest["validation"]
    assert metrics["false_rejection"]["total"] == 5
    assert metrics["false_rejection"]["rate"] <= 0.005
    assert metrics["recall_real"]["total"] == 1
    assert metrics["recall_with_synthetic"]["total"] == 6
    assert config["threshold"] == metrics["threshold"]
    assert config["max_false_rejection"] == 0.005
    assert set(p.name for p in first.iterdir()) == {
        "head.pt",
        "config.json",
        "history.json",
        "manifest.json",
    }
    for name, sha in manifest["file_sha256"].items():
        assert data._sha256(first / name) == sha
    head = model.UsabilityHead()
    head.load_state_dict(torch.load(first / "head.pt", weights_only=True))
    # No encoder pass is needed on a second run: all train/validation features are cached.
    monkeypatch.setattr(model, "encode", lambda *_: pytest.fail("cache miss"))
    second = model.train_head(**inputs)
    assert second != first
    for name in ("config.json", "history.json", "head.pt"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert all(_digests(inputs[name]) == digests for name, digests in before.items())


@pytest.mark.parametrize("damage", ["examples", "items", "image", "dataset", "variant", "source"])
def test_train_head_rejects_damaged_or_incompatible_inputs(training_inputs, damage):
    inputs = training_inputs
    syn, ds = inputs["synthetic"], inputs["dataset"]
    if damage in ("examples", "items"):
        root, name = (ds, "examples.json") if damage == "examples" else (syn, "items.json")
        (root / name).write_text("[]")
    elif damage == "image":
        next((ds / "images").glob("train-*.png")).write_bytes(b"corrupt")
    elif damage == "dataset":
        path = syn / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["dataset_id"] = "different-dataset"
        data._json(path, manifest)
    else:
        items = json.loads((syn / "items.json").read_text())
        items[0]["variant" if damage == "variant" else "sources"] = (
            "held_out" if damage == "variant" else ["not-a-training-source"]
        )
        data._json(syn / "items.json", items)
        manifest = json.loads((syn / "manifest.json").read_text())
        manifest["items_sha256"] = data._sha256(syn / "items.json")
        data._json(syn / "manifest.json", manifest)
    with pytest.raises(ValueError):
        model.train_head(**inputs)
    assert not list(inputs["output_root"].glob("*/manifest.json"))


@pytest.mark.parametrize("key", ["output_root", "cache_root"])
def test_train_head_refuses_writes_inside_inputs(training_inputs, key):
    with pytest.raises(ValueError, match="overlap|artifact"):
        model.train_head(**{**training_inputs, key: training_inputs["orientation_run"] / "out"})


def test_train_head_cli(training_inputs, capsys):
    from huginn.cli import main

    inputs = training_inputs
    args = ["vehicles", "usability", "train", str(inputs["dataset"]), "--synthetic",
            str(inputs["synthetic"]), "--orientation-run", str(inputs["orientation_run"]),
            "--cache-root", str(inputs["cache_root"]), "--output-root", str(inputs["output_root"]),
            "--epochs", "2", "--batch-size", "8"]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "usability run:" in out and "threshold" in out and "false_rejection" in out
    assert main([*args, "--epochs", "0"]) == 1
    assert "epochs" in capsys.readouterr().err


# --- evaluate --------------------------------------------------------------------------


def _scored(kind, label, reasons, score):
    return {"kind": kind, "label": label, "reasons": reasons, "score": score}


HAND_BUILT = [
    _scored("real", "usable", [], 0.1),
    _scored("real", "usable", [], 0.2),
    _scored("real", "usable", [], 0.3),
    _scored("real", "usable", [], 0.95),  # false rejection
    _scored("real", "unusable", ["cut_off"], 0.99),
    _scored("real", "unusable", ["multiple_vehicles"], 0.4),  # miss
    _scored("real", "unusable", ["other"], 0.97),
    _scored("synthetic", "unusable", ["too_small"], 0.96),
    _scored("synthetic", "unusable", ["artifacts"], 0.5),  # miss
]


def test_usability_metrics_on_hand_built_scores():
    metrics = model.usability_metrics(HAND_BUILT, [r["score"] >= 0.9 for r in HAND_BUILT])
    count = lambda m: (m["rejected"], m["total"])  # noqa: E731
    assert count(metrics["false_rejection"]) == (1, 4)
    assert metrics["false_rejection"]["rate"] == 0.25
    assert metrics["false_rejection"]["wilson95"] == pytest.approx([0.0456, 0.6994], abs=1e-4)
    assert count(metrics["recall"]) == (3, 5)
    assert count(metrics["recall_real"]) == (2, 3)
    assert count(metrics["recall_synthetic"]) == (1, 2)
    per_reason = metrics["recall_per_reason"]
    assert set(per_reason) == set(data.REASONS)
    assert count(per_reason["cut_off"]["real"]) == (1, 1)
    assert count(per_reason["cut_off"]["synthetic"]) == (0, 0)
    assert per_reason["cut_off"]["synthetic"]["rate"] is None
    assert per_reason["cut_off"]["synthetic"]["wilson95"] is None
    assert count(per_reason["multiple_vehicles"]["all"]) == (0, 1)
    assert count(per_reason["too_small"]["synthetic"]) == (1, 1)
    assert count(per_reason["artifacts"]["all"]) == (0, 1)
    assert metrics["confusion"]["real"] == {
        "usable->usable": 3, "usable->unusable": 1,
        "unusable->usable": 1, "unusable->unusable": 2,
    }  # fmt: skip
    assert metrics["confusion"]["synthetic"] == {
        "usable->usable": 0, "usable->unusable": 0,
        "unusable->usable": 1, "unusable->unusable": 1,
    }  # fmt: skip


def test_wilson_interval_known_values():
    assert model.wilson(5, 10) == pytest.approx([0.2366, 0.7634], abs=1e-4)
    assert model.wilson(0, 10) == pytest.approx([0.0, 0.2775], abs=1e-4)
    assert model.wilson(0, 0) is None


@pytest.mark.parametrize(
    ("false_rejected", "usable", "hits", "unusable", "passed"),
    [(1, 100, 75, 100, True), (2, 100, 75, 100, False), (1, 100, 74, 100, False),
     (0, 4, 3, 5, False), (0, 0, 9, 9, False)],
)  # fmt: skip
def test_bars_pass_or_fail(false_rejected, usable, hits, unusable, passed):
    rows = [_scored("real", "usable", [], 0) for _ in range(usable)] + [
        _scored("synthetic", "unusable", ["cut_off"], 0) for _ in range(unusable)
    ]
    rejected = [i < false_rejected for i in range(usable)] + [i < hits for i in range(unusable)]
    bars = model.bars(model.usability_metrics(rows, rejected))
    assert bars["pass"] is passed
    assert bars["false_rejection"]["bar"] == model.FALSE_REJECTION_BAR == 0.01
    assert bars["recall"]["bar"] == model.RECALL_BAR == 0.75


@pytest.fixture
def trained(training_inputs):
    run = model.train_head(**training_inputs)
    reports = training_inputs["dataset"].parent / "reports"
    ledger = training_inputs["dataset"].parent / ".final-test-evaluations" / "ds.json"
    return SimpleNamespace(
        run=run, inputs=training_inputs, ledger=ledger,
        kwargs={"cache_root": training_inputs["cache_root"], "output_root": reports},
    )  # fmt: skip


def test_evaluate_validation_report(trained, monkeypatch):
    inputs = trained.inputs
    roots = (inputs["dataset"], inputs["synthetic"], inputs["orientation_run"], trained.run)
    before = [_digests(root) for root in roots]
    read_bytes = model._read_bytes

    def no_test_reads(root, name, *args):
        assert not name.startswith(("images/test-", "images/test/")), "test image read"
        return read_bytes(root, name, *args)

    monkeypatch.setattr(model, "_read_bytes", no_test_reads)
    report = model.evaluate(trained.run, split="validation", **trained.kwargs)
    result = json.loads((report / "report.json").read_text())
    config = json.loads((trained.run / "config.json").read_text())
    assert result["split"] == "validation" and result["threshold"] == config["threshold"]
    assert result["counts"] == {"real": 6, "synthetic": 5}
    metrics = result["metrics"]
    assert metrics["false_rejection"]["total"] == 5 and metrics["recall"]["total"] == 6
    assert metrics["recall_real"]["total"] == 1 and metrics["recall_synthetic"]["total"] == 5
    baseline = result["baseline"]
    assert (baseline["false_rejection"]["rejected"], baseline["false_rejection"]["total"]) == (1, 5)
    assert (baseline["recall_real"]["rejected"], baseline["recall_real"]["total"]) == (1, 1)
    assert baseline["recall_synthetic"]["total"] == 0  # the detector rules see real images only
    assert set(result["bars"]) == {"false_rejection", "recall", "pass"}
    assert result["limitations"]

    with (report / "predictions.csv").open(encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 11
    assert {"name", "kind", "label", "reasons", "score_unusable", "rejected",
            "baseline_rejected"} <= set(predictions[0])  # fmt: skip
    rejected = lambda p: p["rejected"] == "True"  # noqa: E731
    false_rejections = [p for p in predictions if p["label"] == "usable" and rejected(p)]
    misses = [p for p in predictions if p["label"] == "unusable" and not rejected(p)]
    for kind, errors in (("false-rejections", false_rejections), ("misses", misses)):
        sheets = list((report / "errors" / kind).glob("*.jpg"))
        assert len(sheets) == -(-len(errors) // data.LARGE_ROWS)

    manifest = json.loads((report / "manifest.json").read_text())
    assert manifest["kind"] == "usability-report" and manifest["split"] == "validation"
    assert manifest["approvals"]["final_test"] is False
    run_manifest = json.loads((trained.run / "manifest.json").read_text())
    assert manifest["run_id"] == run_manifest["run_id"]
    for name, sha in manifest["file_sha256"].items():
        assert data._sha256(report / name) == sha
    assert "report.json" in manifest["file_sha256"]

    again = model.evaluate(trained.run, split="validation", **trained.kwargs)  # repeatable
    assert again != report
    assert (again / "report.json").read_bytes() == (report / "report.json").read_bytes()
    assert [_digests(root) for root in roots] == before
    assert not trained.ledger.parent.exists()


def test_evaluate_test_needs_approval_and_runs_once(trained, monkeypatch):
    with pytest.raises(ValueError, match="approve"):
        model.evaluate(trained.run, split="test", **trained.kwargs)
    assert not trained.ledger.exists()

    features = model.FeatureCache.features

    def reserved_first(self, items, *args, **kwargs):
        assert trained.ledger.exists(), "test inference before the ledger entry"
        return features(self, items, *args, **kwargs)

    monkeypatch.setattr(model.FeatureCache, "features", reserved_first)
    report = model.evaluate(trained.run, split="test", approve_final_test=True, **trained.kwargs)
    result = json.loads((report / "report.json").read_text())
    assert result["split"] == "test" and result["counts"] == {"real": 6, "synthetic": 5}
    assert isinstance(result["bars"]["pass"], bool)
    manifest = json.loads((report / "manifest.json").read_text())
    assert manifest["approvals"]["final_test"] is True
    entry = json.loads(trained.ledger.read_text())
    assert entry["report_path"] == str(report) and entry["dataset_id"] == "ds"

    with pytest.raises(ValueError, match="already"):
        model.evaluate(trained.run, split="test", approve_final_test=True, **trained.kwargs)
    assert len(list(trained.kwargs["output_root"].glob("*/manifest.json"))) == 1
    with pytest.raises(ValueError, match="split"):
        model.evaluate(trained.run, split="train", **trained.kwargs)


@pytest.mark.parametrize("damage", ["head", "config", "dataset", "synthetic"])
def test_evaluate_rejects_damaged_inputs(trained, damage):
    target = {
        "head": trained.run / "head.pt",
        "config": trained.run / "config.json",
        "dataset": trained.inputs["dataset"] / "manifest.json",
        "synthetic": trained.inputs["synthetic"] / "manifest.json",
    }[damage]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        model.evaluate(trained.run, split="validation", **trained.kwargs)
    with pytest.raises(ValueError, match="mismatch"):
        model.evaluate(trained.run, split="test", approve_final_test=True, **trained.kwargs)
    assert not trained.ledger.exists()  # failed checks never consume the test split


def test_evaluate_refuses_writes_inside_inputs(trained):
    with pytest.raises(ValueError, match="overlap|artifact"):
        model.evaluate(
            trained.run, split="validation",
            **{**trained.kwargs, "output_root": trained.run / "reports"},
        )  # fmt: skip


def test_evaluate_cli(trained, capsys):
    from huginn.cli import main

    args = ["vehicles", "usability", "evaluate", str(trained.run), "--cache-root",
            str(trained.kwargs["cache_root"]), "--output-root",
            str(trained.kwargs["output_root"])]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "usability report:" in out and "false rejection" in out and "bars:" in out
    assert main([*args, "--split", "test"]) == 1
    assert "approve" in capsys.readouterr().err
    assert not trained.ledger.exists()


# --- predict ---------------------------------------------------------------------------


def test_predict_returns_orientation_and_usability_from_one_pass(trained, tmp_path, monkeypatch):
    from huginn.vehicles import training

    image = tmp_path / "car.png"
    image.write_bytes(_png_bytes(_cutout((200, 30, 30), (320, 140))))
    before = _digests(trained.run)
    passes = []
    encode = model.encode
    monkeypatch.setattr(model, "encode", lambda *a: passes.append(1) or encode(*a))
    result = model.predict(trained.run, image)
    assert len(passes) == 1  # one encoder pass for both answers

    expected = training.predict(trained.inputs["orientation_run"], image)
    assert result["image"] == expected["image"] == str(image)
    assert result["orientation"] == {k: v for k, v in expected.items() if k != "image"}
    run_manifest = json.loads((trained.run / "manifest.json").read_text())
    config = json.loads((trained.run / "config.json").read_text())
    assert result["run_id"] == run_manifest["run_id"]
    usability = result["usability"]
    assert set(usability) == {"decision", "unusable_score", "threshold", "reason_scores"}
    assert usability["threshold"] == config["threshold"]
    assert list(usability["reason_scores"]) == list(data.REASONS)
    assert all(
        0 <= s <= 1 for s in (usability["unusable_score"], *usability["reason_scores"].values())
    )
    rejected = usability["unusable_score"] >= usability["threshold"]
    assert usability["decision"] == ("unusable" if rejected else "usable")
    json.dumps(result, allow_nan=False)
    assert _digests(trained.run) == before


def test_predict_fails_clearly_on_invalid_images(trained, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="invalid or unsupported image"):
        model.predict(trained.run, broken)
    with pytest.raises(FileNotFoundError):
        model.predict(trained.run, tmp_path / "missing.png")


def test_predict_cli(trained, tmp_path, capsys):
    from huginn.cli import main

    image = tmp_path / "car.png"
    image.write_bytes(_png_bytes(_cutout((30, 30, 200), (320, 140))))
    assert main(["vehicles", "usability", "predict", str(trained.run), "--image", str(image)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"image", "run_id", "orientation", "usability"}
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"nope")
    assert main(["vehicles", "usability", "predict", str(trained.run), "--image", str(broken)]) == 1
    assert "invalid or unsupported image" in capsys.readouterr().err
