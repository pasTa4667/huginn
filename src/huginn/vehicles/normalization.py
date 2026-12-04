"""Small local original-to-website-image pipeline; originals are never modified."""

import json
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from . import training
from .images import MAX_BYTES, MAX_PIXELS

LOCAL_MODELS = ("u2net", "u2netp")
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class ModelSetupError(RuntimeError):
    """A shared model could not start; abort rather than failing every image."""


def create_remover(model: str, *, only_mask: bool = False):
    """Reuse a lazily created local CPU session; never select a remote backend."""
    session = None

    def remove_background(image: Image.Image) -> Image.Image:
        nonlocal session
        try:
            from rembg import new_session, remove

            if session is None:
                session = new_session(model, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ModelSetupError(f"cannot initialize rembg {model}: {exc}") from exc
        options = {"only_mask": True} if only_mask else {}
        return remove(image, session=session, **options)

    return remove_background


def decode_full(path: Path) -> Image.Image:
    """Decode safely without the classifier's downsampling or white composite."""
    import io

    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("compressed image exceeds 50 MiB")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("decoded image exceeds maximum pixels")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("multiframe image")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGBA")


def _has_white_matte(image: Image.Image) -> bool:
    """Detect a near-opaque white rectangle, not general edge/shadow contamination."""
    # Inspect the near-opaque bounds so transparent padding/soft edges don't hide
    # a matte. This threshold is for detection only; never binarize output alpha.
    bounds = image.getchannel("A").point(lambda a: 255 if a >= 245 else 0).getbbox()
    if bounds is None:
        return False
    left, top, right, bottom = bounds
    sides = (
        (left, top, right, top + 1),
        (left, bottom - 1, right, bottom),
        (left, top, left + 1, bottom),
        (right - 1, top, right, bottom),
    )
    white_sides = 0
    for box in sides:
        edge = image.crop(box)
        # All RGBA channels must be >=245: hidden white RGB is not a matte.
        white = sum(min(pixel) >= 245 for pixel in edge.get_flattened_data())
        white_sides += white >= 0.8 * edge.width * edge.height
    return white_sides >= 3


def prepare_cutout(path: Path, remove_background) -> tuple[Image.Image, str]:
    image = decode_full(path)
    alpha_source = "existing"
    if image.getchannel("A").getextrema()[0] == 255 or _has_white_matte(image):
        image = remove_background(image).convert("RGBA")
        alpha_source = "rembg"
    return _crop_cutout(image), alpha_source


def prepare_shadow_cutout(path: Path, predict_mask) -> tuple[Image.Image | None, dict]:
    """Evaluate one original; rejected eligibility never becomes a fallback export."""
    from . import shadows

    image = decode_full(path)
    if image.width * image.height > shadows.MAX_ANALYSIS_PIXELS:
        return None, dict(
            shadow=dict(
                algorithm_version=shadows.ALGORITHM_VERSION,
                decision="rejected",
                reason=(
                    f"automatic shadow analysis is limited to {shadows.MAX_ANALYSIS_PIXELS} pixels"
                ),
            )
        )
    existing = image.getchannel("A").getextrema()[0] < 255 and not _has_white_matte(image)
    model_input = image
    if existing:
        white = Image.new("RGBA", image.size, "white")
        model_input = Image.alpha_composite(white, image).convert("RGB")
    mask = predict_mask(model_input)
    result, info = shadows.recover_shadow(image, mask, existing_alpha=existing)
    metadata = dict(
        alpha_source="existing" if info["decision"] == "preserved" else "rembg",
        shadow=info,
    )
    return (_crop_cutout(result) if result is not None else None), metadata


def _crop_cutout(image: Image.Image) -> Image.Image:
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("empty foreground mask")
    left, top, right, bottom = bounds
    image = image.crop(
        (
            max(0, left - 2),
            max(0, top - 2),
            min(image.width, right + 2),
            min(image.height, bottom + 2),
        )
    )
    return image


def export_image(image: Image.Image, label: str, height: int, destination: Path) -> None:
    if label == "left":
        image = ImageOps.mirror(image)
    width = max(1, round(image.width * height / image.height))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against accidental same-name writes.
    with destination.open("xb") as stream:
        image.save(stream, format="PNG")


def _paths(source, run, output, height, model):
    if height <= 0:
        raise ValueError("height must be positive")
    if model not in LOCAL_MODELS:
        raise ValueError(f"model must be one of {LOCAL_MODELS}; local models only")
    source, run, output = Path(source), Path(run), Path(output)
    if source.is_symlink() or output.is_symlink():
        raise ValueError("input/output symlinks are not supported")
    source, run, output = source.resolve(), run.resolve(), output.resolve()
    if not source.is_dir() and not (source.is_file() and source.suffix.lower() in SUFFIXES):
        raise ValueError("input must be a directory or PNG, JPEG or WebP file")
    for protected in (source, run):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("input, classifier run and output must not overlap")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory")
    return source, run, output


def _branches(path, predict, prepare, executor, record):
    if executor is None:
        prediction = predict(path)
    else:
        classification = executor.submit(predict, path)
        background = executor.submit(prepare, path)
        # Settle both even when a branch fails: no orphan work between images.
        wait((classification, background))
        if isinstance(background.exception(), ModelSetupError):
            raise background.exception()
        prediction = classification.result()
    # Keep available classification metadata even when obtaining the cutout fails.
    record.update(
        label=prediction["label"], scores=prediction["scores"], reason=prediction["reason"]
    )
    if prediction["label"] == "unknown":
        return None
    if executor is None:
        return prepare(path)
    return background.result()


def _process_image(path, destination, predict, prepare, executor, height):
    started = perf_counter()
    record = dict(input=str(path), output=None, status="error", flipped=False)
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("input must be a regular file, not a symlink")
        cutout = _branches(path, predict, prepare, executor, record)
        label = record["label"]
        if label == "unknown":
            record["status"] = "skipped"
        elif label in ("left", "right"):
            image, metadata = cutout
            record.update(metadata)
            if image is None:
                record.update(status="skipped", reason=record["shadow"]["reason"])
            else:
                export_image(image, label, height, destination)
                record.update(output=str(destination), status="exported", flipped=label == "left")
        else:
            raise ValueError(f"invalid classifier label: {label}")
    except ModelSetupError:
        raise
    except Exception as exc:
        # Image-specific decode/inference/write errors should not abort a batch.
        record.update(status="error", reason=str(exc))
    record["elapsed_seconds"] = perf_counter() - started
    return record


def timing_summary(records: list[dict], total_seconds: float) -> dict:
    durations = [row["elapsed_seconds"] for row in records if row["status"] == "exported"]
    return dict(
        attempted=len(records),
        exported=len(durations),
        skipped=sum(row["status"] == "skipped" for row in records),
        errors=sum(row["status"] == "error" for row in records),
        per_image_seconds=dict(
            mean=sum(durations) / len(durations) if durations else None,
            min=min(durations) if durations else None,
            max=max(durations) if durations else None,
        ),
        total_seconds=total_seconds,
    )


def normalize(
    source,
    *,
    run,
    output,
    height: int = 200,
    model: str = "u2net",
    shadow_mode: str = "off",
    limit: int | None = None,
    sequential: bool = False,
    started: float | None = None,
) -> dict:
    started = perf_counter() if started is None else started
    if shadow_mode not in ("off", "auto"):
        raise ValueError("shadow_mode must be off or auto")
    source, run, output = _paths(source, run, output, height, model)
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    root = source if source.is_dir() else source.parent
    paths = (
        sorted(
            (p for p in source.rglob("*") if p.suffix.lower() in SUFFIXES and not p.is_dir()),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        if source.is_dir()
        else [source]
    )
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError("no supported images found")
    destinations = [output / p.relative_to(root).parent / (p.name + ".png") for p in paths]
    occupied = set(destinations) | {output / "manifest.json"}
    for destination in destinations:
        if any(parent in occupied for parent in destination.parents):
            raise ValueError(f"output path conflict: {destination.relative_to(output)}")
    classifier, classifier_manifest = training.load_run(run)
    if shadow_mode == "auto":
        predict_mask = create_remover(model, only_mask=True)

        def prepare(path):
            return prepare_shadow_cutout(path, predict_mask)
    else:
        remove_background = create_remover(model)

        def prepare(path):
            image, alpha_source = prepare_cutout(path, remove_background)
            return image, dict(alpha_source=alpha_source)

    def predict(path):
        return training.predict_loaded(classifier, classifier_manifest, path)

    output.mkdir(parents=True, exist_ok=True)
    records = []
    pool = nullcontext(None) if sequential else ThreadPoolExecutor(max_workers=2)
    with pool as executor:
        for path, destination in zip(paths, destinations, strict=True):
            records.append(_process_image(path, destination, predict, prepare, executor, height))
    manifest = dict(
        run=str(run),
        run_id=classifier_manifest["run_id"],
        model=model,
        height=height,
        shadow_mode=shadow_mode,
        mode="sequential" if sequential else "parallel",
        images=records,
    )
    if shadow_mode == "auto":
        decisions = [row.get("shadow", {}).get("decision", "not_evaluated") for row in records]
        manifest["shadow_counts"] = {
            key: decisions.count(key)
            for key in ("candidate", "preserved", "rejected", "not_evaluated")
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Aggregate timing is printed after the manifest write, not recursively written
    # into the measured file. Redirect CLI stdout to retain the complete summary.
    manifest["timing"] = timing_summary(records, perf_counter() - started)
    return manifest
