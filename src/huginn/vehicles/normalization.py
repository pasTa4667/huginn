"""Small local original-to-website-image pipeline; originals are never modified."""

import json
import warnings
from pathlib import Path

from PIL import Image, ImageOps

from . import training
from .images import MAX_BYTES, MAX_PIXELS

LOCAL_MODELS = ("u2net", "u2netp")
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class ModelSetupError(RuntimeError):
    """A shared model could not start; abort rather than failing every image."""


def create_remover(model: str):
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
        return remove(image, session=session)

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


def prepare_cutout(path: Path, remove_background) -> tuple[Image.Image, str]:
    image = decode_full(path)
    alpha_source = "existing"
    if image.getchannel("A").getextrema()[0] == 255:
        image = remove_background(image).convert("RGBA")
        alpha_source = "rembg"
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
    return image, alpha_source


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
    if not source.is_file() or source.suffix.lower() not in SUFFIXES:
        raise ValueError("input must be a PNG, JPEG or WebP file")
    for protected in (source, run):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("input, classifier run and output must not overlap")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory")
    return source, run, output


def normalize(source, *, run, output, height: int = 200, model: str = "u2net") -> dict:
    source, run, output = _paths(source, run, output, height, model)
    remove_background = create_remover(model)
    output.mkdir(parents=True, exist_ok=True)
    record = dict(input=str(source), output=None, status="error")
    try:
        prediction = training.predict(run, source)
        record.update(
            label=prediction["label"],
            scores=prediction["scores"],
            reason=prediction["reason"],
            flipped=False,
        )
        if prediction["label"] == "unknown":
            record["status"] = "skipped"
        else:
            image, alpha_source = prepare_cutout(source, remove_background)
            destination = output / (source.name + ".png")
            export_image(image, prediction["label"], height, destination)
            record.update(
                output=str(destination),
                status="exported",
                alpha_source=alpha_source,
                flipped=prediction["label"] == "left",
            )
    except ModelSetupError:
        raise
    except Exception as exc:
        record.update(status="error", reason=str(exc))
    manifest = dict(run=str(run), model=model, height=height, images=[record])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
