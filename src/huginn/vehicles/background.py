"""Local CPU background removal for vehicle images: body-only alpha, no shadows.

Every model sees the image flattened onto white and returns an L mask at source
size. For inputs that already carry alpha, the final alpha is
``min(model, original)``, which drops shadows and white mattes but keeps clean
existing edges. The optional ``background`` dependency group provides rembg and
onnxruntime; they are imported lazily so the main install is unaffected.
"""

import hashlib
import importlib
import io
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps, UnidentifiedImageError

from .images import MAX_BYTES, MAX_PIXELS

Remover = Callable[[Image.Image], Image.Image]

# Alpha at or below this value is invisible in practice; it does not widen the crop.
CROP_THRESHOLD = 8


class EmptyMaskError(ValueError):
    """The mask has no visible pixels; ``alpha`` keeps it for scoring."""

    def __init__(self, alpha: Image.Image):
        super().__init__("empty foreground mask")
        self.alpha = alpha


@dataclass(frozen=True)
class ModelSpec:
    name: str
    role: str  # "candidate" or "teacher"
    backend: str  # "rembg" (session.predict) or "aspect" (direct ORT, dynamic input)
    weights: str  # rembg model whose weights are used
    input: str
    licence: str
    licence_url: str
    commercial: bool | None  # None: unknown, which is never recommendable


_U2NET_LICENCE = ("Apache-2.0", "https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE", True)
_BIREFNET_LICENCE = ("MIT", "https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE", True)

MODELS = {
    spec.name: spec
    for spec in (
        ModelSpec("u2net", "candidate", "rembg", "u2net", "320x320", *_U2NET_LICENCE),
        ModelSpec("u2netp", "candidate", "rembg", "u2netp", "320x320", *_U2NET_LICENCE),
        ModelSpec(
            "u2net-aspect", "candidate", "aspect", "u2net", "long side 320, /32", *_U2NET_LICENCE
        ),
        ModelSpec(
            "u2netp-aspect", "candidate", "aspect", "u2netp", "long side 320, /32", *_U2NET_LICENCE
        ),
        ModelSpec(
            "silueta",
            "candidate",
            "rembg",
            "silueta",
            "320x320",
            "unknown",
            "https://github.com/danielgatis/rembg (weights published without a licence)",
            None,
        ),
        ModelSpec(
            "isnet-general-use",
            "candidate",
            "rembg",
            "isnet-general-use",
            "1024x1024",
            "Apache-2.0",
            "https://github.com/xuebinqin/DIS/blob/main/LICENSE.md",
            True,
        ),
        ModelSpec(
            "birefnet-general-lite",
            "candidate",
            "rembg",
            "birefnet-general-lite",
            "1024x1024",
            *_BIREFNET_LICENCE,
        ),
        ModelSpec(
            "birefnet-general",
            "teacher",
            "rembg",
            "birefnet-general",
            "1024x1024",
            *_BIREFNET_LICENCE,
        ),
    )
}
TEACHER = "birefnet-general"
BLOCKED = {
    "bria-rmbg": "non-commercial weights (CC BY-NC 4.0)",
    "atlascloud": "remote inference sends images off the machine",
}


def model_spec(name: str, *, role: str | None = None) -> ModelSpec:
    """Return an allowlisted model, rejecting unknown, remote and non-commercial ones."""
    if name in BLOCKED:
        raise ValueError(f"model {name!r} is not allowed: {BLOCKED[name]}")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODELS)}")
    spec = MODELS[name]
    if role is not None and spec.role != role:
        raise ValueError(f"model {name!r} is a {spec.role}, not a {role}")
    return spec


def candidates() -> list[str]:
    return [name for name, spec in MODELS.items() if spec.role == "candidate"]


def _require(module: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(
            f"{module} is missing; install the optional group with `uv sync --group background`"
        ) from exc


def session_options(threads: int):
    """ORT options with explicit intra- and inter-op thread limits."""
    if threads < 1:
        raise ValueError("threads must be at least 1")
    options = _require("onnxruntime").SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    return options


def _rembg_class(weights: str):
    sessions = _require("rembg.sessions")
    for session_class in sessions.sessions_class:
        if session_class.name() == weights:
            return session_class
    raise ValueError(f"rembg has no session for {weights!r}")


def model_path(name: str) -> Path:
    """Local weights file for a model, downloading it once into the rembg cache.

    Aspect variants return the dynamic-input rewrite of the rembg weights.
    """
    spec = model_spec(name)
    path = Path(_rembg_class(spec.weights).download_models())
    return dynamic_model(path) if spec.backend == "aspect" else path


RUNTIMES = {
    "cpu": ["CPUExecutionProvider"],
    # Local Apple Neural Engine/GPU; unsupported ops fall back to the CPU.
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
}


def providers(runtime: str) -> list[str]:
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; choose from {', '.join(RUNTIMES)}")
    return list(RUNTIMES[runtime])


def create_remover(name: str, threads: int, runtime: str = "cpu") -> Remover:
    """Load a local session and return ``remover(rgb) -> L mask at source size``."""
    spec = model_spec(name)
    options = session_options(threads)
    if spec.backend == "aspect":
        return _aspect_remover(model_path(name), options, providers(runtime))
    session = _require("rembg").new_session(
        spec.weights, sess_opts=options, providers=providers(runtime)
    )

    def remover(image: Image.Image) -> Image.Image:
        return session.predict(image)[0]

    return remover


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def aspect_size(size: tuple[int, int], long_side: int = 320) -> tuple[int, int]:
    """Scale the long side to ``long_side``; round both sides to multiples of 32 (min 32)."""
    scale = long_side / max(size)
    width, height = (max(32, round(side * scale / 32) * 32) for side in size)
    return width, height


def dynamic_model(path: Path, cache_dir: Path | None = None) -> Path:
    """Rewrite a fixed-size ONNX model's input/output H and W as dynamic, cached by hash.

    u2net/u2netp are fully convolutional, so only the declared shapes change.
    """
    onnx = _require("onnx")
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    target = (cache_dir or path.parent) / f"{path.stem}-dynamic-{digest[:12]}.onnx"
    if target.exists():
        return target
    model = onnx.load(str(path))
    for value in [model.graph.input[0], *model.graph.output]:
        for dim, name in zip(value.type.tensor_type.shape.dim[2:], "hw", strict=True):
            dim.ClearField("dim_value")
            dim.dim_param = name
    del model.graph.value_info[:]
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".{target.name}.{os.getpid()}")
    onnx.save(model, str(staged))
    os.replace(staged, target)
    return target


def normalise(image: Image.Image, size: tuple[int, int]):
    """rembg's u2net preprocessing: Lanczos resize, divide by max, ImageNet mean/std, NCHW."""
    pixels = np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), np.float64)
    pixels = pixels / max(float(pixels.max()), 1e-6)
    pixels = (pixels - np.array(MEAN)) / np.array(STD)
    return pixels.transpose(2, 0, 1)[None].astype(np.float32)


def mask_from_prediction(prediction, size: tuple[int, int]) -> Image.Image:
    """Min-max normalise a 2-D prediction and resize it to the source size (as rembg)."""
    low, high = float(prediction.min()), float(prediction.max())
    scaled = (prediction - low) / max(high - low, 1e-6)
    mask = Image.fromarray((np.clip(scaled, 0, 1) * 255).astype(np.uint8), mode="L")
    return mask.resize(size, Image.Resampling.LANCZOS)


def _aspect_remover(path: Path, options, runtime_providers: list[str] | None = None) -> Remover:
    ort = _require("onnxruntime")
    session = ort.InferenceSession(
        str(path), options, providers=runtime_providers or providers("cpu")
    )
    input_name = session.get_inputs()[0].name

    def remover(image: Image.Image) -> Image.Image:
        prediction = session.run(None, {input_name: normalise(image, aspect_size(image.size))})
        return mask_from_prediction(prediction[0][0, 0], image.size)

    return remover


def decode_full(value: bytes | str | Path) -> Image.Image:
    """Safely decode at full resolution into RGBA, applying EXIF orientation."""
    if not isinstance(value, bytes):
        with Path(value).open("rb") as stream:
            value = stream.read(MAX_BYTES + 1)
    if len(value) > MAX_BYTES:
        raise ValueError("compressed image exceeds 50 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(value)) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("decoded image exceeds maximum pixels")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("multiframe image")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGBA")
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"invalid or unsupported image: {exc}") from exc


def flatten_on_white(image: Image.Image) -> Image.Image:
    """Composite onto white; this is the only view any model gets."""
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def combine_alpha(mask: Image.Image, image: Image.Image) -> Image.Image:
    """Final alpha: ``min(model mask, original alpha)``; identity for opaque inputs."""
    if mask.size != image.size:
        raise ValueError(f"mask size {mask.size} does not match image size {image.size}")
    return ImageChops.darker(mask.convert("L"), image.convert("RGBA").getchannel("A"))


def cutout(image: Image.Image, alpha: Image.Image) -> Image.Image:
    """Apply alpha and crop to its visible bounds; an empty mask is an error."""
    bounds = alpha.point(lambda value: 255 if value > CROP_THRESHOLD else 0).getbbox()
    if bounds is None:
        raise EmptyMaskError(alpha)
    result = image.convert("RGBA")
    result.putalpha(alpha)
    return result.crop(bounds)


def encode_png(image: Image.Image, compress_level: int | None = None) -> bytes:
    """Lossless PNG; ``compress_level`` 0–9 trades size for speed (None: PIL's default, 6)."""
    buffer = io.BytesIO()
    options = {} if compress_level is None else {"compress_level": compress_level}
    image.save(buffer, format="PNG", **options)
    return buffer.getvalue()


def model_mask(image: Image.Image, remover: Remover) -> Image.Image:
    """The model's final alpha for a decoded image: ``min(model(on white), original)``."""
    return combine_alpha(remover(flatten_on_white(image)), image)


def remove_background(raw: bytes, remover: Remover) -> tuple[bytes, Image.Image]:
    """Encoded bytes → decode → mask → combine → crop → PNG; also return full-size alpha."""
    image = decode_full(raw)
    alpha = model_mask(image, remover)
    return encode_png(cutout(image, alpha)), alpha
