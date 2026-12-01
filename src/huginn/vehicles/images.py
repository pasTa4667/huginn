"""Version-1 shared safe decoding: EXIF, white alpha composite, RGB, padded Lanczos.

No processed pixels are written to input files. Callers normalize tensors later.
"""

import io
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 40_000_000


def decode_image(value: bytes | str | Path) -> Image.Image:
    """Return a 224-square RGB preview, rejecting invalid/oversized/multiframe data."""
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
                oriented = ImageOps.exif_transpose(image).convert("RGBA")
                white = Image.new("RGBA", oriented.size, "white")
                rgb = Image.alpha_composite(white, oriented).convert("RGB")
                return ImageOps.pad(rgb, (224, 224), method=Image.Resampling.LANCZOS, color="white")
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"invalid or unsupported image: {exc}") from exc
