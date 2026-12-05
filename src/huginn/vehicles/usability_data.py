"""Vehicle image usability data: taxonomy, mining signals, review batches and freezing.

Mining signals only *find* review candidates; labels always come from the review.
"""

import io

import numpy as np
from PIL import Image

REASONS = ("multiple_vehicles", "no_vehicle", "cut_off", "too_small", "artifacts")
OTHER = "other"  # reviewer-only catch-all; trains only the overall output
REVIEW_REASONS = (*REASONS, OTHER)
OUTPUTS = (*REASONS, "unusable")
LABELS = ("usable", "unusable")

MIN_VEHICLE_WIDTH = 120  # px in the source image; narrower vehicles are too_small
EDGE_MARGIN = 2  # px; a box this close to the left/right edge touches it
EDGE_CONTACT = 0.2  # share of the box height on a touched edge that is vehicle/background
FOREGROUND_ALPHA = 128
NEAR_WHITE = 235  # every RGB channel at least this counts as white canvas
LOW_JPEG_QUALITY = 50  # no source is below 30; the lowest few sit at 30-46
BLUR_WIDTH = 256  # px; the vehicle region is resized to this width before measuring blur
BLUR_THRESHOLD = 200.0  # Laplacian variance on grey inside the vehicle box (~0.5% of images)

# IJG standard luminance quantisation table (quality 50); order does not matter here.
_STANDARD_LUMINANCE = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)  # fmt: skip


def edge_touch(box, size: tuple[int, int], margin: float = EDGE_MARGIN) -> tuple[str, ...]:
    """Sides ("left", "right") that the vehicle box touches; top and bottom are ignored."""
    sides = []
    if box[0] <= margin:
        sides.append("left")
    if box[2] >= size[0] - margin:
        sides.append("right")
    return tuple(sides)


def _foreground(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("RGBA"))
    return (pixels[..., 3] > FOREGROUND_ALPHA) & (pixels[..., :3].min(axis=2) < NEAR_WHITE)


def edge_contact(image: Image.Image, box) -> float:
    """Largest share of the box's rows whose pixel on a touched side edge is non-white.

    A tightly cropped vehicle touches the edge with a bumper or tyre tip only; a sliced
    vehicle (or a full-bleed photo background) fills much of the edge column.
    """
    sides = edge_touch(box, image.size)
    if not sides:
        return 0.0
    foreground = _foreground(image)
    top, bottom = max(0, int(box[1])), min(image.height, int(np.ceil(box[3])))
    if bottom <= top:
        return 0.0
    columns = {"left": 0, "right": image.width - 1}
    return max(float(foreground[top:bottom, columns[side]].mean()) for side in sides)


def too_small(box) -> bool:
    """The detected vehicle is narrower than MIN_VEHICLE_WIDTH source pixels."""
    return box[2] - box[0] < MIN_VEHICLE_WIDTH


def jpeg_quality(image: Image.Image) -> int | None:
    """IJG quality estimated from the luminance quantisation table; None if not a JPEG."""
    tables = getattr(image, "quantization", None)
    if not tables:
        return None
    table = sorted(tables[min(tables)])
    standard = sorted(_STANDARD_LUMINANCE)

    def distance(quality: int) -> int:
        scale = 5000 // quality if quality < 50 else 200 - 2 * quality
        scaled = (min(255, max(1, (value * scale + 50) // 100)) for value in standard)
        return sum(abs(a - b) for a, b in zip(scaled, table, strict=True))

    # Sorted values make the comparison independent of zigzag vs natural order.
    return min(range(1, 101), key=distance)


def blur_score(image: Image.Image, box=None) -> float:
    """Variance of the 4-neighbour Laplacian on grey, inside ``box`` if given.

    The region is first resized to BLUR_WIDTH so large sharp photos and small
    upscaled ones are compared at the same scale.
    """
    grey = image.convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", grey.size, "white"), grey).convert("L")
    if box is not None:
        flat = flat.crop(tuple(int(round(v)) for v in box))
    if flat.width >= 3:
        height = max(1, round(flat.height * BLUR_WIDTH / flat.width))
        flat = flat.resize((BLUR_WIDTH, height), Image.Resampling.LANCZOS)
    pixels = np.asarray(flat, dtype=np.float64)
    if pixels.shape[0] < 3 or pixels.shape[1] < 3:
        return 0.0
    laplacian = (
        pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:]
        - 4 * pixels[1:-1, 1:-1]
    )  # fmt: skip
    return float(laplacian.var())


MINING_FLAGS = ("cut_off", "too_small", "artifacts")


def mining_flags(size: tuple[int, int], box, *, contact: float, quality, blur: float) -> list:
    """Review-candidate flags for the largest vehicle box (None when nothing was detected)."""
    flags = []
    if box is not None and contact >= EDGE_CONTACT:
        flags.append("cut_off")
    if size[0] < MIN_VEHICLE_WIDTH or (box is not None and too_small(box)):
        flags.append("too_small")
    if (quality is not None and quality < LOW_JPEG_QUALITY) or blur < BLUR_THRESHOLD:
        flags.append("artifacts")
    return flags


def open_raw(raw: bytes) -> Image.Image:
    """Open encoded bytes lazily, keeping format metadata such as JPEG tables."""
    return Image.open(io.BytesIO(raw))
