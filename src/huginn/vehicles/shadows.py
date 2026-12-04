"""Version-1 observed-shadow recovery for white/off-white catalogue floors.

Fixed rules promoted from the bounded run-2 concept. Eligibility is not visual
approval. Analysis is native-resolution and does not invent a shadow shape.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

ALGORITHM_VERSION = 1
MAX_ANALYSIS_PIXELS = 4_000_000


def _ground_region(mask):
    foreground = np.asarray(mask) >= 128
    yy, xx = np.nonzero(foreground)
    if len(xx) < 20:
        raise ValueError("insufficient foreground")
    left, right, top, bottom = int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max())
    width, height = right - left + 1, bottom - top + 1
    columns = np.arange(left + int(0.1 * width), right - int(0.1 * width) + 1)
    lower = np.array(
        [
            np.flatnonzero(foreground[:, x])[-1] if foreground[:, x].any() else np.nan
            for x in columns
        ]
    )
    valid = np.isfinite(lower)
    if valid.sum() < 10:
        raise ValueError("insufficient foreground lower outline")
    slope, intercept = np.polyfit(columns[valid], lower[valid], 1)
    y, x = np.indices(foreground.shape)
    # Relative to the inferred vehicle, never fixed fractions of canvas height.
    start = slope * x + intercept - 0.08 * height
    region = (y >= start) & (y <= bottom + 0.25 * height)
    region &= (x >= left - 0.12 * width) & (x <= right + 0.12 * width)
    feather = max(0.5, 0.01 * height)
    gate = ndimage.gaussian_filter(region.astype(np.float32), feather)
    return gate, {
        "slope": float(slope),
        "intercept": float(intercept),
        "body_bounds": [left, top, right + 1, bottom + 1],
        "body_height": height,
        "body_width": width,
        "feather": feather,
    }


def _estimate_background(source, foreground, geometry):
    rgba = np.asarray(source, dtype=float)
    visible = rgba[..., :3] * rgba[..., 3:] / 255 + 255 * (1 - rgba[..., 3:] / 255)
    height, width = foreground.shape
    y, x = np.indices((height, width))
    border = (x < max(2, 0.03 * width)) | (x >= width - max(2, 0.03 * width))
    below = y >= geometry["slope"] * x + geometry["intercept"] - 0.18 * geometry["body_height"]
    samples = border & below & ~foreground
    if samples.sum() < 20:
        raise ValueError("insufficient clear ground-border samples")
    # A bottom edge may contain a real shadow. Sample side margins instead and
    # distinguish repeated sharp pattern edges from smooth shadow attenuation.
    sharp, adjacent = 0, 0
    for axis in (0, 1):
        a = np.take(samples, range(samples.shape[axis] - 1), axis=axis)
        b = np.take(samples, range(1, samples.shape[axis]), axis=axis)
        valid = a & b
        jumps = np.max(np.abs(np.diff(visible, axis=axis)), axis=2) > 35
        sharp += int((jumps & valid).sum())
        adjacent += int(valid.sum())
    texture = sharp / max(1, adjacent)
    if texture > 0.08:
        raise ValueError(f"patterned/abrupt floor texture: sharp-edge fraction {texture:.3f}")
    pixels = visible[samples]
    bright_neutral = (pixels.min(axis=1) >= 225) & (np.ptp(pixels, axis=1) <= 12)
    fraction = float(bright_neutral.mean())
    if bright_neutral.sum() < 20 or fraction < 0.20:
        raise ValueError("insufficient bright neutral background evidence")
    ys, xs = np.nonzero(samples)
    xs, ys, pixels = xs[bright_neutral], ys[bright_neutral], pixels[bright_neutral]
    selection = np.linspace(0, len(xs) - 1, min(4000, len(xs))).astype(int)
    design = np.column_stack(
        (xs[selection] / width, ys[selection] / height, np.ones(len(selection)))
    )
    values = pixels[selection]
    retained = np.ones(len(selection), dtype=bool)
    for _ in range(3):
        fit = np.linalg.lstsq(design[retained], values[retained], rcond=None)[0]
        errors = np.max(np.abs(design @ fit - values), axis=1)
        retained = errors <= max(2.0, float(np.quantile(errors, 0.85)))
    residual = float(np.quantile(np.abs(design[retained] @ fit - values[retained]), 0.95))
    if residual > 8:
        raise ValueError(f"uneven/unexplained floor texture: residual {residual:.2f}")
    background = x[..., None] / width * fit[0] + y[..., None] / height * fit[1] + fit[2]
    return np.clip(background, 225, 255), {
        "samples": int(samples.sum()),
        "bright_neutral_fraction": fraction,
        "sharp_edge_fraction": texture,
        "fit_retained_fraction": float(retained.mean()),
        "fit_residual_p95": residual,
    }


def _extract_opacity(source, background, ground):
    rgba = np.asarray(source, dtype=float)

    def linear(rgb):
        rgb = rgb / 255
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    weights = np.array([0.2126, 0.7152, 0.0722])
    ratio = np.clip(
        (linear(rgba[..., :3]) @ weights) / np.maximum(linear(background) @ weights, 1e-6), 0, 1
    )
    encoded = np.where(ratio <= 0.0031308, ratio * 12.92, 1.055 * ratio ** (1 / 2.4) - 0.055)
    noise = 2 / 255
    alpha = np.clip((1 - encoded - noise) / (1 - noise), 0, 1)
    return alpha * rgba[..., 3] / 255 * ground


def recover_shadow(
    source: Image.Image, body_mask: Image.Image, *, existing_alpha: bool
) -> tuple[Image.Image | None, dict]:
    """Return original-coordinate RGBA (or no export) and JSON-safe diagnostics.

    The caller determines whether existing alpha is usable using its normal
    matte routing. A rejected heuristic decision is distinct from invalid model
    output (ValueError). Callers must never substitute a fallback on rejection.
    """
    if source.mode != "RGBA":
        raise ValueError("shadow source must be RGBA")
    if body_mask.mode != "L" or body_mask.size != source.size:
        raise ValueError("shadow mask must be L and match the original image size")
    info = {
        "algorithm_version": ALGORITHM_VERSION,
        "decision": "rejected",
        "reason": None,
    }
    if source.width * source.height > MAX_ANALYSIS_PIXELS:
        info["reason"] = f"automatic shadow analysis is limited to {MAX_ANALYSIS_PIXELS} pixels"
        return None, info
    try:
        gate, geometry = _ground_region(body_mask)
    except ValueError as exc:
        info["reason"] = str(exc)
        return None, info
    info["geometry"] = geometry
    rgba = np.asarray(source)
    mask = np.asarray(body_mask, dtype=float) / 255
    foreground = mask >= 0.5
    components, count = ndimage.label(foreground)
    sizes = np.bincount(components.ravel())[1:]
    if count == 0 or sizes.max() / sizes.sum() < 0.95:
        info["reason"] = "fragmented/ambiguous vehicle mask"
        return None, info
    radius = max(1, round(0.01 * geometry["body_height"]))
    protected = ndimage.maximum_filter(foreground, size=2 * radius + 1)
    existing = existing_alpha
    # Only flag substantial visible pale ground, not white paint at the edge.
    pale = (gate > 0.5) & ~protected & (rgba[..., :3].min(axis=2) >= 220)
    pale_mass = float((rgba[..., 3] / 255 * pale).sum())
    info["pale_ground_alpha_mass"] = pale_mass
    info["existing_alpha"] = bool(existing)
    if existing and pale_mass < max(9, 0.005 * foreground.sum()):
        info.update(
            decision="preserved",
            reason=(
                "No substantial pale ground detected; existing alpha left untouched "
                "(not a general quality validation)"
            ),
        )
        return source.copy(), info
    try:
        background, background_info = _estimate_background(source, protected, geometry)
    except ValueError as exc:
        info["reason"] = str(exc)
        return None, info
    info["background"] = background_info
    alpha = _extract_opacity(source, background, gate)
    # Discard disconnected marks not touching the vicinity of the vehicle.
    labels, count = ndimage.label(alpha > 3 / 255)
    vicinity = ndimage.maximum_filter(foreground, size=2 * max(2, radius * 3) + 1)
    touching = np.unique(labels[vicinity])
    touching = touching[touching > 0]
    alpha *= np.isin(labels, touching)
    evidence = (alpha > 0.03) & ~protected
    coloured = np.ptp(rgba[..., :3].astype(int), axis=2) > 20
    chroma_fraction = float(coloured[evidence].mean()) if evidence.any() else 0.0
    info["coloured_shadow_fraction"] = chroma_fraction
    if chroma_fraction > 0.10:
        info["reason"] = "non-neutral ground or body-mask leakage"
        return None, info
    if not existing:
        body = Image.composite(source, Image.new("RGBA", source.size), body_mask)
    else:
        body = source.copy()
        new_alpha = rgba[..., 3] * (1 - gate + gate * mask)
        body.putalpha(Image.fromarray(np.rint(new_alpha).astype(np.uint8)))
    shadow_rgba = np.zeros_like(rgba)
    shadow_rgba[..., 3] = np.rint(alpha * 255).astype(np.uint8)
    shadow = Image.fromarray(shadow_rgba)
    result = Image.alpha_composite(shadow, body)
    body_pixels = np.asarray(body)
    assert np.array_equal(
        np.asarray(result)[body_pixels[..., 3] == 255], body_pixels[body_pixels[..., 3] == 255]
    )
    assert np.all(shadow_rgba[..., 3][rgba[..., 3] == 0] == 0)
    info.update(
        decision="candidate",
        reason="Heuristic checks passed; requires visual review, not calibrated confidence",
        soft_shadow_pixels=int(
            np.count_nonzero((shadow_rgba[..., 3] > 0) & (shadow_rgba[..., 3] < 255))
        ),
    )
    return result, info
