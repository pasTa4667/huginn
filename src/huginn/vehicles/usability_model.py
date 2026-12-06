"""Usability head on the frozen orientation encoder: features, cache, training, evaluation.

One forward pass of the orientation ResNet18 yields its unchanged orientation logits and
the ``layer4`` map (512×7×7) that the usability head reads, together with the source
image size that the 224×224 fit hides.
"""

import hashlib
import io
import json
import math
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from . import training
from .background import decode_full
from .dataset import _json, _read_bytes
from .evaluation import _reserve
from .evaluation import _wilson as wilson
from .images import MAX_BYTES
from .source import _code_provenance, _publish, _safe_absolute, _sha256
from .training import CONFIG, image_tensor
from .usability_data import LABELS, OUTPUTS, REASONS, _write_csv, write_large_sheets
from .usability_synthetic import split_variant

PREPROCESSING_VERSION = CONFIG["preprocessing"]["version"]
LAYER4 = (512, 7, 7)
SIZE_CENTER = 8.0  # log2 source size is centred here (256 px) before entering the head


def source_size(raw: bytes) -> tuple[int, int]:
    """Width and height after EXIF orientation, read from the header only."""
    with Image.open(io.BytesIO(raw)) as image:
        orientation = image.getexif().get(0x0112, 1)
        width, height = image.size
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def image_input(raw: bytes) -> tuple[torch.Tensor, tuple[int, int]]:
    """The orientation model's v1 input tensor and the source size of one encoded image."""
    return image_tensor(raw), source_size(raw)


def encode_png(image: Image.Image) -> bytes:
    """In-memory images (synthetic) take the same decode path as files: PNG bytes."""
    buffer = io.BytesIO()
    ImageOps.exif_transpose(image).save(buffer, format="PNG")
    return buffer.getvalue()


def freeze(encoder: nn.Module) -> nn.Module:
    """Eval mode and no gradients: the orientation encoder is never trained here."""
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder


def encode(encoder: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``layer4`` map and orientation logits from one pass, op for op as ResNet.forward."""
    h = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
    h = encoder.layer4(encoder.layer3(encoder.layer2(encoder.layer1(h))))
    logits = encoder.fc(torch.flatten(encoder.avgpool(h), 1))
    return h, logits


class UsabilityHead(nn.Module):
    """layer4 → 1×1 conv → ReLU → [avg ‖ max] ‖ log2 size → dropout → linear → 6 logits."""

    def __init__(self, channels: int = 512, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden + 2, len(OUTPUTS))

    def forward(self, layer4: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.reduce(layer4))
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        sizes = torch.log2(size.float()) - SIZE_CENTER
        return self.out(self.dropout(torch.cat([pooled, sizes], dim=1)))


class UsabilityModel(nn.Module):
    """Frozen orientation encoder plus usability head: one forward, two answers."""

    def __init__(self, encoder: nn.Module, head: UsabilityHead):
        super().__init__()
        self.encoder, self.head = freeze(encoder), head

    def forward(self, x: torch.Tensor, size: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        layer4, orientation = encode(self.encoder, x)
        return orientation, self.head(layer4, size)


class FeatureCache:
    """layer4 maps (float16) and source sizes per image hash, encoder and preprocessing.

    ``root/<encoder sha256[:16]>-p<preprocessing version>/<image sha256>.npz``.
    """

    def __init__(self, root: str | Path, encoder: nn.Module, encoder_sha256: str):
        self.encoder = freeze(encoder)
        self.directory = Path(root) / f"{encoder_sha256[:16]}-p{PREPROCESSING_VERSION}"

    def path(self, sha256: str) -> Path:
        return self.directory / f"{sha256}.npz"

    @torch.inference_mode()
    def features(self, items, batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
        """Features and sizes for ``items`` of ``(sha256, raw bytes or None if cached)``."""
        missing = [(sha, raw) for sha, raw in items if not self.path(sha).exists()]
        self.directory.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            inputs = [image_input(raw) for _, raw in chunk]
            layer4, _ = encode(self.encoder, torch.stack([x for x, _ in inputs]))
            for (sha, _), (_, size), value in zip(chunk, inputs, layer4, strict=True):
                staged = self.path(sha).with_suffix(f".{os.getpid()}.tmp.npz")
                np.savez(staged, layer4=value.half().numpy(), size=np.array(size, np.int64))
                staged.replace(self.path(sha))
        maps, sizes = [], []
        for sha, _ in items:
            with np.load(self.path(sha)) as stored:
                maps.append(torch.from_numpy(stored["layer4"]))
                sizes.append(torch.from_numpy(stored["size"]))
        return torch.stack(maps), torch.stack(sizes)


def targets(label: str, reasons: list[str]) -> list[float]:
    """Multi-label target over OUTPUTS; ``other`` only sets the overall ``unusable``."""
    unusable = label == "unusable"
    return [float(reason in reasons) for reason in OUTPUTS[:-1]] + [float(unusable)]


def fit_head(
    features: torch.Tensor,
    sizes: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    validation=None,
    head: UsabilityHead | None = None,
) -> tuple[UsabilityHead, list[dict]]:
    """Seeded AdamW/BCE training on cached features; returns the head and loss history.

    With ``validation=(features, sizes, labels)`` the head of the epoch with the lowest
    validation loss is returned.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not len(labels) or (validation is not None and not len(validation[2])):
        raise ValueError("training and validation splits must not be empty")
    torch.manual_seed(seed)
    head = head or UsabilityHead(channels=features.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(features[index].float(), sizes[index]), labels[index]
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        entry = {"epoch": epoch, "train_loss": total / len(labels)}
        if validation is not None:
            entry["validation_loss"] = loss_of(head, *validation)
            if best is None or entry["validation_loss"] < best[0]:
                best = (entry["validation_loss"], epoch, _copy_state(head))
        history.append(entry)
    if best is not None:
        head.load_state_dict(best[2])
    return head.eval(), history


def _copy_state(module: nn.Module) -> dict:
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


@torch.inference_mode()
def scores(head: UsabilityHead, features, sizes, batch_size: int = 256) -> torch.Tensor:
    """Sigmoid scores over OUTPUTS for cached features."""
    head.eval()
    parts = [
        torch.sigmoid(head(features[i : i + batch_size].float(), sizes[i : i + batch_size]))
        for i in range(0, len(features), batch_size)
    ]
    return torch.cat(parts) if parts else torch.empty(0, len(OUTPUTS))


@torch.inference_mode()
def loss_of(head: UsabilityHead, features, sizes, labels) -> float:
    head.eval()
    logits = head(features.float(), sizes)
    return nn.functional.binary_cross_entropy_with_logits(logits, labels).item()


def choose_threshold(scores: list[float], usable: list[bool], max_rejection: float) -> float:
    """Lowest threshold whose false-rejection rate on usable images stays within bound.

    A score at or above the threshold rejects. Ties at the boundary stay accepted.
    """
    if not 0 <= max_rejection <= 1:
        raise ValueError("max_rejection must be between 0 and 1")
    usable_scores = sorted(s for s, ok in zip(scores, usable, strict=True) if ok)
    if not usable_scores:
        return 0.5
    allowed = math.floor(max_rejection * len(usable_scores) + 1e-9)
    if allowed >= len(usable_scores):
        return 0.0
    return usable_scores[len(usable_scores) - allowed - 1] + 1e-6


def _checked_json(directory: Path, name: str, expected: str):
    raw = _read_bytes(directory, name)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{name} checksum mismatch")
    return json.loads(raw)


def _cached_split(cache, dataset, synthetic, examples, items, split):
    """Verify images even on cache hits; never open a test image during training."""
    real = [
        dict(e, kind="real", file="images/" + e["name"]) for e in examples if e["split"] == split
    ]
    generated = [dict(i, kind="synthetic", label="unusable") for i in items if i["split"] == split]
    usable_sources = {e["sha256"] for e in real if e["label"] == "usable"}
    for item in generated:
        if item["variant"] != split_variant(split) or not set(item["sources"]) <= usable_sources:
            raise ValueError(f"synthetic variant/source split mismatch: {item['id']}")
    rows = real + generated
    if not real or not generated:
        raise ValueError(f"empty real or synthetic {split} split")
    inputs = []
    for row in rows:
        label, reasons = row["label"], row["reasons"]
        if (
            label not in ("usable", "unusable")
            or not set(reasons) <= set((*REASONS, "other"))
            or (label == "unusable") != bool(reasons)
        ):
            raise ValueError("invalid usability label/reasons")
        root = dataset if row["kind"] == "real" else synthetic
        raw = _read_bytes(root, row["file"], MAX_BYTES)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"image checksum mismatch: {row['file']}")
        inputs.append((row["sha256"], None if cache.path(row["sha256"]).exists() else raw))
    print(f"Caching {split}: {len(real)} real + {len(generated)} synthetic", flush=True)
    features, sizes = cache.features(inputs)
    labels = torch.tensor([targets(r["label"], r["reasons"]) for r in rows])
    return (features, sizes, labels), rows


def _rate(rejected: list[bool], mask: list[bool]) -> dict:
    """Rejected share of the masked rows, with a Wilson 95% interval."""
    total = sum(mask)
    hits = sum(hit and selected for hit, selected in zip(rejected, mask, strict=True))
    return {
        "rejected": hits,
        "total": total,
        "rate": hits / total if total else None,
        "wilson95": wilson(hits, total),
    }


def _validation_summary(values, rows, threshold):
    rejected = [s >= threshold for s in values]
    return {
        "threshold": threshold,
        "false_rejection": _rate(
            rejected, [r["kind"] == "real" and r["label"] == "usable" for r in rows]
        ),
        "recall_real": _rate(
            rejected, [r["kind"] == "real" and r["label"] == "unusable" for r in rows]
        ),
        "recall_with_synthetic": _rate(rejected, [r["label"] == "unusable" for r in rows]),
        "recall_per_reason": {
            reason: _rate(rejected, [reason in r["reasons"] for r in rows]) for reason in REASONS
        },
    }


def _check_outputs(outputs: tuple[Path, ...], inputs: tuple[Path, ...]) -> None:
    """Outputs never overlap inputs or each other, nor sit inside a published artifact."""
    overlap = lambda a, b: a == b or a in b.parents or b in a.parents  # noqa: E731
    for index, output in enumerate(outputs):
        for source in inputs:
            if overlap(output, source):
                raise ValueError(f"input and output trees overlap: {source}")
        if any(overlap(output, other) for other in outputs[index + 1 :]):
            raise ValueError("output trees overlap")
        if any((p / "manifest.json").exists() for p in (output, *output.parents)):
            raise ValueError("output inside an existing artifact")


def train_head(
    dataset: str | Path,
    synthetic: str | Path,
    orientation_run: str | Path,
    *,
    output_root: str | Path = "data/vehicles/usability/runs",
    cache_root: str | Path = "data/vehicles/usability/features",
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> Path:
    """Publish a CPU head selected by validation BCE, with a validation-only threshold.

    Inputs are frozen artifacts; only train/validation images are read. The run stores
    head.pt, config.json, history.json and a checksummed manifest, referencing (never
    copying) the orientation weights. Reject scores >= the stored threshold. False
    rejection is calibrated on real validation usable images only, at <= 0.5%.
    """
    if epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive and finite")
    dataset, synthetic, orientation_run = map(_safe_absolute, (dataset, synthetic, orientation_run))
    root, cache_root = map(_safe_absolute, (output_root, cache_root))
    _check_outputs((root, cache_root), (dataset, synthetic, orientation_run))

    real_manifest = json.loads(_read_bytes(dataset, "manifest.json"))
    synthetic_manifest = json.loads(_read_bytes(synthetic, "manifest.json"))
    if (
        real_manifest["kind"] != "usability-dataset"
        or synthetic_manifest["kind"] != "usability-synthetic"
        or synthetic_manifest["dataset_id"] != real_manifest["dataset_id"]
        or synthetic_manifest["examples_sha256"] != real_manifest["examples_sha256"]
    ):
        raise ValueError("incompatible real and synthetic datasets")
    examples = _checked_json(dataset, "examples.json", real_manifest["examples_sha256"])
    items = _checked_json(synthetic, "items.json", synthetic_manifest["items_sha256"])
    encoder, orientation_manifest = training.load_run(orientation_run)
    encoder = freeze(encoder.cpu())
    encoder_sha = orientation_manifest["file_sha256"]["model.pt"]
    if _sha256(orientation_run / "model.pt") != encoder_sha:
        raise ValueError("orientation model checksum mismatch")
    cache = FeatureCache(cache_root, encoder, encoder_sha)
    train, train_rows = _cached_split(cache, dataset, synthetic, examples, items, "train")
    validation, validation_rows = _cached_split(
        cache, dataset, synthetic, examples, items, "validation"
    )
    usable = [r["kind"] == "real" and r["label"] == "usable" for r in validation_rows]
    if not any(usable):
        raise ValueError("threshold selection requires real validation usable images")
    head, history = fit_head(
        *train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        validation=validation,
    )
    for entry in history:
        print(json.dumps(entry, allow_nan=False), flush=True)
    best = min(history, key=lambda h: h["validation_loss"])
    values = scores(head, *validation[:2])[:, -1].tolist()
    threshold = choose_threshold(values, usable, 0.005)
    if _sha256(orientation_run / "model.pt") != encoder_sha:
        raise ValueError("orientation weights changed during training")
    config = {
        "format_version": 1,
        "architecture": {
            "channels": 512,
            "hidden": 128,
            "dropout": 0.2,
            "size_center": SIZE_CENTER,
        },
        "reasons": list(REASONS),
        "outputs": list(OUTPUTS),
        "preprocessing": CONFIG["preprocessing"],
        "orientation_run_path": str(orientation_run),
        "orientation_run_id": orientation_manifest["run_id"],
        "orientation_model_sha256": encoder_sha,
        "threshold": threshold,
        "max_false_rejection": 0.005,
    }
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    lock = Path(__file__).resolve().parents[3] / "uv.lock"
    if not lock.is_file():
        lock = Path.cwd() / "uv.lock"
    lock_sha = _sha256(lock)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".train-", dir=root) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        torch.save(head.state_dict(), staged / "head.pt")
        _json(staged / "config.json", config)
        _json(staged / "history.json", history)
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "kind": "usability-run",
                "run_id": run_id,
                "created_at": now.isoformat(),
                "dataset_path": str(dataset),
                "dataset_id": real_manifest["dataset_id"],
                "dataset_manifest_sha256": _sha256(dataset / "manifest.json"),
                "synthetic_path": str(synthetic),
                "synthetic_id": synthetic_manifest["synthetic_id"],
                "synthetic_manifest_sha256": _sha256(synthetic / "manifest.json"),
                "orientation_run_path": str(orientation_run),
                "orientation_run_id": orientation_manifest["run_id"],
                "orientation_manifest_sha256": _sha256(orientation_run / "manifest.json"),
                "orientation_model_sha256": encoder_sha,
                "selected_epoch": best["epoch"],
                "selected_validation_loss": best["validation_loss"],
                "selection": "minimum BCE over real + held-out synthetic validation",
                "settings": {
                    "seed": seed,
                    "device": "cpu",
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "optimizer": "AdamW",
                    "weight_decay": 0.01,
                    "criterion": "unweighted BCEWithLogits over OUTPUTS",
                },
                "counts": {
                    split: {
                        kind: sum(r["kind"] == kind for r in rows) for kind in ("real", "synthetic")
                    }
                    for split, rows in (("train", train_rows), ("validation", validation_rows))
                },
                "validation": _validation_summary(values, validation_rows, threshold),
                "environment": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "threads": torch.get_num_threads(),
                },
                "uv_lock_sha256": lock_sha,
                **_code_provenance(),
                "file_sha256": {
                    name: _sha256(staged / name)
                    for name in ("head.pt", "config.json", "history.json")
                },
            },
        )
        destination = root / run_id
        _publish(staged, destination)
    return destination


# --- evaluation ------------------------------------------------------------------------

FALSE_REJECTION_BAR = 0.01  # test bar on real usable images (SPEC)
RECALL_BAR = 0.75  # test bar on real + held-out synthetic unusable images (SPEC)
KINDS = ("real", "synthetic")


def usability_metrics(rows: list[dict], rejected: list[bool]) -> dict:
    """False rejection (real usable), recall (all, real, synthetic, per reason), confusion.

    ``rows`` carry ``kind`` (real|synthetic), ``label`` and ``reasons``; ``rejected`` is the
    decision per row. Every rate has a Wilson 95% interval.
    """

    def unusable(kind):
        return [r["label"] == "unusable" and kind in ("all", r["kind"]) for r in rows]

    return {
        "false_rejection": _rate(
            rejected, [r["kind"] == "real" and r["label"] == "usable" for r in rows]
        ),
        "recall": _rate(rejected, unusable("all")),
        "recall_real": _rate(rejected, unusable("real")),
        "recall_synthetic": _rate(rejected, unusable("synthetic")),
        "recall_per_reason": {
            reason: {
                kind: _rate(
                    rejected,
                    [reason in r["reasons"] and kind in ("all", r["kind"]) for r in rows],
                )
                for kind in (*KINDS, "all")
            }
            for reason in REASONS
        },
        "confusion": {
            kind: {
                f"{truth}->{decision}": sum(
                    r["kind"] == kind and r["label"] == truth and (decision == "unusable") == hit
                    for r, hit in zip(rows, rejected, strict=True)
                )
                for truth in LABELS
                for decision in LABELS
            }
            for kind in KINDS
        },
    }


def bars(metrics: dict) -> dict:
    """Pass or fail against the SPEC bars (point estimates); undefined rates fail."""
    false_rejection, recall = metrics["false_rejection"]["rate"], metrics["recall"]["rate"]
    result = {
        "false_rejection": {
            "value": false_rejection,
            "bar": FALSE_REJECTION_BAR,
            "rule": "<= bar, real usable images",
            "pass": false_rejection is not None and false_rejection <= FALSE_REJECTION_BAR,
        },
        "recall": {
            "value": recall,
            "bar": RECALL_BAR,
            "rule": ">= bar, real + held-out synthetic unusable images",
            "pass": recall is not None and recall >= RECALL_BAR,
        },
    }
    result["pass"] = result["false_rejection"]["pass"] and result["recall"]["pass"]
    return result


def load_usability_run(run: str | Path) -> tuple[dict, dict, UsabilityHead, nn.Module]:
    """Checksum-verified run manifest, config, head (eval) and frozen orientation encoder."""
    run = _safe_absolute(run)
    manifest = json.loads(_read_bytes(run, "manifest.json"))
    if manifest.get("kind") != "usability-run":
        raise ValueError("not a usability run")
    for name, expected in manifest["file_sha256"].items():
        if _sha256(run / name) != expected:
            raise ValueError(f"run file checksum mismatch: {name}")
    config = json.loads(_read_bytes(run, "config.json"))
    architecture = config["architecture"]
    if (
        tuple(config["outputs"]) != OUTPUTS
        or config["preprocessing"] != CONFIG["preprocessing"]
        or architecture["size_center"] != SIZE_CENTER
    ):
        raise ValueError("run config does not match this code (outputs/preprocessing)")
    head = UsabilityHead(architecture["channels"], architecture["hidden"], architecture["dropout"])
    head.load_state_dict(torch.load(run / "head.pt", map_location="cpu", weights_only=True))
    orientation_run = _safe_absolute(config["orientation_run_path"])
    encoder, _ = training.load_run(orientation_run)
    if _sha256(orientation_run / "model.pt") != config["orientation_model_sha256"]:
        raise ValueError("orientation model checksum mismatch")
    return manifest, config, head.eval(), freeze(encoder.cpu())


def _error_sheets(directory: Path, rows: list[dict], dataset: Path, synthetic: Path) -> None:
    """False rejections and misses, one per row on dark and light, worst first."""

    def label(row):
        reason = max(REASONS, key=lambda r: row[f"score_{r}"])
        truth = " ".join(row["reasons"]) or "usable"
        return (
            f"{row['name']}  {row['kind']}  truth: {truth}  unusable {row['score_unusable']:.3f}"
            f"  top: {reason} {row[f'score_{reason}']:.2f}"
        )

    def image(row):
        raw = _read_bytes(dataset if row["kind"] == "real" else synthetic, row["file"], MAX_BYTES)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"image checksum mismatch: {row['file']}")
        return decode_full(raw).convert("RGBA")

    false_rejections = sorted(
        (r for r in rows if r["label"] == "usable" and r["rejected"]),
        key=lambda r: -r["score_unusable"],
    )
    misses = sorted(
        (r for r in rows if r["label"] == "unusable" and not r["rejected"]),
        key=lambda r: (r["kind"] != "real", r["score_unusable"]),
    )
    for name, selected in (("false-rejections", false_rejections), ("misses", misses)):
        write_large_sheets([(label(r), image(r)) for r in selected], directory / name)


def evaluate(
    run: str | Path,
    *,
    split: str = "validation",
    approve_final_test: bool = False,
    output_root: str | Path = "data/vehicles/usability/reports",
    cache_root: str | Path = "data/vehicles/usability/features",
) -> Path:
    """Publish one report of a usability run on validation (repeatable) or test (once).

    Real and held-out synthetic images of the split are scored at the run's validation
    threshold. The report has false rejection, recall (overall, real-only, synthetic,
    per reason) with Wilson intervals, confusion counts, the detector-rule baseline on
    the same real images, pass/fail against the SPEC bars and error sheets. A test
    evaluation needs ``approve_final_test`` and reserves the dataset's ledger entry
    (``<datasets root>/.final-test-evaluations/<dataset id>.json``) before inference;
    a second test use fails.
    """
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    if split == "test" and not approve_final_test:
        raise ValueError("the test split needs --approve-final-test (one use per dataset)")
    run = _safe_absolute(run)
    manifest, config, head, encoder = load_usability_run(run)
    dataset, synthetic = map(_safe_absolute, (manifest["dataset_path"], manifest["synthetic_path"]))
    orientation_run = _safe_absolute(config["orientation_run_path"])
    for root, key in ((dataset, "dataset"), (synthetic, "synthetic")):
        if _sha256(root / "manifest.json") != manifest[f"{key}_manifest_sha256"]:
            raise ValueError(f"{key} manifest mismatch with the run")
    real_manifest = json.loads(_read_bytes(dataset, "manifest.json"))
    synthetic_manifest = json.loads(_read_bytes(synthetic, "manifest.json"))
    examples = _checked_json(dataset, "examples.json", real_manifest["examples_sha256"])
    items = _checked_json(synthetic, "items.json", synthetic_manifest["items_sha256"])
    ledger = dataset.parent / ".final-test-evaluations"
    root, cache_root = map(_safe_absolute, (output_root, cache_root))
    _check_outputs((root, cache_root), (dataset, synthetic, run, orientation_run, ledger))

    threshold = config["threshold"]
    cache = FeatureCache(cache_root, encoder, config["orientation_model_sha256"])
    now = datetime.now(UTC)
    report_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    destination = root / report_id
    provenance = {
        "format_version": 1,
        "kind": "usability-report",
        "report_id": report_id,
        "created_at": now.isoformat(),
        "split": split,
        "run_path": str(run),
        "run_id": manifest["run_id"],
        "run_manifest_sha256": _sha256(run / "manifest.json"),
        "dataset_id": real_manifest["dataset_id"],
        "dataset_manifest_sha256": manifest["dataset_manifest_sha256"],
        "synthetic_id": synthetic_manifest["synthetic_id"],
        "synthetic_manifest_sha256": manifest["synthetic_manifest_sha256"],
        "threshold": threshold,
        "approvals": {"final_test": split == "test", "basis": "caller attestation"},
    }
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluate-", dir=root) as temporary:
        staged = Path(temporary) / "report"
        staged.mkdir()
        if split == "test":
            record = {"report_path": str(destination), **provenance}
            _reserve(ledger, real_manifest["dataset_id"], record)
        (features, sizes, _), rows = _cached_split(
            cache, dataset, synthetic, examples, items, split
        )
        values = scores(head, features, sizes).tolist()
        rejected = [v[-1] >= threshold for v in values]
        real = [r for r in rows if r["kind"] == "real"]
        baseline_rejected = [bool(set(r["mining_flags"]) & set(REASONS)) for r in real]
        baseline = iter(baseline_rejected)
        predictions = [
            {
                "name": r.get("name") or r["id"],
                "kind": r["kind"],
                "file": r["file"],
                "sha256": r["sha256"],
                "label": r["label"],
                "reasons": r["reasons"],
                **{f"score_{o}": s for o, s in zip(OUTPUTS, v, strict=True)},
                "rejected": hit,
                "baseline_rejected": next(baseline) if r["kind"] == "real" else "",
            }
            for r, v, hit in zip(rows, values, rejected, strict=True)
        ]
        metrics = usability_metrics(rows, rejected)
        missing = [
            reason
            for reason, counts in metrics["recall_per_reason"].items()
            if not counts["real"]["total"]
        ]
        _json(
            staged / "report.json",
            {
                "split": split,
                "run_id": manifest["run_id"],
                "dataset_id": real_manifest["dataset_id"],
                "synthetic_id": synthetic_manifest["synthetic_id"],
                "threshold": threshold,
                "threshold_rule": "reject at score >= threshold; chosen on validation for "
                f"<= {config['max_false_rejection']:.1%} false rejection of real usable",
                "counts": {kind: sum(r["kind"] == kind for r in rows) for kind in KINDS},
                "metrics": metrics,
                "bars": bars(metrics),
                "baseline": usability_metrics(real, baseline_rejected),
                "baseline_rule": "reject when the frozen dataset's mining flags contain a "
                f"reason ({', '.join(REASONS)}); review-only flags never reject",
                "warnings": [
                    f"no real {reason} images in {split}: its recall is synthetic-only"
                    for reason in missing
                ],
                "limitations": [
                    "Real unusable images were found mostly through the mining rules, so the "
                    "baseline's real recall is biased upward.",
                    "Synthetic positives use held-out recipe variants but can be easier or "
                    "harder than real ones; real-only recall is reported separately.",
                    "Wilson 95% intervals ignore grouping (shared synthetic sources).",
                    "Epoch and threshold were selected on validation, so validation numbers "
                    "are optimistic.",
                ],
            },
        )
        _write_csv(
            staged / "predictions.csv",
            tuple(predictions[0]),
            [dict(p, reasons=" ".join(p["reasons"])) for p in predictions],
        )
        _error_sheets(staged / "errors", predictions, dataset, synthetic)
        files = sorted(p for p in staged.rglob("*") if p.is_file())
        _json(
            staged / "manifest.json",
            {
                **provenance,
                "ledger": str(ledger / f"{real_manifest['dataset_id']}.json")
                if split == "test"
                else None,
                **_code_provenance(),
                "file_sha256": {p.relative_to(staged).as_posix(): _sha256(p) for p in files},
            },
        )
        _publish(staged, destination)
    return destination


# --- predict ---------------------------------------------------------------------------


@torch.inference_mode()
def predict(run: str | Path, image: str | Path) -> dict:
    """Orientation and usability of one local image from one CPU encoder pass; no writes.

    Returns strict JSON-compatible data::

        {
          "image": "/abs/path.jpg",
          "run_id": "<usability run id>",
          "orientation": {            # identical to `vehicles predict` without "image"
            "run_id": "<orientation run id>",
            "label": "left" | "right" | "unknown",
            "scores": {"left": float, "right": float},
            "reason": "model_class" | "low_confidence" | "score_tie"
          },
          "usability": {
            "decision": "usable" | "unusable",   # unusable when unusable_score >= threshold
            "unusable_score": float,             # sigmoid, 0..1
            "threshold": float,                  # chosen on validation
            "reason_scores": {"multiple_vehicles": float, "no_vehicle": float,
                              "cut_off": float, "too_small": float, "artifacts": float}
          }
        }

    Invalid, oversized or multiframe images raise ``ValueError``; missing files ``OSError``.
    """
    manifest, config, head, encoder = load_usability_run(run)
    path = _safe_absolute(image)
    raw = _read_bytes(path.parent, path.name, MAX_BYTES)
    x, size = image_input(raw)  # decodes (and validates) before reading the header size
    logits, usability = UsabilityModel(encoder, head)(x.unsqueeze(0), torch.tensor([size]))
    orientation = logits.softmax(dim=1)[0].tolist()
    values = torch.sigmoid(usability)[0].tolist()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite usability scores")
    label, reason = training.decide(orientation)
    threshold, unusable = config["threshold"], values[OUTPUTS.index("unusable")]
    return {
        "image": str(path),
        "run_id": manifest["run_id"],
        "orientation": {
            "run_id": config["orientation_run_id"],
            "label": label,
            "scores": dict(zip(training.CLASS_ORDER, orientation, strict=True)),
            "reason": reason,
        },
        "usability": {
            "decision": "unusable" if unusable >= threshold else "usable",
            "unusable_score": unusable,
            "threshold": threshold,
            "reason_scores": dict(zip(REASONS, values[: len(REASONS)], strict=True)),
        },
    }
