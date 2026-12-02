"""Checkpoint-B training and self-contained, CPU-only vehicle prediction."""

import hashlib
import io
import json
import math
import pickle
import platform
import re
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import PIL
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, to_tensor

from .dataset import CLASS_ORDER, _json, _read_bytes, load_dataset
from .images import MAX_BYTES, decode_image
from .source import _code_provenance, _publish, _safe_absolute, _sha256

WEIGHT = ResNet18_Weights.IMAGENET1K_V1
WEIGHT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
CONFIG = {
    "format_version": 1,
    "architecture": "resnet18",
    "class_order": list(CLASS_ORDER),
    "threshold": 0.60,
    "preprocessing": {
        "version": 1,
        "exif_transpose": True,
        "mode": "RGB",
        "alpha_background": "white",
        "resize": "fit_and_white_pad",
        "interpolation": "lanczos",
        "size": [224, 224],
        "scale": "uint8 / 255",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
}
INITIALIZATION = dict(
    identifier="ResNet18_Weights.IMAGENET1K_V1", url=WEIGHT.url, sha256=WEIGHT_SHA
)
SETTINGS = dict(
    seed=42,
    device="cpu",
    batch_size=32,
    drop_last=False,
    optimizer="AdamW",
    weight_decay=0.01,
    criterion="unweighted cross_entropy",
    augmentation=False,
)
LIMITS = {"config.json": 8192, "history.json": 65536, "model.pt": 64 * 1024 * 1024}


def image_tensor(raw: bytes) -> torch.Tensor:
    """Apply the fixed v1 contract to a bounded image, identically on all paths."""
    spec = CONFIG["preprocessing"]
    return normalize(to_tensor(decode_image(raw)), spec["mean"], spec["std"])


def _empty_model() -> nn.Module:
    return resnet18(weights=None, num_classes=len(CLASS_ORDER))


def _initial_model() -> nn.Module:
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    filename = WEIGHT.url.rsplit("/", 1)[1]
    if not (cache / filename).exists():
        # Download into a temporary file; never expose a partially populated cache.
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            downloaded = Path(tmp) / filename
            torch.hub.download_url_to_file(WEIGHT.url, str(downloaded), hash_prefix=WEIGHT_SHA)
            try:
                (cache / filename).hardlink_to(downloaded)
            except FileExistsError:
                pass
    raw = _read_bytes(cache, filename, LIMITS["model.pt"])
    if hashlib.sha256(raw).hexdigest() != WEIGHT_SHA:
        raise ValueError("pretrained weight checksum mismatch")
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_ORDER))
    return model


class _Split:
    def __init__(self, root, rows):
        self.root, self.rows = root, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        raw = _read_bytes(self.root, "images/" + row["path"], MAX_BYTES)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("training image checksum mismatch")
        return image_tensor(raw), CLASS_ORDER.index(row["label"])


@torch.inference_mode()
def _validation_loss(model, loader):
    model.eval()
    total = 0.0
    count = 0
    for x, y in loader:
        total += nn.functional.cross_entropy(model(x), y, reduction="sum").item()
        count += len(y)
    if not count or not math.isfinite(total):
        raise ValueError("empty or nonfinite validation loss")
    return total / count


def _train_epoch(model, batches, optimizer):
    total = 0.0
    count = 0
    steps = 0
    for x, y in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite train loss")
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        if any(g is None for g in grads) or not torch.isfinite(nn.utils.get_total_norm(grads)):
            raise ValueError("missing or nonfinite gradients")
        optimizer.step()
        steps += 1
        total += loss.item() * len(y)
        count += len(y)
    return total / count, steps


def train_dataset(
    dataset: str | Path,
    *,
    approve_checkpoint_b: bool = False,
    smoke_steps: int | None = None,
    output_root: str | Path = "data/vehicles/runs",
) -> Path:
    """Publish either an unselected two-update smoke run or the best of ten epochs."""
    if not approve_checkpoint_b:
        raise ValueError("checkpoint B approval required")
    if smoke_steps not in (None, 2):
        raise ValueError("smoke mode requires exactly two steps")
    root, directory = _safe_absolute(output_root), _safe_absolute(dataset)
    if root == directory or directory in root.parents or root in directory.parents:
        raise ValueError("dataset and run output trees overlap")
    if any((parent / "manifest.json").exists() for parent in (root, *root.parents)):
        raise ValueError("run output inside an existing artifact")
    dataset_hash = hashlib.sha256(_read_bytes(directory, "manifest.json")).hexdigest()
    data = load_dataset(directory)
    if hashlib.sha256(_read_bytes(directory, "manifest.json")).hexdigest() != dataset_hash:
        raise ValueError("dataset manifest changed during verification")
    by_id = {r["image_id"]: r for r in data["examples"]}

    def split(name):
        return _Split(directory, [by_id[i] for i in data["splits"][name]])

    lock = Path(__file__).resolve().parents[3] / "uv.lock"
    if not lock.is_file():  # Wheel install: run from the locked project directory.
        lock = Path.cwd() / "uv.lock"
    if not lock.is_file():
        raise ValueError("training requires the project uv.lock for provenance")
    lock_hash = _sha256(lock)
    generator = torch.Generator().manual_seed(42)
    train = DataLoader(split("train"), batch_size=32, shuffle=True, generator=generator)
    validation = None if smoke_steps else DataLoader(split("validation"), batch_size=32)
    torch.manual_seed(42)
    model = _initial_model().cpu()
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".train-", dir=root) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        history = []
        best = None
        steps = 0
        for epoch in range(1, 2 if smoke_steps else 11):
            head = epoch <= 5
            stage_name = "head_only" if head else "full"
            lr = 0.001 if head else 0.0001
            if epoch in (1, 6):
                model.requires_grad_(not head)
                model.fc.requires_grad_(True)
                optimizer = torch.optim.AdamW(
                    (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.01
                )
            model.train(not head)
            model.fc.train()
            before = model.fc.weight.detach().clone()
            batches = islice((b for _ in range(2) for b in train), 2) if smoke_steps else train
            loss, n = _train_epoch(model, batches, optimizer)
            steps += n
            if torch.equal(before, model.fc.weight):
                raise ValueError("no head parameter update")
            model.eval()
            val = None if smoke_steps else _validation_loss(model, validation)
            entry = dict(
                epoch=epoch,
                stage=stage_name,
                steps=n,
                learning_rate=lr,
                optimizer_reset=epoch == 6,
                train_loss=loss,
                validation_loss=val,
            )
            history.append(entry)
            print(json.dumps(entry, allow_nan=False), flush=True)
            if smoke_steps or best is None or val < best["validation_loss"]:
                torch.save(model.state_dict(), stage / "model.pt")
                best = None if smoke_steps else entry
        _json(stage / "history.json", history)
        _json(stage / "config.json", CONFIG)
        _json(
            stage / "manifest.json",
            dict(
                format_version=1,
                run_id=run_id,
                created_at=now.isoformat(),
                status="smoke" if smoke_steps else "selected",
                checkpoint_b_approved=True,
                dataset_path=str(directory),
                dataset_id=data["manifest"]["dataset_id"],
                dataset_manifest_sha256=dataset_hash,
                initialization=INITIALIZATION,
                class_order=list(CLASS_ORDER),
                threshold=CONFIG["threshold"],
                steps=steps,
                selected_epoch=best["epoch"] if best else None,
                selected_stage=best["stage"] if best else None,
                selected_validation_loss=best["validation_loss"] if best else None,
                settings=SETTINGS,
                environment=dict(
                    python=platform.python_version(),
                    torch=torch.__version__,
                    torchvision=torchvision.__version__,
                    pillow=PIL.__version__,
                    threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                ),
                uv_lock_sha256=lock_hash,
                **_code_provenance(),
                file_sha256={name: _sha256(stage / name) for name in LIMITS},
            ),
        )
        destination = root / run_id
        _publish(stage, destination)
    return destination


def _strict_json(raw):
    def reject(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(raw, parse_constant=reject)


def _check_provenance(manifest):
    env = manifest["environment"]
    if not (
        manifest["initialization"] == INITIALIZATION
        and manifest["settings"] == SETTINGS
        and re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-[0-9a-f]{32}", manifest["run_id"])
        and all(
            re.fullmatch(r"[0-9a-f]{64}", manifest[k])
            for k in ("uv_lock_sha256", "dataset_manifest_sha256")
        )
        and isinstance(manifest["dataset_id"], str)
        and manifest["dataset_id"]
        and Path(manifest["dataset_path"]).is_absolute()
        and datetime.fromisoformat(manifest["created_at"]).tzinfo is not None
        and (
            manifest["code_revision"] is None
            or re.fullmatch("[0-9a-f]{40,64}", manifest["code_revision"])
        )
        and (manifest["code_dirty"] is None or type(manifest["code_dirty"]) is bool)
        and all(
            isinstance(env[k], str) and env[k] for k in ("python", "torch", "torchvision", "pillow")
        )
        and all(type(env[k]) is int and env[k] > 0 for k in ("threads", "interop_threads"))
        and type(env["deterministic_algorithms"]) is bool
    ):
        raise ValueError("invalid run provenance")


def load_run(run: str | Path) -> tuple[nn.Module, dict]:
    """Load only a complete selected v1 run; never consult a dataset or weight cache."""
    root = _safe_absolute(run)
    if {p.name for p in root.iterdir()} != set(LIMITS) | {"manifest.json"}:
        raise ValueError("unexpected or missing run files")
    manifest = _strict_json(_read_bytes(root, "manifest.json", 65536))
    try:
        if manifest["status"] != "selected":
            raise ValueError("smoke/unselected run")
        if (
            manifest["format_version"] != 1
            or manifest["class_order"] != list(CLASS_ORDER)
            or manifest["threshold"] != CONFIG["threshold"]
            or not isinstance(manifest["run_id"], str)
            or manifest["checkpoint_b_approved"] is not True
            or set(manifest["file_sha256"]) != set(LIMITS)
        ):
            raise ValueError("incompatible run manifest")
        _check_provenance(manifest)
        payload = {}
        for name, limit in LIMITS.items():
            raw = _read_bytes(root, name, limit)
            if hashlib.sha256(raw).hexdigest() != manifest["file_sha256"][name]:
                raise ValueError(f"run checksum mismatch: {name}")
            payload[name] = raw
        if _strict_json(payload["config.json"]) != CONFIG:
            raise ValueError("unsupported run config")
        history = _strict_json(payload["history.json"])
        if len(history) != 10 or any(
            r["epoch"] != i
            or r["stage"] != ("head_only" if i <= 5 else "full")
            or not math.isfinite(r["validation_loss"])
            or not math.isfinite(r["train_loss"])
            or type(r["steps"]) is not int
            or r["steps"] < 1
            or r["learning_rate"] != (0.001 if i <= 5 else 0.0001)
            or r["optimizer_reset"] is not (i == 6)
            for i, r in enumerate(history, 1)
        ):
            raise ValueError("incompatible training history")
        best = min(history, key=lambda r: r["validation_loss"])
        if (
            manifest["selected_epoch"] != best["epoch"]
            or manifest["selected_stage"] != best["stage"]
            or manifest["selected_validation_loss"] != best["validation_loss"]
            or manifest["steps"] != sum(r["steps"] for r in history)
        ):
            raise ValueError("invalid selection metadata")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid run schema") from exc
    model = _empty_model()
    try:
        state = torch.load(io.BytesIO(payload["model.pt"]), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, TypeError) as exc:
        raise ValueError("invalid model state dictionary") from exc
    return model.eval(), manifest


ABSTAIN = "unknown"


def decide(scores: list[float]) -> tuple[str, str]:
    """Answer a direction or abstain; "unknown" is never a trained class.

    Ties abstain before the threshold check; equality at the fixed threshold passes.
    """
    if (
        len(scores) != len(CLASS_ORDER)
        or not all(math.isfinite(v) and 0 <= v <= 1 for v in scores)
        or not math.isclose(sum(scores), 1.0, abs_tol=1e-6)
    ):
        raise ValueError("invalid softmax scores")
    top = max(scores)
    if scores.count(top) > 1:
        return ABSTAIN, "score_tie"
    if top < CONFIG["threshold"]:
        return ABSTAIN, "low_confidence"
    return CLASS_ORDER[scores.index(top)], "model_class"


def predict(run: str | Path, image: str | Path) -> dict:
    """Return strict JSON-compatible scores for one local image; perform no writes."""
    model, manifest = load_run(run)
    return predict_loaded(model, manifest, image)


@torch.inference_mode()
def predict_loaded(model: nn.Module, manifest: dict, image: str | Path) -> dict:
    """Predict with a reusable loaded run; preprocessing/abstention stay identical."""
    path = _safe_absolute(image)
    x = image_tensor(_read_bytes(path.parent, path.name, MAX_BYTES))
    scores = model(x.unsqueeze(0)).softmax(dim=1)[0].tolist()
    label, reason = decide(scores)
    return dict(
        image=str(path),
        run_id=manifest["run_id"],
        label=label,
        scores=dict(zip(CLASS_ORDER, scores, strict=True)),
        reason=reason,
    )
