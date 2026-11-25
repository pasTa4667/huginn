"""Small CPU fine-tuning loop with validation-only selection and local artifacts."""

import hashlib
import json
import math
import pickle
import random
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertModel, BertTokenizer, get_linear_schedule_with_warmup

from kobalos.tariffs.model import TariffModel, masked_losses

MODEL_ID = "google-bert/bert-base-uncased"
MODEL_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SETTINGS = {
    "seed": 42,
    "device": "cpu",
    "max_length": 256,
    "padding": "max_length",
    "truncation": True,
    "batch_size": 8,
    "epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "adam_betas": [0.9, 0.999],
    "adam_epsilon": 1e-8,
    "warmup_fraction": 0.1,
    "schedule": "linear",
    "drop_last": False,
    "gradient_accumulation": 1,
    "task_weights": [1.0, 1.0],
    "thresholds": {"tariff": 0.5, "impact": 0.5},
}
DATA_FILES = {
    "posts.json",
    "splits.json",
    "guide.md",
    "labels.csv",
    "exclusions.csv",
    "replacements.csv",
    "duplicate_review.csv",
    "preparation_manifest.json",
}
RUN_FILES = {
    "model.pt",
    "config.json",
    "vocab.txt",
    "tokenizer_settings.json",
    "history.json",
    "truncation.json",
}
TOKENIZER_SETTINGS = {"do_lower_case": True, "tokenize_chinese_chars": True, "strip_accents": None}


def _json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    with path.open("rb") as file:
        raw = file.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError(f"JSON exceeds 16 MiB limit: {path.name}")
    return json.loads(raw)


def _verify_files(directory, hashes, allowed, *, required):
    if not isinstance(hashes, dict) or not required <= hashes.keys() <= allowed:
        raise ValueError("invalid artifact file allowlist")
    for name, expected in hashes.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 600 * 1024 * 1024:
            raise ValueError(f"missing or oversized artifact: {name}")
        if _hash(path) != expected:
            raise ValueError(f"checksum mismatch: {name}")


def load_frozen_data(dataset):
    """Verify frozen bytes, labels, and assignments without tokenizing any split."""
    directory = Path(dataset).resolve()
    try:
        manifest = _read_json(directory / "manifest.json")
        if (
            manifest["format_version"] != 1
            or not manifest["review"]["checkpoint_a_and_labels_approved"]
        ):
            raise ValueError("unsupported or unapproved frozen dataset")
        _verify_files(
            directory,
            manifest["file_sha256"],
            DATA_FILES,
            required={"posts.json", "splits.json", "guide.md"},
        )
        if manifest["review"]["guide_sha256"] != manifest["file_sha256"]["guide.md"]:
            raise ValueError("guide checksum mismatch")
        rows = _read_json(directory / "posts.json")
        splits = _read_json(directory / "splits.json")
        if len(rows) != 300 or set(splits) != {"train", "validation", "test"}:
            raise ValueError("expected frozen 300-post dataset")
        ids = [row["post_id"] for row in rows]
        order = [(datetime.fromisoformat(row["created_at"]), int(row["post_id"])) for row in rows]
        if len(set(ids)) != 300 or order != sorted(order):
            raise ValueError("posts must have unique IDs in chronological order")
        expected = {"train": ids[:200], "validation": ids[200:250], "test": ids[250:]}
        if splits != expected:
            raise ValueError("invalid chronological 200/50/50 assignments")
        for row in rows:
            tariff, impact = row["tariff_related"], row["impact_bullish"]
            if (
                type(tariff) is not int
                or tariff not in (0, 1)
                or (tariff == 0 and impact is not None)
                or (tariff == 1 and (type(impact) is not int or impact not in (0, 1)))
                or not isinstance(row["text"], str)
                or not row["text"].strip()
            ):
                raise ValueError("invalid frozen text or labels")
        groups = {"train": rows[:200], "validation": rows[200:250], "test": rows[250:]}
        return groups, {
            "path": str(directory),
            "dataset_id": manifest["dataset_id"],
            "manifest_sha256": _hash(directory / "manifest.json"),
            "file_sha256": manifest["file_sha256"],
        }
    except (KeyError, TypeError, IndexError, UnicodeError) as exc:
        raise ValueError(f"invalid frozen dataset: {exc}") from exc


def load_training_data(dataset):
    """Return train/validation only, enforcing the training selection prerequisites.

    Test rows are integrity-checked, never tokenized or used for training decisions.
    Evaluation uses load_frozen_data so absent classes remain reportable.
    """
    groups, provenance = load_frozen_data(dataset)
    for label in ("tariff_related", "impact_bullish"):
        if {r[label] for r in groups["train"] if r[label] is not None} != {0, 1}:
            raise ValueError(f"training lacks required {label} classes")
    if not any(r["tariff_related"] for r in groups["validation"]):
        raise ValueError("validation has no impact subset; criterion decision required")
    return {key: groups[key] for key in ("train", "validation")}, provenance


def _tokenizer(vocab_file):
    # Construct WordPiece from vocabulary, never deserialize arbitrary tokenizer.json.
    # GHSA-jrf5-f6jp-7vxc affects the BPE JSON builder, not this WordPiece path.
    vocab = vocab_file.read_text(encoding="utf-8").splitlines()
    if not vocab or len(vocab) != len(set(vocab)):
        raise ValueError("invalid WordPiece vocabulary")
    return BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}, **TOKENIZER_SETTINGS)


def _load_pretrained():
    paths = {
        name: Path(hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION, token=False))
        for name in ("config.json", "vocab.txt", "model.safetensors")
    }
    tokenizer = _tokenizer(paths["vocab.txt"])
    encoder = BertModel.from_pretrained(
        paths["config.json"].parent, local_files_only=True, use_safetensors=True
    )
    return TariffModel(encoder), tokenizer


def tokenize_rows(rows, tokenizer):
    texts = [row["text"] for row in rows]
    lengths = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
    truncated = [
        {"post_id": row["post_id"], "tokens": length}
        for row, length in zip(rows, lengths, strict=True)
        if length > 256
    ]
    inputs = dict(
        tokenizer(texts, padding="max_length", truncation=True, max_length=256, return_tensors="pt")
    )
    inputs["tariff_targets"] = torch.tensor([r["tariff_related"] for r in rows], dtype=torch.float)
    inputs["impact_targets"] = torch.tensor(
        [float("nan") if r["impact_bullish"] is None else r["impact_bullish"] for r in rows],
        dtype=torch.float,
    )
    return inputs, truncated


def step_counts(rows, batch_size, epochs):
    if min(rows, batch_size, epochs) <= 0:
        raise ValueError("rows, batch size and epochs must be positive")
    total = math.ceil(rows / batch_size) * epochs
    return total, math.ceil(total * 0.1)


def make_optimizer(model):
    groups = {True: [], False: []}
    for name, parameter in model.named_parameters():
        groups[name.endswith("bias") or "LayerNorm" in name].append(parameter)
    return torch.optim.AdamW(
        [
            {"params": groups[False], "weight_decay": 0.01},
            {"params": groups[True], "weight_decay": 0.0},
        ],
        lr=2e-5,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def _batches(data, batch_size=8, order=None):
    if order is None:
        order = torch.arange(len(data["tariff_targets"]))
    for indices in order.split(batch_size):
        yield {key: value[indices] for key, value in data.items()}


def _loss(model, batch):
    inputs = {k: v for k, v in batch.items() if not k.endswith("_targets")}
    return masked_losses(*model(**inputs), batch["tariff_targets"], batch["impact_targets"])


def validation_loss(model, data, batch_size=8):
    """Separate global means, NOT the mean of unequal per-batch means."""
    model.eval()
    tariff_sum = impact_sum = tariff_count = impact_count = 0
    with torch.no_grad():
        for batch in _batches(data, batch_size):
            losses = _loss(model, batch)
            n = len(batch["tariff_targets"])
            m = int(((batch["tariff_targets"] == 1) & ~torch.isnan(batch["impact_targets"])).sum())
            tariff_sum += losses.tariff.item() * n
            impact_sum += losses.impact.item() * m
            tariff_count += n
            impact_count += m
    if not tariff_count or not impact_count:
        raise ValueError("validation requires nonempty tariff and impact denominators")
    tariff, impact = tariff_sum / tariff_count, impact_sum / impact_count
    if not math.isfinite(tariff + impact):
        raise ValueError("nonfinite validation loss")
    return {"tariff": tariff, "impact": impact, "combined": tariff + impact}


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train_dataset(
    dataset,
    *,
    output_root="data/tariffs/runs",
    checkpoint_b_approved=False,
    smoke_steps=None,
    inspect_truncation=False,
):
    """Fresh pretrained initialization each call; smoke never loads validation batches.

    Publish only completed runs by atomic rename. Failure/interrupt removes the
    staging directory, and never leaves a manifest claiming a complete run.
    """
    if not checkpoint_b_approved:
        raise ValueError("checkpoint B approval required; use --approve-checkpoint-b")
    if smoke_steps is not None and (type(smoke_steps) is not int or not 1 <= smoke_steps <= 25):
        raise ValueError("smoke steps must be between 1 and 25 (one training epoch)")
    groups, provenance = load_training_data(dataset)
    random.seed(42)
    torch.manual_seed(42)
    model, tokenizer = _load_pretrained()
    model.cpu()
    active = {"train": groups["train"]} if smoke_steps is not None else groups
    tokenized, truncation = {}, {}
    for split, rows in active.items():
        tokenized[split], truncation[split] = tokenize_rows(rows, tokenizer)
    if inspect_truncation:
        return {"max_length": 256, "truncated": truncation}
    optimizer = make_optimizer(model)
    total, warmup = step_counts(200, 8, 3)
    if smoke_steps is not None:
        total, warmup = smoke_steps, math.ceil(smoke_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total)
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
    history, best, selected, steps = [], math.inf, None, 0
    generator = torch.Generator().manual_seed(42)
    with TemporaryDirectory(prefix=".training-", dir=root) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        for epoch in range(1, (1 if smoke_steps is not None else 3) + 1):
            model.train()
            training_losses, learning_rates = [], []
            order = torch.randperm(200, generator=generator)
            for batch in _batches(tokenized["train"], order=order):
                optimizer.zero_grad(set_to_none=True)
                losses = _loss(model, batch)
                if not torch.isfinite(losses.total):
                    raise ValueError("nonfinite training loss")
                losses.total.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                learning_rates.append(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
                steps += 1
                training_losses.append(losses.total.item())
                if smoke_steps is not None and steps == smoke_steps:
                    break
            validation = (
                validation_loss(model, tokenized["validation"]) if smoke_steps is None else None
            )
            history.append(
                {
                    "epoch": epoch,
                    "optimizer_steps": steps,
                    "train_batch_losses": training_losses,
                    "learning_rates": learning_rates,
                    "validation": validation,
                }
            )
            if validation is None or validation["combined"] < best:
                if validation is not None:
                    best, selected = validation["combined"], epoch
                torch.save(model.state_dict(), staged / "model.pt")
            print(f"epoch={epoch} steps={steps} validation={validation}", flush=True)
        model.encoder.config.to_json_file(staged / "config.json")
        vocab = tokenizer.get_vocab()
        (staged / "vocab.txt").write_text(
            "\n".join(sorted(vocab, key=vocab.get)) + "\n", encoding="utf-8"
        )
        _json(staged / "tokenizer_settings.json", TOKENIZER_SETTINGS)
        _json(staged / "history.json", history)
        _json(staged / "truncation.json", truncation)
        dirty = _git("status", "--porcelain")
        _json(
            staged / "manifest.json",
            {
                "format_version": 1,
                "status": "complete",
                "run_id": run_id,
                "created_at": now.isoformat(),
                "mode": "fine_tune" if smoke_steps is None else "training_only_smoke",
                "settings": {**SETTINGS, "epochs": 3 if smoke_steps is None else 1},
                "smoke_steps": smoke_steps,
                "optimizer_steps": steps,
                "warmup_steps": warmup,
                "selected_epoch": selected,
                "selected_validation_loss": None if selected is None else best,
                "selection_criterion": "min global validation BCE sum; earliest tie"
                if selected is not None
                else "none: training-only smoke; not a selected experiment",
                "model": {
                    "id": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "tokenizer_revision": MODEL_REVISION,
                    "initialization": "pretrained encoder; fresh pooler if absent; fresh heads",
                },
                "dataset": provenance,
                "checkpoint_b_approved": True,
                "approval_basis": "caller attestation; frozen dataset bytes unchanged",
                "git_revision": _git("rev-parse", "HEAD"),
                "git_dirty": None if dirty is None else bool(dirty),
                "runtime": {
                    "python": sys.version.split()[0],
                    "torch_threads": torch.get_num_threads(),
                    "torch_interop_threads": torch.get_num_interop_threads(),
                },
                "libraries": {
                    name: version(name)
                    for name in ("torch", "transformers", "tokenizers", "huggingface-hub")
                },
                "truncation_counts": {key: len(value) for key, value in truncation.items()},
                "file_sha256": {name: _hash(staged / name) for name in sorted(RUN_FILES)},
            },
        )
        destination = root / run_id
        if destination.exists():
            raise FileExistsError(f"run already exists: {destination}")
        staged.rename(destination)
    return destination


def load_run(run):
    """Verify and reload local artifacts without Hub calls or dataset access."""
    directory = Path(run).resolve()
    try:
        manifest = _read_json(directory / "manifest.json")
        if manifest["format_version"] != 1 or manifest["status"] != "complete":
            raise ValueError("incomplete or incompatible run")
        _verify_files(directory, manifest["file_sha256"], RUN_FILES, required=RUN_FILES)
        if _read_json(directory / "tokenizer_settings.json") != TOKENIZER_SETTINGS:
            raise ValueError("incompatible tokenizer settings")
        config_data = _read_json(directory / "config.json")
        if not isinstance(config_data, dict) or config_data.get("model_type") != "bert":
            raise ValueError("incompatible model config: expected BERT")
        config = BertConfig.from_dict(config_data)
        model = TariffModel(BertModel(config)).cpu()
        model.load_state_dict(
            torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        )
        tokenizer = _tokenizer(directory / "vocab.txt")
        if len(tokenizer) != config.vocab_size:
            raise ValueError("model/tokenizer vocabulary mismatch")
        return model.eval(), tokenizer, manifest
    except (
        KeyError,
        TypeError,
        IndexError,
        UnicodeError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise ValueError(f"invalid local run: {exc}") from exc
