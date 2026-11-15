"""Offline training contract with synthetic posts and a tiny real BERT/WordPiece."""

import hashlib
import json
import socket

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from kobalos.tariffs.model import TariffModel
from kobalos.tariffs.training import (
    load_run,
    load_training_data,
    make_optimizer,
    step_counts,
    tokenize_rows,
    train_dataset,
    validation_loss,
)


def dump(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def dataset(tmp_path):
    directory = tmp_path / "dataset"
    directory.mkdir()
    rows = [
        {
            "post_id": str(i + 1),
            "created_at": f"2025-04-{1 + i // 24:02}T{i % 24:02}:00:00+00:00",
            "text": "tariff good" if i % 2 else "other",
            "tariff_related": i % 2,
            "impact_bullish": (i // 2) % 2 if i % 2 else None,
        }
        for i in range(300)
    ]
    dump(directory / "posts.json", rows)
    dump(
        directory / "splits.json",
        {
            "train": [r["post_id"] for r in rows[:200]],
            "validation": [r["post_id"] for r in rows[200:250]],
            "test": [r["post_id"] for r in rows[250:]],
        },
    )
    (directory / "guide.md").write_text("synthetic guide")
    refresh_manifest(directory)
    return directory


def refresh_manifest(directory):
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.iterdir()
        if p.name != "manifest.json"
    }
    dump(
        directory / "manifest.json",
        {
            "format_version": 1,
            "dataset_id": "synthetic",
            "file_sha256": hashes,
            "review": {
                "checkpoint_a_and_labels_approved": True,
                "guide_sha256": hashes["guide.md"],
            },
        },
    )


@pytest.fixture
def pretrained(monkeypatch):
    tokenizer = BertTokenizer(
        vocab={
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[MASK]": 4,
            "tariff": 5,
            "good": 6,
            "other": 7,
        }
    )
    config = BertConfig(
        vocab_size=8,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=256,
    )

    def load():
        return TariffModel(BertModel(config)), tokenizer

    monkeypatch.setattr("kobalos.tariffs.training._load_pretrained", load)
    return load


def test_schedule_and_optimizer_exclusions(pretrained):
    assert step_counts(200, 8, 3) == (75, 8)
    assert step_counts(9, 8, 1) == (2, 1)
    model, _ = pretrained()
    optimizer = make_optimizer(model)
    decayed = {id(p) for g in optimizer.param_groups if g["weight_decay"] for p in g["params"]}
    for name, p in model.named_parameters():
        assert (id(p) in decayed) == (not name.endswith("bias") and "LayerNorm" not in name)
    assert optimizer.defaults["lr"] == 2e-5


def test_data_isolation_and_masked_tokenization(dataset, pretrained):
    splits, _ = load_training_data(dataset)
    assert set(splits) == {"train", "validation"}
    assert len(splits["train"]) == 200
    assert len(splits["validation"]) == 50
    _, tokenizer = pretrained()
    rows = [dict(splits["train"][0], text="good " * 300), splits["train"][1]]
    tensors, report = tokenize_rows(rows, tokenizer)
    assert tensors["input_ids"].shape == (2, 256)
    assert torch.isnan(tensors["impact_targets"][0])
    assert tensors["impact_targets"][1] == 0
    assert report == [{"post_id": "1", "tokens": 302}]


def test_validation_uses_global_denominators_and_eval_mode():
    class Fixed(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            assert not self.training and not torch.is_grad_enabled()
            return input_ids[:, 0].float(), input_ids[:, 1].float()

    data = {
        "input_ids": torch.tensor([[0, 2], [1, 0], [2, -1]]),
        "tariff_targets": torch.tensor([1.0, 0.0, 1.0]),
        "impact_targets": torch.tensor([1.0, float("nan"), 0.0]),
    }
    loss = validation_loss(Fixed(), data, batch_size=2)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    expected = bce(data["input_ids"][:, 0].float(), data["tariff_targets"])
    expected += bce(torch.tensor([2.0, -1.0]), torch.tensor([1.0, 0.0]))
    assert loss["combined"] == pytest.approx(expected.item())
    data["impact_targets"][:] = float("nan")
    with pytest.raises(ValueError, match="impact"):
        validation_loss(Fixed(), data)


def test_full_training_roundtrip_and_earliest_tie(dataset, pretrained, tmp_path, monkeypatch):
    references = []

    def tied_validation(model, data, **kwargs):
        model.eval()
        _, tokenizer = pretrained()
        with torch.no_grad():
            references.append(torch.stack(model(**tokenizer(["tariff good"], return_tensors="pt"))))
        return {"tariff": 0.7, "impact": 0.6, "combined": 1.3}

    monkeypatch.setattr("kobalos.tariffs.training.validation_loss", tied_validation)
    root = tmp_path / "runs"
    run = train_dataset(dataset, output_root=root, checkpoint_b_approved=True)
    model, tokenizer, manifest = load_run(run)
    assert manifest["optimizer_steps"] == 75
    assert manifest["warmup_steps"] == 8
    assert manifest["selected_epoch"] == 1
    assert manifest["status"] == "complete"
    assert manifest["dataset"]["path"] == str(dataset.resolve())
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 3
    rates = [rate for epoch in history for rate in epoch["learning_rates"]]
    assert len(rates) == 75
    assert rates[:9] == pytest.approx([2e-5 * step / 8 for step in range(9)])
    assert rates[-1] == pytest.approx(2e-5 / 67)
    assert manifest["settings"]["thresholds"] == {"tariff": 0.5, "impact": 0.5}
    assert manifest["truncation_counts"] == {"train": 0, "validation": 0}
    assert manifest["dataset"]["file_sha256"]["guide.md"]
    assert not model.training
    inputs = tokenizer(["tariff good"], return_tensors="pt")
    with torch.no_grad():
        actual = torch.stack(model(**inputs))
    torch.testing.assert_close(actual, references[0], rtol=0, atol=1e-6)
    smoke = train_dataset(dataset, output_root=root, checkpoint_b_approved=True, smoke_steps=2)
    _, _, short = load_run(smoke)
    assert smoke != run
    assert short["optimizer_steps"] == 2 and short["warmup_steps"] == 1
    assert short["mode"] == "training_only_smoke"
    assert short["selected_epoch"] is None


@pytest.mark.parametrize("name", ["posts.json", "splits.json", "guide.md"])
def test_checksum_tampering_rejected(dataset, name):
    with (dataset / name).open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        load_training_data(dataset)


@pytest.mark.parametrize("mutation", ["overlap", "order", "label", "empty_text", "duplicates"])
def test_invalid_dataset_rejected_even_with_updated_hashes(dataset, mutation):
    rows = json.loads((dataset / "posts.json").read_text())
    splits = json.loads((dataset / "splits.json").read_text())
    if mutation == "overlap":
        splits["validation"][0] = splits["train"][0]
    elif mutation == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "label":
        rows[0]["impact_bullish"] = 0
    elif mutation == "empty_text":
        rows[0]["text"] = " "
    else:
        rows[1]["post_id"] = rows[0]["post_id"]
    dump(dataset / "posts.json", rows)
    dump(dataset / "splits.json", splits)
    refresh_manifest(dataset)
    with pytest.raises(ValueError):
        load_training_data(dataset)


def test_approval_and_failure_leave_no_complete_run(dataset, pretrained, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    with pytest.raises(ValueError, match="checkpoint B"):
        train_dataset(dataset, output_root=root)

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr("kobalos.tariffs.training.validation_loss", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        train_dataset(dataset, output_root=root, checkpoint_b_approved=True)
    assert not list(root.glob("*/manifest.json"))


def test_cli_help_and_error_without_download(dataset, capsys):
    from kobalos.cli import main

    assert main(["tariffs", "train", str(dataset)]) == 1
    assert "checkpoint B" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["tariffs", "train", "--help"])
    assert exc.value.code == 0


def test_smoke_and_inspection_never_tokenize_validation(dataset, pretrained, tmp_path, monkeypatch):
    import kobalos.tariffs.training as training

    observed = []
    original = training.tokenize_rows

    def track(rows, tokenizer):
        observed.extend(r["post_id"] for r in rows)
        return original(rows, tokenizer)

    def forbidden(*args, **kwargs):
        raise AssertionError("smoke must not validate")

    monkeypatch.setattr(training, "tokenize_rows", track)
    monkeypatch.setattr(training, "validation_loss", forbidden)
    root = tmp_path / "runs"
    result = train_dataset(
        dataset,
        output_root=root,
        checkpoint_b_approved=True,
        smoke_steps=1,
        inspect_truncation=True,
    )
    assert result == {"max_length": 256, "truncated": {"train": []}}
    assert not root.exists()
    run = train_dataset(dataset, output_root=root, checkpoint_b_approved=True, smoke_steps=1)
    assert set(observed) == {str(i) for i in range(1, 201)}
    assert json.loads((run / "history.json").read_text())[0]["validation"] is None


@pytest.mark.parametrize("mutation", ["weights", "incomplete", "traversal", "tokenizer"])
def test_corrupt_run_rejected(dataset, pretrained, tmp_path, mutation):
    run = train_dataset(
        dataset, output_root=tmp_path / "runs", checkpoint_b_approved=True, smoke_steps=1
    )
    manifest = json.loads((run / "manifest.json").read_text())
    if mutation == "weights":
        (run / "model.pt").write_bytes(b"corrupt")
    elif mutation == "incomplete":
        manifest["status"] = "training"
    elif mutation == "traversal":
        manifest["file_sha256"]["../escape"] = "anything"
    else:
        dump(run / "tokenizer_settings.json", {"do_lower_case": False})
        manifest["file_sha256"]["tokenizer_settings.json"] = hashlib.sha256(
            (run / "tokenizer_settings.json").read_bytes()
        ).hexdigest()
    dump(run / "manifest.json", manifest)
    with pytest.raises(ValueError):
        load_run(run)


def test_nonfinite_training_fails_without_complete_artifact(
    dataset, pretrained, tmp_path, monkeypatch
):
    from kobalos.tariffs.model import TaskLosses

    monkeypatch.setattr(
        "kobalos.tariffs.training._loss",
        lambda *a: TaskLosses(torch.tensor(float("nan"), requires_grad=True), torch.tensor(0.0)),
    )
    root = tmp_path / "runs"
    with pytest.raises(ValueError, match="nonfinite"):
        train_dataset(dataset, output_root=root, checkpoint_b_approved=True)
    assert not list(root.glob("*/manifest.json"))


def test_empty_validation_impact_stops_before_model_loading(dataset, monkeypatch):
    rows = json.loads((dataset / "posts.json").read_text())
    for row in rows[200:250]:
        row.update(tariff_related=0, impact_bullish=None)
    dump(dataset / "posts.json", rows)
    refresh_manifest(dataset)
    with pytest.raises(ValueError, match="criterion decision"):
        train_dataset(dataset, checkpoint_b_approved=True)


def test_pretrained_uses_one_pinned_revision_without_tokenizer_json(tmp_path, monkeypatch):
    import kobalos.tariffs.training as training

    calls = []
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")

    def download(model, name, **kwargs):
        calls.append((model, name, kwargs))
        return str(tmp_path / name)

    def load(path, **kwargs):
        assert path == tmp_path
        assert kwargs == {"local_files_only": True, "use_safetensors": True}
        return BertModel(
            BertConfig(
                vocab_size=5,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
            )
        )

    monkeypatch.setattr(training, "hf_hub_download", download)
    monkeypatch.setattr(training.BertModel, "from_pretrained", load)
    model, tokenizer = training._load_pretrained()
    assert len(tokenizer) == model.encoder.config.vocab_size == 5
    assert {c[1] for c in calls} == {"config.json", "model.safetensors", "vocab.txt"}
    assert all(
        c[0] == training.MODEL_ID and c[2] == {"revision": training.MODEL_REVISION, "token": False}
        for c in calls
    )
