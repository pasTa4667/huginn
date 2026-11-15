"""Saved-artifact predictions using tiny real BERT/WordPiece, with networking forbidden."""

import hashlib
import json
import socket
from copy import deepcopy

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from kobalos.cli import main
from kobalos.tariffs.inference import predict
from kobalos.tariffs.model import TariffModel
from kobalos.tariffs.training import RUN_FILES, SETTINGS, TOKENIZER_SETTINGS


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def refresh_hashes(run, manifest):
    manifest["file_sha256"] = {
        name: hashlib.sha256((run / name).read_bytes()).hexdigest() for name in RUN_FILES
    }
    dump(run / "manifest.json", manifest)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr("kobalos.tariffs.training.hf_hub_download", forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def saved(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "tariff", "good", "other"]
    tokenizer = BertTokenizer(vocab=dict(zip(vocab, range(len(vocab)), strict=True)))
    torch.manual_seed(42)
    model = TariffModel(
        BertModel(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                max_position_embeddings=256,
            )
        )
    ).eval()
    torch.save(model.state_dict(), run / "model.pt")
    model.encoder.config.to_json_file(run / "config.json")
    (run / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    dump(run / "tokenizer_settings.json", TOKENIZER_SETTINGS)
    dump(run / "history.json", [])
    dump(run / "truncation.json", {})
    manifest = {
        "format_version": 1,
        "status": "complete",
        "mode": "fine_tune",
        "selected_epoch": 1,
        "settings": deepcopy(SETTINGS),
    }
    refresh_hashes(run, manifest)
    return run, model, tokenizer, manifest


def save_constant_heads(saved, tariff, impact):
    run, model, _, manifest = saved
    with torch.no_grad():
        for head, bias in ((model.tariff_head, tariff), (model.impact_head, impact)):
            head.weight.zero_()
            head.bias.fill_(bias)
    torch.save(model.state_dict(), run / "model.pt")
    refresh_hashes(run, manifest)


@pytest.mark.parametrize(
    ("tariff", "impact", "related", "direction"),
    [(-2, 2, False, None), (0, 0, True, "bullish"), (2, -2, True, "bearish")],
)
def test_gate_and_inclusive_default_thresholds(saved, tariff, impact, related, direction):
    save_constant_heads(saved, tariff, impact)
    result = predict(saved[0], text="tariff good")
    assert result["tariff_probability"] == pytest.approx(torch.sigmoid(torch.tensor(float(tariff))))
    assert result["tariff_related"] is related
    assert "not calibrated market odds" in result["warning"]
    if related:
        assert result["impact_bullish_probability"] == pytest.approx(
            torch.sigmoid(torch.tensor(float(impact)))
        )
        assert result["impact_direction"] == direction
    else:
        assert "impact_bullish_probability" not in result
        assert "impact_direction" not in result


def test_saved_thresholds_are_used_not_hardcoded_defaults(saved):
    run, _, _, manifest = saved
    save_constant_heads(saved, 0, 0)
    manifest["settings"]["thresholds"] = {"tariff": 0.6, "impact": 0.6}
    dump(run / "manifest.json", manifest)
    assert predict(run, text="tariff")["tariff_related"] is False
    manifest["settings"]["thresholds"]["tariff"] = 0.4
    dump(run / "manifest.json", manifest)
    assert predict(run, text="tariff")["impact_direction"] == "bearish"


@pytest.mark.parametrize("text", ["TARIFF good", "tariff " * 600])
def test_local_reload_matches_original_cpu_output_and_is_read_only(saved, text, monkeypatch):
    run, original, tokenizer, manifest = saved
    manifest["settings"]["thresholds"]["tariff"] = 0.0  # expose both restored heads
    dump(run / "manifest.json", manifest)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with torch.no_grad():
        logits = original(
            **tokenizer(
                [text], padding="max_length", truncation=True, max_length=256, return_tensors="pt"
            )
        )
    reference = [torch.sigmoid(logit).item() for logit in logits]
    forward = TariffModel.forward

    def check_mode(model, **inputs):
        assert not model.training and not torch.is_grad_enabled()
        assert inputs["input_ids"].device.type == "cpu"
        assert inputs["input_ids"].shape == (1, 256)
        return forward(model, **inputs)

    monkeypatch.setattr(TariffModel, "forward", check_mode)
    first = predict(run, text=text)
    second = predict(run, text=text)
    assert first == second
    assert first["tariff_probability"] == pytest.approx(reference[0], abs=1e-6, rel=0)
    assert first["tariff_related"] is True
    assert first["impact_bullish_probability"] == pytest.approx(reference[1], abs=1e-6, rel=0)
    assert before == {p.name: p.read_bytes() for p in run.iterdir()}


@pytest.mark.parametrize("text", ["", " \t\n", None, "a" * 65537])
def test_invalid_text_rejected_before_loading(tmp_path, text):
    with pytest.raises(ValueError, match="text"):
        predict(tmp_path / "does-not-exist", text=text)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_length", 0),
        ("max_length", 257),
        ("max_length", True),
        ("padding", "longest"),
        ("truncation", False),
        ("device", "cuda"),
        ("thresholds", {"tariff": -0.1, "impact": 0.5}),
        ("thresholds", {"tariff": 0.5, "impact": float("nan")}),
        ("thresholds", {"tariff": True, "impact": 0.5}),
        ("thresholds", {"tariff": 0.5}),
        ("thresholds", None),
    ],
)
def test_incompatible_prediction_settings_rejected(saved, key, value):
    run, _, _, manifest = saved
    manifest["settings"][key] = value
    dump(run / "manifest.json", manifest)
    with pytest.raises(ValueError, match="settings"):
        predict(run, text="tariff")


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "checksum",
        "version",
        "incomplete",
        "smoke",
        "settings",
        "config",
        "state",
        "pickle",
    ],
)
def test_artifact_errors_are_clear_cli_failures(saved, mutation, capsys):
    run, _, _, manifest = saved
    if mutation == "missing":
        (run / "manifest.json").unlink()
    elif mutation == "checksum":
        (run / "vocab.txt").write_text("corrupt")
    elif mutation == "version":
        manifest["format_version"] = 999
        dump(run / "manifest.json", manifest)
    elif mutation == "incomplete":
        manifest["status"] = "training"
        dump(run / "manifest.json", manifest)
    elif mutation == "smoke":
        manifest["mode"] = "training_only_smoke"
        manifest["selected_epoch"] = None
        dump(run / "manifest.json", manifest)
    elif mutation == "settings":
        del manifest["settings"]
        dump(run / "manifest.json", manifest)
    else:
        if mutation == "config":
            config = json.loads((run / "config.json").read_text())
            config["model_type"] = "roberta"
            dump(run / "config.json", config)
        elif mutation == "state":
            torch.save({}, run / "model.pt")
        else:
            (run / "model.pt").write_bytes(b"corrupt")
        refresh_hashes(run, manifest)
    assert main(["tariffs", "predict", str(run), "--text", "tariff"]) == 1
    captured = capsys.readouterr()
    assert "tariffs predict:" in captured.err
    assert not captured.out
    assert "Traceback" not in captured.err


def test_nonfinite_logits_rejected(saved):
    save_constant_heads(saved, float("nan"), 0)
    with pytest.raises(ValueError, match="nonfinite"):
        predict(saved[0], text="tariff")


def test_cli_json_help_and_empty_input(saved, capsys):
    assert main(["tariffs", "predict", str(saved[0]), "--text", "tariff good"]) == 0
    assert "tariff_probability" in json.loads(capsys.readouterr().out)
    assert main(["tariffs", "predict", str(saved[0]), "--text", " "]) == 1
    assert "text" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["tariffs", "predict", "--help"])
    assert exc.value.code == 0
    assert "--text" in capsys.readouterr().out
