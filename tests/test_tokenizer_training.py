import json

import pytest

from kobalos.tokenizer import training


class FakeDataset:
    def __iter__(self):
        return iter([{"text": "banana band"}, {"text": "banana"}, {"text": "ignored"}])


def test_train_huggingface_dataset_saves_model_and_manifest(tmp_path, monkeypatch):
    calls = {}

    class FakeApi:
        def dataset_info(self, name, *, revision):
            calls["requested_revision"] = revision
            return type("Info", (), {"sha": "abc123"})()

    def fake_load_dataset(name, config, *, split, streaming, revision):
        calls.update(name=name, config=config, split=split, streaming=streaming, revision=revision)
        return FakeDataset()

    monkeypatch.setattr(training, "HfApi", FakeApi)
    monkeypatch.setattr(training, "load_dataset", fake_load_dataset)

    run_dir = training.train_huggingface_dataset(
        output_root=tmp_path,
        max_rows=2,
        vocab_size=260,
    )

    manifest = json.loads((run_dir / "manifest.json").read_text())
    model = training.BpeModel.from_json((run_dir / "tokenizer.json").read_text())
    assert calls == {
        "name": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "streaming": True,
        "revision": "abc123",
        "requested_revision": "main",
    }
    assert manifest["dataset"] == "Salesforce/wikitext"
    assert manifest["dataset_config"] == "wikitext-103-raw-v1"
    assert manifest["split"] == "train"
    assert manifest["revision"] == "abc123"
    assert manifest["rows"] == 2
    assert manifest["vocab_size"] == model.vocab_size()
    assert model.decode(model.encode(["banana", "band", "banana"])) == "bananabandbanana"


def test_train_huggingface_dataset_requires_positive_row_limit(tmp_path):
    with pytest.raises(ValueError, match="max_rows must be positive"):
        training.train_huggingface_dataset(output_root=tmp_path, max_rows=0)


def test_each_training_run_gets_a_distinct_directory(tmp_path, monkeypatch):
    class FakeApi:
        def dataset_info(self, name, *, revision):
            return type("Info", (), {"sha": "abc123"})()

    monkeypatch.setattr(training, "HfApi", FakeApi)
    monkeypatch.setattr(training, "load_dataset", lambda *a, **kw: FakeDataset())

    first = training.train_huggingface_dataset(output_root=tmp_path, max_rows=1, vocab_size=256)
    second = training.train_huggingface_dataset(output_root=tmp_path, max_rows=1, vocab_size=256)

    assert first != second
    assert (first / "manifest.json").exists()
    assert (second / "manifest.json").exists()
