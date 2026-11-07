import json

import pytest

from kobalos.data import huggingface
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

    monkeypatch.setattr(huggingface, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface, "load_dataset", fake_load_dataset)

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
    assert manifest["requested_revision"] == "main"
    assert set(manifest) == {
        "format_version",
        "run_id",
        "created_at",
        "git_revision",
        "dataset",
        "dataset_config",
        "split",
        "revision",
        "requested_revision",
        "rows",
        "words",
        "vocab_size",
        "merges",
        "normalizer",
        "pre_tokenizer",
    }
    assert manifest["format_version"] == 1
    assert manifest["rows"] == 2
    assert manifest["words"] == 3
    assert manifest["vocab_size"] == model.vocab_size()
    expected_words = training.pre_tokenize_text("banana band") + training.pre_tokenize_text(
        "banana"
    )
    expected = training.train_bpe(expected_words, 260)
    assert model.merges() == expected.merges()
    assert model.encode(expected_words) == expected.encode(expected_words)
    assert model.decode(model.encode(["banana", "band", "banana"])) == "bananabandbanana"


def test_train_huggingface_dataset_requires_positive_row_limit(tmp_path):
    with pytest.raises(ValueError, match="max_rows must be positive"):
        training.train_huggingface_dataset(output_root=tmp_path, max_rows=0)


def test_each_training_run_gets_a_distinct_directory(tmp_path, monkeypatch):
    class FakeApi:
        def dataset_info(self, name, *, revision):
            return type("Info", (), {"sha": "abc123"})()

    monkeypatch.setattr(huggingface, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface, "load_dataset", lambda *a, **kw: FakeDataset())

    first = training.train_huggingface_dataset(output_root=tmp_path, max_rows=1, vocab_size=256)
    second = training.train_huggingface_dataset(output_root=tmp_path, max_rows=1, vocab_size=256)

    assert first != second
    assert (first / "manifest.json").exists()
    assert (second / "manifest.json").exists()


def test_train_text_source_needs_no_hf_and_limits_document_consumption(tmp_path, monkeypatch):
    def unexpected_hf_call(*args, **kwargs):
        raise AssertionError("generic training must not fetch from Hugging Face")

    monkeypatch.setattr(huggingface, "HfApi", unexpected_hf_call)
    monkeypatch.setattr(huggingface, "load_dataset", unexpected_hf_call)

    class ExampleSource:
        @property
        def provenance(self):
            return {"example_source": "in-memory"}

        def iter_texts(self):
            yield "banana band"
            yield "banana"
            raise AssertionError("training consumed more than max_documents")

    run_dir = training.train_text_source(
        ExampleSource(), output_root=tmp_path, max_documents=2, vocab_size=260
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    model = training.BpeModel.from_json((run_dir / "tokenizer.json").read_text())
    assert manifest["example_source"] == "in-memory"
    assert manifest["rows"] == 2
    assert manifest["words"] == 3
    assert "dataset" not in manifest
    assert model.decode(model.encode(["banana", "band", "banana"])) == "bananabandbanana"


def test_train_text_source_propagates_retrieval_errors_without_saving_a_run(tmp_path):
    class FailingSource:
        @property
        def provenance(self):
            return {"example_source": "failing"}

        def iter_texts(self):
            yield "banana band"
            raise RuntimeError("retrieval failed")

    with pytest.raises(RuntimeError, match="retrieval failed"):
        training.train_text_source(FailingSource(), output_root=tmp_path, max_documents=2)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("limit", [0, -1])
def test_train_text_source_rejects_nonpositive_limits_before_reading(tmp_path, limit):
    class UnreadableSource:
        def iter_texts(self):
            raise AssertionError("invalid limits must fail before reading")

        @property
        def provenance(self):
            raise AssertionError("invalid limits must fail before reading provenance")

    with pytest.raises(ValueError, match="max_documents must be positive"):
        training.train_text_source(UnreadableSource(), output_root=tmp_path, max_documents=limit)
    assert not list(tmp_path.iterdir())
