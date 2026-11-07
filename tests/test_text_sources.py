from itertools import islice

import pytest

from kobalos.data import huggingface


def test_hf_source_pins_revision_and_streams_documents_lazily(monkeypatch):
    calls = []

    class FakeApi:
        def dataset_info(self, name, *, revision):
            calls.append(("info", name, revision))
            return type("Info", (), {"sha": "abc123"})()

    def fake_load_dataset(name, config, **kwargs):
        calls.append(("load", name, config, kwargs))
        yield {"text": "first\nparagraph"}
        yield {"text": ""}
        raise AssertionError("source read beyond the requested documents")

    monkeypatch.setattr(huggingface, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface, "load_dataset", fake_load_dataset)
    source = huggingface.HuggingFaceTextSource(
        dataset_name="example/corpus", dataset_config="raw", split="test", revision="v1"
    )
    documents = source.iter_texts()
    assert calls == [("info", "example/corpus", "v1")]
    assert list(islice(documents, 2)) == ["first\nparagraph", ""]
    assert calls == [
        ("info", "example/corpus", "v1"),
        (
            "load",
            "example/corpus",
            "raw",
            {"split": "test", "streaming": True, "revision": "abc123"},
        ),
    ]
    assert source.provenance == {
        "dataset": "example/corpus",
        "dataset_config": "raw",
        "split": "test",
        "revision": "abc123",
        "requested_revision": "v1",
    }
    # Callers cannot accidentally change the revision used for loading.
    source.provenance["revision"] = "other"
    assert source.provenance["revision"] == "abc123"


@pytest.mark.parametrize("row", [{}, {"text": None}, {"text": 42}])
def test_hf_source_rejects_invalid_text_rows(monkeypatch, row):
    class FakeApi:
        def dataset_info(self, *args, **kwargs):
            return type("Info", (), {"sha": "abc123"})()

    monkeypatch.setattr(huggingface, "HfApi", FakeApi)
    monkeypatch.setattr(
        huggingface, "load_dataset", lambda *args, **kwargs: [{"text": "valid"}, row]
    )
    documents = huggingface.HuggingFaceTextSource().iter_texts()
    assert next(documents) == "valid"
    with pytest.raises(ValueError, match="dataset row 1 has no text string"):
        next(documents)


@pytest.mark.parametrize("revision", [None, ""])
def test_hf_source_refuses_an_unresolved_revision(monkeypatch, revision):
    class FakeApi:
        def dataset_info(self, *args, **kwargs):
            return type("Info", (), {"sha": revision})()

    monkeypatch.setattr(huggingface, "HfApi", FakeApi)
    with pytest.raises(ValueError, match="could not be resolved to a commit SHA"):
        huggingface.HuggingFaceTextSource()
