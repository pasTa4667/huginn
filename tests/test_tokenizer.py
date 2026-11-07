import pytest

from kobalos_core.tokenizer import BpeModel, pre_tokenize_text, train_bpe


def test_pre_tokenize_applies_nfkc_and_splits_on_whitespace() -> None:
    # U+FB01 "fi" ligature -> "fi" under NFKC
    assert pre_tokenize_text("\ufb01re  fighter") == ["fire", "fighter"]


def test_pre_tokenize_split_keeps_leading_whitespace() -> None:
    assert pre_tokenize_text("hello  world", pre_tokenizer="split") == ["hello", "  world"]


def test_pre_tokenize_rejects_unknown_normalizer() -> None:
    with pytest.raises(ValueError, match="unknown normalizer"):
        pre_tokenize_text("x", normalizer="nope")


def test_train_encode_decode_roundtrip() -> None:
    words = ["banana", "band", "bandana"]
    model = train_bpe(words, vocab_size=262)

    assert isinstance(model, BpeModel)
    assert model.vocab_size() == 262
    assert len(model.merges()) == 6

    ids = model.encode(words)
    assert len(ids) < sum(len(w) for w in words)
    assert model.decode(ids) == "".join(words)


def test_model_json_roundtrip_preserves_encoding() -> None:
    words = ["banana", "band", "bandana"]
    model = train_bpe(words, vocab_size=262)

    restored = BpeModel.from_json(model.to_json())

    assert restored.vocab_size() == model.vocab_size()
    assert restored.merges() == model.merges()
    assert restored.encode(words) == model.encode(words)
    assert restored.decode(restored.encode(words)) == "".join(words)


def test_model_json_rejects_unknown_format_version() -> None:
    with pytest.raises(ValueError, match="format_version"):
        BpeModel.from_json('{"format_version":999,"merges":[]}')


def test_train_rejects_too_small_vocab() -> None:
    with pytest.raises(RuntimeError, match="at least 256"):
        train_bpe(["abc"], vocab_size=10)


def test_decode_rejects_unknown_id() -> None:
    model = train_bpe(["abc"], vocab_size=256)
    with pytest.raises(RuntimeError, match="Unknown token id"):
        model.decode([999_999])
