"""Tokenizer training workflows and local run artifacts."""

import json
import subprocess
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from uuid import uuid4

from kobalos.data import TextSource
from kobalos.data.huggingface import HuggingFaceTextSource
from kobalos_core.tokenizer import BpeModel, pre_tokenize_text, train_bpe


def train_text_file(input_path: str | Path, vocab_size: int, sample_size: int = 5) -> None:
    words = pre_tokenize_text(Path(input_path).read_text(encoding="utf-8"))
    model = train_bpe(words, vocab_size)
    print(f"{model!r}: {len(words)} words -> {len(model.merges())} merges")
    sample = words[:sample_size]
    ids = model.encode(sample)
    print(f"sample {sample!r} -> {ids} -> {model.decode(ids)!r}")


def train_huggingface_dataset(
    *,
    output_root: str | Path = "data/tokenizer/runs",
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-103-raw-v1",
    split: str = "train",
    revision: str = "main",
    max_rows: int = 1000,
    vocab_size: int = 8000,
) -> Path:
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")

    source = HuggingFaceTextSource(
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        split=split,
        revision=revision,
    )
    return train_text_source(
        source, output_root=output_root, max_documents=max_rows, vocab_size=vocab_size
    )


def train_text_source(
    source: TextSource,
    *,
    output_root: str | Path = "data/tokenizer/runs",
    max_documents: int = 1000,
    vocab_size: int = 8000,
) -> Path:
    """Train from text documents and save the tokenizer and source provenance.

    The manifest keeps the legacy ``rows`` count, now counting documents.
    Words are still accumulated in memory for the Rust BPE trainer.
    """
    if max_documents <= 0:
        raise ValueError("max_documents must be positive")

    words: list[str] = []
    rows = 0
    for text in islice(source.iter_texts(), max_documents):
        words.extend(pre_tokenize_text(text))
        rows += 1

    model: BpeModel = train_bpe(words, vocab_size)
    created_at = datetime.now(UTC)
    run_id = f"{created_at:%Y%m%dT%H%M%S.%fZ}-{uuid4().hex[:8]}"
    run_dir = Path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "tokenizer.json").write_text(model.to_json() + "\n", encoding="utf-8")

    try:
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_revision = None

    manifest = {
        **source.provenance,
        "format_version": 1,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "git_revision": git_revision,
        "rows": rows,
        "words": len(words),
        "vocab_size": model.vocab_size(),
        "merges": len(model.merges()),
        "normalizer": "nfkc",
        "pre_tokenizer": "whitespace",
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_dir
