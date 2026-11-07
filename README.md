# kobalos

Model training application with a Rust core.

```
kobalos/
├── crates/
│   ├── tokenizer/        Pure Rust: byte-level BPE (normalize → pre-tokenize → train/encode)
│   └── kobalos-core/     PyO3 bindings → Python package `kobalos_core` (tokenizer today;
│                         embedding, tensor, ... later, one submodule per crate)
├── src/kobalos/          Python app: config, Postgres+pgvector (SQLAlchemy/Alembic), CLI, training
├── tests/                Python tests (Rust tests live next to each crate)
├── docker-compose.yml    pgvector Postgres + app
└── Dockerfile
```

## Setup

Requires [uv](https://docs.astral.sh/uv/), a Rust toolchain, and Docker.

```sh
cp .env.example .env
uv sync                       # creates .venv, builds kobalos-core via maturin
docker compose up -d db       # Postgres 18 + pgvector on localhost:5432
uv run alembic upgrade head   # enables the vector extension, creates tables
uv run kobalos db check
```

## Everyday commands

```sh
cargo test --workspace                       # Rust tests
uv run pytest                                # Python tests (db tests skip if Postgres is down)
uv sync --reinstall-package kobalos-core     # rebuild bindings after editing Rust
uv run ruff check . && uv run ruff format .

uv run kobalos bpe train path/to/corpus.txt --vocab-size 2000
uv run kobalos bpe train-hf --max-rows 1000 --vocab-size 8000
uv run alembic revision --autogenerate -m "add thing"
docker compose run --rm app kobalos db check # run the app inside Docker
```

## Tokenizer training artifacts

`kobalos bpe train-hf` streams the WikiText-103 raw training split (default: first 1,000 rows) and writes an immutable run under `data/tokenizer/runs/<run-id>/`:

- `tokenizer.json` — versioned BPE merge table; load with `BpeModel.from_json(...)`.
- `manifest.json` — dataset/config/split, resolved Hugging Face revision, training settings, row/word counts, and source Git revision.

Use `--revision` to select a Hugging Face dataset revision; the recorded revision is resolved to its commit SHA. Use `--output-root` to change the local artifact location. `/data/` is ignored by Git. Review the dataset card and license before using the corpus outside local experimentation.

## Text sources

`src/kobalos/data/` separates retrieving text from tokenizer training:

- `TextSource` is a Python `Protocol`: an interface with `iter_texts() -> Iterator[str]`
  and a `provenance` mapping of source-specific string fields. A matching class satisfies
  the interface without inheriting from it, similar to implementing a Rust trait.
  Type annotations describe the contract; Python does not enforce them at runtime.
- `HuggingFaceTextSource` resolves the requested revision on construction, then streams
  documents lazily from the pinned revision. Each text row is one document, including
  empty strings and text containing newlines. Invalid text rows fail rather than being skipped.
- `train_text_source()` limits document consumption, tokenizes, trains, and writes artifacts.
  Retrieval errors propagate without saving a training run. The trainer still accumulates
  words in memory; lazy retrieval does not make BPE training memory-bounded.

```python
from kobalos.data.huggingface import HuggingFaceTextSource
from kobalos.tokenizer.training import train_text_source

source = HuggingFaceTextSource()
run_dir = train_text_source(source, max_documents=1000, vocab_size=8000)
```

The existing `train-hf` command delegates to this workflow without changing its options or
manifest format. Provenance fields remain at the manifest root; sources must not reuse
training field names. The legacy `rows` field counts documents. Provenance identifies a
source but is not a preserved corpus snapshot. Local-file, Parquet, and API text sources
are not implemented yet; the existing `bpe train` file demo is unchanged.

See [Python protocols](https://docs.python.org/3.12/library/typing.html#typing.Protocol)
for the structural-typing model.

## Using the Rust core from Python

```python
from kobalos_core.tokenizer import pre_tokenize_text, train_bpe

words = pre_tokenize_text("the quick brown fox", normalizer="nfkc", pre_tokenizer="whitespace")
model = train_bpe(words, vocab_size=300)
ids = model.encode(words)
assert model.decode(ids) == "".join(words)
```

## Adding a new Rust module (e.g. `embedding`)

1. `crates/embedding/` — a normal Rust crate; add it to `[workspace.dependencies]` in `Cargo.toml`.
2. `crates/kobalos-core/src/embedding.rs` — `#[pyclass]`/`#[pyfunction]` wrappers with a `register(m)` fn; call it from `src/lib.rs`.
3. `crates/kobalos-core/python/kobalos_core/embedding.py` — re-export from `kobalos_core._native`; add stubs to `_native.pyi`.
4. `uv sync --reinstall-package kobalos-core`.
