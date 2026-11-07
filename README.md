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
