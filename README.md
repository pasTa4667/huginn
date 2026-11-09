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

## Preserving the tariff experiment's source

```sh
uv run kobalos tariffs fetch
uv run kobalos tariffs fetch --help
```

This downloads the approved, commit-pinned public JSON export from
[stiles/trump-truth-social-archive](https://github.com/stiles/trump-truth-social-archive),
not its scraper. No X credentials or database are needed. Each successful fetch creates
`data/tariffs/sources/<snapshot-id>/archive.json` (exact bytes) and `manifest.json`
(revision, URL, SHA-256, retrieval time, observed counts/date range, and license reference).
Prior snapshots are never reused; failed downloads/validation are not published.
Downloads have a 64 MiB limit, a 30-second socket timeout, and a 120-second deadline
checked between reads (a final read may take one additional socket timeout).

`TruthSocialSource(snapshot_path)` from `kobalos.data.truth_social` verifies local
checksums/manifests without network access. `iter_records()` exposes the original
ID, timezone-bearing timestamp, content, URL, media, and any optional fields;
`iter_texts()` adapts content to `TextSource`. The JSON is parsed in memory under
the size cap; it is not a streaming JSON parser. Text, ordering, and identical duplicate
records remain unchanged. Cleaning, eligibility decisions, and labeling are separate steps.

Keep snapshots local under ignored `/data/`. The archive repository is CC0, but that
is not a blanket clearance of third-party rights in posts. Observed dates do not prove
complete coverage, and the archive has no reliable reply/repost/quote flags.

## Preparing candidates for manual review

```sh
uv run kobalos tariffs prepare data/tariffs/sources/<snapshot-id>
uv run kobalos tariffs prepare --help
```

Preparation is offline and leaves the snapshot unchanged. A unique batch under
`data/tariffs/labeling/` contains `labels.csv` (earliest up-to-300 provisional
candidates), ordered `replacements.csv`, exclusions/near-duplicate review CSVs,
cleaned context in `posts.json`, a copied `guide.md`, and a checksummed manifest.
Labels are blank. Selection starts March 20, 2025 UTC, ordered by timestamp then
numeric ID; it never filters on tariff keywords. Unresolved encoding, missing
text, link-only content, and account mismatches are audited rather than guessed.

Stop at checkpoint A: review language, attribution, media/context, encoding
repairs, lexical duplicate suggestions, and the draft guide before labeling.
Use a UTF-8 text/CSV editor, not a spreadsheet (formula execution and ID rounding
risks). See [the labeling workflow](docs/tariff-labeling-guide.md). Dataset freeze
and training are not implemented yet; no model labels are supplied.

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
