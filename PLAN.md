# Hugging Face tokenizer training and artifact versioning

## Context
- The repository has a local-file `kobalos bpe train` command in `src/kobalos/cli.py`.
- It reads the entire input as UTF-8, trains via `kobalos_core.tokenizer`, and currently prints a small round-trip sample; it does not persist a tokenizer or run metadata.
- `.gitignore` excludes `/data/`, suitable for local datasets and generated artifacts.
- `pyproject.toml` now declares Hugging Face's `datasets>=5.1.0`; the dependency is already correct.

## Approach
- Put tokenizer-specific training orchestration in a dedicated `src/kobalos/tokenizer/` package, separate from the general CLI and future training domains.
- Keep `src/kobalos/cli.py` as a thin command entry point that delegates tokenizer training to that package.
- Use Hugging Face WikiText-103 raw, train split, with a configurable row cap (default suitable for a first local run).
- Keep run artifacts local under the existing ignored `/data/` directory. Write each run to a unique, non-overwriting directory with a tokenizer JSON and manifest containing dataset/config/split/revision, training options, code revision, and basic run results.
- Expose tokenizer model save/load through the Rust/Python binding; the current API exposes merges and symbols but has no persistence API.
- Preserve the existing local-file workflow where practical; don't introduce a remote registry or experiment platform yet.
- Ensure artifact serialization is supported by the existing Rust/Python tokenizer API; inspect implementation before finalizing file format.

## Files to modify
- `src/kobalos/tokenizer/` — new tokenizer training package (Hugging Face loading, training orchestration, artifact writing).
- `src/kobalos/cli.py` — thin CLI delegation into the tokenizer package.
- `tests/` — cover dataset-to-training behavior, metadata, and non-overwrite guarantees.
- `README.md` — document setup, command, data/license caveat, and artifact layout.
- `crates/kobalos-core/src/tokenizer.rs` and `crates/tokenizer/src/tokenizer/bpe/model.rs` — add model serialization/deserialization as needed for tokenizer JSON persistence.

## Reuse
- `src/kobalos/cli.py::_bpe_train` currently invokes `pre_tokenize_text` and `train_bpe`; move this orchestration into the dedicated tokenizer package and retain the CLI as a delegate.
- `crates/kobalos-core/python/kobalos_core/tokenizer.py` exposes the Python tokenizer API.
- `BpeModel.merges()` and `BpeModel.symbol()` expose model details, but there is no save/load method yet.
- `pyproject.toml` already declares `datasets>=5.1.0`.
- `/data/` is already ignored in `.gitignore`.

## Steps
- [x] Use WikiText-103 raw/train with a configurable row cap; keep artifacts local under `/data/`.
- [x] Inspect tokenizer persistence: no save/load API exists, so include a Rust/Python binding addition.
- [x] Define unique run directory and manifest contract; ensure no run can overwrite another.
- [x] Implement Hugging Face dataset loading and training in `src/kobalos/tokenizer/`, with a small bounded first-run option; keep CLI integration thin.
- [x] Add tokenizer model JSON save/load support and persist the model plus reproducibility metadata.
- [x] Add focused tests for training, artifacts, and collision/overwrite behavior.
- [x] Update README with the command and verification instructions.

## Verification
- Run focused Python tests and existing `uv run pytest`.
- Run `uv run ruff check .`.
- Execute the documented command against the selected Hugging Face dataset with a small row cap; confirm tokenizer and manifest are created, then confirm a second run does not overwrite the first.

## Text sources: incremental follow-up

### Increment 1 — extract HF text loading

- [x] Define `TextSource` with lazy text-document iteration and stable source provenance.
- [x] Extract HF retrieval and text validation; retain resolved-revision pinning.
- [x] Make artifact-producing training consume the protocol while preserving the HF CLI,
  defaults, flat manifest schema, document order, and training results.
- [x] Verify with offline source tests, a non-HF test source, regression tests, build,
  and a five-axis code review.

Verification: Python tests, Rust workspace tests, Ruff lint/format, wheel/sdist build,
packaged-module inspection, and a live 10-row HF CLI run with saved-model reload passed.
Independent review found no blocking issues; its two test-coverage suggestions were addressed.

### Increment 2 — pending separate approval

- [ ] Add a UTF-8 local-file text source (one file = one document) and demonstrate swapping
  sources through the same training function.

Parquet, APIs, other modalities, snapshots, and a separate service are out of scope for
these increments. Existing local-file demo behavior remains unchanged in increment 1.
