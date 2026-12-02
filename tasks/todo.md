# Todo: Vehicle image normalization prototype

Status: **Approved for autonomous implementation with per-task review/commits.**
Requirements: [SPEC.md](../SPEC.md). Design: [plan.md](plan.md).
No implementation started. Commit each verified slice; do not process the full collection.

## 1. [ ] Normalize one image through the CLI

Deliver `vehicles normalize INPUT --run RUN --output DIR` for one image,
with `--height 200` and `--model u2net` defaults.

Acceptance:
- [ ] Add/lock compatible `rembg[cpu]`; check the initial model's licence.
  Classify the original with existing `predict()`; skip unknowns.
- [ ] Decode separately at full resolution, preserve actual alpha or use rembg,
  crop alpha bounds with the spec's margin, mirror left, resize proportionally
  and save RGBA PNG plus settings/outcome manifest. Keep soft shadow alpha.
- [ ] Test EXIF agreement, original classification input, alpha bypass, left/right/
  unknown behaviour, exact height/auto width, empty masks and invalid images.
  Validate options, protect inputs and reject nonempty/overlapping outputs.

Verify:
```sh
uv run pytest tests/test_vehicle_normalization.py
uv run huginn vehicles normalize --help
uv run ruff check .
uv run ruff format --check .
```
Files: `src/huginn/vehicles/normalization.py`, `src/huginn/cli.py`,
`tests/test_vehicle_normalization.py`, `pyproject.toml`, `uv.lock`.
Depends on: plan approval. Scope: medium (five files).

## 2. [ ] Batch normalization with parallel branches and timing

Acceptance:
- [ ] Accept directories recursively with supported suffixes, sorted relative-path
  order and positive `--limit` counting attempts. Preserve relative directories;
  append `.png` to complete filenames to avoid same-stem collisions.
- [ ] Load classifier once; lazily create at most one rembg session. Share existing
  prediction logic via a small extraction, without changing `predict()` results.
  Reuse one two-thread executor for classify/cutout branches per image; join before
  export and before starting another image. Add `--sequential` for comparison.
- [ ] Record successes, unknown skips and per-file errors in one manifest; continue
  after bad images, return nonzero for errors, abort on startup/config failures.
  Tests cover model reuse, traversal/limits, collisions, mixed outcomes and
  unchanged single-image behaviour. Use events to prove branch overlap and joins,
  including skip/error cleanup, without timing-based assertions.
- [ ] Add `perf_counter()` per-attempt timings to the manifest and print successful
  image mean/min/max, outcome counts and total pipeline wall time. Total includes
  startup, traversal, all attempts, output/manifest writes and executor shutdown;
  excludes uv/Python startup and summary printing. Test with a fake clock,
  including no exports; disclose first-use rembg startup/download in image timing.

Verify:
```sh
uv run pytest tests/test_vehicle_normalization.py tests/test_vehicle_training.py tests/test_vehicle_workflow.py
uv run ruff check .
uv run ruff format --check .
```
Files: `normalization.py`, `training.py`, `cli.py` (all under
`src/huginn/vehicles/` except `src/huginn/cli.py`),
`tests/test_vehicle_normalization.py`.
Depends on: 1. Scope: medium (four files).

### Checkpoint: working CLI

- [ ] Single-image and bounded batch tests pass, with no model downloads.
- [ ] Original-image classification, model reuse and concurrent branch joins pass.
- [ ] Timing accounting and successful-export aggregates are verified offline.

## 3. [ ] Document and review a small real-image sample

Acceptance:
- [ ] Document commands, first-use weight download, mirrored lettering and shadow
  limitations, timing definitions and `--sequential` in README. Select about 40
  varied source images explicitly rather
  than assuming the first 40 sorted files are representative.
- [ ] Export only that sample into a separate ignored directory. Inspect outputs on
  light/dark backgrounds for direction, shadows, white-car edges, checkerboards,
  crop and sizing. Run both parallel/default and `--sequential` on the same sample
  into separate new output directories with cached weights. Record mean/min/max,
  total wall time, counts, sample paths and failures; do not assume a speedup.
  Stop to discuss if shadow quality is inadequate; no unapproved algorithm work.
- [ ] Run regression, lint/format and build checks; record actual results below.

Verify:
```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```
Files: `README.md`, `tasks/todo.md`; review assets remain ignored under `data/`.
Depends on: 2 and working-CLI checkpoint. Scope: small.

### Checkpoint: sample approval

- [ ] User accepts sample quality, including shadows and dark-mode edges.
- [ ] Failures/limitations and verification results are recorded.
- [ ] Stop before bulk processing or further model/algorithm changes.

## Execution notes

None yet.
