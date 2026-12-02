# Todo: Vehicle image normalization prototype

Status: **Implementation complete; sample quality blocked pending user decision.**
Requirements: [SPEC.md](../SPEC.md). Design: [plan.md](plan.md).
Verified implementation slices committed. Do not process the full collection.

## 1. [x] Normalize one image through the CLI

Deliver `vehicles normalize INPUT --run RUN --output DIR` for one image,
with `--height 200` and `--model u2net` defaults.

Acceptance:
- [x] Add/lock compatible `rembg[cpu]`; check the initial model's licence.
  Classify the original with existing `predict()`; skip unknowns.
- [x] Decode separately at full resolution, preserve actual alpha or use rembg,
  crop alpha bounds with the spec's margin, mirror left, resize proportionally
  and save RGBA PNG plus settings/outcome manifest. Keep soft shadow alpha.
- [x] Test EXIF agreement, original classification input, alpha bypass, left/right/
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

## 2. [x] Batch normalization with parallel branches and timing

Acceptance:
- [x] Accept directories recursively with supported suffixes, sorted relative-path
  order and positive `--limit` counting attempts. Preserve relative directories;
  append `.png` to complete filenames to avoid same-stem collisions.
- [x] Load classifier once; lazily create at most one rembg session. Share existing
  prediction logic via a small extraction, without changing `predict()` results.
  Reuse one two-thread executor for classify/cutout branches per image; join before
  export and before starting another image. Add `--sequential` for comparison.
- [x] Record successes, unknown skips and per-file errors in one manifest; continue
  after bad images, return nonzero for errors, abort on startup/config failures.
  Tests cover model reuse, traversal/limits, collisions, mixed outcomes and
  unchanged single-image behaviour. Use events to prove branch overlap and joins,
  including skip/error cleanup, without timing-based assertions.
- [x] Add `perf_counter()` per-attempt timings to the manifest and print successful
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

- [x] Single-image and bounded batch tests pass, with no model downloads.
- [x] Original-image classification, model reuse and concurrent branch joins pass.
- [x] Timing accounting and successful-export aggregates are verified offline.

## 3. [x] Document and review a small real-image sample

Acceptance:
- [x] Document commands, first-use weight download, mirrored lettering and shadow
  limitations, timing definitions and `--sequential` in README. Select about 40
  varied source images explicitly rather than assuming the first 40 sorted files
  are representative.
- [x] Export only that sample into a separate ignored directory. Inspect outputs on
  light/dark backgrounds for direction, shadows, white-car edges, checkerboards,
  crop and sizing. Run both parallel/default and `--sequential` on the same sample
  into separate new output directories with cached weights. Record mean/min/max,
  total wall time, counts, sample paths and failures; do not assume a speedup.
  Stop to discuss if shadow quality is inadequate; no unapproved algorithm work.
- [x] Run regression, lint/format and build checks; record actual results below.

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
- [x] Failures/limitations and verification results are recorded.
- [x] Stopped before bulk processing or further model/algorithm changes.

## Execution notes

### Task 1 — implemented and reviewed
- RED: new focused tests failed importing the not-yet-existing normalization module.
- GREEN: 13 normalization checks; full suite **416 passed**, six existing sklearn warnings.
  Build and changed-file Ruff checks pass; CLI help and diff whitespace checked.
- Independent read-only review: no task-1 blockers. Added session/provider/setup-failure
  tests in response to its coverage notes. Real segmentation quality remains task 3.
- Added rembg 2.0.88 / CPU ONNX runtime; no existing locked package versions changed.
  rembg is MIT; initial u2net/u2netp source project is Apache-2.0:
  https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE .
  This does not establish rights to the source car photos or imply every rembg
  backend is commercially usable; CLI restricts selection to these two local models.
- Global Ruff lint/format fail on **pre-existing**
  `scripts/agent_label_vehicle_batch.py:103` (long line and missing final newline),
  confirmed in HEAD. Left unrelated code untouched; no checks suppressed.
- No real model download or collection export during task 1.

### Task 2 — implemented and reviewed
- RED: eight new checks failed for missing batch/concurrency/timing behaviour.
  GREEN: 21 normalization checks, then four extra review regression cases.
- Independent review found a reserved output namespace collision and lost
  classification metadata on cutout errors. Reproduced all four cases RED;
  added preflight file/directory conflict checks and retained prediction fields.
  Follow-up independent review: both resolved, no blockers.
- Final verification: **25 normalization / 52 focused vehicle / 428 full tests
  passed** (six existing sklearn warnings). Build, CLI help, diff whitespace and
  changed-file Ruff lint/format pass. Global Ruff retains only the task-1
  pre-existing script issue; no suppressions or unrelated edits.
- Parallel branches are joined before export/next image. Session reuse, sequential
  comparison, fake-clock aggregates and no-export statistics are tested.
- Bounded review selection prepared under ignored
  `data/vehicles/normalized/prototype-review/`: 40 explicitly selected images
  from four inspected contact sheets, 22 with existing alpha and 18 opaque.
  Originals/copies hash-verified; selection and hashes recorded locally.

### Task 3 — review performed; quality gate NOT accepted
- Used selected classifier run
  `20261201T201043.960440Z-d3e9e461c3c248fa9712ff8e2d3e9b73`.
  Cached u2net weights once from rembg's official release (176 MB) before timing.
  No source images uploaded; no training or classifier evaluation command run.
- Sample: explicit ranks 1,3,4,5,7,10,11,18,26,30,31,34,35,39,281,284,285,286,
  287,294,295,297,298,307,314,318,320,601,602,603,604,606,608,610,616,625,635,
  638,977,989 in the existing labeling batch. This intentionally selected sample
  is not a random accuracy benchmark or representative alpha-frequency estimate.
- Local evidence: `data/vehicles/normalized/prototype-review/` contains
  `selection.json` (source hashes/paths), `environment.json`, `inputs/`,
  `parallel/`, `sequential/`, mode-specific `*-summary.json`, and
  `review-1.jpg` through `review-4.jpg` (original/light/dark columns).
- Both modes: **40 attempted / 40 exported / 0 skipped / 0 errors**.
  16 left predictions mirrored, 24 right unchanged; 22 alpha bypasses, 18 rembg.
  Verified all outputs RGBA/200 px high, pixel-identical across modes, and original
  and copied input hashes unchanged. Visually inspected all four sheets; no
  obvious remaining left-facing exports. Not an independent accuracy claim.
- Apple M3 Pro, macOS arm64, Python 3.13.11, rembg 2.0.88 / ONNX CPU.
  Single cached-weight comparison (includes per-command model initialization):

  | Mode | Mean/image | Min/image | Max/image | Total, 40 images |
  |---|---:|---:|---:|---:|
  | Parallel | 0.1620 s | 0.0144 s | 0.9733 s | 8.0170 s |
  | Sequential | 0.1618 s | 0.0146 s | 0.8590 s | 7.6394 s |

  Parallel was about 5% slower in total in this one pair; not evidence of a stable
  speed difference. Default remains parallel as requested; `--sequential` is
  available. Within the parallel run, existing-alpha mean was 0.0201 s (22 images)
  and rembg mean 0.3355 s (18; includes first-session initialization). Do not
  extrapolate the mixed sample mean to an all-opaque collection.
- **Quality blocker — shadows:** rembg drops visible ground shadows on opaque
  examples, e.g. rank 7 (`1/019c9a24-5f95-7f4d-a430-dca63611bb1f.png`).
  Existing-alpha shadows are retained, but soft alpha cannot recover shadows
  the segmentation model deleted. No custom shadow reconstruction attempted.
- **Quality blocker — imperfect existing transparency:** rank 1
  (`189/2195248e6bb1795d805fdd8c9120c69c.png`) has actual alpha yet retains
  a conspicuous white background rectangle on dark. Other alpha inputs have
  pale shadow/edge contamination (e.g. ranks 18, 284, 638).
  The approved alpha-bypass rule is too optimistic for these source assets.
- Stop for user decision: allow removing/rebuilding shadows, or investigate
  retaining them; and approve reprocessing imperfect-alpha images rather than
  automatically trusting any alpha. No full-collection export or new model test.
- README documents usage/timing/limitations. Last executable-code verification:
  **428 full tests passed**, six existing sklearn warnings; build and changed-file
  Ruff checks pass. No code changed during task 3. Global Ruff still reports the
  pre-existing script formatting issue recorded under task 1.
- Independent task-3 review checked README timing against implementation, read
  local timing summaries and inspected four review sheets. No documentation
  blockers; confirmed that quality acceptance remains blocked. Tests/hashes were
  not independently rerun by that reviewer.
