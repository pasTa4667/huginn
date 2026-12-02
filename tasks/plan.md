# Plan: Vehicle image normalization prototype

Status: **Implementation complete; sample quality gate blocked.**
Requirements: [SPEC.md](../SPEC.md). Checklist: [todo.md](todo.md).
All three tasks executed and reviewed; see todo.md for verification and sample
quality blockers. Stop for user decision before more processing or algorithm changes.

## Design and dependencies

One normalization module and a thin `huginn vehicles normalize` handler.
CPU execution with two concurrent branches per image via one reused two-thread
executor. Images remain sequential; no services, process pools or training changes.

```text
Original file
  ├── classify original ─────────────────── direction / unknown ─┐
  └── full-resolution EXIF → alpha/rembg → crop ── cutout ───────┤
                                                               ↓ join
                                            skip unknown OR mirror if left
                                                               ↓
                                              resize → PNG + manifest
```

Classification must use original pixels and the existing preprocessing, not the
cropped/rembg output. Unknown predictions skip export. Preserve soft alpha and
shadows; default height 200 px, proportional width.

## Three vertical slices

1. **One image through the CLI.** Add/lock rembg, explicitly select u2net, and
   deliver the complete original-to-PNG path with a manifest. Reuse existing
   `training.predict()` initially; one image requires only one classifier load.
   Test alpha reuse, EXIF, crop/flip/resize, unknowns and input/output safety.
2. **A folder through the same CLI.** Add recursive deterministic traversal,
   `--limit`, relative output paths and per-file outcomes. Extract the smallest
   shared inference helper in `training.py` so batch processing loads the
   classifier once, while keeping existing `predict()` behaviour unchanged.
   Create rembg's session lazily at most once, only if an opaque image needs it.
   Run classify and cutout branches concurrently per image, joining before export;
   add `--sequential` for comparison. Add lightweight wall-time statistics.
3. **Bounded real-image review.** Document usage, run all checks, and review about
   40 representative inputs on light/dark backgrounds. Compare parallel and
   sequential cached-weight runs; record timing summaries and failures.

Dependencies/build order: **1 → 2 → 3**. Each code slice includes its tests.
Detailed acceptance criteria and verification commands live in `todo.md`.

## Checkpoints

- After slice 2: demonstrate single-file and batch CLI with offline tests passing;
  confirm original classification and model reuse before the real sample.
- After slice 3: present sample assets and limitations for user approval.
  Do not continue to a full-collection export automatically.

## Reuse and scope limits

- `vehicles/images.py`: reuse size limits, not its 224-square output for assets.
- `vehicles/training.py`: reuse loading, tensor preprocessing and abstention.
- `cli.py`: existing argparse/lazy-import patterns.
- Existing vehicle tests: protect prediction and workflow behaviour.
- Local PNGs and a small JSON manifest only; no caching/resume framework,
  custom shadow reconstruction, retraining or unrelated refactoring.

## Timing and concurrency

Use `perf_counter()` only. Record each attempt's wall seconds in the manifest;
print exported-image mean/min/max, outcome counts and total pipeline wall time.
Total starts at handler entry (before lazy imports/model loading) and ends after
all image/manifest writes and executor shutdown; summary printing is excluded.
Per-image timing spans concurrent work through export, not the sum of branch times.
First opaque-image timing may include lazy rembg startup; total includes all startup.
Empty exports give unavailable statistics. No stage profiler or dashboard.

Parallel CPU inference can contend with PyTorch/ONNX internal threads, so compare
with `--sequential` rather than promising a speedup. Always join both branches,
even on a skip/error, before continuing. Test overlap with events, not elapsed-time
thresholds; test statistics with a controlled clock.

## Main risk: shadows and edge quality

Existing transparent shadows can be preserved directly. rembg may remove shadows
from opaque inputs or leave halos/checkerboards. First review actual output with
the initial model; do not assume preserving soft alpha recovers a deleted shadow.
If unacceptable, stop and discuss examples before expanding model/algorithm scope.
Verify model-weight commercial licensing before website use.

## Verification

Automated tests use generated images and stubbed model inference, with no network
or real-model downloads. Run focused tests during each slice; before the review
checkpoint run full pytest, Ruff lint/format and build. Real model quality and
warm processing time are measured only in the bounded local review.
