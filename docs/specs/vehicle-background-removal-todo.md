# Todo: Vehicle background-removal evaluation

Spec: [spec](vehicle-background-removal.md). Plan: [plan](vehicle-background-removal-plan.md).
Focused tests: `uv run --group background pytest tests/test_vehicle_background.py`.
Full checks: `uv run pytest && uv run ruff check src tests && uv run ruff format --check src tests`.

## Status

Recommended **u2net-aspect** under the revised bars (SPEC Decisions 6–7):
rescored report `20261205T133340.339855Z-12b8785efb5842e290ff9c018ee3faa2`.
User reviewed the 20 worst images: acceptable (defects are mostly ground shadows).
Open follow-up: reject images with more than one vehicle (sheet #18,
`89bc719d027dc4f5.jpg`); needs its own spec.

## Phase 1: Core and fail-fast probe

## Task 1: Background core with rembg removers + teacher probe

**Description:** Add the `background` dependency group (`rembg[cpu]==2.0.88`,
`onnx`). Create `background.py` with:
- the model table: name, kind, input size, licence and licence source, role
  (candidate or teacher);
- `create_remover(name, threads)`, returning a callable that maps an RGB image
  to an L mask at source size, via `new_session(...).predict`;
- `flatten_on_white`;
- `combine_alpha`: `min(model, original)` for alpha inputs;
- `cutout`: crop to alpha bounds; an empty mask is an error;
- `encode_png`.

Run a one-off probe outside the CLI:
- the teacher on ~20 sources covering every category, including banners,
  badges and white cars;
- write a dark/light sheet to `data/vehicles/background/probe/`;
- download every candidate's weights once.

**Acceptance criteria:**
- [x] The allowlist rejects unknown, remote and non-commercial models with a
      clear error. Thread count reaches `SessionOptions` intra and inter op.
- [x] Flatten, combine, cutout and empty-mask behaviour are covered by offline
      tests with stub masks.
- [x] The probe sheet exists, and the user agrees the teacher is usable. If more
      than about 20% of probe images look wrong, stop and discuss.
      _Probe: `data/vehicles/background/probe/teacher-probe.png`, 22 images
      (7 white, 4 alpha, 4 alpha_matte, 7 other incl. 2 PREMIUM banners, 1 heavy
      shadow, 9 white/silver cars). Agent review: 22/22 usable; user sign-off
      pending at Checkpoint 1._

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] `uv run pytest` (main install still works without the group)
- [x] Manual: inspect the probe sheet on dark and light backgrounds

**Dependencies:** None

**Files likely touched:** `pyproject.toml`, `uv.lock`,
`src/huginn/vehicles/background.py`, `tests/test_vehicle_background.py`

**Estimated scope:** M

## Task 2: Aspect-preserving direct-ORT removers

**Description:** Add the `u2net-aspect` and `u2netp-aspect` candidates.
- Rewrite rembg's cached ONNX file with a dynamic H/W input. Cache the
  rewritten file next to the report or in a model cache dir and keep the
  original's hash.
- Resize to long side 320 with both sides rounded to multiples of 32, using
  rembg's normalisation. Min-max normalise the output and resize back to
  source size.

**Acceptance criteria:**
- [x] `aspect_size` is correct for landscape, portrait, tiny and huge inputs,
      with a minimum of 32.
- [x] The rewritten model accepts non-square inputs and matches the fixed model
      at 320×320 within a small tolerance. This test is skipped without `onnx`
      or cached weights.
- [x] Both variants are in the model table with licences.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: one real image through each variant produces a plausible mask
      _(2 images × all 7 candidates; u2netp-aspect keeps a PREMIUM banner.)_

**Dependencies:** Task 1

**Files likely touched:** `src/huginn/vehicles/background.py`,
`tests/test_vehicle_background.py`

**Estimated scope:** S

### Checkpoint 1
- [x] Tests and Ruff pass
- [x] All weights are cached and every candidate produces a mask
- [x] Teacher probe accepted by the user _(implicitly: user accepted all 140 references)_

## Phase 2: Evaluation set

## Task 3: `background sample`

**Description:** Create `background_eval.sample_eval_set(snapshot, seed,
targets, output_root)` and the CLI command.
- Read the snapshot inventory and deduplicate by SHA-256. Decode safely, reusing
  the existing limits.
- Classify each image as `white`, `alpha`, `alpha_matte` or `other` by the spec
  rules, then pick seeded per-category targets (60/30/15/35).
- Copy the chosen images with hashes and write a manifest with the snapshot id,
  seed, rules, counts and code provenance. Publish atomically.

**Acceptance criteria:**
- [x] Deterministic for a seed; no duplicate hashes; sources unchanged.
- [x] Category rules are tested on synthetic images (white border, transparent
      border, matte, yellow border).
- [x] Fails clearly if a category cannot reach its target. Never overwrites an
      existing set.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: `uv run --group background huginn vehicles background sample
      data/vehicles/sources/<snapshot-id>` yields ~140 images with the expected
      counts _(set `20261205T085039.183365Z-e578de34436d4997827fcf65b034f280`:
      60/30/15/35, 1 undecodable skipped; `other` ≈ 15 banners, 3 checkerboards,
      rest tight crops on white/grey)_

**Dependencies:** Task 1

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`src/huginn/cli.py`, `tests/test_vehicle_background.py`

**Estimated scope:** M

## Task 4: `background reference`

**Description:** For a sampled set:
- run the teacher on each white-flattened image and combine alpha;
- save `references/<name>.png` (L, full source resolution);
- compute tags: `light_vehicle` (median body luminance threshold) and `large`
  (more than 1 Mpx);
- write numbered dark/light review sheets and `review.csv`
  (`name, category, tags, status, reason`). Status and reason start blank.

The command is idempotent only into an empty references dir and never
overwrites.

**Acceptance criteria:**
- [x] Uses only the teacher-role model. A stub teacher in tests produces
      references, tags and a CSV with blank statuses.
- [x] Sheets show the original, the cutout on dark and the cutout on light,
      with the review-row number visible.
- [x] Tag thresholds are tested on synthetic light and dark bodies.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: run on the real set; sheets are readable at a glance
      _(Small sources are now enlarged; for the drafted set use
      `references/sheets-enlarged/`, regenerated from the unchanged masks.)_

_Layout: everything lands atomically in `<set>/references/`: `<stem>.png` masks,
`references.json` (hashes, tags, teacher + weights hash), `sheets/NNN.jpg`, and
`review.csv`._

**Dependencies:** Tasks 1, 3

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`src/huginn/cli.py`, `tests/test_vehicle_background.py`

**Estimated scope:** M

### Checkpoint 2 (human)
- [x] The user fills every `review.csv` row: `accepted` or `excluded` + reason _(all 140 accepted)_

## Phase 3: Freeze and benchmark

## Task 5: `background freeze`

**Description:**
- Validate `review.csv`: every row has a valid status; excluded rows have a
  reason; no extra or missing rows.
- Verify image and reference hashes against the sample manifest.
- Publish a new frozen set (atomic, no overwrite) containing:
  - accepted images and references;
  - the review CSV;
  - counts per category and tag (accepted/excluded);
  - the teacher name;
  - an `eval_hashes` list for future training exclusion.

**Acceptance criteria:**
- [x] Rejects blank or invalid statuses, excluded rows without a reason, hash
      mismatches and an existing destination.
- [x] Counts are correct. Warns, without failing, when the spec minimums are not
      met (≥120 accepted, ≥10 per category, ≥15 `light_vehicle`).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_background.py`
- [x] Manual: freeze the reviewed real set; the printed counts match the spec
      minimums _(140/0; no warnings)_

_Frozen sets are published under `data/vehicles/background/eval-sets/` with
`kind: background-eval-frozen`; `load_frozen_set` re-verifies every hash._

**Dependencies:** Task 4 + Checkpoint 2

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`src/huginn/cli.py`, `tests/test_vehicle_background.py`

**Estimated scope:** S

## Task 6: Benchmark quality slice

**Description:** Add the metric functions:
- `iou` (at alpha ≥ 0.5);
- `alpha_mae`;
- `background_leakage` (alpha > 0.1 on reference background).

Also add `benchmark(frozen_set, candidates, threads, output_root)`, which for
now runs in-process. For each image it runs flatten → mask → combine →
cutout → PNG and records per-image metrics. Aggregate overall, per category
and per tag, and list the 10 worst images. Write `results.json`. The CLI is
`background benchmark --candidates ... --threads ...`.

**Acceptance criteria:**
- [x] Metrics are tested on hand-built masks, including empty foreground and
      empty background.
- [x] With a stub candidate, `results.json` has the documented per-image and
      aggregate fields. Only frozen sets are accepted.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: `--candidates u2netp --threads 2` on the real frozen set finishes
      with plausible numbers _(full run on the frozen set)_

**Dependencies:** Tasks 1, 5

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`src/huginn/cli.py`, `tests/test_vehicle_background.py`

**Estimated scope:** M

## Task 7: Benchmark isolation, latency and environment

**Description:** Move each (candidate, threads) run into a spawn child.
- The child loads the session, warms up on 3 images and times each image from
  encoded bytes to PNG bytes with `perf_counter`.
- It returns latencies, setup time, peak RSS (normalised to bytes per platform)
  and masks; the parent computes metrics.
- Record the environment: CPU/machine, OS, Python, onnxruntime, rembg, and
  model file hashes and licences.

**Acceptance criteria:**
- [x] Latency stats (mean/p50/p95/max) are tested with a fake clock. RSS unit
      conversion is tested for macOS and Linux.
- [x] A child failure is reported per candidate without aborting other
      candidates.
- [x] Thread settings are recorded per run and reach `SessionOptions`.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: `--candidates u2net u2netp --threads 2 4` shows lower latency at
      4 threads and sensible RSS _(smoke copy: u2net p95 715→400 ms, u2netp
      294→166 ms; peak RSS 0.7–0.95 GiB)_

**Dependencies:** Task 6

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`tests/test_vehicle_background.py`

**Estimated scope:** M

## Task 8: Summary, decision rule and sheets

**Description:** Write `summary.md` containing:
- a table per candidate × threads: quality, latency, RSS, licence;
- per-category/tag quality;
- excluded counts and the teacher-bias note;
- the local-estimate caveat;
- the decision-rule outcome.

The decision rule picks the fastest candidate, by p95 at 2 threads, that
passes:
- IoU ≥ 0.97 overall and ≥ 0.95 per category/tag;
- leakage ≤ 0.5%;
- p95 ≤ 300 ms;
- a commercially usable licence.

Otherwise the outcome is "none qualifies → mask-head spec next". Also write
dark/light sheets of each candidate's worst images (20 for the recommended one).

**Acceptance criteria:**
- [x] The decision rule is tested with stub results: a passing candidate is
      picked; a candidate failing a single category, an unknown licence or
      latency is rejected; none passing gives the mask-head outcome.
- [x] Sheets exist for every candidate. The recommended candidate's sheet holds
      20 images.

**Verification:**
- [x] `uv run --group background pytest tests/test_vehicle_background.py`
- [x] Manual: `summary.md` reads clearly on its own _(smoke copy)_

**Dependencies:** Task 7

**Files likely touched:** `src/huginn/vehicles/background_eval.py`,
`tests/test_vehicle_background.py`

**Estimated scope:** S

### Checkpoint 3
- [x] Full run: all candidates at `--threads 2 4` on the frozen set
- [x] The user reviews the recommended candidate's 20 worst images on dark and
      light backgrounds _(u2net-aspect: acceptable; follow-up: reject multi-vehicle
      images)_
- [x] Full tests and Ruff pass

## Phase 4: Documentation

## Task 9: README and spec status

**Description:** Add a short README section with the four commands, the review
step, where artifacts land, and the caveats (local estimates, teacher bias).
Update the SPEC status and record the final recommendation and its report path.

**Acceptance criteria:**
- [x] A new user can run sample → reference → review → freeze → benchmark from
      the README alone.
- [x] SPEC shows the outcome and links the report id.

**Verification:**
- [x] `uv run pytest && uv run ruff check src tests && uv run ruff format --check src tests`

**Dependencies:** Checkpoint 3

**Files likely touched:** `README.md`, `SPEC.md`

**Estimated scope:** XS

### Checkpoint: Complete
- [x] All SPEC success criteria checked _(bars unmet by every candidate → valid outcome)_
- [x] Recommendation or "mask-head next" recorded
