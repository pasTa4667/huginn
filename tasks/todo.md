# Todo: Vehicle image usability

Spec: [SPEC.md](../SPEC.md). Plan: [plan.md](plan.md).
Focused tests: `uv run pytest tests/test_vehicle_usability.py`.
Full checks: `uv run pytest && uv run ruff check src tests && uv run ruff format --check src tests`.

## Phase 1: Real data and early risk check

## Task 1: Taxonomy and extra mining signals

**Description:** Create `usability_data.py` with the taxonomy (`REASONS`,
`OUTPUTS`, `other`, label values) and pure mining-signal functions:
- `edge_touch(box, size)`: the vehicle box touches the left or right image
  edge;
- `too_small(box)`: the detected vehicle is shorter than 40 px (was "narrower than
  120 px"; changed at Checkpoint 1, see SPEC Decision 2);
- `jpeg_quality(image)`: estimated from the quantisation tables, `None` for
  non-JPEG;
- `blur_score(image)`: Laplacian variance on grey.

`scripts/mine_vehicle_issues.py` imports them and adds the flags `cut_off`,
`too_small` and `artifacts` (JPEG quality < 30 or blur below a fixed value). Re-run
the flags from the saved detections (`--detections`) with no model run.

**Acceptance criteria:**
- [x] Signal functions are tested on generated images: edge-touching vs centred
      boxes, heights around 40 px, JPEG saved at q=10 vs q=90, sharp vs blurred.
- [x] A new mining run (reusing detections) lists candidate counts for all flags.

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: inspect the `cut_off`, `too_small` and `artifacts` candidate sheets

**Dependencies:** None

**Files likely touched:** `src/huginn/vehicles/usability_data.py`,
`scripts/mine_vehicle_issues.py`, `tests/test_vehicle_usability.py`

**Estimated scope:** S

## Task 2: `usability prepare`

**Description:** `prepare_batch(snapshot, mining, random, seed, output_root)`
builds the review pool, unique by SHA-256:
- every mining candidate;
- every image in orientation dataset `…d280e2e0`;
- `random` further seeded images.

It publishes a batch with:
- `pool.json`: per image, hash, path, source size, mining flags and origin;
- `review.csv` with the spec's columns, labels blank;
- sheets: mining-flagged rows first, large, on dark and light backgrounds; then
  the rest in a compact numbered grid;
- a copy of `docs/vehicle-usability-labeling-guide.md` (written in this task)
  with its hash;
- a manifest.

CLI: `vehicles usability prepare`.

**Acceptance criteria:**
- [x] Deterministic for a seed; no duplicate hashes; sources and the mining run
      unchanged; never overwrites.
- [x] Every mining candidate and orientation image is in the pool; `review.csv`
      starts blank.
- [x] The labeling guide defines each reason with examples, lists the usable
      edge cases (front/rear, small on canvas, banners beside) and explains the
      check flow.

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: real batch of about 2,100 rows; sheets readable

**Dependencies:** Task 1

**Files likely touched:** `src/huginn/vehicles/usability_data.py`, `src/huginn/cli.py`,
`docs/vehicle-usability-labeling-guide.md`, `tests/test_vehicle_usability.py`

**Estimated scope:** M

## Task 3: Agent first review

**Description:** Review every sheet by eye and fill `label`, `reasons`, `note`,
`agent_label`, `agent_reasons` and `annotator=agent` through a small helper
(`apply_agent_review(batch, decisions)`). The helper writes only the agent and
label columns and never `checked_by`. Re-render a "flagged by agent" sheet set so
the user can check unusable rows first.

**Acceptance criteria:**
- [x] Every row has an agent label; unusable rows have ≥ 1 reason; `other` has a
      note.
- [x] The helper refuses to touch `checked_by` / `checked_at` and rejects unknown
      names or reasons (tested).
- [x] A summary of counts per reason goes to the user.

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: the agent-flagged sheets show the expected kinds of problems

**Outcome:** batch `data/vehicles/usability/labeling/20261205T192037.948986Z-a40acc31fbf840679b59d5ef0146a86f`
(2,142 rows: 255 mining, 910 orientation, 1,000 random; 2 undecodable excluded).
First pass: 2,059 usable, 83 unusable (`too_small` 40 under the old 120 px width rule).
After the `too_small` rule change (vehicle < 40 px tall; the product crops to the vehicle
and shows it 180–200 px tall) the agent labels were redone: **2,090 usable, 52 unusable** —
`no_vehicle` 22, `multiple_vehicles` 19, `too_small` 9, `cut_off` 2, `artifacts` 0. 31 rows
moved to usable (incl. row 107, a 150×123 px car mislabelled before, and row 98 at
39–40 px, approved as usable). Height = non-white/alpha extent; no usable row is under
40 px. All unusable rows are mining candidates; the 1,887 grid rows were all judged usable.
Flagged rows: `agent-sheets/`.

**Dependencies:** Task 2

**Files likely touched:** `src/huginn/vehicles/usability_data.py`, `tests/test_vehicle_usability.py`

**Estimated scope:** M (mostly review time)

## Task 4: Head, feature cache and frozen-feature probe

**Description:** In `usability_model.py`:
- load the orientation run read-only (`training.load_run`) and expose its
  `layer4` map and orientation logits from one forward pass;
- implement `UsabilityHead` as in the spec (layer4 + log2 source size → 6
  logits);
- add a feature cache keyed by image hash and preprocessing version.

Probe: on provisional data (agent labels, ~200 usable plus all agent-unusable
images, plus a few hundred quick synthetic composites), run 5-fold
cross-validated training of the head only. Report recall at ≤ 1% false
rejection per reason.

**Acceptance criteria:**
- [x] Orientation logits are bit-identical with and without the head; encoder
      parameters are unchanged after a head training step (tested with a tiny
      model).
- [x] The cache returns identical features to a fresh forward pass and is keyed
      by hash and preprocessing version.
- [x] The probe report exists. If the frozen features clearly fail (e.g. recall
      < 50% at ≤ 1% false rejection on real positives), stop and discuss.

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: probe numbers reviewed at Checkpoint 1

**Outcome:** `scripts/probe_usability_head.py`, report (re-run on the relabelled batch)
`data/vehicles/usability/reports/probe-20261206T090629.754814Z-59601e94e5f3469c848cf3ea17e7fa7a/`
(5-fold CV grouped by source, 2,142 real rows with agent labels + 300 quick composites,
threshold at ≤ 1% false rejection of real usable = 20/2,090):

| Group | Recall |
|---|---:|
| real unusable (52) | 78.8% |
| real `no_vehicle` (22) / `cut_off` (2) | 100% / 0% |
| real `too_small` (9) | 77.8% |
| real `multiple_vehicles` (19) | 63.2% |
| synthetic `multiple_vehicles` / `no_vehicle` | 97% / 100% |
| synthetic `too_small` / `artifacts` / `cut_off` | 92% / 78% / 57% |

Above the "clearly fails" line (50% on real positives), so the frozen encoder looks
viable. Weak spots: real multi-vehicle (often small 220×128 two-car promos), `cut_off`
(real n=2; synthetic 57%). Missed real positives: `misses/` in the report (file names
are 0-based `review.csv` row indices, i.e. `sheet_row` − 1). The first probe (old
labels, 68.7%) is `probe-20261205T193020.697037Z-b06c19ca1b244bf2b1f02cf9ae14340d`.

**Dependencies:** Task 3 (provisional labels)

**Files likely touched:** `src/huginn/vehicles/usability_model.py`, `tests/test_vehicle_usability.py`

**Estimated scope:** M

### Checkpoint 1 (human)
- [x] Probe result accepted (remaining misses are real misses; `too_small` rule changed to
      vehicle height < 40 px first)
- [x] The user checks every row of `review.csv` and sets `checked_by` (`pasta`; human
      changed rows 52, 76 → `cut_off` and 53, 65 → usable)

## Phase 2: Dataset and synthetic examples

## Task 5: `usability freeze`

**Description:** `freeze_dataset(batch, approve_review, output_root)` validates
`review.csv`:
- every row has `checked_by` and `checked_at`;
- `label` is usable or unusable;
- unusable rows have known reasons, usable rows have none, and `other` has a
  note;
- hashes match `pool.json`.

It then assigns splits (orientation membership kept, otherwise grouped 70/15/15
by SHA-256 and pixel hash, stratified, seed 42). It copies images and publishes
`examples.json`, `splits.json`, the review copy, and a manifest with counts per
split, label and reason plus agent-vs-human agreement.

**Acceptance criteria:**
- [x] Rejects unchecked rows, bad labels or reasons, a usable row with a reason,
      `other` without a note, hash mismatches and missing `--approve-review`.
- [x] Orientation splits are preserved; groups never cross splits; counts are
      correct (tested).
- [x] Warns when the spec minimums are not met (≥ 1,500 usable, ≥ 40 unusable,
      ≥ 8 unusable in validation and in test).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: freeze the checked real batch; counts printed

**Outcome (code):** `freeze_dataset` + `vehicles usability freeze`. Dry run on a temporary copy
of the real batch with placeholder checks (not published): 2,142 rows in 2,132 groups (10
pixel-duplicate pairs); train 1,500 (36 unusable), validation 321 (8), test 321 (8); all 910
orientation images kept their split; no warnings, but validation/test sit exactly at the
8-unusable minimum.

**Outcome (real):** dataset
`data/vehicles/usability/datasets/20261206T103652.676942Z-99439cfcc1344ad986efdcbeb84c317f`
— 2,090 usable, 52 unusable (`no_vehicle` 22, `multiple_vehicles` 19, `too_small` 9,
`cut_off` 2). train 1,500 (36 unusable), validation 321 (8), test 321 (8); no warnings.
Agent/human label agreement 2,138/2,142. Both real `cut_off` images are in train, so
validation/test measure `cut_off` only on synthetic held-out examples.

**Dependencies:** Task 3 + Checkpoint 1

**Files likely touched:** `src/huginn/vehicles/usability_data.py`, `src/huginn/cli.py`,
`tests/test_vehicle_usability.py`

**Estimated scope:** M

## Task 6: Synthetic `multiple_vehicles`, `no_vehicle` + `synthesize`

**Description:** `usability_synthetic.py` with:
- a variant table (training vs held-out: text strings, fonts, colours,
  backgrounds, parameter ranges);
- recipe functions `(rng, sources, variant) -> (image, reasons, params)`;
- `synthesize(dataset, per_reason, seed, output_root)`, which builds `train`
  (training variants), `validation` and `test` (held-out variants, ≥ 50 per
  reason), each from that split's sources only, and publishes images, an items
  manifest and sample sheets.

Recipes:
- `multiple_vehicles`: 2–3 alpha cutouts side by side, overlapping or staggered,
  on varied canvases;
- `no_vehicle`: a grey silhouette (± "?"), text cards, blank or gradient
  canvases.

**Acceptance criteria:**
- [x] Deterministic for a seed; every item records its recipe, variant,
      parameters and source hashes; sources come only from the item's split
      (tested).
- [x] `multiple_vehicles` output has ≥ 2 separate alpha blobs; `no_vehicle`
      contains no source RGB pixels (tested on generated cutouts).
- [x] Training and held-out variants share no strings, fonts, colours or
      backgrounds (tested).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: sample sheets per recipe look like the real mined examples (agent check;
      user approval at Checkpoint 2)

**Outcome:** `usability_synthetic.py` + `vehicles usability synthesize`. Set
`data/vehicles/usability/synthetic/20261206T104641.377274Z-2a01e6f424874f60bf84fcfb512c47dc`
(train 500 + validation 60 + test 60 per reason). Train variants: DejaVu fonts, white/light
grey/yellow, 640×360/220×128/600×400; held-out: STIX fonts, light blue/cream/grey,
480×360/300×200/260×150, other texts and inks (fonts ship with matplotlib, a main dependency).
"Separate blobs" is tested as: every car fully in frame and ≥ 30% of its pixels visible
(the recipe enforces ≥ 40%), since overlapping/staggered layouts merge into one alpha blob.
Cutouts need clean alpha: both top corners of the alpha bounds transparent and ≤ 90% fill;
this drops boxed cars (white rectangle on transparent canvas) — 583/147/124 clean cutouts
remain in train/validation/test.

**Dependencies:** Task 5

**Files likely touched:** `src/huginn/vehicles/usability_synthetic.py`, `src/huginn/cli.py`,
`tests/test_vehicle_usability.py`

**Estimated scope:** M

## Task 7: Synthetic `cut_off`, `too_small`, `artifacts`

**Description:** Add three recipes:
- `cut_off`: crop so 25–60% of the alpha bounds is outside the frame (left,
  right or top);
- `too_small`: the vehicle is 15–38 px tall, optionally on a larger canvas;
- `artifacts`: JPEG quality 3–12, down- and upscaling (5–12×), blur, text across the
  body, a banner over the body.

Opaque sources need vehicle bounds: use alpha sources or the frozen mining
detection box (recorded).

**Acceptance criteria:**
- [x] `cut_off` bounds really cross the frame edge; `too_small` vehicle height
      < 40 px; `artifacts` JPEG items decode with the intended quality (tested).
- [x] Every recipe has training and held-out variants; counts meet the spec
      (≥ 500 training per reason, ≥ 50 per reason for validation and test).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py`
- [x] Manual: real `synthesize` run; sample sheets for all recipes

**Outcome:** full set
`data/vehicles/usability/synthetic/20261206T115029.120943Z-828ae31b86c746c289a3042bdc80a564`
(5 reasons × train 500 / validation 60 / test 60; 17 s). It supersedes the Task 6 set.
- Bounds: clean-alpha bounds, else the non-white extent of white-background images
  (border ≥ 98% white); photo backgrounds are skipped. This replaces the planned mining
  detection box, which the frozen dataset does not carry. Sources with bounds:
  train 1,338, validation 283, test 275.
- Held-out parameters are disjoint discrete values (cut 0.25/0.35/0.45/0.55 vs
  0.3/…/0.6, heights 15…35 vs 17…37 px, JPEG q 3/5/7/9/11 vs 4/6/8/10/12, …).
- Down-and-up scaling is a relative 5–12× factor: the spec's "32–80 px wide" assumed a
  400 px image and left small 220 px sources barely degraded (looked usable).
- JPEG items are stored as `.jpg` at the recipe quality (estimate matches on all items).
- Fix during the run: vehicle bounds are cached per source (51 min → 17 s; identical
  items.json).
- For Checkpoint 2: JPEG q 9–12 items look only mildly degraded at full size.

**Dependencies:** Task 6

**Files likely touched:** `src/huginn/vehicles/usability_synthetic.py`, `tests/test_vehicle_usability.py`

**Estimated scope:** M

### Checkpoint 2 (human)
- [x] The user approves one sample sheet per recipe and variant set (all sheets of set
      `20261206T115029.120943Z-828ae31b86c746c289a3042bdc80a564` approved as is, incl. JPEG q9–12)

## Phase 3: Model

## Task 8: `usability train`

**Description:** `train_head(dataset, synthetic, orientation_run, output_root)`:
- cache features for real and synthetic training and validation images;
- train the head with AdamW and BCE over the 6 outputs, seeded, on CPU;
- select the epoch by validation loss;
- set the threshold with `choose_threshold` on real validation usable images
  (≤ 0.5%).

The run stores head weights, config (reasons, threshold, preprocessing,
orientation run id and model hash), history and manifest. The orientation weights
are never copied or modified, only referenced by hash.

**Acceptance criteria:**
- [x] `choose_threshold` edge cases are tested (no usable images, all equal
      scores, the 0.5% boundary).
- [x] A toy separable set trains to high accuracy; the encoder hash is unchanged
      after training.
- [x] The run records the threshold and validation false rejection and recall
      (real-only and with synthetic).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py` (83 passed)
- [x] Manual: real training run finishes on CPU; history looks sane
- [x] Full checks: 563 Python tests, 8 Rust tests, Ruff lint/format and `uv build` pass

**Outcome:** `train_head` + `vehicles usability train`, reusing the frozen feature cache
and seeded AdamW/BCE loop. Tests cover validation-epoch restoration, threshold boundaries,
repeatable artifacts/cache reuse, input integrity, split-safe synthetic provenance, output
isolation and CLI errors; training never opens test images.

Real run: `data/vehicles/usability/runs/20261206T132149.828929Z-109466d7a78f4074a95fd2bb7d9147bb`
(approved dataset `…84c317f`, synthetic set `…80a564`, orientation run `…e9b73`).
CPU, 2 threads, seed 42, 30 epochs, 1,500 real + 2,500 synthetic training images;
321 real + 300 held-out synthetic validation images. Selected **epoch 21**, validation
BCE **0.05361** (epoch 1: 0.16429; epoch 30: 0.06313). Threshold **0.952159**:
- false rejection: **1/313 = 0.32%** of real usable images;
- real-only recall: **5/8 = 62.5%**;
- real + synthetic recall: **274/308 = 88.96%**.

The orientation weights' hash is unchanged; only the head is saved. These are training
validation summaries, not the Task 9 report with intervals/baseline/error sheets. The
small real-positive count remains a concern for Checkpoint 3; no test evaluation was run.

**Dependencies:** Tasks 4, 5, 7

**Files likely touched:** `src/huginn/vehicles/usability_model.py`, `src/huginn/cli.py`,
`tests/test_vehicle_usability.py`

**Estimated scope:** M

## Task 9: `usability evaluate`

**Description:** `evaluate(run, split, approve_final_test, output_root)`
reports on real and synthetic images:
- false rejection (real usable);
- recall overall, real-only and per reason;
- Wilson 95% intervals;
- confusion counts;
- the detector-rule baseline on the same real images;
- error sheets (false rejections and misses, dark and light).

Test requires `--approve-final-test` and a ledger entry written before
inference, so it can be used only once per dataset.

**Acceptance criteria:**
- [x] Metrics and Wilson intervals are tested on hand-built scores.
- [x] Test without approval fails; a second test use fails (tested).
- [x] The report states pass or fail against both bars.

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py` (98 passed)
- [x] Manual: validation report on the real run
- [x] Full checks: 576 Python tests, 8 Rust tests, Ruff lint/format and `uv build` pass

**Outcome:** `evaluate` + `vehicles usability evaluate <run> [--split test --approve-final-test]`.
It loads the run with its file hashes checked (head, config, history, orientation model, dataset
and synthetic manifests) and scores the split's real and held-out synthetic images at the
run's threshold. The report has `report.json`, `predictions.csv`, `errors/{false-rejections,misses}/`
(dark and light) and a manifest. The baseline rejects a real image when its frozen
`mining_flags` contain a reason; review-only flags (`…_uncertain`, `small_vehicle`) do not count.
The test ledger is `<datasets root>/.final-test-evaluations/<dataset id>.json`. It is reserved
before inference, so a failure after that still uses up the test.

Real validation report
`data/vehicles/usability/reports/20261206T161833.757921Z-e163dbbfdc18419d85903885604553da`
(4 s, run `…bb`, threshold 0.952159; 321 real + 300 synthetic):

| | Model | Detector baseline (real) |
|---|---:|---:|
| False rejection (real usable) | **1/313 = 0.32%** [0.06, 1.79] | 11/313 = 3.51% [1.97, 6.18] |
| Recall, real + synthetic | **274/308 = 89.0%** [85.0, 92.0] | – |
| Recall, real | 5/8 = 62.5% [30.6, 86.3] | 8/8 (biased: positives were mined) |

Per reason (all; real): `multiple_vehicles` 92% (real 1/3), `no_vehicle` 98% (2/3), `cut_off`
92% (no real), `too_small` 89% (2/2), `artifacts` 73% (no real). Bars on validation: pass.
Misses on the real images: a scooter (`no_vehicle`, 0.920) and two two-car promos at
unusable 0.945 and 0.950, just under the threshold, although their `multiple_vehicles` score
is 1.00. The one false rejection is a blurry, upscaled silver SUV (0.966). For Checkpoint 3:
the weakest synthetic reason is `artifacts` (watermarks and mild JPEG are missed), and the
decision uses only the `unusable` score, even when one reason score is near 1.

**Dependencies:** Task 8

**Files likely touched:** `src/huginn/vehicles/usability_model.py`, `src/huginn/cli.py`,
`tests/test_vehicle_usability.py`

**Estimated scope:** M

## Task 10: `usability predict`

**Description:** `predict(run, image)` runs one encoder forward and returns:
- orientation, identical to `vehicles predict`;
- usability: the decision, the unusable score, the threshold and the reason
  scores.

Measure the head's added CPU latency on 100 real images.

**Acceptance criteria:**
- [x] The orientation part equals `training.predict` for the same image
      (tested).
- [x] Invalid images fail clearly; the JSON schema is documented.
- [x] Added latency is reported (spec expects < 5 ms).

**Verification:**
- [x] `uv run pytest tests/test_vehicle_usability.py` (101 passed)
- [x] Manual: predict on a few real usable and unusable images
- [x] Full checks: 579 Python tests, 8 Rust tests, Ruff lint/format and `uv build` pass

**Outcome:** `predict` + `vehicles usability predict <run> --image <path>`. It prints JSON:
`image`, `run_id`, `orientation` (exactly `vehicles predict` without `image`: run_id, label,
scores, reason) and `usability` (`decision`, `unusable_score`, `threshold`, `reason_scores`).
The schema is in the `predict` docstring and the CLI description. It loads the run
checksum-verified, makes one `UsabilityModel` pass (one encoder pass, tested) and writes
nothing. Bad images raise `ValueError` ("invalid or unsupported image"), missing files
`OSError`; the CLI exits 1.

Latency (`scripts/usability_latency.py`; report
`data/vehicles/usability/reports/latency-20261206T162640.248525Z-00d07c35f0d141e88f1b8befcc69c9c7`):
100 seeded real validation images, batch 1, CPU, 6 threads, median of 5 repeats per image.

| | Median | p95 |
|---|---:|---:|
| Orientation forward | 7.43 ms | 8.54 ms |
| Combined forward | 7.49 ms | 8.56 ms |
| Head alone | **0.037 ms** | 0.038 ms |
| Added (combined − orientation) | **0.066 ms** | 0.84 ms (timing noise) |

Decode and preprocessing take 2.0 ms median, the same with or without the head. The head is
far under the 5 ms expectation.

Manual: 9 real validation images (5 unusable, the false rejection, 3 usable). The orientation
output is identical to `vehicles predict` on all 9. Scores match the evaluation report (0.945
and 0.950 for the two missed two-car promos, 0.966 for the false rejection). Ordinary usable
images can still score around 0.54: the score is not calibrated, and only the 0.952
threshold has meaning.

**Dependencies:** Task 8

**Files likely touched:** `src/huginn/vehicles/usability_model.py`, `src/huginn/cli.py`,
`tests/test_vehicle_usability.py`

**Estimated scope:** S

### Checkpoint 3 (human)
- [x] Validation report and error sheets reviewed with the user. The model was right on all
      three reviewed errors; the labels/recipes are stricter than the user:
      - the one false rejection (`5f786290d54a8aa0.png`, 90×57 px, vehicle 57 px tall) passes
        the 40 px rule but would be upscaled ~3.3× for display; it really is unusable;
      - `validation-artifacts-00005` (JPEG q12 at 400×231) looks fine; mild JPEG/pixelation
        misses are not critical;
      - `validation-cut_off-00053` (30% cut, the mildest held-out setting) would be acceptable.
- [x] No more real positives and no constraint changes before the test run (user: results
      are fine for now). Possible follow-ups: `too_small` to ~60 px (20 usable rows < 60 px,
      3 in test), milder JPEG and `cut_off` settings counted as usable.

## Phase 4: Final test and docs

## Task 11: Test evaluation, README, SPEC outcome

**Description:** After explicit user approval, run the single test evaluation.
Add a README usage section (prepare → agent review → human check → freeze →
synthesize → train → evaluate → predict). Record the outcome and report id in
SPEC.

**Acceptance criteria:**
- [x] The test report exists and states the result against both bars.
- [x] README lets a new user run the flow; SPEC records the outcome.

**Verification:**
- [x] `uv run pytest && uv run ruff check src tests && uv run ruff format --check src tests`

**Outcome:** test report
`data/vehicles/usability/reports/20261207T074126.199219Z-3929e0392f694570b7847bd8fbca04e9`
(user-approved single use, ledger reserved): false rejection 1/313 = 0.32% [0.06, 1.79],
recall 270/308 = 87.7% [83.5, 90.9], real-only 5/8; both bars pass. Detector baseline:
17/313 = 5.43% false rejection. Orientation identity checked on all 149 orientation
validation images (`scripts/check_orientation_identity.py`, 149/149 bit-identical).
README section "Vehicle image usability"; SPEC "Outcome" with caveats and follow-ups.

**Dependencies:** Checkpoint 3

**Files likely touched:** `README.md`, `SPEC.md`

**Estimated scope:** XS

### Checkpoint: Complete
- [x] All SPEC success criteria checked

## Later ideas (not planned)

- **Non-uniform backgrounds.** `cut_off` is hard to judge on photo/scene backgrounds
  (rows 53 and 65 looked sliced to the agent but are whole cars; row 52 really is cut).
  If the model can't separate these reliably, consider treating every image without a
  uniform (white/plain) background as unusable, i.e. a new reason. That would need a
  spec change and a measure of how many usable images it would reject.
