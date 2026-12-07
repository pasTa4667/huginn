# Spec: Vehicle image usability

Status: **Draft — awaiting approval** (questions answered, see Decisions). Evidence:
[docs/vehicle-usability-mining.md](docs/vehicle-usability-mining.md). Previous spec:
[background removal](docs/specs/vehicle-background-removal.md).

## Objective

Detect supplier vehicle images that must not be shown, so the pipeline can
reject them before orientation and background removal. One good image may serve
many popular offers, while unusable images are rare and mostly sit on rarely viewed
offers. **Wrongly rejecting a good image is the costly error.**

The model answers *usable* or *unusable*, with a score per reason:

| Reason | Unusable when | Examples |
|---|---|---|
| `multiple_vehicles` | more than one vehicle is a subject | two/three cars side by side or staggered |
| `no_vehicle` | no real vehicle photo | "coming soon" / "manager's special" / "mystery car" placeholders, grey silhouettes, covered cars, bicycles, scooters, blank images |
| `cut_off` | a significant part of the vehicle lies outside the frame | front or rear sliced off by the image edge |
| `too_small` | the vehicle is less than 40 px tall in the source image (> 5× upscaling at the 180–200 px display height of the cropped vehicle) | tiny thumbnails; a small car on a small canvas |
| `artifacts` | quality so poor the cutout would look broken | heavy compression blocks, strong blur, upscaled tiny source, watermark or text across the body, banner covering the body |
| `other` | reviewer-only catch-all for anything else that makes the image unusable | recorded with a note; trains only the overall output |

These are **usable** (not reasons):
- front or rear views; they pass through the pipeline unrotated;
- vehicles that are small *relative to* a large canvas but ≥ 40 px tall, because
  the cutout crops the canvas (the 46 mined examples have median width 307 px);
- banners beside the vehicle, which background removal drops;
- ground shadows and reflections.

Approach:
1. Build a **real reviewed set**. The agent does the first review; the user then
   checks every row.
2. Generate **synthetic unusable examples** for training only.
3. Train a **shared head** on the frozen encoder of the current orientation model,
   run `20261201T201043.960440Z-d3e9e461c3c248fa9712ff8e2d3e9b73`. One CPU forward
   pass returns orientation and usability, and orientation stays bit-identical.
4. Pick the decision threshold on validation and confirm it once on test.

## Tech Stack

- Python ≥3.12, PyTorch/torchvision (already main dependencies), Pillow, NumPy,
  argparse, pytest, Ruff. **No new dependencies.**
- Encoder: ResNet18 from the orientation run, frozen. Same preprocessing v1:
  EXIF, white alpha composite, Lanczos fit and white pad to 224×224, ImageNet
  normalisation.
- Head: reads the `layer4` feature map (512×7×7), so spatial cues like two blobs
  or a vehicle touching an edge survive. It also gets the source size, which
  the 224×224 fit hides and `too_small` needs:

  ```
  layer4 (512×7×7) → 1×1 conv 512→128 → ReLU → [global avg ‖ global max] (256)
  ‖ [log2 source width, log2 source height] (2)
                   → dropout → linear → 6 logits
                     (multiple_vehicles, no_vehicle, cut_off, too_small, artifacts, unusable)
  ```

  Reason logits use sigmoid and multi-label BCE. The `unusable` logit is trained on
  "any reason, including `other`". Its score alone drives the decision; the reason
  scores explain it.
- Frozen features are computed once per image and cached, so training is fast on
  CPU and reproducible.
- Mining reuses `scripts/mine_vehicle_issues.py` (COCO Faster R-CNN) to *find*
  candidates. It is never used for labels or at inference.

## Commands

```sh
# 1. Review batch: mining candidates + the 995 orientation-labelled images
#    + a seeded random sample of other unique images; sheets + review.csv.
uv run huginn vehicles usability prepare data/vehicles/sources/<snapshot-id> \
  --mining data/vehicles/usability/mining/<mining-id> --random 1000 --seed 42

# (agent) first review → fills review.csv with annotator=agent
# (human) checks every row, edits where wrong, sets checked_by

# 2. Freeze: validate the review; grouped train/validation/test splits.
uv run huginn vehicles usability freeze data/vehicles/usability/labeling/<batch-id> \
  --approve-review

# 3. Synthetic unusable examples from train-split images only (seeded).
uv run huginn vehicles usability synthesize data/vehicles/usability/datasets/<dataset-id> \
  --per-reason 600 --seed 42

# 4. Train the head on the frozen orientation encoder.
uv run huginn vehicles usability train data/vehicles/usability/datasets/<dataset-id> \
  --synthetic data/vehicles/usability/synthetic/<synthetic-id> \
  --orientation-run data/vehicles/runs/<run-id>

# 5. Evaluate (validation by default; test once, with separate approval).
uv run huginn vehicles usability evaluate data/vehicles/usability/runs/<run-id> \
  --split validation
uv run huginn vehicles usability evaluate <run> --split test --approve-final-test

# 6. Predict orientation + usability for one image.
uv run huginn vehicles usability predict <run> --image path/to/car.jpg

uv run pytest tests/test_vehicle_usability.py
uv run pytest && uv run ruff check src tests && uv run ruff format --check src tests
```

## Data

- **Review pool:** about 2,100 unique images. It contains:
  - every mining candidate: multi-vehicle, uncertain, no-vehicle, small-vehicle
    and undecodable;
  - the 995 orientation-labelled images, re-reviewed for the new reasons;
  - 1,000 further images, randomly sampled with a seed, to find unusable images
    the detector misses and to measure false rejections.
- **Cheap extra mining signals:** sheet order and candidate lists also use these,
  to surface `cut_off` and `artifacts` candidates:
  - the vehicle box touching the left or right edge;
  - JPEG quality estimated from the quantisation tables;
  - detected vehicle height under 40 px (`too_small`);
  - Laplacian blur variance;
  - source height under 40 px.
- **review.csv columns:** `name, sha256, sheet_row, label (usable|unusable),
  reasons, note, agent_label, agent_reasons, annotator, checked_by, checked_at`.
  The agent fills `label`, `reasons`, `agent_*` and `annotator=agent`. The user
  corrects rows and sets `checked_by` on every row. Freeze refuses unchecked rows.
- **Sheets:** agent-flagged unusable images come first, larger, one per row, on
  dark and light backgrounds. Usable images follow in a compact grid for a fast
  scan.
- **Splits:**
  - images that are in the orientation dataset keep their orientation split, so
    the frozen encoder never "saw" a usability test image during orientation
    training;
  - other images are split 70/15/15, grouped by SHA-256 and by normalised-pixel
    hash, and stratified by usable/unusable.
- **Synthetic** examples are training-only, built only from train-split usable
  images, seeded, and recorded with recipe parameters. Recipes per reason:
  - `multiple_vehicles`: 2–3 vehicle cutouts on white, light grey or yellow, side
    by side, overlapping or staggered, at varied scales. Cutouts come from
    train-split images with existing clean alpha.
  - `no_vehicle`: a grey silhouette from a cutout's alpha (optionally with "?"),
    text cards such as "coming soon" or "photo to follow", and blank or gradient
    canvases.
  - `cut_off`: crop a usable image so that 25–60% of the vehicle's alpha bounds
    falls outside the frame, on the left, right or top. Vehicle bounds: alpha bounds of clean
    cutouts, else the non-white extent of white-background images; photo
    backgrounds are not used for `cut_off`, `too_small` or `artifacts`.
  - `too_small`: downscale a usable image so the vehicle is 15–38 px tall,
    optionally placed on a larger canvas.
  - `artifacts`: JPEG quality 3–12, downscale by 5–12× and upscale back,
    Gaussian blur, large semi-transparent text across the body, a solid banner
    over 20–50% of the body.

  The user reviews a sample sheet per recipe before training.
- **Synthetic evaluation positives:** real unusable images are rare, so
  validation and test also get synthetic *unusable* examples. Each split's set is
  built only from that split's source images. They use **held-out recipe
  variants**: text strings, fonts, colours, canvas backgrounds and parameter
  ranges that never appear in training. False-rejection is measured on **real**
  usable images only. More real positives may also be mined and reviewed at any
  time before the single test run.

## Decision and bars

- The `unusable` threshold is chosen on **validation**: the lowest threshold whose
  false-rejection rate on validation usable images is ≤ 0.5%. A margin below the
  1% test bar.
- **Bars on the test split, evaluated once:**
  - false rejection on real usable images ≤ **1%**;
  - recall ≥ **75%** on unusable images, real and held-out synthetic together.

  Real-only recall is always reported next to it. Everything comes with Wilson
  95% intervals.
- Also reported, but not bars:
  - recall per reason;
  - a baseline: the mining detector's rules applied to the test split;
  - orientation metrics, unchanged;
  - added CPU latency of the head, expected < 5 ms on top of orientation.

## Project Structure

```
src/huginn/vehicles/usability_data.py      → taxonomy, prepare (pool, mining signals, sheets,
                                              review.csv), freeze (validation, grouped splits)
src/huginn/vehicles/usability_synthetic.py → seeded synthetic recipes from train-split images
src/huginn/vehicles/usability_model.py     → head, feature cache, training, threshold selection,
                                              evaluation, predict (orientation + usability)
src/huginn/cli.py                          → thin `vehicles usability {prepare,freeze,
                                              synthesize,train,evaluate,predict}`
tests/test_vehicle_usability.py            → offline tests with generated images, tiny models
scripts/mine_vehicle_issues.py             → existing miner (extra signals added)
data/vehicles/usability/{mining,labeling,datasets,synthetic,runs,reports}/<id>
docs/vehicle-usability-labeling-guide.md   → reasons with examples, edge cases, review flow
README.md                                  → short usage section
```

## Code Style

Follow the vehicle workflow conventions:
- plain functions and pathlib;
- `<UTC timestamp>-<uuid4>` artifact ids, staged and published atomically
  (`source._publish`), manifests with SHA-256 hashes and `_code_provenance()`;
- prepare → human review → freeze checkpoints, plus a separate test approval as in
  `vehicles evaluate`;
- Ruff line length 100.

```python
REASONS = ("multiple_vehicles", "no_vehicle", "cut_off", "too_small", "artifacts")
OUTPUTS = (*REASONS, "unusable")


def choose_threshold(scores: list[float], usable: list[bool], max_rejection: float) -> float:
    """Lowest threshold whose false-rejection rate on usable images stays within bound."""
    usable_scores = sorted(s for s, ok in zip(scores, usable, strict=True) if ok)
    allowed = math.floor(max_rejection * len(usable_scores))
    return usable_scores[len(usable_scores) - allowed - 1] + 1e-6 if usable_scores else 0.5
```

## Testing Strategy

pytest, offline, with small generated images and a tiny randomly initialised
encoder. No weight downloads.

- **Prepare:** the pool is deterministic for a seed; mining candidates are
  included; no duplicate hashes; sources unchanged; review.csv starts with blank
  labels.
- **Freeze:** rejects the following:
  - unchecked rows;
  - invalid labels or reasons;
  - unusable rows without a reason;
  - usable rows with a reason;
  - `other` without a note;
  - hash mismatches.

  Orientation-split membership is preserved; groups never cross splits; counts
  are correct.
- **Synthetic:** each recipe yields the intended property on generated inputs
  (`too_small`: vehicle alpha bounds shorter than 40 px). Evaluation variants
  never share text strings, fonts, colours or backgrounds with training variants:
  - two separate alpha blobs for `multiple_vehicles`;
  - a vehicle box cut by the frame edge for `cut_off`;
  - no source-image pixels for `no_vehicle`.

  Recipes are deterministic for a seed and use train-split sources only.
- **Model:**
  - orientation logits are bit-identical with and without the head;
  - encoder parameters are unchanged after training;
  - the head trains on a toy separable set;
  - the feature cache is keyed by image hash and preprocessing version.
- **Threshold and metrics:** `choose_threshold` edge cases; false rejection,
  recall and Wilson intervals on hand-built scores; test evaluation requires
  approval and is recorded once.
- **Predict:** returns orientation and usability together; invalid images fail
  clearly.

## Boundaries

- **Always:**
  - human-check every agent label before freeze;
  - build each split's synthetic images only from that split's sources, and keep
    training recipe variants out of validation and test;
  - measure false rejection on real usable images only;
  - choose thresholds on validation only;
  - report per-reason counts and exclusions;
  - keep sources, the orientation run and existing datasets unchanged;
  - run tests and Ruff before commits.
- **Ask first:**
  - unfreezing any encoder layer, which changes orientation;
  - adding dependencies;
  - changing the bars after seeing results;
  - adding or removing a reason;
  - any second use of the test split;
  - running on remote or cloud machines.
- **Never:**
  - freeze agent labels without the human check;
  - treat front or rear views as unusable;
  - use the detector or other model output as labels;
  - tune on test;
  - modify the orientation run's weights;
  - build production serving code in this spec.

## Success Criteria

- [x] A frozen real set in which every row is human-checked, containing:
  - ≥ 1,500 usable images;
  - ≥ 40 unusable images, with counts per reason and per split reported;
  - ≥ 8 unusable images each in validation and in test.
- [x] Synthetic sets: ≥ 500 per reason for training, plus ≥ 50 per reason each
  for validation and test from held-out variants. The user approves one sample
  sheet per recipe and variant set.
- [x] Orientation predictions are bit-identical with the head attached, on the
  orientation validation split.
- [x] Test split, one evaluation: false rejection ≤ 1% on real usable images and
  recall ≥ 75% on real + held-out synthetic unusable images. Intervals,
  real-only recall, per-reason recall and the detector baseline are reported.
- [x] `predict` returns orientation + usability (decision, score, reason scores)
  in one CPU forward pass; added latency is reported.
- [x] All tests and Ruff pass; README usage and a labeling guide exist.

## Out of Scope

- Production serving, caching and the behaviour after rejection (placeholder vs
  empty slot).
- Background removal changes and the mask head, although the head design keeps
  the same encoder and so leaves room for one later.
- Retraining or unfreezing the orientation encoder.
- Duplicate or near-duplicate detection beyond split grouping.

## Decisions

1. Review load of about 2,100 rows is fine. The agent reviews first and the user
   checks every row.
2. Vehicles with few pixels are unusable (`too_small`). The product crops to the
   vehicle and shows it 180–200 px tall, so the measure is the vehicle's source
   height: < 40 px (> 5× upscaling) is `too_small`. Decided after reviewing the
   cropped, upscaled candidates: 45 px tall cars (4.4×) are soft but fine; this
   replaced an earlier ≈ 120 px width rule. Vehicles small only relative to a
   large canvas stay usable.
3. Rare positives: mine more, and add held-out synthetic unusable examples to
   validation and test. False rejection stays measured on real images.
4. After the validation review (Checkpoint 3) no more real positives were mined and
   no constraint was changed before the test run. The model was right on the
   reviewed errors; the labels and recipes are somewhat stricter than the user
   (see Outcome).

## Outcome

**Both bars pass on the single test evaluation.**

Artifacts (all under `data/vehicles/usability/`):
- dataset `datasets/20261206T103652.676942Z-99439cfcc1344ad986efdcbeb84c317f`:
  2,142 human-checked rows, 2,090 usable and 52 unusable (`no_vehicle` 22,
  `multiple_vehicles` 19, `too_small` 9, `cut_off` 2, `artifacts` 0); train 1,500
  (36 unusable), validation 321 (8), test 321 (8);
- synthetic set `synthetic/20261206T115029.120943Z-828ae31b86c746c289a3042bdc80a564`:
  5 reasons × train 500, validation 60, test 60;
- run `runs/20261206T132149.828929Z-109466d7a78f4074a95fd2bb7d9147bb` on orientation run
  `…d3e9e461`: epoch 21, threshold 0.952159;
- test report `reports/20261207T074126.199219Z-3929e0392f694570b7847bd8fbca04e9`
  (validation report `…161833.757921Z-e163dbbfdc18419d85903885604553da`).

| Test (once) | Model | Detector baseline (real) |
|---|---:|---:|
| False rejection, real usable (bar ≤ 1%) | **1/313 = 0.32%** [0.06, 1.79] | 17/313 = 5.43% [3.42, 8.52] |
| Recall, real + synthetic (bar ≥ 75%) | **270/308 = 87.7%** [83.5, 90.9] | – |
| Recall, real only | 5/8 = 62.5% [30.6, 86.3] | 8/8 (biased: positives were mined) |
| Recall, synthetic only | 265/300 = 88.3% [84.2, 91.5] | – |

Per reason (all; real): `no_vehicle` 98.5% (4/5), `multiple_vehicles` 96.7% (0/1),
`too_small` 87.1% (1/2), `cut_off` 85.0% (no real), `artifacts` 70.0% (no real).
Wilson 95% intervals in brackets.

Other criteria:
- orientation logits are bit-identical with the head attached on all 149 images
  of the orientation validation split (`reports/orientation-identity-20261207T074218…`);
- the head adds 0.066 ms median CPU latency (head alone 0.037 ms; orientation
  forward 7.4 ms), report `reports/latency-20261206T162640…`.

Caveats:
- Real recall rests on 8 positives per split. `cut_off` and `artifacts` have no
  real positives in validation or test, so they are measured on synthetic images only.
- Real misses on test: a two-car promo (score 0.012), a scooter (`no_vehicle`, 0.72)
  and a small SUV (`too_small` score 0.94, `unusable` 0.93, just under the threshold).
  The decision uses only the `unusable` score, even when a reason score is high.
- Synthetic misses are mostly mild `artifacts` (JPEG q ≥ 9, pixelation), which the
  user judged acceptable, but also some banners and watermarks across the body,
  which are real misses.
- The labels are stricter than the user in places: the one false rejection on
  validation (90×57 px source, 57 px vehicle, ~3.3× upscale) really is unusable,
  and the mildest held-out `cut_off` (30%) would be acceptable. The single
  false rejection on test is a low-resolution sedan photo on a street background.

Possible follow-ups (new spec or dataset): raise `too_small` to about 60 px
(20 usable rows are under 60 px, 3 in test); treat mild JPEG and ≤ 30% `cut_off`
as usable; mine real banner/watermark and multi-vehicle examples; consider
rejecting on a high reason score as well as the `unusable` score.
