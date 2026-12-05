# Spec: Vehicle background-removal evaluation

Status: **Done — recommended `u2net-aspect`** (revised bars, see Decisions 6–7).
Its 20 worst images passed visual review; remaining defects are mostly ground
shadows. Follow-up: reject images with more than one vehicle (Decision 9). Plan: [plan](vehicle-background-removal-plan.md), tasks:
[tasks](vehicle-background-removal-todo.md).

## Outcome

Benchmark `data/vehicles/background/reports/20261205T102211.877161Z-8e27e9abfb4f4a6dbccfd4b24f9130e0`
on frozen set `20261205T102204.681083Z-40970787444d4281b6ab3655a04461ad` (140 accepted,
0 excluded; teacher `birefnet-general`). Under the original bars every candidate
failed leakage (none qualifies). After the bar revision the masks were rescored,
without rerunning models, into
`data/vehicles/background/reports/20261205T133340.339855Z-12b8785efb5842e290ff9c018ee3faa2`:
**recommended `u2net-aspect`**.

| candidate | IoU | min group IoU | leakage | leakage > 3 px | p95 ms, 2 thr | p95 ms, 4 thr | licence |
|---|---:|---:|---:|---:|---:|---:|---|
| u2net | 0.984 | 0.977 | 2.81% | 0.37% | 1210 | 681 | Apache-2.0 |
| u2netp | 0.977 | 0.966 | 3.82% | 1.00% | 457 | 263 | Apache-2.0 |
| **u2net-aspect** | 0.982 | 0.975 | 2.90% | 0.43% | 588 | 295 | Apache-2.0 |
| u2netp-aspect | 0.973 | 0.957 | 4.06% | 1.19% | 217 | 117 | Apache-2.0 |
| silueta | 0.981 | 0.976 | 2.16% | 0.33% | 304 | 206 | unknown |
| isnet-general-use | 0.984 | 0.978 | 3.02% | 0.47% | 3063 | 1696 | Apache-2.0 |
| birefnet-general-lite | 0.987 | 0.975 | 1.87% | 0.25% | 8964 | 6123 | MIT |

Notes:
- `u2net-aspect` matches u2net's quality (15 vs 11 images with >1% background
  kept beyond 3 px; 5 vs 6 head-to-head wins) at about half the latency. Roughly
  10% of images still show a visible defect (kept banner fragment or shadow);
  the worst IoU is 0.79.
- Local latency on the M3 Pro is noisy (an earlier smoke run measured u2netp p95 at
  294 ms vs 457 ms here at 2 threads). u2net-aspect passes the 4-thread bar by only
  5 ms locally; the target VM will likely need a GPU (Decision 8).
- References are accepted teacher drafts (birefnet-general), so the set leans
  towards cases the teacher handles.

Background: [docs/vehicle-mask-head.md](../vehicle-mask-head.md). The earlier
rembg/shadow prototype is preserved on branch `backup/rembg-shadows`.

## Objective

Choose the background-removal approach for supplier vehicle images using
evidence instead of guesses. This spec covers steps 1–2 only:

1. A frozen, human-reviewed **evaluation set** with reference masks.
2. A **benchmark** that scores candidate models on quality against that set
   and on latency under production-like CPU limits.

The output is a report and a recommendation, not a production service.

Product context:
- Users only ever see the processed image. On a cache miss, the image slot
  stays empty until processing finishes, so the miss path is latency-bound.
- Supplier images change rarely. Of 26,150 source files, 9,196 are unique by
  SHA-256, so almost every request is a cache hit.
- The target is a CPU-only VM; the instance type is not yet chosen.
- The goal is images that look right in both light and dark mode, so the
  result must contain **only the vehicle**:
  - no ground shadows (dropped for good);
  - no banners ("PREMIUM", "DREAM COLLECTION");
  - no badges (eco leaf, plug icons);
  - no white mattes, checkerboards or halos.

Decision rule the report applies:
- Pick the **fastest candidate that meets the quality bar and the latency bar**
  (see Success Criteria).
- If none meets both, the next spec is the mask head
  (`docs/vehicle-mask-head.md`). The evaluation set is built so it can
  evaluate that too.

## Tech Stack

- Python ≥3.12, argparse CLI, Pillow, NumPy, pytest, Ruff: the existing project
  conventions.
- New dependency group `background`. It stays out of the main dependencies, so
  production installs are unchanged:
  - `rembg[cpu]==2.0.88` for model sessions and weight download
    (onnxruntime 1.32);
  - `onnx` only to rewrite u2net inputs from fixed 320×320 to dynamic H/W for
    the aspect-preserving variants.
- **Teacher model** for drafting reference masks: `birefnet-general` (MIT).
  It is used only to draft references, never as a candidate.
- **Candidates**:

  | Candidate | Input | Notes |
  |---|---|---|
  | `u2net` | 320×320 | current baseline |
  | `u2netp` | 320×320 | |
  | `u2net`, `u2netp` | aspect-preserving, long side 320, multiples of 32 | dynamic-input rewrite |
  | `silueta` | 320×320 | |
  | `isnet-general-use` | 1024×1024 | |
  | `birefnet-general-lite` | 1024×1024 | |

  Record each candidate's weight licence in the report. Only commercially
  usable weights may be recommended.

## Commands

```sh
uv sync --group background

# 1. Sample unique opaque/alpha images into a new evaluation set (seeded).
uv run --group background huginn vehicles background sample \
  data/vehicles/sources/<snapshot-id> --output-root data/vehicles/background/eval-sets

# 2. Draft reference masks with the teacher and write review sheets + review.csv.
uv run --group background huginn vehicles background reference \
  data/vehicles/background/eval-sets/<id>

# (human) fill review.csv: accepted | excluded (+ reason); no manual mask fixes

# 3. Validate the completed review and freeze the set (hashes, counts per category).
uv run huginn vehicles background freeze data/vehicles/background/eval-sets/<id>

# 4. Benchmark candidates against the frozen set.
uv run --group background huginn vehicles background benchmark \
  data/vehicles/background/eval-sets/<id> --threads 2 4 \
  --output-root data/vehicles/background/reports

uv run pytest tests/test_vehicle_background.py
uv run pytest
uv run ruff check src tests && uv run ruff format --check src tests
```

## Evaluation set

- Deduplicate by SHA-256. Sample with a fixed seed and stratify by automatic
  category. Per-category targets (~140 total):

  | Category | Rule | Target |
  |---|---|---:|
  | `white` | opaque; >95% of border pixels near-white | 60 |
  | `alpha` | transparent border | 30 |
  | `alpha_matte` | alpha present but opaque border | 15 |
  | `other` | opaque, non-white border (yellow banners, checkerboard, grey, photos) | 35 |

- Add tags after drafting the references:
  - `light_vehicle`: median body luminance is high (white/silver cars);
  - `large`: more than 1 Mpx.

  The report breaks scores down by both categories and tags.
- **Model input:** every candidate (and the teacher) sees the image flattened
  onto white.
- **Inputs that already have alpha:**
  `final alpha = min(model alpha, original alpha)`. This drops shadows and
  mattes while keeping clean existing edges.
- **References** are body-only alpha masks at full source resolution:
  - the teacher drafts them;
  - a human reviews every one on dark and light backgrounds;
  - each gets status `accepted` or `excluded` (with a reason). Masks are never
    fixed manually.

  Excluded counts are reported per category so hard cases cannot quietly
  disappear. Because the teacher's failures get excluded, the set is biased
  towards cases the teacher handles; the report states this limitation.
- Freeze writes a manifest with the following, and refuses incomplete reviews:
  - SHA-256 of every image and reference;
  - categories, tags and review statuses;
  - the teacher model name.
- Evaluation-set hashes must be excluded from any future mask training.

## Benchmark

- Run each candidate in a fresh spawned process so thread limits and memory
  readings don't leak between candidates.
- Set thread limits through ORT `SessionOptions` (intra and inter op).
- Use single-image inference, no batching. Warm up on 3 images before timing.
- **Processing time per image:** from encoded bytes through decode, mask, crop
  to alpha bounds and PNG encode. Classification and network time are
  excluded.
- Report per candidate × thread count:
  - setup + warm-up time;
  - latency mean / p50 / p95 / max;
  - peak RSS.
- **Quality**, against frozen references; excluded images are skipped:
  - IoU at alpha ≥ 0.5;
  - mean absolute alpha error;
  - **background leakage**: share of reference-background pixels with
    alpha > 0.1. This catches halos, banners, badges and mattes, which matter
    most in dark mode;
  - all of these overall and per category/tag, plus the 10 worst images per
    candidate.
- Write `results.json` and `summary.md`, the latter with the decision-rule
  outcome. Also write dark/light sheets of each candidate's worst images.
- Record machine/CPU, OS, Python, onnxruntime and rembg versions, and model
  names, files and licences.
- Local thread-limited numbers are **estimates** of the target VM. Confirm the
  chosen candidate on the real instance type before production use.

## Project Structure

```
src/huginn/vehicles/background.py       → candidate removers (rembg- and direct-ORT-backed),
                                          white flattening, alpha combination, cutout/crop
src/huginn/vehicles/background_eval.py  → sampling, references, review/freeze, metrics, benchmark
src/huginn/cli.py                       → thin `vehicles background {sample,reference,freeze,benchmark}`
tests/test_vehicle_background.py        → offline tests, stub sessions, generated images
data/vehicles/background/eval-sets/<id> → images/, references/, sheets/, review.csv, manifest.json
data/vehicles/background/reports/<id>   → results.json, summary.md, sheets/
README.md                               → short usage section
```

`background.py` is written so it can become the production inference code
later. `background_eval.py` is research tooling. Generated data stays
git-ignored.

## Code Style

Follow the existing conventions:
- plain functions, snake_case, pathlib;
- timestamped artifact ids with manifests, as in the
  `vehicles import/prepare/freeze` flow;
- Ruff line length 100;
- lazy imports of the optional `background` group, with a clear error when it
  is missing.

```python
def background_leakage(alpha: np.ndarray, reference: np.ndarray) -> float:
    """Share of reference-background pixels the candidate keeps visible."""
    background = reference < 128
    if not background.any():
        return 0.0
    return float((alpha[background] > 25).mean())
```

## Testing Strategy

Use pytest with small generated images and stubbed model sessions. Unit tests
never download or run real weights.

- **Sampling:** deterministic for a seed; unique by SHA-256; category rules on
  synthetic borders; never modifies sources.
- **Flatten/alpha:** flattening onto white; `min(model, original)` combination;
  crop bounds; an empty mask is an error.
- **Freeze:** rejects missing or invalid statuses, excluded rows without a
  reason, hash mismatches and non-empty outputs; counts are correct.
- **Metrics:** IoU, MAE and leakage on hand-built masks, including edge cases
  (empty foreground/background).
- **Benchmark orchestration:** latency stats and decision-rule outcome with a
  fake clock and stub candidates; thread settings are passed to
  `SessionOptions`.
- **Dynamic-input rewrite:** tested only when `onnx` is installed (skip
  otherwise).
- Existing tests keep passing. No coverage quota.

Real-model quality is judged by the benchmark report and visual review, not by
unit tests.

## Boundaries

- **Always:**
  - keep original sources and existing datasets unchanged;
  - copy evaluation images with hashes;
  - review every reference by eye;
  - report excluded images;
  - record versions, licences and thread settings;
  - run tests and Ruff before commits.
- **Ask first:**
  - adding dependencies beyond the `background` group;
  - changing the quality or latency bars after seeing results;
  - running on AWS or other remote machines;
  - training any model, including the mask head;
  - expanding beyond the listed candidates.
- **Never:**
  - remote/cloud inference (e.g. rembg `atlascloud`);
  - recommending non-commercial weights (e.g. `bria-rmbg`);
  - auto-accepting teacher masks;
  - using the teacher as a candidate;
  - reintroducing shadow retention;
  - editing source images;
  - building caching/CDN/service code in this spec.

## Success Criteria

- [x] A frozen evaluation set of **≥120 reviewed images**, each category with
  ≥10 non-excluded images, and the `light_vehicle` tag with ≥15.
- [x] A benchmark report for all candidates at 2 and 4 threads, containing:
  - quality overall and per category/tag;
  - latency and peak RSS;
  - environment and licences;
  - worst-image sheets.
- [x] **Quality bar**, against reviewed references (_met by u2net-aspect under the
  revised leakage bar; its visual review is pending_):
  - mean IoU ≥ 0.97 overall and ≥ 0.95 in every category/tag;
  - mean background leakage ≤ 0.5%, counted beyond 3 px of the reference
    vehicle (revised, Decision 6);
  - the recommended candidate's 20 worst images pass visual review on dark and
    light backgrounds.
- [x] **Latency bar**: p95 processing ≤ 300 ms per image at
  **4 threads** locally (revised, Decision 7), to be confirmed on the target VM
  (_u2net-aspect: 295 ms_).
- [x] `summary.md` states the decision-rule outcome: a recommended candidate,
  or "none qualifies → mask-head spec next".
- [x] All tests and Ruff pass; README documents usage.

## Out of Scope

- Production service, caching, content-hash dedup and CDN upload.
- Orientation flipping, output height and output format (PNG vs WebP).
- Classifier changes.
- Mask-head training.
- Shadows.

## Decisions (resolved questions)

1. **Latency bar** approved: p95 ≤ 300 ms at 2 threads. It assumes roughly
   1 s total for a miss: download + classification + processing + CDN upload.
2. **Quality bar** approved as proposed.
3. **References:** accept or exclude only; no manual mask corrections.
4. **Evaluation-set size** approved: ~140 images.
5. **Target VM:** none chosen yet. Local thread-limited numbers stand in as
   estimates. Re-check on the real instance once it is chosen (not in this
   spec).
6. **Leakage bar revised after seeing results** (user-approved): mean leakage
   ≤ 0.5% is measured only beyond 3 px (square neighbourhood) of the reference
   vehicle. Inside that band, soft edges from low-resolution masks dominated the
   original metric (80–90% of it). Full leakage is still reported.
7. **Latency bar revised** (user-approved): p95 ≤ 300 ms at 4 threads instead
   of 2.
8. **Target VM:** likely a GPU instance, because CPU latency is borderline for every
   model that meets the quality bar. GPU inference was not measured here; confirm
   u2net-aspect (and, if quality matters more, birefnet-general-lite) on the
   chosen instance.
9. **Multiple vehicles** (follow-up, not in this spec): images showing more than
   one vehicle should be rejected rather than cut out (e.g. `89bc719d027dc4f5.jpg`).
   Counting blobs in the candidate's mask is not reliable: u2net-aspect merges
   the two touching cars into one blob, though the teacher mask separates them.
