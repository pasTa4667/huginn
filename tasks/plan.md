# Implementation Plan: Vehicle image usability

Spec: [SPEC.md](../SPEC.md). Task list: [todo.md](todo.md).

## Overview

Build a human-checked real dataset of usable and unusable supplier images, plus
seeded synthetic unusable examples. Train a small multi-label head on the frozen
encoder of orientation run `…d3e9e461`. Choose the threshold on validation for
≤ 0.5% false rejection, then evaluate once on test against the spec's bars:
≤ 1% false rejection, ≥ 75% recall.

## Architecture Decisions

- **Three modules plus a thin CLI** (`vehicles usability …`):
  - `usability_data.py`: taxonomy, mining signals, prepare, freeze.
  - `usability_synthetic.py`: recipes and `synthesize`.
  - `usability_model.py`: head, feature cache, train, threshold, evaluate,
    predict.
- **Taxonomy in one place.** `REASONS = (multiple_vehicles, no_vehicle, cut_off,
  too_small, artifacts)`; `other` is reviewer-only; `OUTPUTS = (*REASONS,
  unusable)`.
- **Mining signals are library code.** Edge touch, small width, JPEG quality and
  blur live in `usability_data.py`. `scripts/mine_vehicle_issues.py` imports them,
  so tests cover the rules.
- **Review flow mirrors orientation:**
  1. `prepare` publishes a batch: `review.csv`, sheets, `pool.json`, the guide copy
     and a manifest.
  2. The agent fills `label`, `reasons`, `agent_label`, `agent_reasons` and
     `annotator=agent`.
  3. The user corrects rows and sets `checked_by` / `checked_at` on every row.
  4. `freeze --approve-review` validates and publishes a dataset with copied
     images.
- **Splits.** Images in orientation dataset `…d280e2e0` keep their orientation split.
  Others get grouped 70/15/15 by SHA-256 and normalised-pixel hash, stratified by
  usable/unusable, seed 42.
- **Synthetic sets** are published per split:
  - `train` uses training variants;
  - `validation` and `test` use held-out variants, built from that split's
    sources only.

  Each item records its recipe, parameters and source hashes. Cutouts come only
  from images with existing clean alpha in that split.
- **Model.** The orientation run's ResNet18 is loaded read-only; the head reads
  `layer4` (512×7×7) plus the log2 of the source size.
  - **Feature cache:** `layer4` maps are cached per image hash and preprocessing
    version (float16 `.npy`), so training never re-runs the encoder.
  - **Training:** BCE over 6 outputs; the `unusable` output is trained on "any
    reason, or `other`".
  - **Selection:** epoch selection uses validation loss; the threshold uses
    `choose_threshold` on real validation usable images (≤ 0.5%).
- **Evaluation:**
  - **Validation:** repeatable.
  - **Test:** needs `--approve-final-test`, is reserved in a ledger before
    inference, and runs once.
  - **Baseline:** the detector rules from the mining run, applied to the same
    images.
- **Inference:** `predict` runs one encoder pass that returns the orientation
  logits (unchanged) and the usability head output.

## Dependency Graph

```
mining signals (T1) ──► prepare (T2) ──► agent review (T3) ──► [human check] ──► freeze (T5)
                                     │                                         │
                    head + feature cache + frozen-feature probe (T4)           │
                                                                               ▼
                         synthetic recipes (T6, T7) ── built per split ◄───────┘
                                                        │
                                       train + threshold (T8) ──► evaluate (T9) ──► predict (T10)
                                                                                    │
                                                         [validation review] ──► test once + docs (T11)
```

## Task List

### Phase 1: Real data and early risk check
- [x] Task 1: Taxonomy and extra mining signals (cut_off, too_small, artifacts candidates)
- [x] Task 2: `usability prepare`: review pool, sheets, review.csv, labeling guide
- [x] Task 3: Agent first review of the batch
- [x] Task 4: Head, feature cache and frozen-feature probe (fail fast)

### Checkpoint 1 (human)
- [x] Probe shows the frozen features separate the reasons; otherwise stop and discuss
- [x] The user checks every review row (`checked_by` set)

### Phase 2: Dataset and synthetic examples
- [x] Task 5: `usability freeze`: validation and grouped splits
- [x] Task 6: Synthetic recipes `multiple_vehicles`, `no_vehicle` + `usability synthesize`
- [x] Task 7: Synthetic recipes `cut_off`, `too_small`, `artifacts`

### Checkpoint 2 (human)
- [x] The user approves one sample sheet per recipe (training and held-out variants)

### Phase 3: Model
- [ ] Task 8: `usability train`: head training, epoch selection, threshold
- [ ] Task 9: `usability evaluate`: metrics, intervals, baseline, test ledger
- [ ] Task 10: `usability predict`: orientation + usability in one pass, latency

### Checkpoint 3 (human)
- [ ] Validation report reviewed; decide whether to mine/review more positives first

### Phase 4: Final test and docs
- [ ] Task 11: One test evaluation (approved), README, SPEC outcome

### Checkpoint: Complete
- [ ] All SPEC success criteria checked

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Frozen orientation features don't encode "two cars", placeholders or blur | High | Task 4 probe before the big review/synthetic work; fallback options (unfreezing upper layers is "ask first") |
| Synthetic examples are easier than real ones, so recall is overstated | High | Held-out variants for validation and test; real-only recall always reported; mine more real positives before test |
| Too few real unusable images in test (wide intervals) | Med | Mining candidates first in the pool; Wilson intervals; synthetic evaluation positives |
| Usable images look "unusual" (banners, front views) and get rejected | High (costly error) | Threshold set on real validation usable at ≤ 0.5%; error sheets of false rejections at Checkpoint 3 |
| 2,100-row review is slow to check | Med | Agent first pass; flagged rows first and larger; compact grid for usable rows |
| Orientation run accidentally changed | High | Encoder loaded read-only; bit-identical test; weights hash checked before and after |
| Near-duplicate variants leak across splits | Low | Group by SHA-256 + pixel hash; orientation splits kept; residual risk documented |

## Open Questions

None blocking.
