# Spec: Vehicle image orientation classifier

> **Amendment (2026-12-01):** the model now has two classes, `[left, right]`.
> Images without a clear lateral direction are labeled `excluded` (with an
> `exclusion_reason`) and kept out of the dataset; `unknown` is returned only as
> abstention (`low_confidence` / `score_tie`). The always-unknown baseline and
> unknown-recall target no longer apply. Text below describing a learned
> `unknown` class is superseded.

Status: **Draft — awaiting user approval.** Implementation, image copying, and labeling have not started.

## 1. Objective

Build a local learning experiment in Huginn that classifies the direction a
vehicle's nose points in an image: `left`, `right`, or `unknown`. Demonstrate
transfer learning, explicit labeling, leakage-resistant evaluation, and
reproducible local artifacts, following the existing tariffs experiment.

The primary user is the project author learning image classification. Prediction
must also accept new local car images without access to the training data or
original asset collection. Generalization beyond catalog images is an evaluation
question, not a promised capability.

This is **one capability** with preparation/training/prediction stages, not a new
generic ML platform. No separate capability map is needed.

### Confirmed requirements

- Direction means the vehicle's front/nose points toward the viewer's left/right,
  not which side of the vehicle is visible.
- Images without a clear direction must return `unknown`.
- The assistant may visually label the initial examples. Record agent authorship;
  do not describe agent labels as human annotations or independent ground truth.
- Copy the source images into this project. Never modify the originals under
  `/Users/felix.langbein/rewrite/ac-assets/public/vehicles`.
- Preserve versioned datasets, labels, runs, and provenance, as with tariffs.

### Proposed defaults for approval

- Local Python CLI; CPU is the reference training/inference device.
- Include cars, vans, trucks, and buses under the same orientation rule.
- Copy the entire source collection once; label a bounded subset, not all files.
- Three learned classes plus confidence-based abstention to `unknown`.
- All images/model artifacts remain local and Git-ignored; no uploads.
- Review checkpoints remain explicit user decisions. Permission for the assistant
  to label is not permission to approve its own labels or open the final test.

## 2. Technology and scope

Use **PyTorch + torchvision ResNet-18 with ImageNet-pretrained weights**, Pillow
for decoding/preprocessing, and the existing classification reporting/plotting
utilities. Replace the final layer with three outputs, in fixed class order
`[left, right, unknown]`.

PyTorch, Pillow, matplotlib, and classification utilities are already available.
Add a torch-compatible torchvision version and declare Pillow directly because
this feature imports it. Resolve and lock compatible versions in `uv.lock`;
do not guess future version numbers or unnecessarily upgrade existing packages.

Pin `ResNet18_Weights.IMAGENET1K_V1`, not the moving `DEFAULT` alias. Record the
weight identifier, original download URL, full SHA-256 of initial weights, and
installed torch/torchvision versions. The first training invocation may download
these public weights; prediction/reload must never download anything. Support
training from an already populated cache without network access.

Hugging Face is not required for v1. CLIP, car-view checkpoints with different
label semantics, training from scratch, detection/cropping models, a web UI,
cloud services, DVC/MLflow, and model publishing are out of scope.

References investigated:
- https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
- https://huggingface.co/mitbersh/car-view-classification
- https://huggingface.co/docs/transformers/en/tasks/zero_shot_image_classification

## 3. Dataset and labeling contract

### 3.1 Preserve a local source snapshot

Investigation found 25,107 files, approximately 967 MiB, in 126 subdirectories
plus root-level images. These are observations, not hard-coded expected counts.
Formats include JPG/JPEG, PNG, WebP, AVIF, and GIF. A random sample contained one
undecodable file, transparency, and many 220 × 128 thumbnails.

`vehicles import` copies every regular source file byte-for-byte, preserving
relative paths into a unique `data/vehicles/sources/<snapshot-id>/images/`.
It must:

- Read originals only; use independent file copies, never symlinks or hard links.
- Reject overlapping source/output trees, symlinks, path traversal, and special
  files. Do not follow symlinked directories or accept unsafe artifact paths.
- Inventory relative path, byte length, and SHA-256 for every copied file; verify
  destination bytes against the read source bytes. Detect changes during copy
  and fail rather than publish an inconsistent snapshot.
- Preserve undecodable image bytes in the snapshot; flag them during preparation.
- Record source path, UTC time, inventory hash, total bytes/count, code revision,
  and source provenance. File extensions are not proof of decodability.
- Stage output and atomically publish only a complete snapshot. Never overwrite
  an existing ID or alter the source directory, even on failure.

After import, preparation and all later stages use only project-local copies.
Renaming/unmounting the external source must not break the experiment.

### 3.2 Prepare and label a review batch

Prepare a seeded, deterministic candidate order (seed 42) across source folders,
formats, and available dimensions. Folder names are provenance, not labels or
assumed vehicle identities. Record the selection method and class-enrichment
choices; class-balanced selection does not estimate real-world prevalence.

Target **600 reviewed examples**, approximately 200 per class, using additional
candidate batches when needed. Do not label the entire collection. If genuine
unknowns or independent examples are scarce, present actual counts for approval;
do not fabricate labels to meet quotas. Default readiness requires at least
50 examples per class overall and 10 per class in validation and test.

Preparation emits a copied/hash-pinned labeling guide, candidate inventory,
editable `labels.csv`, `exclusions.csv`, `duplicate_review.csv`, and a manifest.
Produce numbered contact sheets from local copies for actual visual inspection;
retain stable image IDs so the assistant can associate each decision with the
correct file. Preparation itself does not invent labels.

Each label row records image ID/path/hash, label, review status, annotator type
and identifier, annotation time, notes, and duplicate-group ID. Keep `unreviewed`
distinct from the actual `unknown` class. The assistant records its model/session
identifier when available, otherwise explicitly records it as unavailable.

Labeling rules:

- `left` / `right`: one dominant vehicle with a confidently inferable nose
  pointing toward that image edge; side and three-quarter views qualify.
- `unknown`: straight front/rear views without clear lateral direction,
  ambiguous silhouettes/crops, conflicting multiple vehicles, no vehicle, or
  otherwise insufficient visual evidence. Record an unknown-reason category.
- Rear three-quarter views may be directional if the nose direction is clear.
  Vehicle-side names and text/logos must not determine the label.
- Corrupt, oversized, unsupported, and animated/multiframe files are technical
  exclusions, not examples of `unknown`; never silently take a GIF's first frame.
- Correct EXIF orientation before visual inspection. Label that displayed view.
- Do not download extra datasets or synthesize examples to fill missing classes
  without approval. Unreviewable files stay pending/excluded, never guessed.

Find exact-byte duplicates and decoded-pixel duplicates; suggest perceptually
similar pairs for visual review using a documented, versioned hash/threshold.
Keep confirmed duplicates, resized variants, and mirrored variants in the same
group even if their labels differ. Record reviewer decisions; heuristic matching
is not proof of a shared identity. Group known same-vehicle/photo variants when
visually identifiable, and disclose residual leakage risk.

**Checkpoint A:** user reviews the guide, counts, agent labeling provenance,
representative examples, exclusions, and duplicate decisions before freezing.

### 3.3 Freeze a self-contained dataset

`vehicles freeze --approve-review` validates the review batch against its source
snapshot; unresolved labels/duplicate decisions or hash mismatches block it.
The flag attests an actual user decision, not an automatic agent approval.

Publish a unique immutable dataset with copies of the selected image bytes,
`examples.json`, `splits.json`, guide, reviewed CSVs, and manifest. Preserve
original images: no normalization/resizing is written back into copied bytes.

Assign duplicate groups deterministically to approximately **70% train / 15%
validation / 15% test**, stratifying classes as group constraints permit. Store
actual assignments, seed, algorithm/settings, counts, group IDs, and deviations.
Fail readiness checks instead of splitting duplicate groups to fill quotas.
Do not reuse tariffs' chronological 200/50/50 split or fixed sample-count rules.

After assignment, test pixels/labels must not be used for training decisions,
threshold selection, or error-driven dataset curation. Annotation before the
split is allowed; assistant-labeled test data is not an independent human audit.
Use group-held-out validation/test data to estimate within-source generalization.
Testing on genuinely different camera/phone photos remains separate follow-up
work requiring an approved, licensed source.

## 4. Training and prediction behavior

### Preprocessing, shared by training and inference

Decode with Pillow, apply EXIF orientation, composite transparency onto white,
and convert to RGB. Fit within 224 × 224 preserving aspect ratio, pad with white,
convert to tensors, and use the pinned ImageNet mean/std. Save all settings,
including interpolation and preprocessing format version, in the run.

No random crops, rotations, or flips in v1. Ordinary horizontal-flip augmentation
would reverse directional labels; introducing label-aware flips is future work.
Allow at most 50 MiB compressed and 40 million decoded pixels per image; turn
Pillow decompression-bomb warnings into errors. Reject undecodable, unsupported,
and multiframe inputs clearly; invalid input is an error, not `unknown`.

### Training defaults

- Seed 42; CPU; batch size 32; no dropped last batch.
- Three-class cross-entropy; AdamW with weight decay 0.01, no class weighting.
- Epochs 1–5: train the new head only, learning rate `1e-3`; backbone parameters
  and BatchNorm running statistics frozen (backbone in evaluation mode).
- Epochs 6–10: unfreeze the full network, fresh AdamW at `1e-4`; record the
  optimizer reset and actual updates. No scheduler or hyperparameter search.
- Validate in evaluation mode after each epoch. Save the checkpoint with lowest
  mean validation cross-entropy across all ten epochs; earliest epoch wins ties.
- A two-step smoke mode uses train data only and is clearly marked unselected;
  smoke artifacts cannot be used as completed prediction/evaluation models.
- Training checks dataset integrity but never feeds test images through the
  model. Abort on nonfinite loss/gradients or missing required classes.
- Print epoch, stage, steps, training loss, and validation loss. Save history.

**Checkpoint B:** approve frozen counts/splits, preprocessing examples, training
settings, and download implications before full training. Each run starts from
the pinned pretrained initialization, not a previous experiment's checkpoint.

### Prediction

Use saved preprocessing/class order/threshold, CPU evaluation mode, and
`torch.inference_mode()`. Compute three softmax scores. If the largest score is
below **0.60**, return `unknown` with reason `low_confidence`; otherwise return the
winning class (`unknown` included). Resolve exact argmax ties to `unknown`;
threshold equality passes. Scores are not calibrated probabilities of correctness.

Return strict JSON with image ID or local input path, run ID, `label`, all three
`scores`, and `reason` (`model_class`, `low_confidence`, or `score_tie`).
Explain that low confidence is abstention, whereas the learned unknown class
represents labeled ambiguity. This is not a guarantee of rejecting arbitrary
out-of-distribution images; confident mistakes remain possible.

Prediction writes nothing and requires only the saved run plus the supplied
image—not the source snapshot, dataset, database, network, or pretrained cache.
Load architecture without automatic pretrained initialization; load saved state
dictionaries with `weights_only=True`. Verify artifact allowlists, sizes, schema,
and checksums before loading. Saved local artifacts must still be trusted.

## 5. Versioning and artifacts

Follow tariffs' local artifact conventions rather than introducing a registry.
Every source snapshot, labeling batch, dataset, training run, and report gets a
unique timestamp/UUID ID, `format_version`, UTC creation time, and manifest.
Readers reject incompatible versions; no silent schema migration.

- Source manifests hash the inventory and every original file copy.
- Label batches retain the source manifest hash and copied guide hash. The batch
  is the explicit editable workspace; freezing captures its exact reviewed bytes.
- Frozen datasets retain source/batch/guide hashes, annotations and authorship,
  selection/exclusions/duplicate decisions, image hashes, and split assignments.
- Run manifests retain dataset manifest hash, initialization identity/hash,
  settings, class order, threshold, selected epoch/stage/loss, actual steps,
  git commit/dirty status, `uv.lock` hash, Python/library versions, CPU thread
  counts, seed/determinism settings, and output hashes.
- Runs contain `model.pt`, architecture config, preprocessing/decision settings,
  history, and manifest. Reload requires no remote weights. Checksum coverage
  includes all files consumed by loaders, excluding the manifest's own bytes.
- Reports retain run/dataset/settings hashes, exact split, baseline definition,
  approval attestations, metrics, predictions, and plot checksums.
- Publish only after successful staging using atomic rename on the same
  filesystem. Failures publish no complete artifact; never overwrite prior IDs.
- Corrections create new datasets; retraining creates new runs. Never edit a
  frozen artifact or silently repoint an old run to newer data.

Code, canonical labeling guide, tests, dependency lock, and this spec belong in
Git. Images, editable labels, snapshots, datasets, models, reports, and final-test
ledgers stay under already ignored `/data/`. Preserve these together when backing
up. Checksums detect corruption, not malicious rewrites or data loss. Git alone
cannot restore ignored images/labels/models; remote backup, Git LFS, and DVC are
explicitly deferred. Determinism is scoped to the recorded environment, not a
promise of bitwise identical training across hardware/library versions.

## 6. Evaluation and acceptance

**Checkpoint C:** review the completed selected run before validation evaluation.
Reuse `build_classification_report()` and existing confusion-matrix plotting;
keep explicit class order and undefined metrics as `null` with warnings.

Each report includes final-decision accuracy, per-class precision/recall/F1/support,
macro-F1, confusion matrices, raw argmax metrics, learned-unknown counts,
confidence-abstention counts, directional coverage, and accuracy among directional
predictions (`null` when none). Include a training-majority baseline with stable
class-order tie-breaking and an always-unknown baseline, so rejecting everything
cannot masquerade as a successful orientation model. Save JSON, predictions CSV,
confusion PNGs, and validation-only error contact sheets with stable IDs.

Initial learning targets (not promised outcomes): directional precision >= 90%
for both left and right, unknown recall >= 80%, and macro-F1 >= 0.85; report class
support and sampling uncertainty. A miss is a documented experiment result, not
permission to weaken targets, relabel difficult examples, or inspect test data.
Any threshold changes use validation only and create a new immutable run/decision
artifact before testing; the first implementation uses the fixed 0.60 threshold.

Final test requires **separate explicit approval**, not inferred from spec,
labeling, or validation approval. Reserve a local final-test ledger before any
test inference, independent of report/run/output-root IDs, as in tariffs. Use a
stable holdout identity inherited by derived datasets that retain that test set;
relabeling or refreezing must not silently unlock repeated tests. Interrupted
attempts remain reserved for user investigation. No automatic retry/deletion or
post-test tuning; another experiment needs an explicit new evaluation decision.
Do not emit browsable test-error sheets during development.

Functional acceptance:

1. Import preserves original bytes/tree and independently copied local files;
   subsequent stages still work with the external source unavailable.
2. Agent-authored labels, unknown reasons, review decisions, hashes, and immutable
   group-separated assignments can be traced from run back to source bytes.
3. Offline smoke proves finite loss and real head updates; a completed real run
   records head-only and full-network stages and validation-selected weights.
4. Reloaded CPU scores match pre-save scores within absolute tolerance `1e-6`,
   relative tolerance zero; prediction works with only run and new image present.
5. Unknown-class, low-confidence, and tie branches are covered by deterministic
   tests; real ambiguous-image performance is measured rather than guaranteed.
6. Validation reports show model/baselines/support and disclose catalog-domain and
   agent-annotation limitations. No test inference occurs without separate approval.
7. Existing tariffs/tokenizer behavior and tests continue to pass.

## 7. Commands

These are the **proposed CLI contract**, not commands implemented by this spec.
Angle-bracket placeholders refer to IDs/directories printed by preceding commands.

```sh
# Copy all source files once; offline, originals read-only.
uv run huginn vehicles import \
  --source /Users/felix.langbein/rewrite/ac-assets/public/vehicles

# Prepare an initial bounded review pool; request another batch if needed.
uv run huginn vehicles prepare data/vehicles/sources/<snapshot-id> \
  --candidate-count 1200 --seed 42
# Assistant visually labels local copies; user approves checkpoint A.
uv run huginn vehicles freeze data/vehicles/labeling/<batch-id> --approve-review

# Checkpoint B precedes smoke/full training. Initial weights may need downloading.
uv run huginn vehicles train data/vehicles/datasets/<dataset-id> \
  --approve-checkpoint-b --smoke-steps 2
uv run huginn vehicles train data/vehicles/datasets/<dataset-id> \
  --approve-checkpoint-b

# Offline: no model cache, source, or dataset needed for prediction.
UV_OFFLINE=1 uv run huginn vehicles predict data/vehicles/runs/<run-id> \
  --image /absolute/path/to/new-car.jpg

UV_OFFLINE=1 MPLBACKEND=Agg uv run huginn vehicles evaluate \
  data/vehicles/runs/<run-id> --split validation --approve-checkpoint-c

# Only after separate final-test approval; not part of routine verification.
UV_OFFLINE=1 MPLBACKEND=Agg uv run huginn vehicles evaluate \
  data/vehicles/runs/<run-id> --split test \
  --approve-checkpoint-c --approve-final-test

# Help, tests, lint, format, and packaging.
uv run huginn vehicles --help
UV_OFFLINE=1 uv run pytest tests/test_vehicle_*.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

`UV_OFFLINE` controls dependency resolution, not application network behavior.
Application import/prepare/freeze/predict/evaluate are offline by construction.
All commands print output IDs/paths, surface actionable errors with nonzero exit
status, and do not require credentials or a database.

## 8. Project structure

```text
SPEC.md                                 This experiment's approved contract
src/huginn/cli.py                       Thin vehicles subcommand delegation
src/huginn/vehicles/
  __init__.py
  source.py                             Local independent-copy snapshot/import
  dataset.py                            Preparation, review validation, freezing
  labeling-guide.md                     Canonical packaged labeling instructions
  images.py                             Shared decoding/preprocessing
  model.py                              ResNet-18 setup and training stages
  training.py                           Smoke/full runs and artifact reload
  inference.py                          Shared scores/decision and prediction
  evaluation.py                         Baselines, metrics, reports, test gate
src/huginn/visualization/               Reuse existing generic report/plot code
tests/test_vehicle_*.py                  Focused offline tests
docs/vehicle-labeling-guide.md           Workflow and annotation examples
README.md                               Setup, lifecycle commands, limitations
pyproject.toml, uv.lock                  Direct dependencies and resolved versions
data/vehicles/                          Ignored local artifacts
  sources/<snapshot-id>/                Byte-preserved copy + inventory/manifest
  labeling/<batch-id>/                   Review workspace and contact sheets
  datasets/<dataset-id>/                Self-contained immutable selected dataset
  datasets/.final-test-evaluations/      Preserved test-use ledger
  runs/<run-id>/                        Saved model/settings/history/manifest
  reports/<report-id>/                   Metrics/predictions/plots/manifest
```

File boundaries may be consolidated during planning when simpler. Do not extract
a universal artifact store or refactor tariffs merely to share a few helpers.
Reuse existing generic classification metrics and plotting through public APIs;
vehicle code must not import tariff-private helpers or use tariff-only schemas.

## 9. Code style

Follow existing Python 3.12+, Ruff configuration (100-character lines), snake_case
functions, explicit settings, small functions, typed public boundaries, and thin
argparse handlers. Prefer ordinary functions/dataclasses over frameworks. No
image paths, folder IDs, filenames, or provenance metadata become model features.

Example of the intended pure decision boundary (illustrative, not implementation):

```python
from collections.abc import Mapping


def decide_orientation(scores: Mapping[str, float], *, threshold: float) -> str:
    """Decide from validated finite softmax scores in the saved class order."""
    best = max(scores.values())
    winners = [label for label, score in scores.items() if score == best]
    if len(winners) != 1 or best < threshold:
        return "unknown"
    return winners[0]
```

Validate labels, finite scores, thresholds, manifest schemas, safe paths, file
allowlists, and checksums at public boundaries. JSON must reject NaN/Infinity.
Never deserialize arbitrary model objects or execute remote custom model code.

## 10. Testing strategy

Use existing pytest. Unit/integration fixtures use tiny generated RGB/RGBA,
EXIF-oriented, malformed, multiframe, and duplicate images in temporary trees.
Tests must not read the real asset directory, download pretrained weights, access
the database/network, or require 600 manually labeled examples.

Cover:
- Independent copies, byte preservation, read-only source behavior, source-change
  failure, overlap/symlink/traversal rejection, duplicate paths, atomic failure,
  and non-overwrite guarantees.
- EXIF handling, white alpha compositing, aspect-ratio padding, input limits,
  decompression-bomb/invalid/multiframe errors, identical train/inference transforms.
- Missing/unreviewed/conflicting labels, exact/pixel/perceptual duplicate review,
  immutable frozen copies, class readiness, seeded split determinism, and no group
  overlap. Mirrored fixtures must be grouped; flipping labels is never implicit.
- Head dimensions and gradients, frozen backbone/BatchNorm behavior, unfreezing,
  optimizer transition, finite updates, weighted-by-example validation means,
  earliest-tie checkpoint selection, smoke restrictions, and no test decoding in
  training. Use small models or random initialization in tests, never downloads.
- Manifest/checksum/schema rejection, damaged/incomplete artifacts, dirty-code
  metadata, stable class order, safe reload, and offline score round-trips.
- Unknown decisions at below/equal/above threshold, ties, learned unknowns,
  invalid/nonfinite scores, strict JSON, and read-only isolated prediction.
- Exact metric/baseline behavior, absent-class warnings, coverage/abstention
  counts, plot/report consistency, approval gates, and test reservation including
  alternate output roots, inherited holdouts, and interrupted attempts.
- CLI delegation, help/error status, and existing project regression suites.

Verification requires passing focused/full pytest and Ruff checks, successful
packaging including the canonical guide, a real local import/review/freeze,
a train-only smoke, one approved training run, and approved validation reporting.
Document actual measurements; synthetic tests cannot establish model accuracy.
No arbitrary coverage percentage is introduced; every contract branch above must
have a runnable check. Never skip failing tests to finish the experiment.

## 11. Boundaries and approval

**Always**
- Work from independent project-local copies after import; keep originals intact.
- Record honest agent labeling provenance and preserve reproducibility metadata.
- Keep image data/model artifacts local, checksummed, uniquely versioned, and
  excluded from Git; preserve test-use ledgers alongside backups.
- Run appropriate checks, preserve existing behavior, disclose uncertain labels,
  scarce unknown examples, residual duplicate risk, and weak evaluation results.

**Ask first**
- Freeze labels (checkpoint A), run full training (B), evaluate validation (C),
  and access the final test (separate explicit approval).
- Change scope/classes, readiness/quality targets, pretrained backbone,
  preprocessing/threshold, split policy, or dataset lineage.
- Add dependencies beyond the approved torchvision/direct Pillow declaration,
  alter CI/database/Rust code, use acceleration instead of reference CPU runs,
  obtain external data, upload anything, publish artifacts, or delete old versions.

**Never**
- Modify, rename, normalize, delete, or link-write originals under ac-assets.
- Invent visual labels without inspecting the corresponding images, equate
  pending review with unknown, or claim assistant labels are human ground truth.
- Train on validation/test rows, split duplicate groups, tune on test outcomes,
  or claim confidence guarantees reliable unknown detection on arbitrary images.
- Overwrite frozen versions, load arbitrary pickled model objects, commit private
  images/secrets/large artifacts, or silently treat checksums as backups/authentication.

## Approval and next step

Approve or amend the defaults in this draft, especially three-class unknowns,
600-example target, CPU/two-stage training, confidence threshold, and local-only
artifact retention. After approval, produce the implementation plan and task
breakdown for review before implementation. This spec does not itself authorize
checkpoint attestations, final-test use, or a claim that any experiment passed.
