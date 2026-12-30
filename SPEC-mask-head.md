# Spec: `mask-head` — vehicle mask from the orientation encoder

Status: **Approved (2026-12-18), revised the same day:** latency is now measured on the
x86 target CPU. **Revised 2026-12-22:** the output is the finished WebP instead of a PNG
cutout (Resolved question 11). **Revised 2026-12-24:** quality comes before speed, and the
latency bar is 100 ms (Resolved question 12). **Revised 2026-12-25:** the bar is 60 ms and
the goal 30 ms (Resolved question 13). First module of the
[vehicle vision map](SPEC.md). Plan: [tasks/plan.md](tasks/plan.md); tasks:
[tasks/todo.md](tasks/todo.md). Idea and prototype timings:
[docs/vehicle-mask-head.md](docs/vehicle-mask-head.md).

## Objective

Add a third head to the frozen ResNet18 orientation encoder: a small decoder that
outputs the vehicle's alpha mask. One forward pass then returns orientation, usability
and the mask. It replaces the separate background remover (`u2net-aspect`, 295 ms p95)
at the same quality.

People only ever see the cutout, in light and dark mode, so the mask covers the vehicle
body only: no ground shadows, banners, badges, white mattes or halos.

**Where the output goes.** PHP is the origin of an image CDN. On a cache miss it downloads
the supplier's image, sends us the image and the requested size, and passes our WebP
through. The link check, the download, the cache headers and a fallback for when we're down
are PHP's job.

Done when:

- the mask passes the `u2net-aspect` quality bars on the frozen background set (the
  test, used once);
- the combined model reaches p95 ≤ 60 ms end to end, from the source bytes to the finished
  WebP at 400 px. This is measured with the fastest off-the-shelf runtime on the x86
  target CPU: Zen 4, CPU only, 4 threads (SPEC.md Decision 3). The goal of 30 ms is
  `vision`'s job, once the mask is good enough;
- orientation and usability outputs stay bit-identical in PyTorch.

## Approach

1. **Latency budget first.** Before any training, the frozen encoder is exported with
   untrained candidate decoders: a few widths, with and without a light
   full-resolution edge path. Each is timed end to end on the frozen set's images, with
   p50 and p95 per stage.
   - **The number that counts:** PyTorch CPU and ONNX Runtime CPU in a linux/amd64
     container on our hosted Zen 4 VM, at 1 and 4 threads, and at 8 if the VM has 8
     vCPUs (decided 2026-12-22).
   - **On the M3 Pro:** the same two runtimes, as a first estimate. Core ML was compared too, and
     was dropped on 2026-12-29 (Resolved question 14).

   Only designs within the 60 ms bar on the x86 target get trained. If several pass the
   quality bars, the fastest of them wins.
2. **Distillation from a teacher.** `birefnet-general` (MIT; ~1 GB; it drafted the
   frozen set's references) labels every eligible image once, offline. The decoder
   learns the teacher's soft alpha.
   - Sources with a clean real alpha (`Source.clean_alpha`) use that alpha as the label
     instead, if it shows only the body: at most 0.5% leakage beyond 3 px of the teacher's
     mask. Many of these alphas include a ground shadow (Task 9).
   - They are also composited onto synthetic backgrounds: off-white gradients, yellow
     banners, baked-in checkerboards, some with a dark ground shadow that isn't part of the
     label. Some light cars are brightened until their panels are nearly as white as the
     background (Task 14d). Only the body is composited, so the harder
     backgrounds get exact labels.
3. **Train the decoder only.** It reads the encoder's maps at every scale (56×56 down to
   7×7) through skip connections, top-down as in FPN or U-Net. The model is selected on
   validation loss, earliest best.
4. **Evaluate like a background candidate.** Quality is scored with the background
   benchmark's own functions, groups, bars and worst-image sheets, so the results
   compare directly with `u2net-aspect`. One timed path serves the budget, validation
   and the test:
   1. decode, flatten on white, and pad to 224 (the classifier's v1 preprocessing, from
      the same decode);
   2. one forward pass;
   3. fill holes in the vehicle (`fill_holes`: see-through areas that it encloses and that don't
      look like the background), crop the padding off the mask and resize it to the source size;
   4. take the minimum with the original alpha;
   5. crop to the vehicle, shrink into the requested size (never enlarge), mirror it if the
      vehicle faces left, and encode as WebP with transparency.

   Quality is scored on the alpha of step 4, at the source size and never mirrored.
5. **Export** the selected model two ways, each checked against PyTorch:
   - safetensors, for `vision`;
   - ONNX, for ONNX Runtime.

## Decisions

1. **Input:** the classifier's existing 224×224 white-padded input, so one shared pass.
   Changing it would change the classifier.
2. **Output:** one channel, the vehicle body's alpha (0–1) at 224×224.
   - **Shadows:** none in this spec. A follow-up can add either a synthetic contact
     shadow or the real shadow as a second learned output.
3. **Encoder frozen.** Unfreezing upper layers is a separate, later decision. It changes
   orientation and usability, which would then need re-evaluation.
4. **Eligible images:** the unique, decodable sources of snapshot
   `20261201T092816.068320Z-…`, about 9,000. Excluded:
   - the frozen set's 140 images and their near-duplicates (dHash-v1, normal or
     mirrored, Hamming ≤ 4, as in `dataset.py`);
   - at the freeze (decided 2026-12-24): images whose mask has a frozen reference's outline
     (IoU ≥ 0.97 at 224 px, on the soft alphas or at alpha ≥ 0.5), which dHash misses on
     another background, and images marked `no_vehicle` in the usability dataset;
   - for training only, images in the orientation and usability test splits. They may go
     to validation. This keeps unfreezing possible later without contaminating those
     tests.
5. **Splits:** train/validation 85/15, seeded, grouped by near-duplicate: dHash within 4, and
   the teacher's masks share an outline (IoU ≥ 0.95). dHash alone chains different cars in
   the same pose into one group of 4,360 images (Task 9). The frozen set
   is the test: used once, after explicit approval, reserved in a ledger before
   inference, as for the orientation and usability tests. Retesting after a failure
   needs a newly frozen set.
6. **Teacher masks are never edited.**
   - Automatic checks drop obviously broken masks, for example empty or nearly
     full-frame ones.
   - A seeded sample of 200, plus everything the checks flag, is reviewed on sheets: the
     agent first, then you. Rejected masks are excluded, and the sample's error rate is
     recorded.
7. **Quality is measured on the deployed runtime and precision,** for example ONNX
   Runtime on the x86 CPU, not only in PyTorch f32.
8. **Techniques.**
   - Distillation, as above.
   - Batch norm folded into the convolutions at export.
   - Re-parameterised decoder blocks (train with extra branches, merge them into one conv
     for inference) only if the budget is tight.
   - int8 and other speed work belong to `vision`.
9. **Dependencies:** `onnxscript` (MIT, for the `torch.export`-based ONNX exporter) joins the
   optional `background` group, next to `onnx` and `onnxruntime`. Nothing new in the main install. New code uses no
   deprecated APIs. Safetensors files
   are written by a small writer of our own; the `safetensors` package, already
   installed with `transformers`, checks them in tests.

## Commands

```sh
uv sync --group background                    # onnx, onnxruntime, rembg

# Labels: eligibility and the teacher, once; resumable
uv run --group background huginn vehicles mask teacher data/vehicles/sources/<snapshot-id> \
  --exclude data/vehicles/background/eval-sets/<frozen-id> \
  --usability-run data/vehicles/usability/runs/<run-id> --threads 8
# A. latency budget: untrained designs × runtimes, per stage (images only, no scoring)
uv run --group background huginn vehicles mask budget \
  data/vehicles/background/eval-sets/<frozen-id> --threads 4
# B. checks, splits and review pool → review → freeze → composites
uv run huginn vehicles mask prepare data/vehicles/mask/teacher/<teacher-id>
uv run huginn vehicles mask freeze data/vehicles/mask/labeling/<batch-id> --approve-review
uv run huginn vehicles mask synthesize data/vehicles/mask/datasets/<dataset-id>
# C. train, export, validate on the deployed runtime
uv run huginn vehicles mask train data/vehicles/mask/datasets/<dataset-id> \
  --synthetic data/vehicles/mask/synthetic/<synthetic-id> \
  --usability-run data/vehicles/usability/runs/<run-id> --design <name> --approve-checkpoint-b
uv run --group background huginn vehicles mask export data/vehicles/mask/runs/<run-id>
uv run --group background huginn vehicles mask evaluate data/vehicles/mask/runs/<run-id> \
  --runtime onnx-cpu --threads 4                # and torch-cpu, the reference
# Final test, once, after separate approval
uv run --group background huginn vehicles mask evaluate data/vehicles/mask/runs/<run-id> \
  --split test --runtime onnx-cpu --latency data/vehicles/mask/budget/<report-id> … \
  --approve-checkpoint-c --approve-final-test

uv run pytest tests/test_vehicle_mask.py
uv run ruff check . && uv run ruff format --check .
```

## Project structure

```
src/huginn/vehicles/
├── mask_model.py      designs, combined model, timed path, scoring and reports, training
├── mask_runtime.py    exports (safetensors, ONNX), runtime sessions, evaluation,
│                      budget
├── mask_data.py       eligibility, teacher run, checks, splits, review pool, freeze
└── mask_synthetic.py  composites of real-alpha cutouts on hard backgrounds
tests/test_vehicle_mask.py
docs/vehicle-mask-review-guide.md    copied into each review batch
data/vehicles/mask/{teacher,labeling,datasets,synthetic,budget,runs,reports}/<id>/
                                     (ignored, local)
```

## Code style

Same as the other vehicles modules:

- each module's docstring states its contract, and functions have one-line docstrings;
- runs get unique ids and are published atomically, with manifests and checksums;
- approvals are explicit flags that attest a decision; they don't grant one;
- ruff with line length 100.

The combined model keeps the usability pattern of one forward pass with several answers:

```python
class VehicleModel(nn.Module):
    """Frozen encoder and three heads: one forward pass, three answers."""

    def forward(self, x: torch.Tensor, size: torch.Tensor):
        maps = encode_maps(self.encoder, x)  # layer1..layer4, op for op as ResNet.forward
        orientation = self.encoder.fc(torch.flatten(self.encoder.avgpool(maps[-1]), 1))
        return orientation, self.usability(maps[-1], size), self.mask(maps)
```

## Testing strategy

- pytest with synthetic images and small random weights. No downloads and no real data;
  the teacher is a stub.
- Unit tests:
  - mask geometry: cropping the padding and resizing to the source size, then the
    minimum with the original alpha;
  - data: near-duplicate exclusion (exact and mirrored); grouped splits never crossing;
    composites keeping image and label aligned; the automatic mask checks;
  - model: preprocessing equal to `image_tensor(raw)` bit for bit; orientation logits
    bit-identical with and without the decoder; decoder output shape;
  - exports matching PyTorch within tolerance;
  - workflow: manifests, checksums, approval flags, and reserving the test once.
- Real-data runs happen at the checkpoints, not in tests.

## Boundaries

- **Always:**
  - keep the frozen set and its near-duplicates out of training and validation;
  - record provenance: teacher SHA-256, code revision, data hashes;
  - publish under new ids and never overwrite;
  - measure quality on the deployed runtime and precision;
  - stop at each checkpoint.
- **Ask first:** unfreezing the encoder; changing the 224 input; adding a shadow
  channel; changing the bars.
- **Never:**
  - train, select or tune on the frozen set;
  - edit teacher masks;
  - send images off the machine. The one exception is the frozen set's 140 images, which
    go to our hosted Zen 4 test VM and are deleted with it;
  - change `ac-mono` or `ac-mono-environment`;
  - use non-commercial weights (for example `bria-rmbg`) for labels.

## Checkpoints

- **A:** budget report reviewed; the candidate designs and runtime to pursue chosen.
- **B:** teacher labels checked (check counts, reviewed sample) and the dataset frozen;
  training inputs approved.
- **C:** validation results reviewed; one run selected and exported. If it passes the
  quality bars, speed is next.
- **Final test:** separate explicit approval; runs once.

## Success criteria

1. **Budget report.** It gives p50 and p95 per stage for every candidate × runtime, and
   names the designs that fit 60 ms and 30 ms end to end.
2. **Teacher labels.** Every eligible image is labelled, with check counts and the
   reviewed sample's error rate recorded.
   - The run is resumable.
   - Expect up to ~20 h on CPU at 8 threads, extrapolated from the 140 references.
3. **Training run.** Validation metrics against the teacher are reported per category
   and tag, using the same metrics and groups as the frozen set. The orientation
   bit-identity check passes.
4. **Final test,** once, on the frozen set:
   - IoU ≥ 0.97 overall, and ≥ 0.95 in every category and tag;
   - mean leakage ≤ 0.5% beyond 3 px;
   - worst-image sheets reviewed by eye;
   - reported, not a bar: holes, meaning images that lose more than 1% of the vehicle's solid
     body (decided 2026-12-27). 140 images hold too few of them for a verdict.
5. **Latency.** End-to-end p95 ≤ 60 ms on the frozen set, from the source bytes to the
   finished WebP with at most 400 px on the longer side. It is measured with the fastest
   off-the-shelf runtime on the x86 target CPU, at 4 threads. 200 px is reported too.
   Each stage is reported separately, and the M3 Pro numbers sit alongside. The report also
   says whether the goal of 30 ms is reached; missing it isn't a failure.
6. **Exports.** The safetensors and ONNX exports match PyTorch within tolerance, and
   orientation and usability decisions agree on validation.

## Risks

- **White or silver cars on white** backgrounds are the hardest case, and common.
- **Frozen features may lack fine edges.** The edge path is the first fallback; unfreezing
  (ask first) is the second.
- **Teacher errors get copied.** Review limits that but doesn't remove it. The frozen
  set's references come from the same teacher, so the test measures agreement with it.
- **Large sources.** A 224-px mask is upsampled up to ~7×, which softens edges. If the
  `large` tag or the leakage bar fails, add edge refinement at source resolution, for
  example a guided filter.
- **30 ms needs more than off-the-shelf parts.** The six designs project to 35–41 ms at p95
  on the VM (Checkpoint A). That's within the bar but misses the goal. The trained `w64e`
  measures 36 ms, and 31–32 ms as int8 (Task 8g).
- **Speed work can change the mask,** for example int8 or another input size. The final test
  runs once, so Checkpoint C decides whether such work comes before it.
- **The way PHP calls us can still change.** It's agreed before integrating (plan, Open
  Questions).

## Resolved questions

1. **Latency:** encoding the output counts. The bar and the goal are in question 13.
2. **The frozen set** is a once-only test.
3. **Shadows:** body only. Shadows are a follow-up.
4. **Teacher review:** 200 sampled masks plus everything the checks flag.
5. **`coremltools`** joined the optional `background` group (replaced by 14).
6. **Target CPU:** x86 Zen 4 (EPYC 9554), CPU only, 4 threads. The M3 Pro is for
   comparison only.
7. **Independent of `ac-mono`:** nothing is added to `ac-mono` or
   `ac-mono-environment`.

8. **The x86 test host** is a hosted Zen 4 VM of our own, a cloud instance from the same
   EPYC generation as the EPYC 9554, not the nonprod VM. The frozen set's 140 images and
   the model weights go there; nothing else does. It runs in Felix's private AWS account;
   Felix asked, and both may go there if they are deleted afterwards (2026-12-22). So: no
   snapshots, backups or S3, and the disk is deleted with the VM.
9. **Dependencies and deprecations** (2026-12-21): new dependencies no longer need
   asking first. New code uses no deprecated APIs, so ONNX goes through the
   `torch.export`-based exporter, with `onnxscript` in the `background` group.
10. **Encoding** (2026-12-21; replaced by 11): the cutout is a lossless PNG at compression
    level 1, PIL as before. Making encoding faster or smaller is deferred: candidates are our own
    Rust encoder (`vision`) and WebP, which was slower than PNG in a first test (lossless
    21 ms, lossy 39 ms at p95). The output format stays a product choice.
    On the VM no design was within 30 ms, mostly because of large images. So the cutout is
    limited to 400 px on the longer side (2026-12-22): it's displayed at up to 200×200 px,
    and twice that stays sharp on high-resolution screens.
11. **The output is the finished image** (2026-12-22): a WebP with transparency, in the
    requested size, mirrored if the vehicle faces left. What counts is the whole time until
    the CDN has the image, not our share of it. Returning only the mask, or a PNG, makes our
    part faster but the whole slower, because PHP then has to decode, resize and encode
    again (measured, Task 8f). Quality 90, and libwebp's `method 0`: 3–5× faster than the
    default for files 7–9% larger.
12. **Quality before speed** (2026-12-24; the bar is replaced by 13). 30 ms was an estimate, not something PHP needs. On
    a cache miss PHP first downloads the supplier's image, which took 0.3–5 s (12 images, one
    try each from the Mac), and the CDN then caches the result. So p95 ≤ 100 ms is the bar,
    and a design between 30 and 100 ms isn't rejected. Being as fast as possible stays the
    goal: speed work resumes when a trained mask passes the quality bars on validation
    (Checkpoint C).
13. **A tighter latency bar** (Felix, 2026-12-25): p95 ≤ 60 ms is acceptable, 30 ms is the goal,
    and anything faster is welcome. The separate 15 ms goal is dropped. Quality still comes
    first. No design is ruled out: with ONNX Runtime at 4 threads all six measured 39–45 ms on
    the VM, with the larger PNG output (Task 8d).
14. **No Core ML** (Felix, 2026-12-29). It only runs on Apple hardware, and production is x86. Exports,
    evaluations and the budget count on `onnx-cpu` and `torch-cpu` only. Training on the Mac's GPU
    uses PyTorch's MPS and isn't affected. The code and `coremltools` were removed the same day
    (Task 14h).
