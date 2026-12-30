# Implementation Plan: `mask-head` — vehicle mask from the orientation encoder

Spec: [SPEC-mask-head.md](../SPEC-mask-head.md) (map: [SPEC.md](../SPEC.md)). Task
list: [todo.md](todo.md).

## Overview

The third head is built in thin steps, each reviewable on its own:

1. **A first slice on synthetic data** runs end to end: one pass with three answers,
   the timed path to the finished image, and a scored report.
2. **Labels.** Eligibility, then the teacher run (~20 h) on this Mac, in resumable
   sessions.
3. **The latency budget** across runtimes. Code is written while sessions run; the
   measurements on this Mac only run between sessions.
4. **The dataset:** checks, review, freeze and composites.
5. **Training, export and validation** on the runtime that will be deployed.
6. **The once-only test.**

## Dependency graph

```
VehicleModel (frozen encoder + three heads)
  └─► timed path: bytes → decode → 224 input → forward → mask → finished WebP, per stage
        ├─► scored report: background metrics, groups, bars, sheets
        └─► exports + runtime sessions ─► budget report ─────────────────── Checkpoint A

eligibility (exclusions, near-duplicates) ─► teacher run (~20 h, resumable)
  └─► prepare (checks, splits, review pool) ─► review + freeze ─► composites ─ Checkpoint B

train (each chosen design) ─► export ─► evaluate on validation ───────────── Checkpoint C
final test, once ─────────────────────────────────────────────────────────── Checkpoint D
```

## Architecture decisions

- **One timed path.** The budget, validation and the test all call the same function,
  so a latency number means the same thing everywhere. It returns per-stage times:
  decode, preprocess, forward, mask, encode. The forward step is a pluggable callable;
  PyTorch and ONNX Runtime each provide one.
- **Two runtimes count: `onnx-cpu` and `torch-cpu`** (Felix, 2026-12-29). The first suits the x86
  production server, the second is the reference. "Every runtime" in an open task means these two.
  Core ML only runs on Apple hardware, so it gets no new exports, measurements or criteria.
- **We render the finished image** (decided 2026-12-22, Task 8f): the timed path ends with a
  WebP in the requested size that the CDN can cache as it is. PHP only passes it on. The
  whole job counts, not our share of it.
- **Reuse, don't rewrite:**
  - `background`: `decode_full`, `flatten_on_white`, `combine_alpha`, `cutout`, and the
    teacher via `create_remover`;
  - `background_eval`: the metrics, `categorize`, `tags_for`, `aggregate`, `worst`,
    `write_sheets`, and the bar constants;
  - `dataset._dhash`; `usability_model.load_usability_run` and `freeze`;
  - `usability_synthetic.Source` and its clean-alpha rule;
  - `evaluation._reserve` for the test ledger;
  - `source._publish`, `_sha256` and `_code_provenance`.
- **Four modules,** mirroring `usability_*`:
  - `mask_model.py`: designs, combined model, timed path, scoring and reports, training;
  - `mask_runtime.py`: exports, runtime sessions, evaluation, budget;
  - `mask_data.py`: eligibility, teacher run, checks, splits, review, freeze;
  - `mask_synthetic.py`: composites.
- **Quality first, then speed** (decided 2026-12-24; spec, Resolved questions 12 and 13). 60 ms
  at p95 is the bar and 30 ms the goal; anything faster is welcome. Speed work resumes after Checkpoint C.
- **Decoder designs for the budget:**
  - FPN-lite: 1×1 laterals from layer1–4 to width W, then top-down upsample-and-add;
  - a 3×3 conv at 56×56, then upsampling to 224 through one light conv;
  - optional edge path: a small conv stem on the 224 input, joined before the last
    conv;
  - W ∈ {16, 32, 64}, with and without the edge path: six designs, named `w16`,
    `w16e`, `w32`, … Checkpoint A chose `w64e` and `w32` for training.
- **Targets and loss.** The label alpha is mapped into the 224 padded frame with the
  same geometry as the input; the padding's target is 0. The loss is BCE on the soft
  alpha plus a soft-IoU term.
- **Training** runs with seed 42, on the CPU by default. Since 2026-12-29 `--device mps` trains on
  the Mac's GPU: the same quality in half an hour instead of 3.6 h (Task 14g).
- **Cheap fixes before training runs** (2026-12-29). Look at the failures, try a rule after the
  forward pass, then a small experiment on the hard images. A full run confirms a fix that already
  looks good; it isn't how we search for one.
- **Holes are filled after the forward pass** (Task 14f), only where the vehicle encloses them and
  they don't look like the background.
- **Measurement** follows the `u2net-aspect` benchmark:
  - each (design, runtime) pair runs in a fresh spawned process with explicit thread
    limits: torch threads, ONNX Runtime intra- and inter-op threads;
  - 3 warm-up images, then one timed call per image.
- **Two machines.**
  - The x86 target (Zen 4, CPU only, 4 threads) decides latency. It is measured in a
    linux/amd64 container of this repository, started by hand on our hosted Zen 4 VM,
    a cloud instance from the same EPYC generation (for example AWS c7a or m7a). The VM
    runs only while we measure. Only the frozen set's 140 images and the exports go there.
  - The M3 Pro is the development machine. It scores quality, and its latency is
    only a first estimate.
  - Nothing goes into `ac-mono` or `ac-mono-environment`.
- **The VM as code** (`infra/mask-budget/`, Tasks 8b–8d). More than one short run needs;
  chosen to learn the tools.
  - Terraform decides what exists (VM, disk, firewall, SSH key); Ansible decides what
    happens on it (Docker, inputs, image, runs). One directory each, no modules or roles,
    local state.
  - AWS `c7a.2xlarge` in Frankfurt: guaranteed Zen 4, and each vCPU is a physical core.
    If the account's quota stays below 8 vCPUs, `c7a.xlarge` with 4: the deciding 4-thread
    numbers remain, the 8-thread ones are dropped, and a design that lands just above
    the bar is repeated on a larger VM before it's rejected.
    Hetzner's dedicated plan reported Zen 3 in third-party tests, and its Zen 4 plan shares
    the CPU, which would distort the p95.
  - The VM deletes itself after 3 hours if it's forgotten.
- **Secrets:** the AWS access key is the only one.
  - It lives in 1Password (`Employee` vault). The repository holds `op://` references, and
    `op run` resolves them for one command at a time.
  - It reaches the AWS CLI and Terraform as environment variables: never a Terraform
    variable, a file, the state, Ansible or the VM.
  - Not 1Password's Terraform provider: it passes secrets into resources, and none of ours
    needs one.
  - Its IAM user can only manage EC2 in one region and launch two instance types, which
    limits the damage if the key leaks.
- **Exports:**
  - ONNX via `torch.onnx.export(..., dynamo=True)`, the `torch.export`-based exporter
    (`onnxscript`); no deprecated APIs;
  - safetensors via a small writer of our own (an 8-byte header length, a JSON header,
    raw little-endian data). Batch norm is folded in, so `vision` needs no batch-norm
    op. The `safetensors` package reads the file back in tests.
- **Test ledger:** `data/vehicles/background/eval-sets/.final-test-evaluations/`, one
  entry per frozen set, reserved before inference.
- **Data:** `data/vehicles/mask/{teacher,labeling,datasets,synthetic,budget,runs,reports}/<id>/`.
  Unique ids, atomic publishing, never overwritten.

## Phases and checkpoints

| Phase | Tasks | Checkpoint |
|---|---|---|
| 1. First slice on synthetic data | 1–3 | 1: one pass → cutout → scored report |
| 2. Labels | 4–5 | the first teacher session has run |
| 3. Latency budget | 6, 6b, 7, 8, 8b–8f | A: designs and runtime chosen (done 2026-12-24) |
| 4. Dataset | 9–11 | B: labels reviewed, dataset frozen, composites checked, training approved |
| 5. Train, export, validate | 12, 12b–12e, 13, 14, 14b–14i | C: one run and its runtime selected (done 2026-12-30: `w64e`, `onnx-cpu`, f32) |
| 6. Latency of the trained model, final test | 8g, 15 | the test has run once (passed 2026-12-30) |
| 7. More images, visible defects, clean-up | 16, 17, 18 | D: cutouts good enough by eye; outcome recorded |

## Working agreement per task

1. Implement only the task's concept.
2. Run the standard checks (top of `todo.md`) and the task's own verification.
3. Commit in the existing style, e.g. `feat(vehicles): mask …` or `docs(vehicles): …`.
4. **Stop.** Summarise what changed and why, and wait for Felix's review. Feedback goes
   into follow-up commits before the next task starts.
5. Long real-data runs (teacher, budget, training) start at the end of their task.
   Their results are reviewed at the next checkpoint.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Near-duplicates of frozen images leak into training | High: the test would be worth nothing | dHash exclusion, normal and mirrored, before the teacher run; a sheet of the exclusions is checked in Task 4 |
| Frozen features too weak for clean edges | High | Edge-path designs in the budget; composites for hard backgrounds; unfreezing only after asking |
| Photo and studio backgrounds leak, and the final test has more of them than validation | High: about 41% risk of missing the leakage bar (rough) | Tasks 12b–12e (proposed): check that the decoder can learn them, correct wrong labels, add such composites, train again |
| White panels turn see-through, and no bar catches it | High: visible in dark mode, on 12 of 1,250 validation images | Tasks 14b–14e: measured, more near-white cars in the data, trained again: 7 images. Task 14f fills enclosed holes that differ from the background: 4 images. Reported in the final test, not a bar |
| Pasted cars look different from real photos | Med: better composites, but no better real images | Real photo and studio images decide in Task 12e, composites only support |
| The teacher run takes ~20 h | Med | Resumable sessions with identical settings, from a pinned worktree, under `caffeinate`; nothing heavy runs alongside |
| No design reaches the 30 ms goal | Med: happened (Task 8d, best 39 ms) | It doesn't block training: the bar is 60 ms. Large images cause it: decoding, two resizes and the encoding. The output is limited to the requested size (Tasks 8e, 8f). The trained model is measured in 8g, then faster parts and `vision` |
| Speed work after the once-only test changes the mask | High: the test result would no longer apply | After the test only work that leaves the mask as it is, for example the WebP encoding |
| What PHP needs from us changes before integrating | Med | Size, mirroring and format are parameters of one function; agree on the open points below before integrating |
| More flagged masks than anyone can review | Med | Above 300 flagged, review a seeded 300 of them and record that |
| The cloud VM's CPU differs from production's EPYC 9554 (model, clock, neighbours) | Med | The report records the CPU model and flags and warns off Zen 4. Use a non-burstable instance type. Two runs, a third if they differ by more than 10%. Confirm once on production hardware before integrating |
| A new AWS account can't launch 8 vCPUs (quota, Free plan) | Med: could wait days | Checked first, in Task 8b. Then: request 8; if refused, 4 (`c7a.xlarge`); if that's refused too, Hetzner's CPX42 (Zen 4, shared CPU) |
| A forgotten VM keeps costing (~$11 a day) | Med | It deletes itself after 3 hours; $5 alert; a check for leftovers after `destroy` |
| The AWS key leaks | Med | Only in 1Password; narrow policy; deactivated between uses |
| Laptop timing noise | Med | Isolated processes, warm-up, mains power with other apps closed. Two budget runs; a third if they differ by more than 10% |

## Open Questions

**Next session:** Tasks 16 (more images), 17 (visible defects) and 18 (clean up `data/`), in `todo.md`.

None blocking. Int8 was tried before the final test and dropped (Task 14i). Speed work from here
on must not change the mask, or the test result no longer applies.

To agree with Yauheni before integrating, against the `ac-mono` code as it is then:
- **Background:** we return transparency, for light and dark mode.
- **Small images:** we never enlarge.
- **Fixed boxes:** for a size like `300x200` we return only the car, fitted into the box, not
  a canvas of exactly that size.
- **Animated images:** our decoder refuses them.
- **Size:** the widest list layout shows the car 224 px wide, so a sharp image there needs
  about 450 px. We measure at 400.

Settled 2026-12-22: cutouts are displayed at up to 200×200 px, so 400 px on the longer side
is enough (Task 8e). Since Task 8f the caller chooses the size; 400 px is what we measure.

Settled 2026-12-22: the VM runs in Felix's private AWS account, and the 140 images and the
model weights may go there if they are deleted afterwards (spec, Resolved question 8).
