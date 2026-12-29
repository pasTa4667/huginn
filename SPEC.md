# Vehicle vision: goal and capability map

Status: **Map approved (2026-12-18).** Build order: `mask-head` → `vision` →
`huginn-core`. Each module gets its own spec next to this file, and this file is the
index:

- [SPEC-mask-head.md](SPEC-mask-head.md): approved 2026-12-18. Plan in
  [tasks/plan.md](tasks/plan.md).
- `SPEC-vision.md`: after `mask-head`.

The previous spec (`kernels` milestone 1, f32 matmul) is done. Its targets and results
are in [docs/kernels/perf-log.md](docs/kernels/perf-log.md); its full text, plan and task
list are in git at `28a91b7`.

## Goal

For every supplier image, produce the orientation, the usability decision and the finished
image of the vehicle: cut out, in the requested size, as WebP:

- **Quality and speed both count, quality first** (2026-12-24). The mask passes its quality
  bars, then we work on speed again.
- **Speed: as fast as we can get.** 60 ms at p95 is the bar: a slower model doesn't go to
  production. 30 ms is the goal, and anything faster is welcome (2026-12-25).
- Today the pieces take 10.6 ms (classification) and 217 ms (background removal) at
  the median, 316 ms end to end at p95.

Definitions (confirmed 2026-12-18; output changed from PNG to WebP 2026-12-22):

- **Latency.** Measured the same way as the `u2net-aspect` baseline, whose output was a PNG.
  Encoding counts, because it is part of producing the image:
  - from the encoded image bytes to orientation, usability and the finished WebP with
    transparency, at most 400 px on the longer side (200 px is reported too);
  - warm, batch 1, p95 over the frozen background evaluation set (140 images);
  - **the number that counts:** x86 production-like CPU (Zen 4, see Decision 3), CPU
    only, 4 threads, in a linux/amd64 container. 1 and 8 threads are reported too;
  - the M3 Pro only gives a first estimate, with the same runtimes. Core ML and the Neural
    Engine aren't measured (Decision 4).

  Each stage is reported separately: decode, preprocess, model, mask post-processing
  and encode.

  Once PHP calls us over HTTP, two more limits apply, on 4 cores. No module owns that
  service yet:
  - p95 ≤ 100 ms from PHP's request to our response;
  - 20 images at once, as from an offer list with nothing cached, are done within 500 ms.
- **Mask quality.** The bars that selected `u2net-aspect`, on the same frozen set:
  - IoU ≥ 0.97 overall, and ≥ 0.95 in every category and tag;
  - mean leakage ≤ 0.5% beyond 3 px of the vehicle.

  The mask covers the vehicle body only. The set's images stay out of all training.
- **Orientation and usability** decisions stay the same as the current runs'.

## Decisions

1. **Anything that makes it faster is allowed.** That includes libraries, whole runtimes
   such as ONNX Runtime, and the GPU, but not Core ML (Decision 4). The fastest option goes
   to production.
2. **Bigger components get one implementation of our own.** Examples are safetensors
   loading, GPU kernels and embeddings. We write the fast design directly, not a ladder
   from slowest to fastest as with matmul, and measure it against the library it would
   replace.
3. **"Fastest" means on the production-like CPU.** Production will most likely be an x86
   VM without a GPU:
   - the measured nonprod VM, `ac-app-01-nonprod`, has an AMD EPYC 9554 (Zen 4), 16
     vCPUs, 1 MiB L2 per core, and AVX-512 including VNNI and BF16;
   - the prod app VMs have 32 vCPUs on the same hypervisor generation, shared with other
     services;
   - the M3 Pro stays the development machine;
   - latency is measured on a hosted Zen 4 VM of our own, a cloud instance from the same
     EPYC generation (for example AWS c7a or m7a), not on the nonprod VM. The rejected
     alternatives: the nonprod VM is shared, and a Ryzen 5 1600 (Zen 1, AVX2 only) would
     be far too slow to stand in.

   Whether the service runs on the Swarm isn't decided. That doesn't change the target
   CPU.
4. **No Core ML** (Felix, 2026-12-29). It only runs on Apple hardware, and production is x86. So
   no new exports, measurements, checks or acceptance criteria for it. Two runtimes count:
   `onnx-cpu`, which suits production, and `torch-cpu`, the reference. Training on the Mac's GPU
   uses PyTorch's MPS, which isn't Core ML, and stays. Older results with Core ML stay as a record.
4. **The model may be specialised for the task.** Options include a shared encoder, the
   input size, the decoder design, distillation and quantisation, as long as the quality
   bars hold.
5. **Independent of `ac-mono`.** Everything is built and tested in this repository.
   Nothing is added to `ac-mono` or `ac-mono-environment` until we decide to integrate.

## Capability map

| Module id | Responsibility | Depends on |
|---|---|---|
| `kernels` (exists) | Compute kernels and measurement tooling. Matmul is done; the ops `vision` needs are added here under the `vision` spec | — |
| `mask-head` (new) | Python/PyTorch. A segmentation decoder on the frozen orientation encoder:<br>• latency budget per design on off-the-shelf runtimes<br>• teacher pseudo-labels<br>• training<br>• quality on the frozen set<br>• export | — |
| `vision` | Rust. The full model, from image bytes to orientation, usability and the finished WebP. Our own implementations are measured against libraries and runtimes, and the fastest wins; this module owns the speed goal: 30 ms, then as fast as we can get | `kernels`, `mask-head` |
| `huginn-core` (exists) | PyO3 bindings, adds `huginn_core.vision` | `vision` |

Both new modules work on **one model**: the shared ResNet18 encoder with three heads
(orientation, usability, mask), run as one forward pass per image. `mask-head` adds and
trains the third head, and `vision` runs the whole model fast.

## Known inputs

| Baseline (M3 Pro) | Quality | Latency (p50 / p95) |
|---|---|---|
| ResNet18 orientation + usability head, PyTorch eager CPU, 6 threads, 100 validation images | current runs `…d3e9b73`, `…9147bb` | forward 7.49 / 8.56 ms; decode + preprocess 1.98 / 8.32 ms |
| Pipeline, 500 random sources, 4 threads: PyTorch classifier + `u2net-aspect` on ONNX Runtime CPU | — | classification incl. preprocessing 10.6 / 17.8 ms; removal 217 / 294 ms; total 228 / 316 ms |
| Same, MPS classifier + `u2net-aspect` on CoreML (CPU and GPU) | — | classification 11.7 / 19.1 ms; removal 120 / 186 ms; total 132 / 214 ms |
| `u2net-aspect` on the frozen set, ONNX Runtime CPU, 4 threads, bytes → PNG | IoU 0.982, min group 0.975, leakage beyond 3 px 0.43% | p95 295 ms |
| Untrained prototype decoder on ResNet18, PyTorch eager CPU, 4 threads ([idea](docs/vehicle-mask-head.md)) | unknown | 19.2 ms at 224×224, 39.6 ms at 320×320 |
| PIL decode and PNG encode on the frozen set (one run, 2026-12-18) | — | decode 0.4 / 2.0 ms; PNG encode 1.6 / 11.8 ms (max 88 ms) |

- **Where these numbers come from:**
  - pipeline runs: `data/vehicles/pipeline-benchmark-500{,-gpu}/report.json` (local);
  - usability spec: `git show 50aa5ed:SPEC.md`;
  - background-removal spec: `git show 50aa5ed:docs/specs/vehicle-background-removal.md`.

  The frozen set is `20261205T102204.681083Z-…`: 140 teacher references from
  `birefnet-general`, all accepted. Median 38 kpx, p95 374 kpx; one image is tagged
  `large` (4.6 MP).
- **Source images are small.** The median is 220×128 px, and the 95th percentile width
  is 810 px.
- **Work.** ResNet18 at 224×224 is about 3.6 GFLOP, nearly all in 20 convolutions. As
  im2col matmuls: m = 64–512, k = 64–4608, n = 12544 down to 49.
- **Kernels as they are.** `neon` reaches 110 GFLOP/s on 1 thread and `parallel` about
  490 GFLOP/s on 6 threads, at 1024³. Accelerate (AMX) reached 430–1590 GFLOP/s. All of
  that is Apple-only:
  - on the Zen 4 target, `vision` needs an AVX-512 (or AVX2) microkernel, and x86
    libraries replace Accelerate (oneDNN, or ONNX Runtime's own kernels);
  - Zen 4 runs 512-bit instructions as two 256-bit halves. Its rough f32 peak is about
    100–120 GFLOP/s per core, close to an M3 P-core;
  - VNNI makes int8 up to about 4× faster than f32 in theory, which makes quantisation
    worth trying in `vision`.
- **Every baseline above is from the M3 Pro.** The x86 numbers are in
  [tasks/todo.md](tasks/todo.md), Task 8d.
- **Left over from `kernels`, for `vision`:**
  - On the model-like shapes, the kernels trail `matrixmultiply` by 15–30%. The cause is
    per-call allocation and packing, plus edge tiles.
  - A 2D ic × jc split doubles `stem` on 6 threads. It needs a raw-pointer C in the
    microkernel.
  - Thread count per call: below 1024³, 6 threads beat the 12-thread global pool.
  - The placeholder model-like shapes in `kernels::measure` should become the real
    layer shapes.
