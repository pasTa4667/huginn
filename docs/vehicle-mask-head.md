# Idea: mask head on the existing vehicle classifier

Status: **brainstorm / not implemented.**

## Problem

Classification takes about 10–70 ms per image, but background removal with
rembg/u2net takes 100–900 ms. Supplier offers arrive within 1–3 s, so background
removal is the bottleneck for new images.

Source images are small: in a 1,500-file sample, the median size is
**220×128 px** and the 95th percentile width is 810 px. u2net enlarges every
image to 320×320 and runs a 44M-parameter (176 MB) model. Most of that work
adds no visible quality for images this small.

## Idea

The ResNet18 classifier already extracts features at four scales:

| Feature map | Stride | Channels |
|---|---:|---:|
| `layer1` | 4 | 64 |
| `layer2` | 8 | 128 |
| `layer3` | 16 | 256 |
| `layer4` | 32 | 512 |

Add a small FPN/U-Net-style decoder that combines these feature maps and
outputs a mask in the same forward pass as the class:

```
image ─► ResNet18 encoder ─┬─► avgpool ─► fc ─► left / right / unknown
                           └─► light decoder (skip connections) ─► mask
```

One forward pass then returns both the orientation and the mask.

## Feasibility measurement

Untrained prototype: 1×1 lateral convs to 64 channels, top-down upsampling and
two 3×3 conv blocks, plus a small full-resolution stem for edge detail.
PyTorch eager, CPU, 4 threads, Apple M3 Pro:

| Input | Classifier only | Classifier + mask |
|---|---:|---:|
| 224×224 | 7.8 ms | 19.2 ms |
| 160×288 | 7.2 ms | 18.2 ms |
| 320×320 | 18.5 ms | 39.6 ms |
| 256×448 | 18.4 ms | 44.2 ms |

The decoder adds about 0.1M parameters (11.2M → 11.3M total). ONNX Runtime or
CoreML export should make it faster still. These are timing numbers only; mask
quality is unproven until the decoder is trained.

### Baseline to beat

Measured with `scripts/benchmark_background_baseline.py`, which lives on the
`backup/rembg-shadows` branch together with the removed rembg/shadow
prototype. Sample: 60 unique opaque
sources (median 28 kpx), the same M3 Pro, default ONNX Runtime threads.
Times cover mask inference plus applying the alpha; image decoding is excluded.
The IoU column compares each variant with the current rembg/u2net masks. It
measures agreement, not ground truth.

| Variant | Mean | p95 | IoU vs current |
|---|---:|---:|---:|
| rembg u2net, 320×320 (current) | 292 ms | 313 ms | 1.000 |
| rembg u2netp, 320×320 | 112 ms | 127 ms | 0.977 |
| direct ORT u2netp, aspect-preserving (long side 320) | 69 ms | 90 ms | 0.969 |
| direct ORT u2net, CoreML (Mac only) | 82 ms | 93 ms | 0.986 |
| direct ORT u2netp, CoreML (Mac only) | 54 ms | 57 ms | 0.967 |

rembg's own overhead is negligible; model inference dominates. The
untrained mask head above estimates about 19 ms at 224×224 in eager PyTorch.

## Design notes

- **Freeze the encoder.** Train only the decoder so classification stays
  bit-identical and does not need retraining or re-evaluation. If masks turn
  out weak, unfreeze the upper layers later and re-check classification as a
  separate decision.
- **Two output channels:**
  1. vehicle body alpha;
  2. ground-shadow opacity.

  The shadow channel could eventually replace the heuristics in
  `shadows.py`, which currently depend on rembg's body mask and reject many
  images.
- **Resolution.** A 224-wide mask is close to native size for most sources. For
  larger images, upsample the mask and refine only the edge band, for example
  with a guided filter or by converting white to transparency against the
  estimated background colour.
- **Padding waste.** The classifier's preprocessing pads each image to a
  224×224 square with white, so a typical 220×128 car fills only about 57% of
  the input. Spending fewer pixels on padding would require a non-square input,
  and that changes the classifier's input. Keep 224×224 first.

## Training data (no manual mask drawing)

1. **Real alpha (~20% of sources).** These masks are already correct. Use them
   as ground truth, and also composite them onto synthetic backgrounds: white,
   off-white gradients, Hertz-style yellow and baked-in checkerboards. Composite
   only the body and drop the original shadows, because those labels would
   conflict with the shadow channel.
2. **Pseudo-labels for opaque images.** Run a large, slow, high-quality teacher
   model (e.g. BiRefNet or ISNet) **once, offline** over the ~9.2k unique
   source images (26,150 files, 9,196 unique SHA-256). A large model teaches the
   small one, and the slow model is never used live.
3. **Shadow labels.** Use images where `shadows.py` reports `candidate` and the
   result passes visual review.
4. **Review.** Spot-check the pseudo-labels, especially for white and silver
   cars on white backgrounds, before training on them.

Check the teacher model's weight licence before using its outputs commercially.

## Evaluation

Use a fixed, reviewed holdout set covering white/silver cars on white, dark
cars, soft ground shadows, yellow banners, baked-in checkerboards, imperfect
existing alpha (white rectangle behind the car) and large sources. Compare
against the u2net and u2netp baselines on:

- mask IoU and boundary F-score against the teacher or real alpha;
- visual review on light and dark page backgrounds;
- end-to-end latency per image, including decode and PNG encode.

## Risks / open questions

- **White on white:** this is the hardest case and is common in rental fleets.
- **Frozen features:** features trained for orientation may not carry enough
  fine boundary detail. The full-resolution stem helps, but this is unproven.
- **Teacher errors:** pseudo-labels copy the teacher's mistakes; review limits
  but does not remove that risk.
- **Banners:** should the yellow "PREMIUM" banner be removed (keeping only the
  car), or kept?
