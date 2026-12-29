# The exported vehicle model

`huginn vehicles mask export` writes a trained run as safetensors, for `vision`, and as ONNX,
for ONNX Runtime. Both take the same inputs and give the same outputs. It still writes two Core ML
files too, which aren't needed: production is x86. This page describes the inputs and outputs, and
the names in the safetensors file for anyone who runs the model without PyTorch, such as `vision`.

## Inputs and outputs

One image at a time, in NCHW order.

| | name | shape | type | content |
|---|---|---|---|---|
| in | `x` | 1×3×224×224 | f32 | RGB, prepared as below |
| in | `size` | 1×2 | i64 | width and height of the source image, after EXIF rotation |
| out | `orientation` | 1×2 | f32 | logits, in the order of `class_order` |
| out | `usability` | 1×6 | f32 | logits, in the order of `usability_outputs` |
| out | `mask` | 1×1×224×224 | f32 | logits of the vehicle's alpha |

**Preparing `x`:** apply the EXIF rotation, flatten on white, shrink or enlarge to fit 224×224
(Lanczos), centre on white, divide by 255, subtract the mean and divide by the standard deviation.
The numbers are in `manifest.json` under `preprocessing`.

**Reading the outputs:** the thresholds and orders are in `manifest.json`.

- **Orientation:** softmax. The larger score wins if it reaches `thresholds.orientation`; otherwise,
  and for a tie, the answer is `unknown`.
- **Usability:** sigmoid. The image is unusable if the last output reaches `thresholds.usability`.
- **Mask:** fill the holes, sigmoid, crop the padding off, resize to the source (bilinear), and take
  the minimum with the source's own alpha.
- **Filling holes** (`mask_model.fill_holes`), in the 224 frame. Areas are pixels with a negative
  logit, joined across all eight neighbours.
  - An area that doesn't touch the frame's border is enclosed. The others are background.
  - The background's colour is the median of its pixels inside the padding, per channel. Without
    such pixels nothing is filled.
  - An enclosed area is a hole if more than half of its pixels differ from that colour by more than
    32 of 255 in some channel. Otherwise it's a gap, such as a see-through window, and stays open.
  - A hole gets alpha 1, and so do the pixels up to 2 px around it that are at least 3 px inside the
    vehicle.

## Tensors in `model.safetensors`

All are f32. Convolution weights are (out, in, height, width), linear weights (out, in). Every batch
norm is folded into the convolution before it, so each convolution has a bias and no batch norm is
left. The names are PyTorch's; the numbers in them count modules, so a few are skipped.

**Encoder** (ResNet18, `encoder.`). `N` is the stage 1–4 with C = 64, 128, 256, 512 channels, `B` the
block 0–1. Each name stands for a `.weight` and a `.bias`.

| name | weight | stride, padding |
|---|---|---|
| `encoder.conv1` | 64×3×7×7 | 2, 3 |
| `encoder.layerN.B.conv1` | C×in×3×3 | 2 for `N` ≥ 2 and `B` = 0, else 1; 1 |
| `encoder.layerN.B.conv2` | C×C×3×3 | 1, 1 |
| `encoder.layerN.0.downsample.0` (`N` ≥ 2) | C×C/2×1×1 | 2, 0 |
| `encoder.fc` | 2×512 | linear |

**Usability head** (`usability.`)

| name | weight | |
|---|---|---|
| `usability.reduce` | 128×512×1×1 | convolution |
| `usability.out` | 6×258 | linear |

**Mask decoder** (`mask.`). `W` is the design's width (64 for `w64e`). `J` is `W` + 8 with the edge path
(designs ending in `e`), else `W`; designs without it have no `mask.edge` tensors.

| name | weight | padding |
|---|---|---|
| `mask.laterals.0` … `.3` | W×C×1×1, for stages 1–4 | 0 |
| `mask.smooth.0` | W×W×3×3 | 1 |
| `mask.edge.0.0` | 8×3×3×3 | 1 |
| `mask.edge.1.0` | 8×8×3×3 | 1 |
| `mask.out` | 1×J×3×3 | 1 |

## The forward pass

```
h  = maxpool(relu(conv1(x)))                      3×3, stride 2, padding 1
block(h) = relu(conv2(relu(conv1(h))) + s)        s = h, or downsample.0(h) if it exists
m1 … m4 = the outputs of layer1 … layer4          56, 28, 14 and 7 px

orientation = fc(mean of m4 over its 7×7)

r = relu(reduce(m4))
usability = out(concat(mean of r, maximum of r, log2(width) − 8, log2(height) − 8))

t = laterals.3(m4)
t = up2(t) + laterals.2(m3)                       up2: nearest neighbour, ×2
t = up2(t) + laterals.1(m2)
t = up2(t) + laterals.0(m1)
t = up4(relu(smooth.0(t)))                        up4: bilinear, ×4, align_corners = false
e = relu(edge.1.0(relu(edge.0.0(x))))             designs with the edge path
mask = out(concat(t, e))
```

## The file format

[safetensors](https://github.com/huggingface/safetensors): the length of the header as a
little-endian u64, a JSON header (`name → dtype, shape, data_offsets`) padded with spaces to a
multiple of 8 bytes, then the tensors' raw little-endian data without gaps, in the header's order.
The offsets count from the end of the header.
