# Mining supplier images for usability problems

Status: **evidence for a future "image usability" spec; nothing trained yet.**

## Method

`scripts/mine_vehicle_issues.py` ran torchvision's COCO-pretrained Faster R-CNN
ResNet50-FPN v2 once over all 9,196 unique source images (26,150 files) of snapshot
`20261201T092816.068320Z-c5982ae8d3dd4135886c98e6179171b9`. It took about 223 ms
per image on the M3 Pro GPU (MPS), 34 min in total. Vehicle classes are car,
motorcycle, bus and truck, at score ≥ 0.5 after class-agnostic NMS.

A box that lies at least 60% inside a larger vehicle box is not counted. The
detector often adds a second box over the front or rear half of the same car.
Without that filter, 196 images were flagged, mostly wrongly; with it, 31. The
flags were recomputed from the saved detections (`--detections`), without
rerunning the model.

Run: `data/vehicles/usability/mining/20261205T175340.854210Z-470d9d4e898b4574aab84021c8d2b791/`
(candidate CSVs and `sheets/<flag>/`, boxes drawn).

## Findings

| Flag | Unique images | Files | Agent review of the sheets |
|---|---:|---:|---|
| `multiple_vehicles` | 31 | 101 | ~18 really show 2–3 cars; the rest are reflections or shadows boxed as a car, "Dream Collection" banners, or one van split in two |
| `multiple_vehicles_uncertain` (60–80% nested) | 56 | – | first page all false: one vehicle with a split box |
| `no_vehicle` | 18 | 70 | 17 are unusable: "coming soon" / "manager's special" / "mystery car" placeholders, grey silhouettes, covered cars, a bicycle, a scooter; 1 is a real van (score 0.46) |
| `small_vehicle` (< 15% of image) | 46 | 57 | usable cars on a large white canvas; the cutout crop already handles them, but they have few pixels |
| `undecodable` | 2 | 19 | one is an empty file (16 copies), one is a corrupt PNG |

So genuinely unusable images are rare: about 0.2–0.3% of unique images each for
multiple vehicles and for placeholders / no vehicle. Each is reused up to 4 times.
The evaluation set's 1 in 140 overstated the multi-vehicle rate.

## Implications for a usability model

- Placeholders ("coming soon", silhouettes, covered cars) are a distinct and
  common unusable type; add them to the taxonomy next to `multiple_vehicles`
  and `no_vehicle`.
- Positives are rare, so random sampling will not find enough of them. Seed the
  labels from these candidate lists and review them on the sheets. Consider
  synthetic positives too: compose two cutout vehicles on one canvas, paste
  placeholder graphics.
- The off-the-shelf detector is a good **miner** but a poor **judge**: about 40%
  of its multi-vehicle flags are wrong (reflections, banners, split boxes).
- Every file in this snapshot has now been screened once. Only new images need a
  live check.

## Extra pixel signals (usability spec, Task 1)

The miner now also flags `cut_off`, `too_small` and `artifacts` candidates. The
rules live in `huginn.vehicles.usability_data` and are tested there. They were
recomputed from the saved detections without a model run (23 s):

| Flag | Rule (largest vehicle box) | Unique images |
|---|---|---:|
| `cut_off` | box within 2 px of the left/right edge and ≥ 20% of the box's rows non-white on that edge | 31 |
| `too_small` | box shorter than 40 px, or source shorter than 40 px | 11 |
| `artifacts` | JPEG quality < 50 (from the quantisation tables) or Laplacian variance < 200 on the box resized to 256 px wide | 44 |

Run: `data/vehicles/usability/mining/20261206T090450.239204Z-917eab7dfbb64694b312135752204cbd/`.

The `too_small` rule was first "narrower than 120 px" (60 candidates, run
`20261205T191659.067330Z-48c9cf7aa5924728b43ab3bcbf16c209`). It became "shorter
than 40 px" because the product crops to the vehicle and shows it 180–200 px
tall, so vehicle height sets the upscaling (SPEC Decision 2). All 9 reviewed
`too_small` rows are among the 11 new candidates.

- A box merely touching an edge is common (545 images) and almost always a tight
  crop; the edge-contact share removes those. The remaining `cut_off`
  candidates are mostly full-bleed photo backgrounds (yellow "PREMIUM" banners,
  scenery) plus a few really sliced vans and cars.
- No source has JPEG quality below 30; the lowest are 30, 37 and 46 and look fine.
- Low blur surfaces tiny upscaled sources, covered cars, grey silhouettes,
  scooters and promo collages, so it doubles as a `no_vehicle` miner.
