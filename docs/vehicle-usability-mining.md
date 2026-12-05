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
