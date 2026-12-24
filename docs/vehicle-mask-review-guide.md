# Vehicle masks: review guide

Decide for every row whether the mask may be used as a training label. The mask head
learns to copy these masks, so a wrong one teaches the mistake.

**A good mask shows the whole vehicle and nothing else.** Judge the cutout on dark and
on light. **Never fix a mask:** reject it, and the image is left out.

## Status

- `accepted`: use it. `reason` stays empty.
- `rejected`: leave the image out. `reason` names the main problem.

## Reasons

| Reason | Reject when |
|---|---|
| `missing_part` | part of the vehicle is cut away: a wheel, a bumper, the roof, a mirror, or a piece of a white car that faded into a white background |
| `shadow` | a ground shadow or reflection is kept |
| `background` | something else is kept: a floor, a banner, a badge, a logo, text, a white box or a second object |
| `edge` | a halo, or an outline that is clearly rough or blurred at the size on the sheet |
| `no_vehicle` | there is no real vehicle, for example "photo coming soon" or a grey silhouette |

## Accept

- **Windows:** opaque or see-through, both are fine.
- **Soft edges** up to about 3 px wide in the source image. Small sources are enlarged on
  the sheets, so their edges look softer than they are.
- **A missing antenna,** or another detail as thin as that.
- **Things attached to the vehicle:** number plates, roof racks, stickers.
- **A cut-off vehicle,** if the mask covers all of what the image shows.
- **Several vehicles,** if the mask covers all of them.

When in doubt, reject: leaving out one good image costs almost nothing.

## Review flow

1. `vehicles mask prepare` publishes the batch: `labels.json`, `sheets/`, a blank
   `review.csv` and this guide.
2. Each sheet row shows the original, the cutout on dark and the cutout on light, labelled
   `<row> <name> <size> <label source> <failed checks>`. Flagged masks come first. A failed
   check is a hint, not a verdict.
3. **Agent first pass.** The agent fills `status`, `reason`, `agent_status`, `agent_reason`
   and `annotator` for every row.
4. **Human check of every row.** Correct `status` and `reason` where they are wrong; leave
   the agent columns as they are. Then set `checked_by` (your name) and `checked_at` (UTC
   ISO time, e.g. `2026-12-28T10:00:00+00:00`) on **every** row, including the ones you did
   not change.

The seeded sample is drawn from all images. Its share of rejected masks estimates how many
of the labels nobody looked at are wrong.
