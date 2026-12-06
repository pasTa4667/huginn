# Vehicle image usability: labeling guide

Decide for every image whether it may be shown to customers after orientation and
background removal. **Wrongly rejecting a good image is the costly error**: one
good image may serve many popular offers. When in doubt, label `usable`.

## Labels

- `usable`: show it. `reasons` stays empty.
- `unusable`: do not show it. `reasons` lists **every** reason that applies,
  separated by spaces (for example `multiple_vehicles artifacts`).

## Reasons

| Reason | Unusable when | Examples |
|---|---|---|
| `multiple_vehicles` | more than one vehicle is a subject | two or three cars side by side or staggered; promo collages of several cars |
| `no_vehicle` | no real vehicle photo | "coming soon", "manager's special", "mystery car" placeholders; grey silhouettes (with or without "?"); covered cars; bicycles, scooters, motorbikes; blank images |
| `cut_off` | a significant part of the vehicle lies outside the frame | front or rear sliced off by the image edge; roof cut by the top edge |
| `too_small` | the vehicle is less than 40 px **tall in the source image** (the product crops to the vehicle and shows it 180–200 px tall, so this is > 5× upscaling) | tiny thumbnails; a small car on a small canvas (check the size in the sheet label) |
| `artifacts` | quality so poor the cutout would look broken | heavy compression blocks; strong blur; an upscaled tiny source; a watermark or text across the body; a banner covering the body |
| `other` | anything else that makes the image unusable | always write a `note` explaining it |

## Usable edge cases (not reasons)

- **Front or rear views.** They pass through the pipeline unrotated.
- **Small relative to the canvas.** A car that fills little of a large canvas but
  is at least 40 px tall is usable: the cutout crops the canvas. A soft but
  recognisable car at 4–5× upscaling (40–50 px tall) is still usable.
- **Banners beside the vehicle**, such as a yellow "PREMIUM" strip or a logo in a
  corner: background removal drops them. Only text or banners **over the body**
  count as `artifacts`.
- **Photo backgrounds** (showroom, street, scenery): usable if one whole vehicle
  is the subject.
- **Ground shadows and reflections**, and a second car that is only a reflection.
- **Tight crops** where a bumper, mirror or tyre just touches the edge. Only a
  significant missing part is `cut_off`.
- **Number plate blurs**, small dealer stickers and supplier logos on the car.
- **Trucks, vans, pickups and campers** (also with a roof tent) are vehicles.

## Review flow

1. `vehicles usability prepare` publishes the batch: `review.csv`, `pool.json`,
   `sheets/` and this guide.
2. The sheets come in two parts. Mining-flagged rows come first, one per row,
   on dark and light backgrounds, labelled `<sheet_row> <name> <width>x<height>
   <mining flags>`. The rest follow in a compact grid labelled with `sheet_row`.
   Mining flags only order the review; they are never labels.
3. **Agent first pass.** The agent fills `label`, `reasons`, `note`,
   `agent_label`, `agent_reasons` and `annotator=agent` for every row and
   re-renders the rows it judged unusable as `agent-sheets/`.
4. **Human check of every row.** Check the agent-unusable rows first
   (`agent-sheets/`), then scan the grid sheets for missed unusable images.
   Correct `label`, `reasons` and `note` where wrong; leave `agent_label` and
   `agent_reasons` as they are. Then set `checked_by` (your name) and
   `checked_at` (UTC ISO time, e.g. `2026-12-06T10:00:00+00:00`) on **every**
   row, including the ones you did not change.
5. `vehicles usability freeze --approve-review` refuses unchecked rows, unknown
   labels or reasons, `unusable` without a reason, `usable` with a reason,
   `other` without a note and changed images.
