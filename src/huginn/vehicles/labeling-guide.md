# Vehicle nose direction — labeling guide v2

Inspect the EXIF-corrected, white-composited image, not its filename or logo.
The model has two classes; uncertainty is handled by abstention at inference,
not by a trained "unknown" class.
- `left` / `right`: one dominant vehicle with a confidently inferable nose
  pointing toward that image edge. Side and three-quarter views qualify; rear
  three-quarter views qualify only when the nose direction is clear. Label the
  image as displayed, even if it is a mirrored copy.
- `excluded`: reviewed, but no confidently inferable lateral direction. Record
  one `exclusion_reason`: `front_rear`, `ambiguous_crop`, `multiple_vehicles`,
  `no_vehicle`, or `insufficient_evidence`. Excluded rows stay in the batch
  record but are not frozen into the dataset. Never use it for unreviewed rows.
- Corrupt, unsupported, oversized and multiframe images are technical exclusions.
  Do not guess unreviewable images or create labels to reach a class quota.

## Review files

Contact sheets are row-major, five columns, forty images/sheet. Each thumbnail
has its candidate rank and stable image ID; join to candidates.json/labels.csv
by ID, never by a filename guess. Originals remain unchanged in the snapshot.
Set review_status to `reviewed` only after inspecting the displayed image. Record
annotator_type (`agent` or `human`), model/session identifier (or explicitly
`unavailable`), UTC annotated_at, and notes. Agent labels are not human ground truth.
Preparation leaves every label blank and every status `unreviewed`.

Review every duplicate_review.csv pair: decision `same_group` or `different`,
reviewer, UTC reviewed_at, and notes. Byte and normalized-pixel equality are
strong evidence; dHash (64 bits, <=4 distance, including mirror) is only a
suggestion. Mirrored pairs can have opposite labels but share a group. Assign
the same duplicate_group to the transitive union of confirmed pairs. Group other
recognizable same-photo/vehicle variants too; record manual decisions in notes.
Unreviewed pairs must remain pending; do not auto-approve heuristic suggestions.

## Limits and checkpoint A

The pool is seeded and bounded, round-robin across folder/extension strata;
all decodable dimensions in that pool are retained. No full-collection perceptual
search or identity inference is performed. White padding preserves aspect ratio.
Pixel equality is measured on the normalized 224-square RGB display, not original
resolution. Similarity can miss resized/cropped variants or flag unrelated cars.
Record residual leakage risk. Target about 1000 reviewed examples (at least
50 per class), present actual counts and exclusions rather than invent labels.
Review class counts, exclusions, duplicate decisions and representative images
with the user before freezing. Assistant annotation is not checkpoint approval.
