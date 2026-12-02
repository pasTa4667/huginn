# Spec: Vehicle image normalization prototype

Status: **Spec and plan approved; autonomous implementation authorized.**
Replaces the completed classifier specification at the user's request. Existing
classifier code, weights, datasets and preprocessing remain unchanged.

## Objective

Produce transparent, right-facing catalogue vehicle assets for the website using
the existing orientation classifier, rembg and Pillow. This is one small local
CLI capability, not a production image platform.

Confirmed requirements:
- All successfully exported vehicles face right: horizontally mirror left-facing
  cars, leave right-facing cars unchanged. Mirroring also reverses lettering.
- Keep existing ground shadows where possible; do not generate new shadows.
- Default output height is **200 px**, configurable with `--height`. Compute width
  from the cropped image's aspect ratio; no stretching or fixed-width canvas.
- Preserve originals and write derivatives separately. No classifier retraining.

## Pipeline

1. For each original, run two independent branches concurrently:
   - Classify with the existing preprocessing and decision threshold.
   - Decode a separate full-resolution image with EXIF correction; preserve actual
     transparency (including shadows), or use rembg for an opaque image. Crop
     alpha bounds with a fixed 2-pixel safety margin where available.
   Never use the classifier's 224-square preview to produce the asset.
2. Join both branches before export. Skip `unknown` predictions and record the
   reason; never guess a direction. Mirror left-facing results.
3. Resize proportionally to the requested height using Pillow/Lanczos. Height
   includes the retained shadow and margin; width is automatic, minimum 1 px.
4. Save RGBA PNG and a small JSON manifest with settings and per-image outcomes.

Use one standard-library two-thread executor per invocation; images themselves
remain sequential. Each model sees only one image at a time and is loaded at most
once. Wait for both branches even on errors/skips before starting the next image.
Background work may therefore be wasted on an unknown image. Add `--sequential`
to compare against classification-first execution (which can skip background work
for unknowns). CPU library thread pools can contend: parallel is not promised to
be faster. No process pool, queue or worker-count tuning.

Preserve soft alpha: do not binarize masks or deliberately strip shadows.
**Shadow retention on opaque images is an experiment, not a rembg guarantee.**
Inspect sample results before bulk use. If rembg removes important shadows or
leaves opaque grey/white backgrounds, stop and discuss a small adjustment rather
than quietly accepting that result or adding a custom shadow model.

## Tech stack and commands

Use existing Python, argparse, PyTorch/torchvision and Pillow. Add
`rembg[cpu]` with a compatible locked version; avoid unrelated upgrades.
Select `u2net` explicitly as the initial baseline, with `--model` for comparison.
Verify the selected weights' commercial licence before website use; rembg's MIT
licence does not cover every supported model. Local inference only; the selected
weights may download on first use. Reuse sessions, not per-file model loading.

Proposed CLI (to be implemented):
```sh
# One image; --output is a new/empty output directory.
uv run huginn vehicles normalize path/to/car.jpg \
  --run data/vehicles/runs/<run-id> --output data/vehicles/normalized/sample

# Recursively process a directory, initially a bounded sample.
uv run huginn vehicles normalize path/to/images \
  --run data/vehicles/runs/<run-id> --output data/vehicles/normalized/review \
  --height 200 --model u2net --limit 40

uv run huginn vehicles normalize --help
uv run pytest tests/test_vehicle_normalization.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

PNG only for this prototype. Supported input suffixes: PNG, JPEG and WebP.
Visit directory inputs in sorted relative-path order; `--limit` caps attempts.
Preserve relative directories and append `.png` to the input filename
(`car.jpg.png`) to avoid same-stem collisions. Require a disjoint, new/empty output
directory; never overwrite inputs or earlier outputs. Validate positive height
and limit; reject corrupt, oversized or multiframe images using existing limits.
Record per-file errors and continue; startup/configuration failures abort.
Exit nonzero on errors, while recording unknown predictions as skips, not errors.
An empty mask is an error. Reuse the classifier and rembg model once per invocation.

## Lightweight timing (always enabled)

Use `time.perf_counter()`; no profiling dependency or tracing framework.
- Record each attempted image's wall time in the manifest, from branch dispatch
  through both branches and PNG writing (or final skip/error). Overlapping branch
  times are not added together.
- Print count, mean, minimum and maximum seconds per **successfully exported**
  image, plus attempted/exported/skipped/error counts. With no exports, statistics
  are unavailable, not zero. Failed/skipped work is still included in total time.
- Print total pipeline wall time, measured from normalize-handler entry before
  lazy imports, loading and traversal through all image and manifest writes and
  executor cleanup. Excludes Python/uv startup and printing the timing summary.
- Per-image times exclude shared classifier startup; the first opaque image may
  include lazy rembg initialization/download. Total includes both. Disclose this
  in the summary/docs; compare cached-weight runs for speed, not download time.

Keep per-image seconds and execution mode in the manifest; print aggregate/total
metrics afterward so measuring manifest writes does not require rewriting metrics.
Do not infer total duration by summing image times or averaging branch durations.

## Project structure and code style

- `src/huginn/vehicles/normalization.py`: full-resolution processing and orchestration.
- `src/huginn/vehicles/training.py`: only a small inference-reuse extraction if needed
  to load the classifier once; existing `predict` behaviour must stay unchanged.
- `src/huginn/cli.py`: thin argparse handler.
- `tests/test_vehicle_normalization.py`: focused offline checks.
- `data/vehicles/normalized/`: ignored generated images and manifest.
- `README.md`: short usage example and limitations.

Use ordinary functions, snake_case, pathlib and existing Ruff conventions:
```python
def resize_to_height(image: Image.Image, height: int) -> Image.Image:
    width = max(1, round(image.width * height / image.height))
    return image.resize((width, height), Image.Resampling.LANCZOS)
```
No service, queue, database, plugin system, elaborate cache or new artifact framework.
The manifest needs only input/output, predicted label/scores, flip, alpha/rembg
choice, status/reason and elapsed seconds, plus shared classifier run, model,
height and execution-mode settings.

## Testing and success criteria

Use pytest with small generated images and stubbed classifier/rembg responses:
- Original pixels reach classification; EXIF handling agrees between branches.
- Existing alpha bypasses rembg; soft shadow alpha survives crop/resize.
- Left flips, right does not, unknown skips. Height is exact, width proportional.
- Invalid inputs/empty masks are recorded; no input changes or output collisions.
- Model/session loading happens at most once per invocation, not once per image.
- Both branches overlap by default, join before export and finish before the next
  image; sequential mode preserves output semantics. Use synchronization events
  in tests rather than flaky speed assertions.
- Fake-clock tests verify per-image/total timing, successful-export aggregates,
  skip/error accounting and the no-export case.
- Existing prediction and regression tests still pass. No coverage quota added.

Manually review about 40 varied source images (white/dark cars, shadows,
transparency, opaque/checkerboard backgrounds, differing padding). Compare PNGs
on light and dark backgrounds; record observed failures and timing summaries.
Compare parallel and sequential cached-weight runs on the same bounded sample.
Shadow retention and edge quality require visual approval, not a claim that unit
tests prove real segmentation quality. No automatic full-collection run.

## Boundaries

- Always: preserve originals/training assets, retain soft alpha, record failures,
  keep the classifier's input unchanged, test the small implementation.
- Ask first: retraining, paid/restrictive model use, custom shadow reconstruction,
  external image uploads, or expanding beyond the sample.
- Never: silently guess unknown orientation, stretch images, flatten to white,
  edit original images, or add production infrastructure for this prototype.

The user approved autonomous implementation, per-step review and commits. Stop
for unresolved questions or sample-quality issues; do not bulk-process images.
