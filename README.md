# huginn

Model training application with a Rust core.

```
huginn/
├── crates/
│   ├── tokenizer/        Pure Rust: byte-level BPE (normalize → pre-tokenize → train/encode)
│   ├── kernels/          Pure Rust: CPU compute kernels (matmul) and their measurement tools
│   └── huginn-core/     PyO3 bindings → Python package `huginn_core` (tokenizer today;
│                         embedding, tensor, ... later, one submodule per crate)
├── src/huginn/          Python app: config, Postgres+pgvector (SQLAlchemy/Alembic), CLI, training
├── tests/                Python tests (Rust tests live next to each crate)
├── docker-compose.yml    pgvector Postgres + app
└── Dockerfile
```

## Setup

Requires [uv](https://docs.astral.sh/uv/), a Rust toolchain, and Docker.

```sh
cp .env.example .env
uv sync                       # creates .venv, builds huginn-core via maturin
docker compose up -d db       # Postgres 18 + pgvector on localhost:5432
uv run alembic upgrade head   # enables the vector extension, creates tables
uv run huginn db check
```

## Everyday commands

```sh
cargo test --workspace                       # Rust tests
uv run pytest                                # Python tests (db tests skip if Postgres is down)
uv sync --reinstall-package huginn-core     # rebuild bindings after editing Rust
uv run ruff check . && uv run ruff format .

uv run huginn bpe train path/to/corpus.txt --vocab-size 2000
uv run huginn bpe train-hf --max-rows 1000 --vocab-size 8000
uv run alembic revision --autogenerate -m "add thing"
docker compose run --rm app huginn db check # run the app inside Docker
```

## CPU kernels

`crates/kernels` takes f32 matmul from a naive triple loop towards hardware peak and
measures every step: a correctness suite against an f64 reference, criterion A/B
benchmarks, a `report` scoreboard with FMA peak, bandwidth and roofline, `tracing` spans
and profiling. It is not used by `huginn-core` yet. See the
[crate README](crates/kernels/README.md) for commands and how to read the results, and
[`docs/kernels/perf-log.md`](docs/kernels/perf-log.md) for the history.

## Tokenizer training artifacts

`huginn bpe train-hf` streams the WikiText-103 raw training split (default: first 1,000 rows) and writes an immutable run under `data/tokenizer/runs/<run-id>/`:

- `tokenizer.json` — versioned BPE merge table; load with `BpeModel.from_json(...)`.
- `manifest.json` — dataset/config/split, resolved Hugging Face revision, training settings, row/word counts, and source Git revision.

Use `--revision` to select a Hugging Face dataset revision; the recorded revision is resolved to its commit SHA. Use `--output-root` to change the local artifact location. `/data/` is ignored by Git. Review the dataset card and license before using the corpus outside local experimentation.

## Text sources

`src/huginn/data/` separates retrieving text from tokenizer training:

- `TextSource` is a Python `Protocol`: an interface with `iter_texts() -> Iterator[str]`
  and a `provenance` mapping of source-specific string fields. A matching class satisfies
  the interface without inheriting from it, similar to implementing a Rust trait.
  Type annotations describe the contract; Python does not enforce them at runtime.
- `HuggingFaceTextSource` resolves the requested revision on construction, then streams
  documents lazily from the pinned revision. Each text row is one document, including
  empty strings and text containing newlines. Invalid text rows fail rather than being skipped.
- `train_text_source()` limits document consumption, tokenizes, trains, and writes artifacts.
  Retrieval errors propagate without saving a training run. The trainer still accumulates
  words in memory; lazy retrieval does not make BPE training memory-bounded.

```python
from huginn.data.huggingface import HuggingFaceTextSource
from huginn.tokenizer.training import train_text_source

source = HuggingFaceTextSource()
run_dir = train_text_source(source, max_documents=1000, vocab_size=8000)
```

The existing `train-hf` command delegates to this workflow without changing its options or
manifest format. Provenance fields remain at the manifest root; sources must not reuse
training field names. The legacy `rows` field counts documents. Provenance identifies a
source but is not a preserved corpus snapshot. Local-file, Parquet, and API text sources
are not implemented yet; the existing `bpe train` file demo is unchanged.

See [Python protocols](https://docs.python.org/3.12/library/typing.html#typing.Protocol)
for the structural-typing model.

## Preserving the tariff experiment's source

Checkpoint C is approved and validation reviewed; final-test evaluation still needs
separate approval.

```sh
uv run huginn tariffs fetch
uv run huginn tariffs fetch --help
```

This downloads the approved, commit-pinned public JSON export from
[stiles/trump-truth-social-archive](https://github.com/stiles/trump-truth-social-archive),
not its scraper. No X credentials or database are needed. Each successful fetch creates
`data/tariffs/sources/<snapshot-id>/archive.json` (exact bytes) and `manifest.json`
(revision, URL, SHA-256, retrieval time, observed counts/date range, and license reference).
Prior snapshots are never reused; failed downloads/validation are not published.
Downloads have a 64 MiB limit, a 30-second socket timeout, and a 120-second deadline
checked between reads (a final read may take one additional socket timeout).

`TruthSocialSource(snapshot_path)` from `huginn.data.truth_social` verifies local
checksums/manifests without network access. `iter_records()` exposes the original
ID, timezone-bearing timestamp, content, URL, media, and any optional fields;
`iter_texts()` adapts content to `TextSource`. The JSON is parsed in memory under
the size cap; it is not a streaming JSON parser. Text, ordering, and identical duplicate
records remain unchanged. Cleaning, eligibility decisions, and labeling are separate steps.

Keep snapshots local under ignored `/data/`. The archive repository is CC0, but that
is not a blanket clearance of third-party rights in posts. Observed dates do not prove
complete coverage, and the archive has no reliable reply/repost/quote flags.

## Preparing candidates for manual review

```sh
uv run huginn tariffs prepare data/tariffs/sources/<snapshot-id>
uv run huginn tariffs prepare --help
```

Preparation is offline and leaves the snapshot unchanged. A unique batch under
`data/tariffs/labeling/` contains `labels.csv` (earliest up-to-300 provisional
candidates), ordered `replacements.csv`, exclusions/near-duplicate review CSVs,
cleaned context in `posts.json`, a copied `guide.md`, and a checksummed manifest.
Labels are blank. Selection starts March 20, 2025 UTC, ordered by timestamp then
numeric ID; it never filters on tariff keywords. Unresolved encoding, missing
text, link-only content, and account mismatches are audited rather than guessed.

Stop at checkpoint A: review language, attribution, media/context, encoding
repairs, lexical duplicate suggestions, and the draft guide before labeling.
Use a UTF-8 text/CSV editor, not a spreadsheet (formula execution and ID rounding
risks). See [the labeling workflow](docs/tariff-labeling-guide.md). Preparation
does not generate labels or approve a review.

## Freezing reviewed labels

```sh
uv run huginn tariffs freeze data/tariffs/labeling/<batch-id> --approve-review
uv run huginn tariffs freeze --help
```

`--approve-review` attests user approval of checkpoint A, the guide, labels,
exclusions, and duplicate decisions; it does not claim human authorship of labels.
Freeze works offline, verifying the preserved source, preparation checksums,
unchanged CSV context/order, binary labels, and deterministic replacements. It
requires exactly 300 accepted rows and a resolved review of the selected prefix.
Original lexical duplicate suggestions cannot be deleted; confirmed duplicate
groups (including transitive groups) retain only their earliest member. Unused
replacement-pool reviews may remain pending. Local input files have a combined
128 MiB limit; checksums detect corruption, not malicious rewriting of every file
and its manifest. Keep the approved batch and source snapshot trusted and local.

Each success creates a unique directory under `data/tariffs/datasets/`:

- `posts.json`: 300 cleaned examples with integer labels; non-tariff impact is
  JSON `null`, **not** bearish/zero.
- `splits.json`: earliest 200 `train`, next 50 `validation`, latest 50 `test` IDs,
  ordered by UTC timestamp then numeric ID, without shuffling across boundaries.
- Reviewed labeling/replacement/duplicate/exclusion CSVs, unchanged `guide.md`,
  and `preparation_manifest.json` preserve the review context.
- `manifest.json`: source/labeling references and hashes, output checksums,
  approval attestation, split/class counts, date boundaries, and missing-class warnings.

Prior datasets and labeling inputs are never overwritten. Failed validation or
writes do not publish a dataset. `--output-root` changes the destination.
**Stop at checkpoint B** to approve the persisted assignments, counts, and
limitations before training. Missing classes are reported, never rebalanced;
this experiment's current test set has no tariff posts, so tariff-positive recall
and impact test metrics will be unsupported. Training requires explicit checkpoint B attestation.

## Offline two-head BERT smoke check

```sh
HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run huginn tariffs smoke
uv run huginn tariffs smoke --help
```

After `uv sync` installs the locked dependencies, this runs offline on CPU with
seed 42, a tiny **randomly initialized** BERT, synthetic token IDs, and one backward
pass. It reads no posts or splits, downloads no weights/tokenizer, and saves no
artifacts. It prints tariff/impact/combined losses and verifies finite, nonzero
gradient paths through the shared encoder and both one-logit heads. A failed
check returns status 1. The random model is not useful for prediction; pretrained
fine-tuning is a separate command below.

Each head returns a raw logit (not a probability). `BCEWithLogitsLoss` already
includes sigmoid: tariff BCE averages every row, while impact BCE averages only
true tariff rows with available binary impact targets. At the tensor boundary,
missing impact is NaN, not bearish/zero; non-tariff placeholders are ignored.
An empty impact subset contributes differentiable zero. The two task means are
added with equal weights, even when their sample counts differ.

## Fine-tune the tariff model

After checkpoint B approval, use the frozen dataset directory (not a labeling batch):

```sh
uv run huginn tariffs train <dataset-directory> --approve-checkpoint-b --inspect-truncation
uv run huginn tariffs train <dataset-directory> --approve-checkpoint-b --smoke-steps 2
uv run huginn tariffs train <dataset-directory> --approve-checkpoint-b
uv run huginn tariffs train --help
```

Inspect the reported truncated training/validation IDs against the local posts
before the full run. Inspection performs no optimizer updates and saves no run.
The short smoke uses training rows only, saves a clearly marked smoke artifact,
and performs **no validation selection**. Each invocation starts from the original
pretrained encoder and fresh heads, never a previous experiment's weights.

The first invocation downloads public `google-bert/bert-base-uncased` config,
Safetensors weights (about 440 MB), and WordPiece vocabulary at the shared model/
tokenizer commit `86b5e0934494bd15c9632b12f734a8a67f723594`. No token or paid
service is needed. Once cached, set `HF_HUB_OFFLINE=1 UV_OFFLINE=1` to run offline.
The tokenizer is constructed from that pinned vocabulary, not arbitrary tokenizer
JSON; local reload also uses the saved vocabulary and fixed BERT normalization.
Only text becomes model input. Test rows are checked for dataset integrity but
are never tokenized, trained on, or evaluated by this command.

Full training uses CPU, seed 42, length 256 including special tokens, fixed-length
padding, batch size 8, and 3 epochs: 75 AdamW steps, 8 warmup steps, then linear
decay. Learning rate is `2e-5`; weight decay is `0.01` except biases/LayerNorm.
Epoch selection minimizes **mean tariff validation BCE + mean impact validation
BCE on true tariff rows**, using separate full-set denominators and the earliest
epoch on ties. An empty validation impact subset requires a new human decision.
Training prints epoch progress; loss is not an accuracy or return forecast.

Every completed invocation creates a unique ignored `data/tariffs/runs/<run-id>/`
(or `--output-root`) containing `model.pt`, `config.json`, `vocab.txt`,
`tokenizer_settings.json`, epoch `history.json`, `truncation.json`, and a final
`manifest.json`. The manifest records settings, actual steps, selected epoch,
model/code revisions, dirty state, runtime versions/thread counts, dataset/guide/
split hashes, and artifact checksums. Weights reload with `weights_only=True`;
no pretrained download is needed. Keep artifacts local and trusted: checksums
identify corruption, not an attacker rewriting both a file and its manifest.
Failures do not publish complete runs; earlier runs are never overwritten.

`training.load_run()` supports the offline model/tokenizer round-trip. Use the
prediction command below for new text and the evaluation command for
classification metrics/baselines. Checkpoint C is approved and real validation
reviewed; final-test evaluation remains pending separate approval. A smoke
artifact must not substitute for the validation-selected experiment.

## Predict from a saved tariff run

```sh
HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run huginn tariffs predict <run-directory> \
  --text "This synthetic example proposes an import tariff on copper widgets."
uv run huginn tariffs predict --help
```

Prediction loads only local saved weights, BERT config, WordPiece vocabulary,
tokenizer settings, and manifest. It needs no network, credentials, database,
original dataset, or pretrained cache, and writes nothing. Use a completed,
validation-selected fine-tune run, not a training-only smoke artifact.

JSON output includes `tariff_probability` and `tariff_related`. Only when the
tariff gate is positive does it include `impact_bullish_probability` and
`impact_direction` (`bullish`/`bearish`). Saved thresholds apply independently
(default 0.5; equality counts as positive). The impact score is conditional on
tariff-related text, not the joint probability of both classifications. Neither
score is calibrated market odds or a forecast of actual S&P 500 returns; the
model learns the annotator's interpretation. Output includes this warning.

Text must be nonblank and at most 65,536 characters. The saved normalization,
padding, and truncation apply (this run: 256 tokens including special tokens);
longer text loses its tail. Incomplete, incompatible, or checksum-damaged
artifacts fail with status 1. CPU inference disables dropout and gradients;
repeat/reload checks use absolute tolerance `1e-6`, relative tolerance zero.
Keep artifacts trusted and local; checksums are not authenticity guarantees.
Do not use held-out test posts as development examples.

## Evaluate a saved tariff run

Only after checkpoint C approval, evaluate validation with local artifacts:

```sh
HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run huginn tariffs evaluate \
  <run-directory> --approve-checkpoint-c
uv run huginn tariffs evaluate --help
```

Validation is the default. The saved dataset path is used unless `--dataset`
points to an exact hash-matching copy. Model/tokenizer load once; evaluation uses
saved CPU batching, tokenization, and inclusive thresholds without fitting or
tuning. Only the selected split is tokenized. Training-label majorities use
class order `[0, 1]`, taking the first class on ties; impact uses only true tariff
training rows. No training impact rows means an explicitly unavailable baseline.

Each unique ignored `data/tariffs/reports/<report-id>/` contains:

- `report.json`: accuracy, per-class precision/recall/F1/support, count matrices,
  warnings, training baseline choices/counts, saved settings, split IDs/hash,
  run/dataset references/checksums, approval attestations, and library versions.
  Undefined metrics are `null`, never fabricated zero or NaN.
- `predictions.csv`: IDs, true labels (blank non-tariff impact), both head scores
  and decisions, gated outcomes, and baseline predictions. No source text.
- `model_tariff.png`, `model_impact.png`, `model_outcome.png` and matching
  `baseline_*.png` files: the exact JSON matrices, true rows/predicted columns.
  Unavailable baseline views are explicitly recorded and have no PNG.
- `COMPLETE`: output checksums, atomically published only after every artifact
  succeeds. A directory without this marker is partial, not a successful report.

Impact metrics include **all true tariff rows**, even tariff-head false negatives;
three-way outcomes expose gate errors in non-tariff/tariff-bearish/tariff-bullish
order. Empty subsets say “No examples”. The real validation impact subset has
only **two posts**; per-class support and noisy small-sample limitations matter
more than headline accuracy. Scores describe subjective annotations, not observed
S&P 500 returns or trading performance.

Do not run the test split during development. Only after reviewing validation
and obtaining **separate explicit final-test approval**, add
`--split test --approve-final-test` (and retain `--approve-checkpoint-c`). Flags
attest approval; they do not grant it. The first attempt exclusively reserves a
ledger entry in `<original-dataset-parent>/.final-test-evaluations/`, keyed by
the frozen dataset manifest hash, before inference. Preserve this ledger with
artifacts, even when using `--dataset` or another `--output-root`; new report IDs,
run IDs, or output roots do not permit a repeat. Interrupted attempts remain
reserved and require human investigation, not automatic retries or deletion.
This is a local workflow guard, not protection against intentional artifact or
ledger tampering. Existing run/dataset files and prior reports are not changed.

## Vehicle orientation experiment

The local vehicle experiment classifies the nose direction as `left` or `right`.
There is no trained `unknown` class: reviewed images without a clear lateral
direction are labeled `excluded` (with a reason) and kept out of the dataset, and
the model abstains with `unknown` at inference when unsure. Import makes independent,
verified byte copies, and preparation uses only that local snapshot:

```sh
uv run huginn vehicles import --source /path/to/local/vehicles
uv run huginn vehicles prepare data/vehicles/sources/<snapshot-id> --candidate-count 1200
uv run huginn vehicles freeze --help
```

Visually review the numbered sheets using the copied labeling guide. Complete
labels, annotation provenance, exclusion reasons and duplicate decisions; connect
same-vehicle/photo/mirrored variants into reviewed duplicate groups. Agent labels
are not independently audited human ground truth. **Stop for user checkpoint A
approval** of the actual batch before running:

```sh
uv run huginn vehicles freeze data/vehicles/labeling/<batch-id> --approve-review
```

The flag attests an actual approval; it does not grant one. A unique local
`data/vehicles/datasets/<dataset-id>/` contains unchanged image copies,
`examples.json`, `splits.json`, exact reviewed CSVs/guide, additional review and
attribution files under `review/`, and a checksummed manifest. Seed-42 largest-group-
first greedy stratification targets 70/15/15 without splitting groups. Actual
counts and deviations are recorded; fewer than 50/class overall, 10/class in
validation/test, or a missing training class blocks publication. This is not an
exact-quota optimizer, and reviewed groups can still miss correlated variants.

Same-content refreezes automatically retain the first test content identity,
even after relabeling or changing output roots. An overlapping changed cohort
requires `--parent-dataset /path/to/prior-dataset` and must retain its exact test
content without expanding groups across its boundary. Parent lineage also retains
the original ledger location when relocated. Keep the canonical local
`data/vehicles/datasets/.holdouts/` index (relative to the working project) and
future `.final-test-evaluations/` ledger with artifact backups. Interrupted freezes
may leave a conservative split pin, but no complete dataset; a pin is **not** a
final-test evaluation reservation. These guards do not prevent deliberate tampering
or replace backups. All image/artifact data stays ignored and local.

**Checkpoint B:** review the frozen cohort, train/validation preview transforms,
CPU settings, and initial weight download before approving either training command.

```sh
uv run huginn vehicles train "$DATASET" --approve-checkpoint-b --smoke-steps 2
uv run huginn vehicles train "$DATASET" --approve-checkpoint-b
uv run --offline huginn vehicles predict "$RUN" --image /path/to/new-car.jpg
```

Each invocation starts from the same SHA-256-pinned torchvision ResNet-18 V1
weights (one download into the torch hub cache if absent). Smoke uses only train
images and cannot be loaded for prediction. The full CPU run trains the head for
five epochs, then all parameters for five with a fresh optimizer. `$RUN` is the
printed full run directory; its `model.pt` is the earliest checkpoint with the
lowest mean validation cross-entropy, not necessarily the last epoch.

Prediction requires just this trusted run and the new image. Input is EXIF-corrected
RGB with white padding, no crop or flip, and ImageNet normalization. JSON includes
both softmax scores. `unknown` is only ever an abstention: `low_confidence` (top
score below 0.60) or `score_tie`. Invalid images fail instead. Scores are not
calibrated correctness probabilities; tune the threshold on validation coverage
versus directional accuracy.
After separate checkpoint C approval, evaluate the selected run on validation:

```sh
UV_OFFLINE=1 MPLBACKEND=Agg uv run huginn vehicles evaluate "$RUN" \
  --split validation --approve-checkpoint-c
```

The report contains final (with an abstain column) and raw confusion matrices,
the train-majority baseline, directional coverage/accuracy, predictions and
validation-only error sheets. A relocated `--dataset` must match the recorded
manifest SHA-256. The final test needs **separate explicit approval**; it is not
part of normal verification. See the [review and backup guide](docs/vehicle-labeling-guide.md).

### Earlier three-class experiment

An earlier `left`/`right`/`unknown` run on 600 Wikimedia Commons images reached
74.4% raw validation accuracy but was not representative of supplier images; its
artifacts were removed. The current workflow uses supplier images from
`ac-assets/public/vehicles` and two classes.

## Vehicle image usability

Rejects supplier images that can't be shown as a single vehicle cutout. A small
multi-label head on the frozen orientation encoder
scores five reasons — `multiple_vehicles`, `no_vehicle`, `cut_off`, `too_small`
(vehicle < 40 px tall in the source) and `artifacts` — plus an overall `unusable`
score that alone drives the decision. Orientation output is unchanged: the head
reads the encoder's `layer4` map from the same forward pass.

```sh
# 0. Find candidates with the COCO detector (never used for labels), see
#    docs/vehicle-usability-mining.md.
uv run python scripts/mine_vehicle_issues.py --help
# 1. Review batch: mining candidates + orientation images + seeded random images.
uv run huginn vehicles usability prepare data/vehicles/sources/<snapshot-id> \
  --mining data/vehicles/usability/mining/<mining-id> --random 1000 --seed 42
```

`prepare` publishes `review.csv`, numbered sheets (dark and light) and a copy of the
[labeling guide](docs/vehicle-usability-labeling-guide.md). The agent reviews first
(`usability_data.apply_agent_review`, which never touches `checked_by`); then a
human checks **every** row and sets `checked_by` / `checked_at`. Then:

```sh
# 2. Freeze: validates the review; grouped 70/15/15 splits (orientation splits kept).
uv run huginn vehicles usability freeze data/vehicles/usability/labeling/<batch-id> \
  --approve-review
# 3. Seeded synthetic unusable images per split; held-out variants for validation/test.
uv run huginn vehicles usability synthesize data/vehicles/usability/datasets/<dataset-id> \
  --per-reason 500 --eval-per-reason 60
# 4. Train the head (CPU, cached frozen features); threshold for <= 0.5% false
#    rejection on real validation usable images.
uv run huginn vehicles usability train data/vehicles/usability/datasets/<dataset-id> \
  --synthetic data/vehicles/usability/synthetic/<synthetic-id> \
  --orientation-run data/vehicles/runs/<orientation-run-id>
# 5. Evaluate on validation (report, predictions.csv, error sheets).
uv run huginn vehicles usability evaluate data/vehicles/usability/runs/<run-id>
# 6. Orientation + usability for one image, one encoder pass, JSON.
uv run huginn vehicles usability predict data/vehicles/usability/runs/<run-id> \
  --image path/to/car.jpg
```

`predict` prints `orientation` (exactly `vehicles predict`) and `usability`
(`decision`, `unusable_score`, `threshold`, `reason_scores`). Scores are not
calibrated; only the run's threshold has meaning.
`scripts/usability_latency.py <run>` measures the head's added CPU latency and
`scripts/check_orientation_identity.py <run>` checks that orientation logits are
bit-identical with the head attached.

The test split is used **once per dataset**, after explicit user approval:
`evaluate <run> --split test --approve-final-test` reserves the use in
`data/vehicles/usability/datasets/.final-test-evaluations/` before inference.
A new test evaluation needs a newly frozen dataset.

Current result (orientation run `…d3e9b73`, usability run `…9147bb`): on test, false rejection
0.32% (1/313) and recall 87.7% on real + held-out synthetic unusable images. Details
and caveats are in the usability spec's "Outcome", kept in git:
`git show 50aa5ed:SPEC.md`.

## Vehicle background-removal evaluation

Chooses a local CPU background remover for supplier vehicle images from evidence
(spec, kept in git: `git show 50aa5ed:docs/specs/vehicle-background-removal.md`). The result must contain only the vehicle: no ground shadows,
banners, badges, white mattes or halos. Every model sees the image flattened onto
white; inputs that already have alpha keep `min(model, original)` alpha. The
optional `background` group (rembg 2.0.88, onnxruntime, onnx) stays out of the
main install:

```sh
uv sync --group background
# 1. Seeded, SHA-256-deduplicated sample: white/alpha/alpha_matte/other = 60/30/15/35.
uv run --group background huginn vehicles background sample \
  data/vehicles/sources/<snapshot-id>
# 2. Teacher (birefnet-general, ~1 GB download once) drafts body-only reference masks.
uv run --group background huginn vehicles background reference \
  data/vehicles/background/eval-sets/<set-id> --threads 8
```

`reference` writes `<set-id>/references/` once: one mask per image, `references.json`
(hashes, tags `light_vehicle`/`large`), numbered sheets (`sheets/NNN.jpg`: original,
cutout on dark, cutout on light) and a blank `review.csv`. **Review every row by
eye** and set `status` to `accepted` or `excluded` with a `reason`. Never edit a
mask; exclude it instead. Then freeze and benchmark:

```sh
# 3. Validates the review and hashes; publishes a new frozen set (the draft is unchanged).
uv run huginn vehicles background freeze data/vehicles/background/eval-sets/<set-id>
# 4. Each candidate × thread count runs in a fresh spawned process.
uv run --group background huginn vehicles background benchmark \
  data/vehicles/background/eval-sets/<frozen-id> --threads 2 4
# Subsets: --candidates u2netp u2netp-aspect
```

Candidates: `u2net`, `u2netp`, their aspect-preserving `-aspect` variants (dynamic
ONNX input, long side 320), `silueta` (licence unknown, so never recommended),
`isnet-general-use` and `birefnet-general-lite`. Remote (`atlascloud`) and
non-commercial (`bria-rmbg`) models are rejected. A report under
`data/vehicles/background/reports/<report-id>/` holds `results.json` (per-image
IoU, alpha MAE and background leakage; aggregates per category and tag; latency
mean/p50/p95/max over bytes → PNG; setup time; peak RSS; environment; licences and
weight hashes), `masks/`, worst-image `sheets/`, and `summary.md`. The summary
applies the decision rule: the fastest candidate by p95 at 4 threads with IoU ≥ 0.97
overall and ≥ 0.95 in every category/tag, leakage ≤ 0.5% beyond 3 px of the vehicle
(soft edges inside that band don't count), p95 ≤ 300 ms and a commercial licence.
Otherwise it says "none qualifies → mask-head spec next"
([idea](docs/vehicle-mask-head.md)).

`huginn vehicles background rescore <report>` recomputes metrics, decision, summary
and sheets from a report's saved masks without rerunning models, under a new id.
Current result: `u2net-aspect` (see the spec's "Outcome").

Caveats: thread-limited local latencies only estimate the future VM; confirm there
before production. References are accepted or excluded teacher drafts, so the set
leans towards cases the teacher handles; excluded counts are reported per category
and tag. Keep the frozen manifest's `eval_hashes` out of any future mask training.

## Vehicle mask head: teacher labels

The mask head ([spec](SPEC-mask-head.md), [plan](tasks/plan.md)) learns from
`birefnet-general` masks of every eligible snapshot image, made exactly as the frozen
references were. Eligible means unique, decodable, not in the frozen set and not a
dHash near-duplicate of it; test-split images are kept but marked `train_excluded`.
Everything runs on this machine.

```sh
# First session: a new run, stopped after 6 hours.
uv run --group background huginn vehicles mask teacher data/vehicles/sources/<snapshot-id> \
  --exclude data/vehicles/background/eval-sets/<frozen-id> \
  --usability-run data/vehicles/usability/runs/<run-id> --threads 8 --hours 6
# Every later session; the settings come from the first one.
uv run --group background huginn vehicles mask teacher --resume <teacher-id> --hours 6
```

Sessions:

- **Run from a pinned worktree,** so every session runs the same code:
  `git worktree add ../huginn-teacher <commit>`, then run there with
  `--output-root $PWD/../huginn/data/vehicles/mask/teacher` and absolute input paths.
- **Stopping.** A session ends after `--hours` or `--limit`, or on Ctrl-C/SIGTERM once
  the current image is done; a second Ctrl-C aborts that image too. A kill loses at
  most one image. It prints the `--resume` command.
- **No sleep.** On macOS the command holds `caffeinate -i -s` while it runs. Stay on
  mains power; closing the lid on battery still sleeps.
- **Nothing heavy alongside:** no measurements, training or other real-data runs.
- **Same settings.** A resume refuses if the teacher, runtime, threads, inputs or the
  eligible list differ, checks every finished mask, and redoes a torn last line. A
  second session on the same run is refused while one is running.

An unfinished run lives in `data/vehicles/mask/teacher/.unfinished/<id>/`
(`config.json`, `eligibility.json`, `masks/<sha256>.png`, `progress.jsonl`,
`sessions.jsonl`). Once every image is done it gets `labels.json` and a checksummed
`manifest.json` (teacher SHA-256, eligibility counts, timing, sessions with their code
revisions) and is published as `data/vehicles/mask/teacher/<id>/`. Only published runs
are read by the next steps.

## Vehicle mask head: review batch

```sh
uv run huginn vehicles mask prepare data/vehicles/mask/teacher/<teacher-id>
```

It publishes `data/vehicles/mask/labeling/<batch-id>/` in about a minute and never changes
the teacher run:

- **`labels.json`:** one row per image with its label source, mask, checks, group, split and
  review row.
- **Label:** a clean cutout's own alpha, if it shows only the vehicle; otherwise the
  teacher's mask. Many supplier cutouts carry a ground shadow in their alpha, so the alpha
  must stay within the leakage bar (0.5% beyond 3 px) around the teacher's mask. The real
  alphas used are in `masks/`; the teacher's masks stay in the teacher run.
- **Checks** flag labels that are empty, cover 95% of the image or more, or touch three or
  more image borders.
- **Splits:** 85/15 train/validation by group. A group holds near-duplicates (dHash within 4)
  whose masks also share an outline (IoU of 0.95 or more), normal or mirrored. Groups with an
  image from the orientation or usability test split go to validation.
- **Review:** every flagged mask (above 300, a seeded 300) and a seeded 200 of all images, as
  numbered `sheets/` and a blank `review.csv`. The rules are in the
  [review guide](docs/vehicle-mask-review-guide.md).

An agent fills in a first pass (`mask_data.apply_agent_review`, which never touches
`checked_by`). Then a person checks every row and freezes the dataset:

```sh
uv run huginn vehicles mask freeze data/vehicles/mask/labeling/<batch-id> --approve-review
```

It refuses unchecked rows, edited context columns and changed labels or inputs, and publishes
`data/vehicles/mask/datasets/<dataset-id>/`:

- **`examples.json`:** the images kept, each with its row from `labels.json` and its review
  result, if it was reviewed. `masks/` holds their labels; the images stay in the snapshot.
- **`excluded.json`:** the images left out, with their reasons:
  - `rejected`: the review rejected the mask;
  - `late_rejected`: rejected after the review, see below;
  - `frozen_look_alike`: the teacher's mask has the outline of a frozen test image (IoU of 0.97
    or more at 224 px, normal or mirrored), so it's probably the same picture on another
    background;
  - `no_vehicle`: marked so in the usability dataset.
- **`manifest.json`:** the inputs' checksums, counts per split and reason, and the share of the
  seeded sample that was rejected.

If you find wrong labels later, freeze the same batch again with `--late-rejections <file.csv>`.
The file has the columns `name`, `reason` (as in the review guide), `checked_by` and `checked_at`,
all filled in by a person. This publishes a new dataset with the same splits and without those
images. The old dataset stays.

## Vehicle mask head: photo backgrounds

```sh
uv run huginn vehicles mask backgrounds [--places 200] [--seed 42]
```

It downloads 360° photos of streets, car parks and landscapes from
[Poly Haven](https://polyhaven.com) (CC0), about 25 MB each, one at a time. From each it cuts four
views at a car photo's height and angle, and keeps only those. If it stops, run it again: it goes
on where it was.

- **No vehicles:** a COCO detector drops every view with a vehicle, because a composite's label
  would miss it.
- **Splits:** a sixth of the places is for validation. Places of one series (same name but for a
  number, within 2 km, or the same photographers on the same day) stay in one split.
- **Output:** `data/vehicles/mask/backgrounds/<backgrounds-id>/` with `images/`, `views.json`,
  `places.json` (URL, checksums, camera, dropped views), `sheets/`, a blank `review.csv` and
  `manifest.json`.

The detector misses some vehicles, so a person checks every view on the sheets. In `review.csv`,
set `status` to `accepted`, or to `rejected` if any vehicle is visible, and fill in `checked_by`
and `checked_at` (UTC) on every row.

## Vehicle mask head: composites

```sh
uv run huginn vehicles mask synthesize data/vehicles/mask/datasets/<dataset-id> \
  --backgrounds data/vehicles/mask/backgrounds/<backgrounds-id> \
  [--per-background 500] [--validation-per-background 100]
```

It puts the dataset's real cutouts (label source `real_alpha`) on six hard backgrounds:
off-white gradients, yellow banners, baked-in checkerboards, plain white, studios and photos. Three
more (`bright_white`, `bright_off_white` and `bright_studio`) show brightened cars. The
car's pixels are moved but never scaled, so its alpha is the exact label.

- **Studio:** a wall and a floor with a soft horizon, a light spot and darker corners. About a
  third have the car's own brightness.
- **Photo:** the accepted views from above.
- **Brightened cars:** more exposure until 20–35% of the body is near-white (every channel at 240 or
  more), because real cars like that are rare and the mask gets holes there. Highlights are squeezed,
  not clipped. Only light cars are used: those that need a gain of at most 1.4. Their studio always
  has the car's own brightness.
- **JPEG:** half of the studio, photo and brightened composites are saved as JPEG (quality 70–95), as real
  photos are. Labels are always PNG.
- **Ground shadow:** every second composite gets one, solid black from tyre to tyre and fading
  outwards. It's never part of the label.
- **Splits:** each split uses only its own images. Validation also has its own colours, texts,
  fonts, patterns, shadow fades (`VARIANTS` in `mask_synthetic.py`) and places, except on plain
  white.
- **Output:** `data/vehicles/mask/synthetic/<synthetic-id>/` with `items.json` (split,
  background, source image, position, shadow, exposure), `images/`, `labels/`, `manifest.json` and
  `sheets/<split>/<background>/`: the first 16 composites, each with its cutout on dark and on
  light. The same seed gives the same images and labels.

Look at the sheets before training.

## Vehicle mask head: training

```sh
uv run huginn vehicles mask train data/vehicles/mask/datasets/<dataset-id> \
  --synthetic data/vehicles/mask/synthetic/<synthetic-id> \
  --usability-run data/vehicles/usability/runs/<run-id> \
  --design w64e --approve-checkpoint-b [--epochs 20] [--device mps]
```

It trains one design's decoder: about 3.6 h on the CPU, or half an hour on the Mac's GPU with
`--device mps`. Plug the Mac in. You can stop it at any time and keep the best epoch, but not
continue it later.
The encoder and both existing heads stay frozen: the run fails if one of their weights or
answers changes by a single bit.

- **Data:** the train split's images plus the train composites, mirrored at random. Input and
  label get the same padded 224 frame. All of it is loaded into memory first (about 2 GB).
- **Loss:** binary cross-entropy on the soft alpha plus 1 − soft IoU, per image.
- **Settings:** AdamW, batches of 32, learning rate 0.002 falling to 0 along a cosine, seed 42.
  The same seed gives the same start, order and mirroring. The weights can still differ in the
  last digits from run to run, also with one thread, so two long runs may not end up identical.
  CPU and GPU round differently too; in a trial, both gave the same quality (Task 14g).
- **Selection:** the earliest epoch with the lowest loss on real validation images. The loss on
  validation composites is recorded next to it, but doesn't choose.
- **Watching it:** every epoch prints a line with the training loss and, for real validation
  images and for composites, the loss and the IoU in the 224 frame. `sheets/epoch-NN/` shows the
  same eight validation images with the current masks. Overfitting means that the training loss
  falls while the validation loss rises for several epochs; the best epoch is kept either way.
- **Stopping:** Ctrl-C (or SIGTERM) ends it after the current batch and publishes the best epoch
  so far as a normal run; `stopped` in the manifest says so. The learning rate is planned for all
  epochs, so a stopped run misses the calm last ones. A second Ctrl-C aborts without publishing.
- **While it runs,** everything is in `data/vehicles/mask/runs/.unfinished/<run-id>/`. A crash
  leaves it there without a manifest, so nothing else can load it.
- **Output:** `data/vehicles/mask/runs/<run-id>/` with `decoder.pt`, `history.json`, the
  sheets and `manifest.json`, which names the dataset, composites, usability run and orientation run by
  checksum.
- **Smoke run:** `--smoke-steps 2` makes two updates to check the machinery. The result can't
  be evaluated or exported.

## Vehicle mask head: export

```sh
uv run --group background huginn vehicles mask export data/vehicles/mask/runs/<run-id>
```

It writes a trained run in the forms other software can run, and checks each one against PyTorch.

- **Files:** `model.safetensors` for `vision` and `model.onnx` for ONNX Runtime. Each holds the
  encoder, both existing heads and the decoder.
  [Inputs, outputs and tensor names](docs/vehicle-mask-export.md).
- **safetensors:** our own writer. Batch norm is folded into the convolutions, so whoever runs the
  file needs no batch norm.
- **Check:** both files run on all validation images of the run's dataset next to PyTorch on the
  CPU: `model.onnx` in ONNX Runtime, the safetensors file read back with the official reader.
  - **Logits** must match within 1e-4. If an output's largest logit is above 10, 1e-5 of
    it is allowed, because rounding grows with the logits: 5e-4 at 50.
  - **Decisions** (orientation and usability) must be the same, unless PyTorch was within that
    tolerance of the threshold. Every changed decision is listed with its scores.
- **Output:** `data/vehicles/mask/models/<id>/` with the files, `manifest.json` (run, thresholds,
  checksums, the full comparison) and `summary.md`. If something doesn't match, it's published
  all the same, `parity.passed` is false and the exit code is 1.
- Smoke runs are refused.

## Vehicle mask head: evaluation on validation

```sh
uv run --group background huginn vehicles mask evaluate data/vehicles/mask/runs/<run-id> \
  --runtime onnx-cpu [--threads 4]
```

It scores a trained run on one runtime, through the same timed path as the latency budget. The
frozen test set isn't opened, except by the final test below.

- **Runtimes:** `onnx-cpu`, which suits production, and `torch-cpu`, the reference. The name is
  always required, because quality counts on the runtime that will be deployed.
- **Bars,** on the real validation images of the run's dataset only: IoU of 0.97 or more overall
  and 0.95 in every category and tag, at most 0.5% leakage beyond 3 px, p95 of at most 60 ms.
  The goal of 30 ms is reported, but missing it fails nothing.
- **Filled holes:** see-through areas that the vehicle encloses are made solid, unless they look like
  the background, as see-through windows do. The report counts those images as `filled`.
- **Holes:** what is left of them: how much of the vehicle's solid body is see-through, and how much of that is white or
  silver. An image that loses more than 1% counts as a hole. Reported, not a bar.
- **Composites:** the held-out ones are a group of their own, per background and with or without
  a ground shadow. They never count for the bars.
- **Next to PyTorch:** every orientation or usability decision that changes on this runtime is
  listed with its scores, as in the export. It doesn't count for the bars either.
- **Isolation:** a fresh process with torch and ONNX Runtime limited to `--threads`.
- **Latency** only decides on the x86 target. Any other CPU gets a warning in the report.
- **Output:** `data/vehicles/mask/reports/<id>/` with `report.json` (every image's scores and stage
  times), `summary.md`, the 20 worst images in `sheets/` and `sheets-composites/`, and the 20 with
  the largest holes in `sheets-missing/`. The exit code is 0 even if a bar is missed.

## Vehicle mask head: final test, once

After Checkpoint C and **separate explicit approval**:

```sh
uv run --group background huginn vehicles mask evaluate data/vehicles/mask/runs/<run-id> \
  --split test --runtime onnx-cpu --latency data/vehicles/mask/budget/<report-id> … \
  --approve-checkpoint-c --approve-final-test
```

- **It works once per frozen set,** for all runs together. Before the model sees an image, the set's
  entry is reserved in `data/vehicles/background/eval-sets/.final-test-evaluations/`. A failed or
  interrupted test stays used. Git doesn't track the ledger, so keep it when cleaning up `data/`.
- **Which set:** the one the run's dataset was kept away from, by path and checksum.
- **Checked before the reservation:** the approvals, the run, every image and reference, and the
  latency reports.
- **Quality** is scored on this machine, with the bars above. There are no composites.
- **Latency** comes from the `--latency` reports of `mask budget` on the x86 target. They must belong
  to this run, this ONNX file and this set, without a warning. The slowest one at 400 px decides;
  other sizes are listed. This machine's times are reported, but don't decide.
- **Next to `u2net-aspect`,** the background remover it replaces, with that one's recorded results.

## Vehicle mask head: latency budget

Times the one timed path on a frozen set's images: decode, preprocess, forward, mask, WebP
encode. Images only: references are never opened and nothing is scored. It measures either a
trained mask run (`--run`) or, as before any training, the frozen encoder and heads of a
usability run with each untrained decoder design (`--usability-run`, seed 0).

```sh
uv run --group background huginn vehicles mask budget \
  data/vehicles/background/eval-sets/<frozen-id> \
  --run data/vehicles/mask/runs/<run-id> [--onnx data/vehicles/mask/models/<id>/model.onnx] \
  --threads 1,4,8 [--size 400] [--runtimes torch-cpu onnx-cpu]
uv run --group background huginn vehicles mask budget \
  data/vehicles/background/eval-sets/<frozen-id> \
  --usability-run data/vehicles/usability/runs/<run-id> [--designs w16 w32e …] …
```

- **`--onnx`:** the file `onnx-cpu` opens, for example the published `model.onnx` or an int8 copy
  of it. Its SHA-256 is in the report. Without it the run is exported anew.

- **Runtimes:** `torch-cpu` and `onnx-cpu`, both by default. Exports are cached in
  `data/vehicles/mask/exports/<key>/`, so only the first run converts.
- **Isolation:** each design × runtime × thread count runs in a fresh spawned process
  with torch's intra- and inter-op threads and ONNX Runtime's limited to the count.
  3 warm-up images, then one timed
  call per image. A pair that fails, crashes or gives no result within `--timeout`
  (900 s) is recorded and the rest still run.
- **Output:** the finished image, as the CDN will cache it: a WebP with transparency
  (quality 90, `method 0`), at most `--size` px on the longer side (default 400; `output` in
  the report). It's displayed at up to 200×200 px, and twice that stays sharp on
  high-resolution screens. The vehicle is cropped first, then shrunk but never enlarged, and
  mirrored if it's labelled `left`. All of that is timed as `encode`. `mask_model.predict`
  takes a width, a height, both or neither. The scored alpha stays at the source size and
  is never mirrored.
- **Parity:** after timing, every measured runtime but `torch-cpu` runs the frozen set's
  model inputs next to `torch-cpu`, in its own process: the largest difference per
  output and of the mask's alpha, whether every image is within the runtime's tolerance, and
  which orientation and usability decisions changed, the same as for `mask export`.
- **CPU:** the report records the CPU model, vendor, family, cores and flags. A host that
  isn't Zen 4 (AuthenticAMD, family 25, AVX-512) gets a warning at the top of the
  summary: its timings don't decide the budget.
- **Report:** `data/vehicles/mask/budget/<id>/report.json` (per-image stage times,
  p50/p95 per stage and end to end, setup time, peak RSS, parity, CPU, environment) and
  `summary.md`, which marks the pairs with p95 within 60 ms (the bar) and within 30 ms (the goal).
- **Measuring:** mains power, other apps closed, the machine otherwise idle. Two runs;
  a third if their p95 differs by more than 10%.

### Runbook: the budget on the x86 target

The numbers that count come from a linux/amd64 container on our hosted Zen 4 VM,
PyTorch CPU and ONNX Runtime CPU at 1 and 4 threads, and at 8 if the VM has 8 vCPUs. The
image holds code only. Only the frozen set's manifest and 140 images (no references) and
the model weights (the mask run without its sheets, the ONNX files, the usability run and its
orientation run) go to the VM, and they are deleted with it. Nothing goes into `ac-mono` or `ac-mono-environment`.

The VM is an AWS `c7a`, created by Terraform and set up by Ansible. It costs money until
it's destroyed. Setup, options and the check for leftovers:
[infra/mask-budget/README.md](infra/mask-budget/README.md). In short, from a clean
checkout:

```sh
cd infra/mask-budget/terraform
export TF_VAR_ssh_cidr="$(curl -4fsS https://checkip.amazonaws.com)/32"
op run --env-file=../aws.env -- terraform plan -out=vm.tfplan
op run --env-file=../aws.env -- terraform apply vm.tfplan

cd ../ansible
HOST="$(terraform -chdir=../terraform output -raw public_ip),"
ansible-playbook -i "$HOST" setup.yml
ansible-playbook -i "$HOST" budget.yml    # two runs; a third with -e runs=1
ansible-playbook -i "$HOST" budget.yml -e size=200 -e runs=1

cd ../terraform
op run --env-file=../aws.env -- terraform plan -destroy -out=destroy.tfplan
op run --env-file=../aws.env -- terraform apply destroy.tfplan
```

A smoke run on the Mac under emulation (`docker build --platform linux/amd64 …`, then
the same `docker run --platform linux/amd64 …`) checks the image and the mounts. Its
timings are meaningless; its summary says so (`not Zen 4: VirtualApple`).

## Generic classification reports

`build_classification_report()` works with ordinary integer or string labels,
independently of the tariff experiment, models, or datasets:

```python
import json
from huginn.visualization.classification import build_classification_report

report = build_classification_report(
    ["cat", "dog", "bird"],
    ["cat", "cat", "bird"],
    labels=["bird", "cat", "dog"],
    display_labels=["Bird", "Cat", "Dog"],
)
print(json.dumps(report, allow_nan=False, indent=2))
```

The typed dictionary includes sample count, accuracy, ordered `per_class`
precision/recall/F1/support, raw `confusion_matrix`, and warnings. Matrix rows
are true labels and columns are predictions, both in explicit `labels` order.
Absent classes remain present; undefined scores are `None` (JSON `null`),
not zero. Empty input retains a zero matrix/support and undefined accuracy/scores.
Invalid shapes, mixed/unknown labels, and duplicate classes/display names raise
`ValueError`. No files are written. Tariff evaluation owns its separate
artifact loading, split approval, and persistence adapter.

### Plot a confusion matrix

```python
from matplotlib import pyplot as plt
from huginn.visualization.plotting import plot_confusion_matrix

figure = plot_confusion_matrix(report, title="Animal classifier")
try:
    figure.savefig("confusion-matrix.png", dpi=150)
finally:
    plt.close(figure)
```

The figure uses the report's raw integer counts and class order: true-label rows,
predicted-label columns, explicit display names, and sample count. Empty subsets
say **No examples**. Invalid dimensions, noninteger/negative counts, or a sample
count inconsistent with the matrix raise `ValueError`; counts must fit signed
64-bit integers. Rendering does not recompute metrics or mutate the report.

Set `MPLBACKEND=Agg` when running headlessly; notebooks can use
`display(figure)`. The function neither selects a backend nor opens a window or
saves a file. Figures are not registered with pyplot; callers own export,
display, and cleanup (release references when finished). Metric-only imports do
not load Matplotlib. No model, dataset, network access, or database is needed.

## Using the Rust core from Python

```python
from huginn_core.tokenizer import pre_tokenize_text, train_bpe

words = pre_tokenize_text("the quick brown fox", normalizer="nfkc", pre_tokenizer="whitespace")
model = train_bpe(words, vocab_size=300)
ids = model.encode(words)
assert model.decode(ids) == "".join(words)
```

## Adding a new Rust module (e.g. `embedding`)

1. `crates/embedding/` — a normal Rust crate; add it to `[workspace.dependencies]` in `Cargo.toml`.
2. `crates/huginn-core/src/embedding.rs` — `#[pyclass]`/`#[pyfunction]` wrappers with a `register(m)` fn; call it from `src/lib.rs`.
3. `crates/huginn-core/python/huginn_core/embedding.py` — re-export from `huginn_core._native`; add stubs to `_native.pyi`.
4. `uv sync --reinstall-package huginn-core`.
