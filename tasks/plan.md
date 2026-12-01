# Plan: Vehicle image orientation classifier

Status: **Tasks 1–6 implemented and verified; stopped for completion review.**
Source of requirements: [SPEC.md](../SPEC.md). Tasks/results: [todo.md](todo.md).
The user approved the Commons-only freeze, training inputs/settings, and checkpoint C
for validation only. Three of four validation learning targets were missed. See the
execution records below in `todo.md`. Final-test use remains unapproved.

## Approach

Six working slices, in order. Each adds a usable CLI path and its tests, rather
than building all models, all storage, then all commands separately.

```text
1 Import local copies
        ↓
2 Prepare candidates + visually label ── checkpoint A: approve review
        ↓
3 Freeze grouped dataset ────────────── checkpoint B: approve training inputs
        ↓
4 Train → save → predict new image ──── checkpoint C: approve run evaluation
        ↓
5 Evaluate validation + guard test use
        ↓
6 Verify/document the complete workflow

Final test: separate explicit approval; not a completion requirement.
```

## Keep it simple

- One `huginn vehicles` command family, thin handlers in `cli.py`, ordinary
  functions under `src/huginn/vehicles/`. No services, plugins, databases,
  experiment framework, generic artifact store, or unrelated refactoring.
- Keep the spec's file layout as a guide, not a requirement to create empty
  layers. Model construction, training, reload, and prediction can initially
  live in one `training.py`; extract only if it actually improves readability.
- Add compatible torchvision and direct Pillow dependencies once, with lockfile
  updates. Check official installed-version documentation when implementing.
  Preserve existing torch version/index choices where possible; do not silently
  upgrade unrelated packages. Verify CPU compatibility, including the existing
  Linux CPU-wheel source configuration.
- Use standard-library file copies, CSV/JSON, SHA-256, UUIDs, staging directories,
  and atomic publication. Follow tariffs' conventions without importing its
  private helpers or imposing its fixed counts/chronological splits.
- Use one shared image decoder/preprocessor for previews, training, and inference:
  EXIF correction, white alpha background, RGB, aspect-preserving 224-square pad,
  fixed normalization. Keep originals and copied image bytes unchanged.
- Preparation operates on a bounded candidate pool (initially 1,200). Exact-byte
  and normalized-pixel hashes identify repeats; a simple documented perceptual
  hash compares normal/mirrored previews and proposes pairs for review. No
  embedding model or full-collection quadratic matching. Residual duplicate
  risk is reported, not hidden.
- Assign reviewed duplicate groups with a seeded greedy stratified split toward
  70/15/15. Save assignments and deviations. Do not build an optimizer to achieve
  exact quotas; fail readiness checks and ask when groups prevent a viable split.
- Start with the exact spec defaults: three classes, ResNet-18 V1 weights,
  five head-only plus five full-network epochs on CPU, validation-loss selection,
  fixed 0.60 decision threshold. No tuning knobs or augmentation pipeline.
- Reuse `visualization.classification.build_classification_report()` and
  `visualization.plotting.plot_confusion_matrix()`. Compute vehicle-specific
  summaries locally; do not redesign the generic report schema. Macro-F1 is the
  mean across the fixed three classes, or null with a warning if undefined.
- Report counts/support and simple Wilson intervals for directional precision
  and unknown recall; disclose correlated groups and agent-label limitations.
  No bootstrap framework or claim of independently audited accuracy.

## Existing evidence and reuse

| Existing code | Reuse or lesson |
|---|---|
| `src/huginn/cli.py` | argparse subcommands, lazy imports, delegated execution |
| `src/huginn/data/truth_social.py` | preserved source bytes + provenance + staged publication |
| `src/huginn/tariffs/dataset.py` | copied guide, editable review CSVs, strict freeze checks |
| `src/huginn/tariffs/training.py` | approval gate, train-only smoke, validation-selected state dict, offline reload |
| `src/huginn/tariffs/evaluation.py` | baseline reports, approval attestations, reservation before test inference |
| `tests/test_tariff_training.py` | tiny fixtures, blocked network, patched pretrained loader |
| `.gitignore` | `/data/` already excluded; no new storage/versioning dependency |

Each new artifact records the spec's lineage/settings/checksums. Mutable review
batches are separate from immutable source/dataset/run/report versions. Test
holdout identity is based on sorted test-image content identities, not labels or
run/dataset IDs, and preserved on derived datasets. The reservation stays in the
canonical local ledger even when evaluating a matching relocated dataset.
This is a local workflow guard, not tamper protection. Do not add automatic
relabeling/retraining/threshold-revision machinery in this first implementation.

## Six deliverables

1. **Import:** independently copy the collection and publish a verified snapshot.
2. **Prepare and label:** produce local contact sheets/review files; assistant
   visually labels about 600 examples, recording authorship and unknown reasons.
3. **Freeze:** publish self-contained reviewed images, immutable labels, grouped
   splits, and inherited holdout identity.
4. **Train and predict:** smoke/full training, saved selected model, offline JSON
   prediction from just the run and a new image.
5. **Evaluate:** validation reports/baselines and a tested final-test approval guard.
6. **Verify and document:** run the complete approved learning workflow, record
   actual outcomes/limitations, and finish regression/package verification.

Detailed acceptance checks and commands are in `todo.md`; no second checklist
is maintained here. Everything runs sequentially; delegation is unnecessary.

## Checkpoints and risks

- **After 2 / A:** review source verification, guide, agent labels, exclusions,
  duplicate decisions, and actual counts. No freeze until the user approves.
- **After 3 / B:** review frozen groups/counts, sample train/validation transforms,
  pinned weight download, and training defaults. No training invocation with an
  approval flag until the actual approval exists.
- **After 4 / C:** review selected run, provenance, history, and reload results.
  No validation evaluation until approved. Training's validation-loss selection
  is part of B's approved training procedure, not a separate C evaluation.
- **After 6:** review measured learning results and whether another iteration is
  useful. Missing quality targets remain visible; do not lower them to finish.
- **Final test:** never included in routine checks. Separate user approval is
  needed; interrupted reservations remain reserved for investigation.

Main risks: few real unknowns, noisy agent labels, duplicates across split
boundaries, and catalog-only generalization. Present counts/examples early and
pause if the target dataset cannot be assembled honestly. No synthetic unknowns
or external downloads to fill gaps. Approximately 1 GiB plus working/artifact
space is needed; check free space before import. Local ignored versions are not
backups. Do not rename/unmount the user's external source to test isolation;
prove isolation with fixtures and by blocking access to it in later stages.

## Verification policy

Write focused failing checks before implementing each behavior, then run the
slice through its CLI. Use generated tiny images/models and block network in
automated tests; real data work is an explicit local experiment, not a fixture.
Preserve the spec's validation, path, input-size, checksum, publication, and
non-overwrite guarantees throughout—not as a final hardening task.

After each code slice: focused pytest, full regression pytest, Ruff lint/format,
and `uv build` (including the packaged labeling guide once added). Update command
documentation as each path becomes usable; the last task consolidates the guide
and records results, not all earlier testing. Approval flags attest real user
approval; they do not create it. No commits, uploads, or final-test run are implied
by approval of this plan.
