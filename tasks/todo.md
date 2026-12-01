# Todos: Vehicle image orientation classifier

Status: **Tasks 1–6 implemented and verified; A, B and validation-only C approved.**
Stopped for completion review. The selected CPU run, validation results and target
misses are recorded below. Final-test use is not approved. Do not stage or commit.
Requirements: [SPEC.md](../SPEC.md). Design/order: [plan.md](plan.md).

Six tasks only. Check off a task after its acceptance criteria and verification
pass; do not confuse implementation completion with user checkpoint approval.
Commands below use `$SNAPSHOT`, `$BATCH`, `$DATASET`, and `$RUN` set to the exact
artifact directories printed by earlier commands. Record those paths and results
here during execution. All real artifacts stay under ignored `data/vehicles/`.

**After each code task:** run its focused tests, `uv run pytest`,
`uv run ruff check .`, `uv run ruff format --check .`, and `uv build`.
Tests use temporary images and patched/tiny models, never the real collection or
network. User-facing CLI help/docstrings must match the implemented slice.

## 1. [x] Import an independent, versioned local image snapshot

**Description:** Add `huginn vehicles import`, from command to verified artifact.
Declare/lock compatible torchvision and Pillow dependencies once at the start.

**Acceptance**
- [x] Independently copy all regular files with relative paths and SHA-256/size
  inventory, provenance, and atomic non-overwriting publication; leave originals
  untouched, including malformed images. Check available disk space first.
- [x] Reject overlapping trees, symlinks/special files, unsafe paths, and detected
  source changes; failed imports do not publish a complete snapshot. Automated
  tests cover failure cleanup, changed bytes, independent copies, and repeat runs.
- [x] Run the real import once after implementation approval, verify local hashes
  and original source hashes, and record snapshot path/count/bytes. Do not rename
  or modify the external collection as part of isolation testing.

**Verify:** `uv run pytest tests/test_vehicle_source.py`; then:

```sh
uv run huginn vehicles import \
  --source /Users/felix.langbein/rewrite/ac-assets/public/vehicles
```

**Execution record (task 1)**
- Snapshot: `data/vehicles/sources/20261126T123116.177255Z-0925dd45e3b0418b80b33efab9fbae1b/`.
- Imported and independently reverified **25,107 files / 963,847,571 bytes**.
  Every original and copied file matches inventory size/SHA-256; copied files
  have independent filesystem identities. Original collection was not renamed
  or modified; no image decoder was used.
- Inventory SHA-256: `378d0ba8bb8a36ac6fd60b222fa175bc78064d77149304dc83f4bd95b899ec03`.
- Manifest records revision `5abfba9705dfd94fd32dabf943913c02db6fc4b4`, dirty working
  tree, original source path, UTC creation time, counts, and verification method.
- Added torchvision 0.29.2 (Linux CPU 0.29.2+cpu) and direct Pillow 13 dependency;
  existing torch 2.15.0 and all other locked package versions remain unchanged.
  Verified installed torchvision import and its torch compatibility requirement.
- Focused tests: **21 passed**. Full suite: **314 passed**, six existing sklearn
  single-label warnings. Ruff lint/format, `uv build`, CLI help, and diff whitespace
  checks passed. Artifacts remain Git-ignored; no commits made.
- Five-axis review completed: no remaining critical/important findings. Scan errors
  fail closed rather than silently omitting unreadable subtrees; covered by a test.
  Atomic non-overwriting publication uses macOS/Linux native rename flags; macOS
  runtime verified here, Linux CPU dependency resolution verified but Linux runtime
  not exercised. Source must stay quiescent; not an adversarial point-in-time
  filesystem snapshot or a power-loss-safe backup.

**Depends on:** task 1 implementation authorization (received in this request).
**Files:** `src/huginn/vehicles/source.py`, `src/huginn/cli.py`,
`tests/test_vehicle_source.py`, `pyproject.toml`, `uv.lock`, plus the empty
`src/huginn/vehicles/__init__.py` package marker.
**Scope:** Medium; five substantive files and the package marker.

## 2. [x] Prepare a bounded review batch and visually label it

**Description:** Add `vehicles prepare` and use it to assemble the first honest
agent-labeled batch from the project-local snapshot.

**Acceptance**
- [x] Produce deterministic candidates, review CSVs, copied guide, provenance,
  exclusions, and ID-linked contact sheets using the shared safe image decoder.
  Cover EXIF, transparency, aspect-preserving padding, size limits, and corrupt/
  multiframe exclusions; never write processed pixels back into preserved images.
- [x] Detect byte/pixel duplicates and suggest perceptual/mirrored pairs within
  the bounded pool for visual review; record groups/decisions. Tests cover stable
  ordering/IDs, image errors, duplicate suggestions, and source isolation.
- [x] Visually inspect and label about 600 examples, targeting 200/class, with
  agent identity/time, review status, and unknown reasons. Resolve duplicate
  decisions and present representative labels/counts/exclusions for review.
  If insufficient, prepare a larger batch and carry over only hash-matching
  reviewed rows; do not add an automatic annotation or batch-merging framework.

**Verify:** `uv run pytest tests/test_vehicle_dataset.py`; then:

```sh
uv run huginn vehicles prepare "$SNAPSHOT" --candidate-count 1200 --seed 42
```

Manually inspect generated sheets/CSV associations and record the actual class
counts. Unreviewed is not unknown. Scarce classes require discussion, not invented labels.

**Depends on:** 1.
**Files:** `src/huginn/vehicles/dataset.py`, `src/huginn/vehicles/images.py`,
`src/huginn/vehicles/labeling-guide.md`, `src/huginn/cli.py`,
`tests/test_vehicle_dataset.py`.
**Scope:** Medium, five files; annotation is bounded local data work.

**Execution record (task 2, partial — not ready to freeze)**
- Batch: `data/vehicles/labeling/20261126T144526.535404Z-12df5d62ed184181b6b141421c63d836/`.
  Seed 42, 1,200 attempted, **1,196 eligible / 4 technical exclusions**;
  30 ID-linked contact sheets and 901 duplicate suggestions. Snapshot-local inputs
  only; reverified all 25,107 snapshot files / 963,847,571 bytes after preparation.
- Visually inspected sheets 001–015 and manually transcribed **600 labels**:
  **264 left / 332 right / 4 unknown**. The four unknowns (ranks 195, 262, 374,
  375) are no-vehicle placeholders, not independent ambiguous-view examples.
  Remaining 596 rows are blank/unreviewed, never classified as unknown.
- Agent model/session and UTC annotation time are recorded per row. Manual
  transcription is retained in `visual-decisions.txt`; `review-summary.json`
  records counts/blockers. Representative inspected labels: rank 1 right,
  rank 6 left, rank 28 right (rear three-quarter truck), rank 195 unknown.
- Confirmed **143 byte/pixel-equal pairs** among inspected images and propagated
  their groups; **758 suggestions remain pending**. No heuristic auto-labeler or
  automatic pair approval was introduced. Groups are provisional, not freeze-ready.
- **Blocked for discussion:** unknown class is far below 50 examples and consists
  of repeats of a placeholder. Do not invent labels, freeze, or train. Further
  class enrichment and visual duplicate review remain required. Selection currently
  balances folders/extensions, retains all decodable dimensions within the bounded
  pool, but does not explicitly stratify dimensions across the full snapshot.
- RED: focused suite initially failed because dataset/images modules did not exist.
  GREEN: **8 focused / 322 full tests passed** (six existing sklearn warnings).
  Ruff lint/format, `uv build`, CLI help, wheel guide inclusion, and diff whitespace
  checks passed. Tests include external-source unavailability, tampering, unsafe
  paths, EXIF/transparency/padding, size/bomb/multiframe/corruption rejection,
  deterministic selection, duplicate suggestions, bounded counts and failure cleanup.
- Five-axis review: no critical findings or remaining implementation defects found.
  **Important — this section / task 2 acceptance:** scarce unknowns and unresolved
  duplicate decisions prevent completion/checkpoint A; resume reviewed selection
  and pair adjudication before freezing. **Important — SPEC.md §3.2 / dataset.py
  `_candidate_order`:** explicit dimension-stratified selection remains a spec gap;
  add it or obtain an approved scope amendment before claiming task 2 complete.
  Readability/architecture follow thin CLI + local functions; security rejects
  unsafe paths/checksum mismatches without touching preserved bytes; performance
  bounds decoding and quadratic matching to at most 5,000 attempted files.
  No new dependencies; no freezing/training/final-test use; no commits made.

**Execution record (task 2 follow-up — dimension-stratified selection)**
- Implemented the remaining sampling-code gap from SPEC.md §3.2: preparation now
  surveys verified snapshot bytes for stored header width/height, then uses seeded
  folder/extension/exact-dimension round robin. Header failures stay in a separate
  stratum, not silently dropped. Candidate JSON records dimensions and the manifest
  records selection v2 and survey size. Existing batches/labels are unchanged.
- Header inspection does not fully decode the collection; pixel decoding and pair
  matching remain bounded to the requested candidate pool. The survey adds a full
  snapshot read/hash pass (linear in snapshot bytes), with at most 50 MiB + 1 byte
  retained per file. Selected bytes are independently reverified before decoding.
- RED: new integration test failed on missing dimension metadata. GREEN: 12 focused
  tests and **326 full tests passed** (six existing sklearn warnings); Ruff lint,
  format, `uv build`, CLI help and diff whitespace checks passed. Four new tests
  cover dimension coverage, seeds/order independence, malformed-header retention,
  bounded full decoding and tampering outside the selected pool.
- Five-axis review of this follow-up: no critical or important implementation
  findings. Correctness is fixture-tested; readability/architecture retain local
  helpers and thin CLI; security retains path/type/hash checks; performance adds
  one linear survey, not full-collection pixel decoding or quadratic matching.
- The earlier dimension-selection finding is resolved for newly prepared batches;
  the existing v1 batch has not been regenerated. No real data/labels were changed,
  no checkpoint approved, and no freeze/training/test evaluation or commits made.
  **Task 2 remains open:** discuss scarce unknown examples and complete visual
  duplicate adjudication before checkpoint A. Do not mark the whole task complete.

**Execution record (task 2 follow-up — larger pool and visual review)**
- User authorized a larger local batch and continued duplicate review, not
  checkpoint A. Prepared `data/vehicles/labeling/20261126T151055.181587Z-5f7d803e138a4c818ce9390f29833d2b/`
  with v2 dimension-stratified selection, seed 42: **2,400 attempted / 2,399
  eligible / 1 technical exclusion / 3,141 duplicate suggestions**.
- Carried **228** reviewed labels only for matching ID/path/byte hash/pixel hash,
  preserving original agent identity/time. Inspected full-size sheets 001–006,
  manually transcribed ranks 1–240, and screened remaining ranks on smaller
  search sheets. Screening is triage, not completed annotation. Enlarged three
  possible unknowns individually: rank 293 is a placeholder (`no_vehicle`),
  rank 1063 is a genuine head-on vehicle (`front_rear`), rank 1120 points right.
- New CSV: **447 reviewed — 192 left / 253 right / 2 unknown; 1,952 unreviewed**.
  No additional obvious unknowns found at search-sheet resolution; subtle cases
  may have been missed. Manual decisions and provenance live in the batch's
  `visual-decisions.txt`, `carryover.json`, and `followup-provenance.json`.
- Visually inspected 120 pending old-batch duplicate pairs: **30 same-group /
  87 different / 3 uncertain left pending**. Original batch now has **641 pending**
  suggestions (down from 758); its 600 label values are unchanged. Preserved
  pre-follow-up CSV/summary backups. Propagated confirmed groups transitively;
  transferred 32 resolved pairs to the new batch only for matching identities.
  New batch has **3,109 pending** suggestions. No heuristic auto-approval.
- Verification: **12 focused / 326 full tests passed**, six existing sklearn
  warnings; Ruff lint/format, `uv build`, and diff whitespace checks passed.
  Assertion-based artifact audit verified annotation/group/count consistency and
  all **25,107 files / 963,847,571 bytes in each snapshot and original tree**.
  Audit caught overwritten author/time on one re-reviewed carried placeholder;
  restored original provenance and reran successfully for all 228 carried labels.
  No production behavior changed; this was data work, not a new code slice.
- Five-axis review recorded in the new batch's `README-review.md`:
  **Important — this record / task 2 acceptance:** unknown scarcity and pending
  duplicate/label review still block checkpoint A and freeze. Only one genuine
  head-on unknown was identified; repeated placeholders do not establish class
  diversity. Additional independent unknown images require a source-expansion
  decision, not invented labels or relaxed thresholds. No critical findings;
  readability/architecture retain explicit one-off records without a framework;
  security checks preserve source bytes/provenance; performance stays pool-bounded.
- **Task 2 remains incomplete.** No checkpoint approval, freeze, training,
  final-test use, production code changes, staging, or commits in this follow-up.

**Execution record (task 2 follow-up — approved external enrichment, partial)**
- User approved expanding the source collection, with new files kept locally
  under `data/`. Acquisition/provenance/scripts:
  `data/vehicles/expansion-20261126T153841Z/`. Downloaded **18 real Commons
  images**, retaining page/author/license metadata, retrieval URLs/times and
  SHA-256: two original files and sixteen Commons thumbnails (requested 960px).
  No synthetic examples, uploads, or dependencies were added.
- Original-file downloads were rate-limited; switched to provider-recommended
  standard thumbnails, then stopped when those also returned HTTP 429. The
  intended 80-image acquisition is **not complete**; no automatic retry follows.
- Imported an independent snapshot:
  `data/vehicles/sources/20261126T154135.213896Z-aada939ea808476d99a881f05826724d/`.
  Prepared a separate batch:
  `data/vehicles/labeling/20261126T154135.646275Z-99bcc6e998cc4c0b8576c309c4e24612/`.
  Visually inspected all 18 candidates and enlarged five directional views:
  **12 unknown / 3 left / 3 right**, all agent-authored with time/model provenance
  (session identifier unavailable). No technical exclusions or heuristic pairs.
  Manually grouped ranks 2/11 as the same display vehicle: **17 provisional groups**.
  Categories selected candidates; they did not supply labels.
- No earlier snapshots/batches/labels were edited or merged. The new batch's
  `review-summary.json` and `README-review.md` record limitations. In particular,
  cross-source duplicate review and source/background confounding remain open.
- Verification: **33 focused / 326 full tests passed**, six existing sklearn
  warnings; Ruff lint/format, `uv build`, and diff whitespace checks passed.
  Offline runnable `annotate-and-audit.py --audit-only` verifies all 18 original/
  snapshot byte and preview hashes, independent copies, metadata, labels and groups.
- Five-axis review: no critical findings. **Important:** this partial enrichment
  still does not satisfy class readiness or earlier pending duplicate decisions;
  no checkpoint A/freeze until those are resolved. **Important:** source-domain
  confounding needs explicit review before combining catalog and Commons data.
  Readability/architecture retain separate explicit artifacts, security checks
  preserve bytes and local-only retention, and processing remains bounded.
  No production-code changes, staging, commits, freezing, training, or test use.

**Execution record (task 2 follow-up — resumed enrichment and duplicate review)**
- User explicitly authorized resuming external enrichment and visual duplicate
  review, without committing or approving checkpoint A. New local packet:
  `data/vehicles/expansion-20261127T100824Z/`; includes acquisition/API provenance,
  readable attribution, manual decisions, evidence sheets, backups and audits.
- Downloaded **74 additional real Commons images / 15,165,055 bytes**: 34 from
  front-view and 40 from rear-view categories, which selected candidates but did
  not supply labels. Retained author/license/page/rendition URLs, times and hashes.
  Bounded sequential acquisition finished without rate limiting; no retry or
  further acquisition is scheduled. Earlier acquisition artifacts are unchanged.
- Imported independent snapshot:
  `data/vehicles/sources/20261127T101259.472709Z-176664db90814bf793fad4ecc4f3ae05/`.
  Prepared separate batch:
  `data/vehicles/labeling/20261127T101305.902716Z-92da1256843e4a838af615bfe6f73e33/`.
  All 74 eligible, zero technical exclusions. Inspected both full sheets and 12
  enlarged details; manually labeled **48 unknown / 17 left / 9 right**, recording
  model/session/time and unknown reasons (37 front/rear, 6 crop, 3 multiple-vehicle,
  2 insufficient-evidence). No category-based labels or synthetic examples.
- Visually recorded **11 manual same-group links / 63 provisional groups** despite
  zero dHash suggestions. Four explicit cross-batch links inherit earlier external
  group IDs for gold-sedan/silver-concept views; earlier labels/groups are unchanged.
  One black-Studebaker identity pair remains pending, not guessed different.
- Larger catalog batch: visually inspected **96 pairs — 19 same-group / 75 different /
  2 uncertain**. Confirmed groups propagated transitively; **3,015 pending** remain
  (down from 3,109). Catalog class labels, authors and annotation times are unchanged;
  pre-edit CSV bytes are backed up. First catalog/earlier external batches unchanged.
- Selected larger-catalog plus two external batches contain **539 reviewed rows:
  212 left / 265 right / 62 unknown**, not a merged dataset or independent-example
  count. Distinct byte hashes: 202/253/62; provisional supporting group IDs:
  200/253/54. Older overlapping catalog batches are excluded from these totals.
  The larger pool still has 1,952 unreviewed rows, never treated as unknown.
- Verification: **33 focused / 326 full tests passed**, six existing sklearn
  warnings; Ruff lint/format, `uv build`, exact packaged-guide and whitespace checks
  passed. Audits reject initially unreviewed data and pass after transcription.
  Rechecked all source/copy hashes and complete inventories: catalog 25,107 files /
  963,847,571 bytes; earlier external 18 / 9,118,457 bytes; new 74 / 15,165,055 bytes.
  Offline audits run with network blocked leave evidence/CSV bytes unchanged.
  Original source bytes, Git HEAD and staged index match pre-follow-up state.
- Five-axis self-review: `data/vehicles/expansion-20261127T100824Z/README-review.md`.
  No critical findings. **Important:** 60 of 62 unknown rows are Commons photos,
  while 445 of 477 directional rows are catalog images: source/background can
  predict class. Agree on a defensible source-balanced selection/enrichment and
  evaluation strategy before combining/freezing. **Important:** 3,015 catalog
  pairs plus one new pair remain pending; selection/labels are incomplete and
  the approximate 600 target is not yet met. **Important:** manual review found
  variants missed entirely by dHash; residual identity leakage still needs review.
  Readability/architecture retain explicit local artifacts and existing CLI/decoder;
  security retains bounded allowlisted reads and provenance; performance remains
  candidate/request-bounded. No new production code or dependencies.
- **Task 2 remains incomplete; checkpoint A is not approved.** All real artifacts
  remain ignored/local. No automatic merging, staging, commits, freezing, training,
  final-test reservation or evaluation occurred.

**Execution record (task 2 follow-up — approved source-balancing enrichment)**
- User explicitly approved continuing source-balanced enrichment and duplicate
  review, followed by five-axis review, without staging, committing or checkpoint A.
  New local packet: `data/vehicles/balance-20261127T104603Z/` (scripts, provenance,
  attribution, manual decisions, backups, enlarged evidence, audits and review).
- Acquired **120 new Commons images / 20,945,266 bytes**, using six fixed side-view
  categories, seeded round robin and exclusion of previously acquired page IDs.
  120 sequential image-download attempts, bounded to 130, with two-second spacing;
  no retry/rate-limit bypass. Categories selected candidates, never supplied labels.
  Retained page/author/license/rendition URLs, retrieval times and SHA-256.
- Independent snapshot:
  `data/vehicles/sources/20261127T105247.207865Z-0c90842951794df78ace8a7a36a93664/`.
  Separate batch:
  `data/vehicles/labeling/20261127T105256.985016Z-62ea758d3bb249c29a8220f3cf4c74b2/`.
  All 120 decoded, zero technical exclusions. Inspected all three sheets, six
  enlarged detail sheets and cross-batch identity evidence. **116 manually labeled:
  73 left / 38 right / 5 unknown** (multiple-vehicle ambiguity), with agent/time/ID
  provenance. Montage rank 8, diagrams 16/46 and miniature model 25 remain blank
  and unreviewed pending selection policy, not fabricated unknown examples.
- Visually resolved both new dHash suggestions, added six other same-group links
  and one different pair; **two identity pairs remain pending**. New batch has 112
  provisional groups (including four unlabeled candidates). One cross-batch link
  inherits the prior blue-Amphicar group without changing earlier labels/groups.
  A bounded cross-batch screen of 212 Commons candidates / 12,372 comparisons
  found no dHash/byte/pixel suggestions; it missed the visually identified link,
  so it is explicitly not identity clearance or evidence of zero leakage.
- Larger catalog batch: inspected **96 more pairs — 20 same / 75 different /
  1 uncertain**. Propagated groups transitively; **2,920 pending** remain, down
  from 3,015. All class labels/authorship/times unchanged. Refreshed its previously
  stale duplicate-count summary; old CSV/summary bytes are retained in this packet.
- Four distinct batches now contain **655 reviewed rows: 285 left / 303 right /
  67 unknown**. Commons alone: **93 left / 50 right / 65 unknown**; catalog:
  **192 / 253 / 2**. These are not independent-example counts or a merged dataset.
  `balance-summary.json` reports byte/group support and **2,923 total pending
  pairs**. Pooled source/class confounding remains; propose discussing a balanced
  Commons cohort while keeping catalog separate, not silently changing the
  approximately-600/200-per-class target or approving a reduced cohort.
- Verification: label/pair audits failed on untranscribed decisions before
  transcription and passed afterwards; acquisition/hash/group audits also passed.
  **33 focused / 326 full
  tests passed**, six existing sklearn warnings; Ruff lint/format, offline build,
  packaged-guide and diff checks passed. Network-blocked audits reverified every
  source/copy inventory and byte hash across all four snapshots, including the
  original 25,107-file catalog. Git HEAD/index and production code are unchanged.
- Five-axis self-review: `data/vehicles/balance-20261127T104603Z/README-review.md`.
  No critical findings. **Important:** pooled source confounding, incomplete
  duplicate/selection review, and unproven grouped-split viability still block A.
  Commons has exactly 50 right rows, not 50 independently verified groups. Readability and
  architecture retain explicit one-off local artifacts, security retains bounded
  allowlisted reads/attribution/backups, and processing remains request/pool-bounded.
- **Task 2 remains incomplete.** No batch merging, new production behavior or
  dependencies, checkpoint approval, staging, commits, freeze, training, evaluation
  or final-test use. Original files remain unchanged; all new images stay ignored.

**Execution record (task 2 complete — Commons-only 600-image review cohort)**
- User authorized continuing Commons-only enrichment and duplicate review until
  the next task is unblocked. Kept the catalog separate, without changing the
  600 / approximately-200-per-class target, class semantics or readiness limits.
  Review packet: `data/vehicles/cohort-20261127T122020Z/CHECKPOINT-A.md`;
  representative selected images: `representatives.jpg` alongside that document.
- Acquired **520 additional real Commons images / 99,952,221 bytes**, retaining
  author/license/page/rendition metadata and hashes. Metadata collection stopped
  on HTTP 429; successful responses were cached without retrying the failed API
  request. Image collection stopped at 307 when an unscaled original was limited;
  respected `Retry-After: 600`, never retried that image, and acquired 213 more
  using cached standard 960px thumbnail URLs only, sequentially three seconds apart.
  Acquisition is finished; no background retry or further download is scheduled.
- Visually inspected all 520 new candidates plus enlarged details; manually
  labeled **514**, leaving six nonstandard candidates explicitly excluded, not
  invented unknowns. Combined Commons pool: **732 candidates / 722 reviewed**;
  ten unlabelled nonstandard rows and nine additional unresolved-identity rows
  are excluded from selection. Eligible reviewed pool: **313 left / 202 right /
  198 unknown**. All earlier batches and original label provenance are unchanged.
- Reinspected earlier Commons sheets, 13 pooled sorted identity sheets, six
  continuation identity sheets and seven pooled byte/pixel/dHash proposals.
  Recorded **41 manual identity sets** plus inherited groups, including variants
  missed by dHash. Uncertain identities are excluded rather than guessed different.
  The catalog's **2,920 pending pairs remain outside the selected cohort**; they
  are neither cleared nor a dependency of this Commons-only freeze.
- Seed-47 one-off reviewed selection prioritizes distinct groups within class,
  retaining **600 images: 201 left / 201 right / 198 unknown**. This meets the
  unchanged approximate class target without fabricating two unknowns. Imported
  independent selected snapshot:
  `data/vehicles/sources/20261127T131715.430572Z-3833ff8e08bf4a448ac85df0dbafdff1/`
  (**120,162,341 bytes**), then prepared selected review batch:
  `data/vehicles/labeling/20261127T131720.844909Z-066c865915704c519bebfe58d34541de/`.
  Neither artifact is a frozen dataset; no split has been assigned.
- Final batch: **545 groups**, class-supporting groups **201 left / 188 right /
  171 unknown**, largest group nine images. **58 resolved pair rows / zero pending
  pairs / zero unreviewed labels**. Single-image groups per class: **191 / 173 /
  154**, ample count-only evidence for the later 10/class validation/test minima;
  task 3 must still validate its actual grouped 70/15/15 assignments.
- Unknown reasons: **150 front/rear / 26 multiple vehicles / 13 ambiguous crops /
  nine insufficient-evidence**. Preserved all selected annotator IDs/times/class/
  reason/notes exactly; only new transitive group IDs can differ. 175 annotations
  come from earlier Commons batches and 425 from this session's new batches.
  Batch includes copied selection/identity decisions, lineage, readable attribution,
  guide, reviewed CSVs and 15 ID-linked full contact sheets. Agent labels are not
  independent human ground truth; no category-based labeler or merge framework.
- Verification: annotation audits rejected untranscribed rows before application
  and passed afterwards. Independent network-blocked `audit-cohort.py` verifies all
  selected byte/preview hashes, independent copies, carried annotation fields,
  group/pair consistency and connectivity, parent inventories and original catalog
  **25,107 files / 963,847,571 bytes**. Earlier batches, production files, Git HEAD
  and staged index match the recorded baseline. **326 tests passed** (six existing
  sklearn warnings); Ruff lint/format, offline build, packaged-guide equality and
  diff whitespace checks passed. No new production code/dependencies or code review.
- Residual limitations remain explicit in the review packet: photographer/event/
  background correlation within Commons, fallible manual same-vehicle recognition,
  class/view-enriched prevalence and agent annotation. The cohort removes pooled
  catalog-versus-Commons confounding, not every possible shortcut or leakage risk;
  within-Commons results will not prove catalog/arbitrary-phone-photo performance.
- **Task 2 is complete; checkpoint A is not approved.** Task 3 is ready for that
  user decision. No actual split, freeze, training, evaluation/final-test use,
  staging or commits. All acquisition/selection scripts and real artifacts stay
  ignored/local under `data/`; only this task record changes outside ignored data.

### Checkpoint A — after tasks 1–2

- [x] Tests/build pass; local snapshot is verified; guide, labels, exclusions,
  duplicate decisions, authorship, and actual class counts are presented.
- [x] **User approves the reviewed batch before freezing.** Explicit "yes" in
  this conversation to freezing 600 Commons images (201 left / 201 right /
  198 unknown), 545 groups, with agent-label and residual identity-leakage
  limitations. Approval applies to batch
  `20261127T131720.844909Z-066c865915704c519bebfe58d34541de` and the guide,
  selection/exclusions and duplicate decisions in its checkpoint-A packet.
  Recorded 2026-11-27 UTC; no training/evaluation/final-test approval.

## 3. [x] Freeze a self-contained, leakage-resistant dataset

**Description:** Add `vehicles freeze`, publishing reviewed image copies and
immutable group-separated train/validation/test assignments.

**Acceptance**
- [x] Require checkpoint A; reject altered source context, missing/unreviewed
  labels, unresolved duplicate decisions, and mismatched hashes. Preserve reviewed
  CSVs/guide and selected image bytes in a uniquely versioned dataset.
- [x] Deterministically assign whole duplicate groups toward 70/15/15, record
  deviations, and enforce >=50 examples/class overall and >=10/class in validation
  and test. Preserve a stable holdout identity across label-only/derived revisions;
  never split a group or change thresholds just to meet counts.
- [x] Tests prove self-containment, reproducible assignments, zero group overlap,
  readiness failures, holdout inheritance, safe paths/checksums, atomic failure,
  and no overwrite. Freeze the actual approved batch and print counts/lineage.

**Verify:** `uv run pytest tests/test_vehicle_dataset.py`; then, only after A:

```sh
uv run huginn vehicles freeze "$BATCH" --approve-review
```

**Depends on:** 2 and checkpoint A.
**Files:** `src/huginn/vehicles/dataset.py`, `src/huginn/cli.py`,
`tests/test_vehicle_dataset.py`.
**Scope:** Medium, three files.

**Execution record (task 3 implementation; actual freeze awaits checkpoint A)**
- Added `vehicles freeze --approve-review`, requiring an actual checkpoint-A
  attestation before reading inputs. The current request authorizes code changes,
  not approval of the real reviewed cohort. **Checkpoint A remains unapproved;
  task 3 stays incomplete until its actual approved freeze runs.**
- Validates source/batch/guide/image identities, all labels and provenance,
  technical exclusions, reconstructed duplicate suggestions and connected reviewed
  groups. Preserves reviewed bytes and additional lineage/license files; stages
  independent image copies and atomically publishes a unique, checksummed dataset.
- Seed-42 largest-group-first greedy class/size stratification targets 70/15/15;
  stores actual counts, settings and deviations, and fails unchanged readiness
  limits rather than splitting groups or repairing quotas silently.
- Canonical local `.holdouts/` pins prevent same-content relabel/refreeze resets,
  including alternate output roots. Overlapping changed cohorts require
  `--parent-dataset` and retain exact held-out content and the original ledger
  location. An interrupted freeze can leave a conservative split pin, never a
  test-use reservation; keep the index/ledger with local backups.
- Added self-contained integrity loading and CLI/count/lineage documentation in
  `README.md`. No training/prediction/evaluation implementation or real split,
  freeze, checkpoint approval, test-use reservation, staging, or commit.
- Verification: **365 full tests passed** (including 51 vehicle dataset tests;
  39 new checks), with the six existing sklearn warnings. Network is blocked in
  the vehicle dataset tests. Ruff lint/format, offline `uv build`, packaged-guide
  equality, freeze CLI help, and diff whitespace checks passed. The original
  staged index and Git HEAD are unchanged. No real dataset/holdout index exists.
- `/skill:review` five-axis self-review:
  - **Correctness:** fixed repeated derived-cohort lookup and canonical-ledger
    inheritance after relocation, with failing-then-passing regression checks.
    Schema failures, source context, grouped readiness, deterministic ordering,
    exact/pixel/mirrored review, interrupted publication and non-overwrite are covered.
  - **Readability:** explicit validation/splitting/lineage/publication helpers;
    documented split objective, conservative split pins and approval boundaries.
  - **Architecture:** ordinary functions, thin CLI, shared source/decoder helpers;
    no new dependencies or changes to tariffs, Rust, CI or database behavior.
  - **Security:** fixed nested-output mutation of a frozen parent and rejected
    holdout-index overlap with review/source inputs. Regression checks cover safe
    paths, links, bounded metadata, checksums and self-contained read-only loading.
  - **Performance:** one image at a time for validation/copy/loading; perceptual
    comparison remains bounded to <=5,000 candidates, not the whole collection.
    The small lineage index scans local prior cohort metadata, not prior pixels.
  - **Critical:** no outstanding findings. **Important:** actual checkpoint A and
    the real freeze remain outstanding (see the unchecked approval above).
    No additional suggestions are required before that user decision.

**Execution record (task 3 complete — checkpoint-A-approved real freeze)**
- Explicit user "yes" approved the cohort described at checkpoint A, including
  600 images / 545 groups and the disclosed annotation/identity limitations.
  Ran `UV_OFFLINE=1 uv run huginn vehicles freeze` on the exact approved batch
  with `--approve-review`. No production-code changes or new tests were needed
  in this follow-up; the existing task-3 implementation passed its real-data run.
- Frozen dataset:
  `data/vehicles/datasets/20261127T140956.939262Z-0f34bdfef7a248bd9b0f5bc575502253/`.
  Preserved **600 independent image copies / 120,162,341 bytes**, exact reviewed
  CSVs/guide, source/batch hashes and attribution/selection/identity lineage.
  **613 payload files** are covered by the manifest's checksum inventory.
- Actual grouped assignment (left / right / unknown):

  | Split | Images | Groups | Class counts |
  |---|---:|---:|---|
  | train | 421 | 382 | 141 / 141 / 139 |
  | validation | 90 | 82 | 30 / 30 / 30 |
  | test | 89 | 81 | 30 / 30 / 29 |

  Zero group, exact-byte or normalized-pixel overlap. Assignment is reproducible
  under seed 42; 70/15/15 deviations and all unchanged readiness checks pass.
- Dataset manifest SHA-256:
  `19d075d3f1dac53e96578f3a18a6d1cf0e9e40d1c6b6e1ffb48e2eae0bad8eee`.
  Cohort content identity:
  `ce821d2bb34e4212ea3ee2b8c4621db44202467b85d6bb91a1ab60da28b92a78`.
  Pinned holdout identity:
  `417c97a3cf349d43fd6838e7d41fd1d9024ea1ae8ab9f9e29de1c68e9d208baf`.
  Keep the `.holdouts/` pin with backups; it is not a final-test-use reservation.
- Local evidence: `data/vehicles/freeze-LIbZL4RM/` contains approval/baseline,
  `freeze.log`, runnable read-only `audit-freeze.py`, `audit.json` and the review.
  The audit verifies all payload hashes, independent copies, unchanged source and
  review bytes, deterministic/grouped assignments, pin identity, exact reviewed
  provenance, and wheel guide equality. Loading succeeds with non-dataset reads,
  network and image decoding blocked. An initial audit guard falsely treated
  descriptor-relative opens as cwd-relative; corrected descriptor tracking and
  reran successfully without changing production code or frozen artifacts.
- Verification: **51 focused / 365 full tests passed**, six existing sklearn
  single-label warnings; Ruff lint/format, offline `uv build`, freeze CLI help,
  packaged guide equality and diff whitespace checks passed. Git HEAD, staged
  index and production files are unchanged from the pre-freeze baseline.
- `/skill:review`: correctness, readability, architecture, security and performance
  reviewed; **no Critical or Important findings**. One non-blocking Suggestion:
  annotate the public split/freeze/load function boundaries (`dataset.py:531`,
  `:656`, `:798`) to match SPEC.md §9. Detailed evidence/recommendation is in
  `data/vehicles/freeze-LIbZL4RM/README-review.md`.
- **Task 3 complete; stop at checkpoint B.** No training, evaluation, final-test
  inference/reservation, new downloads, source edits, staging or commits. Test
  pixels were not decoded after assignment; audits use only bytes and metadata.
  Existing review summaries remain unchanged historical pre-freeze evidence.

### Checkpoint B — before training

- [x] Reviewed 613 frozen payload hashes, group/class counts, train/validation
  transforms (`data/vehicles/checkpoint-b-c5l5d4yz/previews.png`), pinned download and CPU defaults.
- [x] **User approved B** ("yes approve") for Task 4, including the two-step
  smoke and one full CPU run. No test previews or evaluation approval.

## 4. [x] Train, save, and predict from one local run

**Description:** Deliver the full learning path: `vehicles train` and `vehicles
predict`, sharing the saved preprocessing and decision contract.

**Acceptance**
- [x] Implement pinned ResNet-18 initialization with full weight hash, three-class
  head, train-only smoke, five head-only epochs with frozen backbone/BatchNorm,
  then five full-network epochs with optimizer reset. Select minimum mean
  validation loss with earliest ties; never decode/feed test images for training.
- [x] Save/reload a uniquely published, checksummed selected run with history,
  settings, provenance/environment, and safe state dicts. Prediction loads only
  run + new image, returns strict JSON, and handles learned unknown, <0.60 scores,
  and ties; invalid images fail rather than become unknown. No network or writes
  during prediction, no automatic model download during reload.
- [x] Tests cover gradients/stages/BatchNorm, checkpoint choice, nonfinite errors,
  smoke restrictions, tampered artifacts, unknown/threshold/tie branches, isolated
  offline prediction, and score round-trip (`atol=1e-6`, `rtol=0`). Run approved
  real smoke/full training and demonstrate prediction on a non-test local image.

**Verify:** `uv run pytest tests/test_vehicle_training.py`; then, only after B:

```sh
uv run huginn vehicles train "$DATASET" --approve-checkpoint-b --smoke-steps 2
uv run huginn vehicles train "$DATASET" --approve-checkpoint-b
UV_OFFLINE=1 uv run huginn vehicles predict "$RUN" --image /path/to/new-car.jpg
```

Use a new user-supplied image if available; otherwise explicitly identify a
source image outside the frozen dataset as a within-domain demonstration, not
proof of generalization to arbitrary photos. Record run IDs and selected epoch.

**Depends on:** 3 and checkpoint B.
**Files:** `src/huginn/vehicles/training.py` (model/loop/reload/predict functions),
`src/huginn/vehicles/images.py`, `src/huginn/cli.py`,
`tests/test_vehicle_training.py`.
**Scope:** Medium, four files; one cohesive train-to-prediction path.

**Execution and review (Task 4)**
- Smoke `data/vehicles/runs/20261130T105739.205657Z-9a4e5617ea104721b9769e3fcb06dfc5/`:
  two train-only updates, mean train loss 1.05919, unselected.
- Full `data/vehicles/runs/20261130T105747.349350Z-f571da5aba5d4af38f56bcb1a5c16a91/`:
  140 CPU steps (14/epoch), five head-only epochs and five full, optimizer reset at
  epoch 6. Selected epoch **7** with validation CE **0.6924755520**; epoch 10
  reached train CE 0.02283 but validation CE 0.71383. No retraining or tuning.
- Dataset hash matches the Task 3 freeze. The downloaded official ResNet-18 V1
  checkpoint SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`;
  both runs started independently from these cached, reverified bytes. The run
  manifest records all file hashes, environment, lock, dirty Git revision and settings.
- Evidence: `data/vehicles/checkpoint-c-0lvJTAOY/{train.log,prediction.json,demo-78448745.jpg}`.
  First demo chosen from the earlier Commons side-view batch before inference;
  path, exact and normalized-pixel hashes and recorded group are outside the
  frozen cohort. No claim of independently audited vehicle identity. It faces
  **left**; the model incorrectly returned **right** (0.68690, `model_class`).
  This is a within-domain functional demo, not an accuracy estimate.
- The real prediction CLI ran with network, dataset/source/cache file contents
  and project writes denied by the OS. Python/Torch import requires runtime scratch
  space (a sandbox denying even scratch failed before prediction); repeated with
  a dedicated temporary directory and `/dev/null` allowed. No model cache needed.
- Five-axis review: tested earliest tied minimum, stage gradients/BN/optimizer
  transition, sample-weighted loss, read-only offline round trip (`atol=1e-6`),
  nonfinite abort/cleanup and schema/checksum rejection. Fixed provenance validation,
  nested artifact output, late lockfile lookup and malformed state-dict errors.
  Thin CLI, shared decoder and bounded batch reads; no dependency changes.
  No remaining blocking implementation findings. Quality concern: confidence did
  not prevent a directional mistake; review the validation report before judging utility.
- Final verification: **26 focused / 391 full tests passed** (six existing sklearn
  warnings). Ruff lint/format, offline build, wheel payload and diff whitespace
  checks passed. Both run checksum inventories and all 613 dataset payloads
  reverified; the preexisting Git index is unchanged.
- No test pixels decoded, final-test reservation, validation reporting, staging or commit.

### Checkpoint C — before validation reporting

- [x] Tests/build pass; reviewed actual run history, selected epoch, weight/dataset
  provenance, and isolated prediction/reload results.
- [x] **User approved validation only** ("yes" to checkpoint C for the selected epoch-7 run).

## 5. [x] Report validation results and protect the final test

**Description:** Add `vehicles evaluate`, reusing current classification metrics
and plotting instead of building another reporting system.

**Acceptance**
- [x] Publish checksummed JSON/CSV/PNG reports with raw/final metrics, macro-F1,
  class support, uncertainty intervals, unknown/abstention counts, directional
  coverage/accuracy, training-majority and always-unknown baselines, and
  validation-only error sheets. Undefined values stay null with warnings.
- [x] Require matching dataset/run hashes and checkpoint C. Require separate
  explicit approval for test, reserving a stable holdout ledger entry before
  inference, independent of output/run IDs and matching dataset relocations.
  Repeat/interrupted attempts stay blocked; no automatic retries or test sheets.
- [x] Tests cover exact baseline/metric summaries, missing classes/empty coverage,
  plotted counts, read-only inputs, atomic reports, approval gates, inherited
  holdout identity, alternate roots, and interrupted reservations. Run validation
  only and compare actual results against the spec's unchanged learning targets.

**Verify:** `uv run pytest tests/test_vehicle_evaluation.py`; then, only after C:

```sh
UV_OFFLINE=1 MPLBACKEND=Agg uv run huginn vehicles evaluate "$RUN" \
  --split validation --approve-checkpoint-c
```

**Depends on:** 4 and checkpoint C.
**Files:** `src/huginn/vehicles/evaluation.py`, `src/huginn/cli.py`,
`tests/test_vehicle_evaluation.py`.
**Scope:** Medium, three files. Final-test behavior is tested on fixtures only.

**Execution and review (Task 5)**
- Ran the selected epoch-7 model once on validation only, using the approved frozen
  dataset. Report: `data/vehicles/reports/20261130T112132.474411Z-0ef3d20163d545e5aabf6be2facece3c/`.
  The manifest binds split, approvals, run/dataset/config hashes and eight payloads:
  JSON, CSV, four confusion PNGs and two stable-ID validation error sheets.
- 90 images, 82 groups, 30/class. Raw argmax: 67/90 correct, macro-F1 0.746.
  Fixed 0.60 decision: 52/90 correct, macro-F1 0.564 (target ≥0.85 missed).
  Both baselines get 30/90 and macro-F1 0.167. Direction issued on 33/90,
  correct on 25/33. Final unknown: 26 learned + 31 low-confidence + 0 ties.
- Left precision 11/13 = 84.6% (image-level 95% Wilson 57.8–95.7%), right
  14/20 = 70.0% (48.1–85.5%): both missed 90%. Unknown recall 27/30 = 90.0%
  (74.4–96.5%) met the 80% point target, but 30 directional examples also ended
  up unknown. Small denominators and within-group correlation limit interpretation.
- Review: cross-checked CSV decisions and all four matrices against exact validation
  membership. Shared preprocessing, decision rule, generic classification report and
  plotting; bounded batches/pages, immutable staged publication, separate approvals.
  Synthetic failure/relocation/derived-cohort checks preserve the canonical exclusive
  reservation before inference; failed reports do not publish. No blocking code
  findings. **Quality finding:** three of four learning targets missed. No tuning.

## 6. [x] Verify and document the learning workflow

**Description:** Finish with a repeatable, understandable experiment—not another
round of architecture or unapproved model tuning.

**Acceptance**
- [x] Add a small offline CLI integration check through import/prepare/freeze/
  training/predict/validation using synthetic fixtures and an injected tiny
  model; ensure the labeling guide is packaged. Focused/full tests, Ruff, and
  packaging pass without changing existing tariffs/tokenizer behavior.
- [x] Document exact commands, class/unknown semantics, assistant labeling,
  versioned artifact paths, approval gates, safe offline reload, local backup
  limitations, actual data/run/report IDs, and observed validation results.
- [x] Verify all approved real stages above have run and record unresolved quality
  misses, scarce classes, duplicate risk, and catalog-domain limitations. No
  final-test inference or threshold tuning is required to finish this task.

**Verify:** `uv run pytest tests/test_vehicle_*.py`, `uv run pytest`,
`uv run ruff check .`, `uv run ruff format --check .`, `uv build`; inspect the built
wheel for the canonical guide and replay documented commands against existing
local artifacts without silently retraining/refreezing them.

**Depends on:** 5.
**Files:** `README.md`, `docs/vehicle-labeling-guide.md`,
`tests/test_vehicle_workflow.py`, this task list for actual paths/results.
**Scope:** Medium, four files.

**Execution and review (Task 6)**
- `tests/test_vehicle_workflow.py` exercises all six CLI paths on temporary images
  and an injected tiny model, offline. Makes external/source/review inputs unavailable
  after their respective stages and prohibits decoding fixture test images downstream.
- Documented the approved workflow, exact artifact IDs, observed validation results,
  approval and backup boundaries in `README.md` and `docs/vehicle-labeling-guide.md`.
  Replayed read-only report inspection and offline prediction (same demo scores),
  without rerunning the real freeze, training or evaluation.
- 110 vehicle tests; **403 full tests passed**, six existing sklearn warnings. Ruff
  lint/format, offline build, wheel guide/module equality and whitespace checks passed.
  Independently verified 613 dataset, 3 selected-run and 8 report payload hashes,
  600 selected originals and snapshot copies, and PNG integrity. Real final-test ledger
  absent; Git HEAD and preexisting index unchanged. No commits or staging.

### Completion review

- [x] All six tasks' implementation/verification checks pass and limitations/target
  misses are recorded. Stopped for the user's review of those results.
- [x] Source originals remain unchanged; artifacts remain local/ignored; no
  final-test ledger reservation or test inference occurred during development.

**Optional final test:** stop and ask for separate approval after validation
review. Do not add `--approve-final-test` to routine verification or mark it
approved merely because the plan is approved.
