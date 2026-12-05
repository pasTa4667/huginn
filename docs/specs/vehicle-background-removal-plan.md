# Implementation Plan: Vehicle background-removal evaluation

Spec: [spec](vehicle-background-removal.md). Task list: [tasks](vehicle-background-removal-todo.md).

Outcome: **u2net-aspect** recommended under revised bars; see the spec's "Outcome".

## Overview

Build a reviewed evaluation set of ~140 supplier vehicle images with body-only
reference masks. Then benchmark candidate background-removal models on quality
and on CPU latency at 2 and 4 threads. The result is a `summary.md` that either
recommends a candidate or concludes "none qualifies → mask-head spec next".

## Architecture Decisions

- **Two modules.**
  - `background.py`: the inference core. It holds the removers, white
    flattening, alpha combination, crop and PNG encoding, and may later become
    production code.
  - `background_eval.py`: research tooling for sampling, references,
    review/freeze, metrics and the benchmark.
  - The CLI stays thin: `huginn vehicles background {sample,reference,freeze,benchmark}`.
- **One remover interface.** `remover(rgb: Image) -> L mask` at source size.
  - Candidate removers wrap `rembg.new_session(...).predict(...)`. Only the
    mask is used, never `rembg.remove`, so flattening, alpha combination and
    cutout are ours and identical for every candidate.
  - The aspect-preserving u2net/u2netp variants use direct onnxruntime with a
    dynamic-input ONNX rewrite. That rewrite is the only use of `onnx`.
- **Model allowlist.** Candidate and teacher names come from a fixed table that
  also records licence and input size. Remote sessions (`atlascloud`) and
  non-commercial weights cannot be selected.
- **Artifact conventions match the vehicle workflow.**
  - Ids are `<UTC timestamp>-<uuid4>`.
  - Each artifact is staged in a temp dir and published atomically with
    `source._publish`.
  - Manifests record SHA-256 hashes and `_code_provenance()`.
  - Review CSVs follow the `prepare → human → freeze` checkpoint pattern from
    `dataset.py`.
- **Freeze is non-destructive.** `freeze` writes a new frozen set that
  references the draft set's hashes, rather than mutating the draft set.
  Benchmarks accept only frozen sets.
- **Benchmark isolation.** Each (candidate, threads) pair runs in a
  `multiprocessing` spawn child.
  - Threads are set through `SessionOptions` intra/inter op.
  - The child reports latencies, peak RSS and its alpha masks (saved as PNGs in
    the report).
  - The parent computes metrics, so quality code never runs inside the timed
    process.
- **Unit tests stay offline.** Real weights are never loaded in tests.
  Removers are injected as plain callables.

## Dependency Graph

```
background.py core (remover interface, flatten/combine, cutout, model table)
   │
   ├── sample  ──► reference (teacher + tags + sheets + review.csv)
   │                   │
   │              [human review]
   │                   │
   │                freeze
   │                   │
   └───────────────► benchmark: quality metrics ─► latency/RSS isolation ─► summary + sheets
```

## Task List

### Phase 1: Core and fail-fast probe
- [x] Task 1: Background core with rembg removers, plus a teacher probe on ~20 images
- [x] Task 2: Aspect-preserving direct-ORT removers (dynamic-input rewrite)

### Checkpoint 1
- [x] Tests and Ruff pass
- [x] All candidate and teacher weights download and produce masks
- [x] The teacher probe sheet looks usable; stop if BiRefNet fails on many banners or white cars

### Phase 2: Evaluation set
- [x] Task 3: `background sample`: stratified, deduplicated, seeded evaluation set
- [x] Task 4: `background reference`: teacher masks, tags, review sheets, review.csv

### Checkpoint 2 (human)
- [x] The user reviews every reference: `accepted` or `excluded` + reason

### Phase 3: Freeze and benchmark
- [x] Task 5: `background freeze`: validate the review and publish the frozen set
- [x] Task 6: Benchmark quality slice: one candidate end-to-end to results.json
- [x] Task 7: Benchmark isolation: per-process threads, latency, RSS, environment
- [x] Task 8: Summary, decision rule and worst-image sheets

### Checkpoint 3
- [x] Full benchmark run on the frozen set at 2 and 4 threads
- [x] The user visually reviews the recommended candidate's 20 worst images

### Phase 4: Documentation
- [x] Task 9: README usage section; SPEC status update

### Checkpoint: Complete
- [x] All spec success criteria met; recommendation recorded (u2net-aspect, revised bars)

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| BiRefNet teacher mishandles banners/badges/white cars → many exclusions | High | Teacher probe in Task 1 before building the review flow; report exclusions per category; stop and discuss if >20% would be excluded |
| Accept/exclude-only review biases the set towards teacher-easy images | Med | State it in summary.md; report exclusion counts per category and tag |
| M3 Pro thread-limited latency ≠ the future VM | Med | Label results as estimates; record CPU/env; re-check on the real VM later (out of scope) |
| Large weight downloads (BiRefNet ~1 GB) / slow 1024-px candidates | Low | Download once in Task 1; `--candidates` flag to rerun subsets |
| Unclear weight licences (e.g. `silueta`) | Med | Licence table with source links; "unknown" licence ⇒ not recommendable |
| Every candidate fails the quality bar | Med (expected possibility) | This is a valid outcome: summary says "mask-head spec next" |
| `ru_maxrss` units differ (bytes on macOS, KiB on Linux) | Low | Normalise by platform; unit-test the conversion |

## Open Questions

None blocking. The target VM type remains unknown; the spec accepts local
estimates for now.
