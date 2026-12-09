# Implementation Plan: `kernels` crate — matmul and performance measurement

Spec: [SPEC.md](../SPEC.md). Task list: [todo.md](todo.md).

## Overview

Build `crates/kernels`. A first thin slice is correct and measured end to end
(`naive` matmul, correctness suite, a minimal report). Measurement then grows in
depth: peak, bandwidth and roofline; machine info and saved results; criterion;
tracing; and a profiling guide. On top of that comes the variant ladder `reordered` →
`tiled` → `packed` → `neon` → `parallel`, each step measured against the previous one.
Every task is one concept and one commit, and work stops for review after each.

## Dependency graph

```
Dims + registry + naive ──► correctness suite (seeded inputs, f64 oracle)
        │
        ├──► timing stats ──► report v0 (GFLOP/s table)
        │                        │
        │        FMA peak probe ─┤──► % of peak
        │   bandwidth probe ─────┤──► roofline column
        │   machine info ────────┴──► report outputs (JSON, summary, perf-log rows)
        │
        ├──► criterion bench ──► reference rows (matrixmultiply, Accelerate)
        ├──► tracing feature + trace example
        └──► profiling profile + README
                 │
                 ▼
reordered ──► tiled ──► packing ──► scalar microkernel ──► packed (blocking loops)
                                                    │
                                     neon microkernel ──► neon tuning
                                                    │
                                     parallel ──► scaling study
```

## Architecture Decisions

- **The registry is the single seam.** Tests, criterion and the report iterate
  `VARIANTS`. Adding a variant is a new file plus one line, and the variant is then
  tested, benchmarked and reported with nothing else to change.
- **The f64 oracle lives in the tests, not in `naive`.** `naive` is the slow baseline and
  is checked by the same suite as every other variant.
- **Testable logic lives in the library (`kernels::measure`).** That covers stats,
  FLOPs, intensity, roofline, report id, perf-log row formatting, peak and bandwidth
  probes, and machine info. Examples stay thin: argument parsing, printing, file
  output. The library has no I/O apart from machine info's `sysctl`, `rustc` and
  `git` calls.
- **Two timing systems, two jobs:**
  - **criterion** answers "did this change help?", with statistics and saved baselines.
  - **report** is the scoreboard: all variants and shapes, % of peak, roofline,
    threads, saved results.
- **`Variant` gains `threaded: bool`** (the spec was updated). The report runs thread
  counts above 1 only for threaded variants and reports their speedup.
- **`packed` is built for reuse.** Packing is generic over the register-tile size
  (`const MR: usize, const NR: usize`). The scalar and NEON microkernels share the
  packing code and the blocking loops; `neon` swaps only the microkernel and its
  tile size.
- **No new dependencies until the task that needs them.** `criterion` and
  `matrixmultiply` arrive in Task 10, the `tracing` crates in Task 12. Each is added to
  `[workspace.dependencies]` and inherited by the crate, as in `tokenizer`.
- **Accelerate is a reference row only.** It is linked through an `extern "C"` block in
  `examples/report.rs` under `cfg(target_os = "macos")` and never from the library.

## Phases and checkpoints

| Phase | Tasks | Checkpoint |
|---|---|---|
| 1. First slice: correct and measured | 1–4 | `naive` passes the suite; report prints GFLOP/s |
| 2. How fast could it be? | 5–7 | % of peak and roofline in the report; probes pass sanity checks |
| 3. Recording and tooling | 8–13 | Spec success criteria 1–7 met |
| 4. Memory hierarchy | 14–15 | `reordered` and `tiled` measured, perf log updated |
| 5. Packed BLIS-style kernel | 16–18 | `packed` registered and measured |
| 6. SIMD | 19–20 | `neon` ≥ 50% of single-thread peak at 1024³, compared with `matrixmultiply` |
| 7. Threads | 21–22 | `parallel` scaling measured; milestones table complete |

## Working agreement per task

1. Implement only the task's concept.
2. Run the standard checks (top of `todo.md`) plus the task's own verification.
3. Performance tasks: run criterion against the previous variant's saved baseline and
   the report (`--quick` at least). Add a perf-log row.
4. Commit using the existing message style, e.g. `feat(kernels): ...` or
   `docs(kernels): ...`. Before/after numbers go in the commit body.
5. **Stop.** Summarise what changed and why, and wait for Felix's review. Review
   feedback goes into follow-up commits before the next task starts.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Laptop timing noise (thermals, background apps, E-core scheduling) | High | Median with p10/p90; criterion for A/B; run on mains power with other apps closed; repeat runs whose spread is > 5% |
| macOS moves "single-threaded" runs onto E-cores | Med | Watch for bimodal samples. If they appear, raise the thread's QoS class (`pthread_set_qos_class_self_np` through a small FFI call; ask first) |
| Compiler optimises a probe or benchmark away | High | `black_box` on inputs and outputs; sanity ranges in the report; `naive` milestone check |
| Error bound rejects a correct variant | Low | The bound holds for any summation order and for FMA. A failure is a bug; never loosen the bound |
| Variants that block over k forget to zero C | Med | C is pre-filled with NaN in every test |
| Debug test runs too slow | Low | 1024³ only in release; random shapes ≤ 300 |
| `packed`/`neon` too big for one reviewable step | Med | Already split into 3 + 2 tasks; split further if a step exceeds ~150 lines of Rust |
| Accelerate linking problems | Low | macOS-only, reference only; drop the row if linking fails |

## Open Questions

None blocking. The commit flow above (commit, then stop for review) is the default.
Say if you'd rather review uncommitted changes and commit afterwards.
