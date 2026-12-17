# Todo: `kernels` crate — matmul and performance measurement

Spec: [SPEC.md](../SPEC.md). Plan: [plan.md](plan.md).

**Standard checks** (every task):

```sh
cargo test -p kernels
cargo fmt --check
cargo clippy -p kernels --all-targets --all-features -- -D warnings
```

**Every task ends** with a commit (`feat(kernels): …` / `docs(kernels): …`), a short
summary of what changed and why, and a **stop for review**.

**Performance tasks additionally:**
- save a criterion baseline *before* the change;
- compare against it afterwards;
- run `report --quick`;
- add a perf-log row.

---

## Phase 1: First slice — correct and measured

## Task 1: Crate skeleton, `Dims`, registry and `naive`

**Description:** Create `crates/kernels` (workspace-inherited fields, no dependencies
yet), with `Dims`, `MatmulFn`, `Variant { name, run, max_size, threaded }`,
`VARIANTS`, the `naive` variant and the public `matmul()` entry point. `matmul()`
dispatches to the last registered variant. This follows the spec's Code Style snippet.

**Acceptance criteria:**
- [x] `matmul()` reproduces a hand-computed 2×3 · 3×2 product.
- [x] A wrong length for A, B or C panics (three `#[should_panic]` tests).
- [x] `cargo build --workspace` succeeds; `huginn-core` is unchanged.

**Verification:** standard checks; `cargo build --workspace`.

**Dependencies:** None

**Files:** `crates/kernels/Cargo.toml`, `src/lib.rs`, `src/matmul/mod.rs`,
`src/matmul/naive.rs`, `tests/matmul.rs`

**Scope:** Small

## Task 2: Correctness suite — seeded inputs and f64 oracle

**Description:**
- **Seeded generator.** `measure` gets a seeded xorshift generator and
  `random_matrix(len, seed)` with values in [−1, 1].
- **Oracle.** The test file gets an f64 reference that also returns Σ|a|·|b| per
  element, and an `assert_within_bound` helper that checks the spec's
  `2·k·ε·Σ|a||b|` bound and reports variant, shape and the worst element.
- **Every registered variant runs on:**
  - the edge-shape set: the full m×k×n product of the spec's sizes, or a fixed seeded
    subset of 300 triples if the debug run exceeds 10 s;
  - `k = 0`, `m = 0` and `n = 0`;
  - 50 seeded random shapes ≤ 300;
  - 1024³ in release only.
- **NaN pre-fill.** C is pre-filled with NaN in every case.

**Acceptance criteria:**
- [x] `naive` passes every case.
- [x] Manual check: an off-by-one in `naive`'s k loop fails the suite with a readable
      message. Then revert it. (Spec success criterion 1.)
- [x] The generator is deterministic for a seed, stays within [−1, 1] and is
      unit-tested.

**Verification:** standard checks; `cargo test -p kernels --release` runs the 1024³ case.

**Dependencies:** Task 1

**Files:** `src/measure/mod.rs`, `src/lib.rs`, `tests/matmul.rs`

**Scope:** Small

## Task 3: Timing and sample statistics

**Description:** Add `src/measure/timing.rs` with:
- `TimingConfig` with two presets: `default` (100 ms warm-up, ≥ 10 ms per sample,
  15 samples) and `quick` (20 ms warm-up, ≥ 2 ms per sample, 5 samples);
- `time(config, f) -> Samples`: each sample repeats the call until the minimum time is
  reached and records seconds per call;
- `Samples::{median, percentile, min}` (linear interpolation);
- `gflops(dims, secs)`.

**Acceptance criteria:**
- [x] Median and percentiles are correct on hand-built samples: odd, even and single
      sample. Empty samples panic.
- [x] `time` returns `samples` positive values and calls the closure at least that
      many times.
- [x] `gflops(Dims {1024, 1024, 1024}, 1.0)` ≈ 2.147.

**Verification:** standard checks

Implemented; left uncommitted for review. Workspace tests/build, release tests
(including 1024³), clippy and `cargo fmt -p kernels --check` pass. Workspace-wide
`cargo fmt --check` flags existing formatting in `crates/tokenizer`; left unchanged.

**Dependencies:** Task 1

**Files:** `src/measure/timing.rs`, `src/measure/mod.rs`

**Scope:** Small

## Task 4: Report v0 — GFLOP/s table

**Description:**
- **Shapes in the library.** The spec's shapes move into `measure`: square sizes and the
  model-like set, each named.
- **`examples/report.rs`.** Runs every registered variant on every shape (square sizes
  capped by `max_size`; 2048 only without `--quick`) and prints a markdown table:
  variant, shape, m×k×n, median / p10 / p90 ms, GFLOP/s.
- **Flags:** `--quick` and `--variant <name>[,<name>]`. An unknown name prints the
  available names and exits non-zero.

**Acceptance criteria:**
- [x] `report --quick` prints the `naive` table in under 60 s.
- [x] `naive` numbers are plausible: low single-digit GFLOP/s, slower at 512 than at 64.
- [x] `--variant nope` fails with the list of variants.

Implemented; left uncommitted for review. `--quick` takes ~1.2 s; naive runs at
3.8 GFLOP/s at 64³ and 2.7 at 512³.

**Verification:** standard checks;
`cargo run -p kernels --release --example report -- --quick`

**Dependencies:** Tasks 2, 3

**Files:** `examples/report.rs`, `src/measure/mod.rs` (shapes), `crates/kernels/Cargo.toml`
(`anyhow` dev-dependency)

**Scope:** Small

### Checkpoint 1: First slice
- [x] Standard checks pass; `cargo test --workspace` passes.
- [x] `naive` is correct and its numbers are in the report.
- [x] Review with Felix. (Signed off 2026-12-17.)

Agent review (done late, after Tasks 5–6 were committed): debug and release test
suites pass, including 1024³; clippy and `cargo fmt -p kernels --check` are clean.
Workspace `cargo fmt --check` still flags only the existing `crates/tokenizer`
formatting. I re-checked success criterion 1 by hand: an off-by-one in `naive`'s k loop
fails 3 suite tests and names the variant, shape and worst element. Then I reverted it.
`report --quick --variant naive` takes 2.2 s and gives 2.7–4.3 GFLOP/s (2.1–3.4% of
peak), slower at 512 than at 64. No code changes needed. Small notes: the commits use
the `feat(matmul)` scope where the plan says `feat(kernels)`, and the Task 3–6 notes
still say "left uncommitted".

---

## Phase 2: How fast could it be?

## Task 5: FMA peak probe — single thread, scalar and NEON

**Description:** Add `src/measure/peak.rs`. It runs a fixed number of FMAs on `CHAINS`
independent accumulators (a const generic), using scalar `f32::mul_add` and NEON
`vfmaq_f32` (aarch64 only). Results are protected with `black_box`. It returns
GFLOP/s.

In the report:
- `--peak-only` prints a sweep over 1, 2, 4, 8, 12, 16 and 24 chains for both
  versions. This shows FMA latency against throughput.
- The best result is the single-thread peak, which feeds a new `% of peak` column.
- A warning is printed if the SIMD peak is outside 30–300 GFLOP/s.

**Acceptance criteria:**
- [x] SIMD peak at 1 thread is within the sanity range (expect ~100–140 GFLOP/s).
- [x] The sweep rises and then plateaus. Scalar peak is ≈ SIMD peak / 4.
- [x] `--peak-only` finishes in < 5 s. `naive` shows ~1–3% of peak.

Implemented; left uncommitted for review. SIMD reaches 128–130 GFLOP/s at 16–24 chains,
which fits 4-cycle latency × 4 pipes. Scalar reaches 31.6 GFLOP/s (SIMD/4.1).
`--peak-only` takes ~0.7 s. `naive` is at 2.3–3.4% of peak. Two probe pitfalls are fixed
and explained in the module doc: the accumulator must be the `fmla` addend, and the
scalar chains need an `asm!` barrier to stop SLP vectorisation.

**Verification:** standard checks; `report -- --peak-only`; `report -- --quick`

**Dependencies:** Task 4

**Files:** `src/measure/peak.rs`, `src/measure/mod.rs`, `examples/report.rs`

**Scope:** Small

## Task 6: Multi-thread FMA peak

**Description:** `fma_peak_threads(threads)` runs the best-chain SIMD probe on N
scoped threads that start together behind a barrier, and sums their GFLOP/s. The
report's peak section shows 1, 6 and 12 threads, the scaling factor, and a note that
macOS can't pin threads, so 12 threads mix P- and E-cores.

**Acceptance criteria:**
- [x] 1 → 6 thread scaling ≥ 5× (spec success criterion 6).
- [x] The 12-thread result is reported and labelled as mixed P/E.

Implemented; left uncommitted for review. On Apple M3 Pro (6 P + 6 E cores),
`--peak-only` reports 129.3 / 678.9 / 914.9 GFLOP/s at 1 / 6 / 12 threads:
5.25× and 7.08× scaling. Workers warm up before the barrier, then measure over
concurrent 100 ms windows; summing independent per-worker minima inflated the
12-thread result as workers migrated between cores. `--peak-only` takes ~1.5 s
excluding compilation; `--quick` takes ~2.1 s. New tests cover positive results,
SIMD availability and zero-thread rejection. Workspace tests/build, release tests
(including 1024³), clippy and `cargo fmt -p kernels --check` pass. Workspace-wide
`cargo fmt --check` still flags pre-existing formatting in `crates/tokenizer`;
left unchanged.

**Verification:** standard checks; `report -- --peak-only`

**Dependencies:** Task 5

**Files:** `src/measure/peak.rs`, `examples/report.rs`

**Scope:** Small

## Task 7: Memory bandwidth and roofline

**Description:**
- **Bandwidth probe.** `bandwidth(working_set_bytes, threads)` repeatedly read-sums a
  buffer and returns GB/s. It runs at 64 KiB, 1 MiB, 8 MiB, 64 MiB and 512 MiB, with
  1 and 6 threads.
- **Metrics in `measure`.** `intensity(dims)` and
  `roofline(dims, peak, bandwidth)`, using DRAM bandwidth (the largest working set).
- **Report.** Prints the bandwidth table and adds `FLOP/B` and `roofline GFLOP/s`
  columns to the results table.

**Acceptance criteria:**
- [x] Bandwidth steps down from L1 to L2 to DRAM sizes.
- [x] `intensity` and `roofline` are unit-tested on hand-computed shapes.
- [x] Peak and bandwidth together take < 15 s.

Implemented and committed for review. Read bandwidth at 1 thread: about 160 GB/s at
64 KiB (L1), 90–100 GB/s at 1 and 8 MiB (L2), and 65–74 GB/s at 64 and 512 MiB (DRAM).
At 6 threads: about 730 GB/s (L1), 500–600 GB/s (L2), and 70–105 GB/s (DRAM; noisy
under background load). The working set is the total over all threads, split evenly.
A plain `fold` sum vectorised to only 4 `add.2d` accumulators and capped L1 at ~117
GB/s, which is add latency, not bandwidth. `read_sum` now keeps 32 lanes (16
registers). The buffer is filled with ones so it can't be served from the zero page.
The FMA and bandwidth probes share one `concurrent` harness: warm up, barrier, then a
shared 100 ms window. The roofline uses 1-thread DRAM bandwidth. Every current shape is
compute-bound: the lowest intensity, `stem` at 5.0 FLOP/B × ~66 GB/s, is above peak.
`--peak-only` takes ~2.7 s and `--quick` ~3.5 s.

**Verification:** standard checks; `report -- --peak-only`; `report -- --quick`

**Dependencies:** Task 5

**Files:** `src/measure/peak.rs`, `src/measure/mod.rs`, `examples/report.rs`

**Scope:** Small

### Checkpoint 2: Ceilings
- [x] Standard checks pass.
- [x] Report shows peak, bandwidth, % of peak and roofline; the probes pass their
      sanity checks.
- [x] Review with Felix. (Signed off 2026-12-17.)

Agent review: the debug test suite, clippy and `cargo fmt -p kernels --check` pass.
`report --quick` takes 4.8 s and prints the sweep, the thread table, bandwidth, and
`% of peak`, `FLOP/B` and `roofline` columns. The first run happened under background
load (load average ~3, OrbStack ~65% CPU) and gave 112.7 GFLOP/s SIMD and only 3.98×
scaling to 6 threads. Three `--peak-only` reruns gave 124.6–127.7 GFLOP/s, 4.97–5.31×
to 6 threads and 6.1–6.9× to 12 threads. Criterion 6 holds with the machine quiet but
is load-sensitive, so run peak checks with other apps closed. Bandwidth steps down from
L1 (~94–160 GB/s) to DRAM (~61–72 GB/s). No code changes.

---

## Phase 3: Recording and tooling

## Task 8: Machine info and report header

**Description:** `src/measure/machine.rs` collects, best effort (`"unknown"` on failure,
never an error):
- CPU name, P/E core counts and cache sizes: `sysctl` on macOS, `/proc/cpuinfo` on
  Linux;
- OS and architecture;
- enabled target features;
- `rustc -V`;
- build profile;
- git short commit and dirty flag.

The report prints a header and warns loudly in debug builds.

**Acceptance criteria:**
- [x] The header shows Apple M3 Pro, 6 + 6 cores, 128 KiB L1d and 16 MiB L2.
- [x] Parsing helpers are unit-tested on captured `sysctl` output.
- [x] A debug-build run prints the warning.

Implemented and committed for review. `Machine::collect()` runs one `sysctl` call with
all keys (it exits 1 on an unknown oid but still prints the rest, so stdout is used
whatever the exit status), plus `rustc -V` and `git`, from the crate directory. On
Apple silicon the P-core caches come from `hw.perflevel0.*`, because the plain
`hw.l1dcachesize`/`hw.l2cachesize` report the E-cores (64 KiB / 4 MiB). Intel Macs fall
back to the plain keys. On Linux, `/proc/cpuinfo` gives the model name and processor
count; caches stay unknown. Target features are the compile-time SIMD ones (`neon,
fp16, dotprod` here). The profile comes from `debug_assertions`, so `profiling` shows
as `release`. `dirty` counts untracked files. `Machine::header()` returns the markdown
header, ready for `summary.md` in Task 9, and adds a bold `WARNING` line in debug
builds; the stderr warning stays. `size_label` moved from the report into `measure`.
10 new unit tests use captured M3 Pro output, an Intel-style fallback, garbled input,
cpuinfo and the header text.

**Verification:** standard checks; `report -- --peak-only`;
`cargo run -p kernels --example report -- --peak-only` (debug, shows the warning)

**Dependencies:** Task 4

**Files:** `src/measure/machine.rs`, `src/measure/mod.rs`, `examples/report.rs`

**Scope:** Small

## Task 9: Report outputs and perf log

**Description:**
- **Formatting helpers in `measure`.** `report_id(unix_secs, commit)` produces
  `YYYYMMDDTHHMMSSZ-<commit>` (UTC, no date crate), plus `perf_log_row(...)`.
- **Files.** The report writes `results.json` (machine, peaks, bandwidth, results;
  via `serde_json::json!`) and `summary.md` (the same tables as stdout) to
  `data/kernels/reports/<id>/`. The root can be changed with `--output-root`.
- **Perf-log rows.** It prints one row per variant: date, commit, variant, change
  (left as `TODO`), 512³ and 1024³ GFLOP/s with % of peak, model-shape GFLOP/s, and
  report id.
- **Perf log.** Create `docs/kernels/perf-log.md` with a short intro, a machine and
  peaks section, and the first `naive` row.

**Acceptance criteria:**
- [x] `report_id` and the row format are unit-tested (fixed timestamps, including a
      leap day).
- [x] The files are written and `results.json` parses.
- [x] `git status` shows only `perf-log.md`; reports stay ignored.

Implemented and committed for review. `report_id`, `utc_date` and `perf_log_row` live
in `measure`; the UTC conversion is Hinnant's `civil_from_days` (tests: epoch, the last
second of 2024-02-29, 2000-02-29 and the non-leap 2100). `PERF_LOG_HEADER` is shared by
the report and the log, and a test keeps it in step with the row and `MODEL_SHAPES`.
Row columns: date, commit, variant, change (`TODO`), 512³ and 1024³ GFLOP/s with % of
peak, the four model shapes, report id; shapes that weren't run show `–`. The commit is
`<short>-dirty` with uncommitted changes, in both the id and the row. The report writes
through a `Tee` (stdout + `summary.md`, so the summary is exactly what was printed) and
builds `results.json` with `json!` (machine, peaks incl. sweep and thread counts,
bandwidth rows, per-shape results). The default root is the workspace's
`data/kernels/reports`, whatever the cwd; `--output-root` overrides it. `--peak-only`
also writes files, with empty results. `--quick` takes ~3.9 s, the full run ~6.5 s. The
first perf-log row is `naive` from a full run (2.8 GFLOP/s, 2.2% at 512³); that run
had load average ~7, noted in the log.

**Verification:** standard checks; `report -- --quick`;
`python3 -m json.tool data/kernels/reports/<id>/results.json`

**Dependencies:** Tasks 7, 8

**Files:** `src/measure/mod.rs`, `examples/report.rs`, `crates/kernels/Cargo.toml`
(`serde_json` dev-dependency), `docs/kernels/perf-log.md`

**Scope:** Medium

## Task 10: Criterion benchmarks

**Description:** Add `criterion` and `matrixmultiply` to `[workspace.dependencies]` and
as dev-dependencies of `kernels`, and add `[[bench]] matmul` (`harness = false`).
`benches/matmul.rs` has one group per shape and benchmarks every variant (respecting
`max_size`) plus a `matrixmultiply` baseline. `Throughput::Elements(flops)` makes
criterion's Gelem/s read as GFLOP/s.

**Acceptance criteria:**
- [x] `cargo bench -p kernels --bench matmul` shows throughput per variant × shape,
      including `matrixmultiply`.
- [x] `--save-baseline before` followed by `--baseline before` prints change %.
- [x] A filter such as `-- naive/256` runs only that case.

Implemented; left uncommitted for review. `criterion 0.8` and `matrixmultiply 0.3` are
workspace dev-dependencies; `cargo tree -p kernels -e normal` is still empty. One group
per shape from `report_shapes(usize::MAX, false)` (2048 is left to the full report);
variants are skipped above their `max_size`. Ids are `<shape>/<variant>/<shape>`, so
the spec's `-- naive/256` filter matches exactly one case. Before benchmarking,
`sgemm` is checked against `VARIANTS[0]` on 64³; transposed B strides fail it (max
error 14.2), checked by hand and reverted. Config: 1 s warm-up, 3 s measurement, 20
samples above 1e8 FLOPs. A full run takes ~1m50s (load average ~5): `naive`
2.1–3.8 GFLOP/s, `matrixmultiply` 55–97 GFLOP/s. `pointwise/naive` prints criterion's
"unable to complete 100 samples" warning; harmless, it just runs a bit longer.

**Verification:** standard checks; the three bench commands above

**Dependencies:** Task 4

**Files:** `Cargo.toml` (root), `crates/kernels/Cargo.toml`, `benches/matmul.rs`

**Scope:** Small

## Task 11: Reference rows in the report

**Description:** The report adds two reference rows:
- **`matrixmultiply::sgemm`** on every platform;
- **Accelerate `cblas_sgemm`** (row-major, no transpose) on macOS only, through an
  `extern "C"` block with `#[link(name = "Accelerate", kind = "framework")]`.

Before timing, each reference is checked against `naive` on 64³ within the error
bound, so a wrong FFI call can't produce plausible but wrong numbers. The rows are
marked `reference` in stdout, the summary and JSON. A note explains that Accelerate
uses AMX and can exceed NEON peak.

**Acceptance criteria:**
- [x] Both rows appear, and the sanity check passes.
- [x] Without macOS (`cfg`), the crate builds and only the Accelerate row is missing.

Implemented; left uncommitted for review. References are `Variant`s (`MATRIXMULTIPLY`,
`ACCELERATE`, unlimited `max_size`) in a `REFERENCES` list, so they share the timing,
table and JSON code. They live in `crates/kernels/support/reference.rs`, which the report
and the bench both include with `#[path]`. Outside `examples/` and `benches/`, Cargo doesn't
make it a target, and the library never sees it. The bench now uses `MATRIXMULTIPLY` and
the shared `check_references()` (the rigorous bound) instead of its own copy and `< 1e-3`
check. Its cases are unchanged: Accelerate is checked but not benchmarked.
They always run after the selected variants, including with `--variant`, because they are
the comparison point. Rows are labelled `<name> (reference)` in stdout, `summary.md` and
the perf-log rows; JSON results have `"reference": true|false`. Accelerate is an
`unsafe extern "C"` `cblas_sgemm`
(row-major, no transpose, leading dims `max(1)` as BLAS requires). `check_references`
runs before the peaks and exits non-zero unless every reference is within
2 × `2·k·ε·Σ|a||b|` of `naive` on 64³ (both are within the bound of the exact product).
Checked by hand, then reverted: a transposed-B Accelerate call fails (error 1.25 vs bound
4e-4), and so does `naive` perturbed by 1e-3. The non-macOS path was checked by swapping
`target_os = "macos"` for `"none"` (no other targets are installed): clippy is clean and
the report prints only the `matrixmultiply` row. `--quick` (~6.5 s): `matrixmultiply` 72–109 GFLOP/s (84%
of peak at 512³/1024³), Accelerate 430–1590 GFLOP/s (up to ~1220% of the NEON peak). The
Accelerate numbers stay the same with `VECLIB_MAXIMUM_THREADS=1`, so this is one AMX
unit, not extra threads.

**Verification:** standard checks; `report -- --quick`

**Dependencies:** Tasks 9, 10

**Files:** `examples/report.rs`, `support/reference.rs`, `benches/matmul.rs`

**Scope:** Small

## Task 12: Tracing feature and trace example

**Description:**
- **Dependencies.** Add `tracing`, `tracing-subscriber` and `tracing-chrome` to
  workspace deps. `kernels` gets optional `tracing` and the feature
  `trace = ["dep:tracing"]`.
- **Span.** With `trace` enabled, `matmul()` enters a `trace_span!("matmul", variant,
  m, k, n)`.
- **Example.** `examples/trace.rs` (`required-features = ["trace"]`) runs the
  model-like shapes three times as a fake forward pass under a Chrome layer, writes
  `data/kernels/trace.json` and prints the path.
- **Overhead bench.** A `span_overhead` criterion group (only with `trace`) compares an
  8×8×8 `matmul()` with no subscriber against one with a subscriber.

**Acceptance criteria:**
- [x] `trace.json` opens in https://ui.perfetto.dev with one span per call and the
      fields shown. (Opened in the Perfetto UI by Felix.)
- [x] `cargo tree -p kernels -e normal` lists no `tracing` without the feature.
- [x] The overhead is reported in ns per call.

Implemented; left uncommitted for review. `tracing 0.1`, `tracing-subscriber 0.3` and
`tracing-chrome 0.7` are workspace deps. `kernels` gets optional `tracing` (feature
`trace = ["dep:tracing"]`); the other two are dev-dependencies. `DEFAULT` is now
`&Variant`, so `matmul()` can name the variant. It enters
`trace_span!("matmul", variant = %name, m, k, n)`. With `%`, Perfetto shows `naive`
instead of `"naive"`. New `tests/trace.rs` (`#![cfg(feature = "trace")]`, so run it
with `--features trace`) records spans with a small `Layer`. It checks one `matmul`
span per call with all four fields, and that C is unchanged. It failed before the span
was added. `examples/trace.rs` (`required-features = ["trace"]`) allocates inputs up
front, then runs the four model shapes three times. Each pass is in an `info`-level
`forward` span. It writes `data/kernels/trace.json` at the workspace root and prints
the path. The file has 12 `matmul` B/E pairs inside 3 `forward` pairs, with the
fields as `args`. Felix opened it in the Perfetto UI. Without
`--features trace`, Cargo refuses the example with a clear message. The
`span_overhead` group times an 8×8×8 call three ways: `direct` (variant fn, no span)
242 ns; `no_subscriber` 242 ns (disabled span ≈ 0–1 ns); `registry` 293–296 ns
(≈ +51 ns per call). Two runs, load average ~6.6, `registry` CI ±~20 ns. The cases
run in that order: once a subscriber has existed, the callsite's cached interest is no
longer "never", so filter to one case to time it alone. Without `trace`,
`cargo tree -p kernels -e normal` is empty. With it, it lists `tracing` +
`tracing-core`, plus the `tracing-attributes` proc macro (default feature, unused).

**Verification:** standard checks;
`cargo run -p kernels --release --features trace --example trace`;
`cargo bench -p kernels --features trace --bench matmul -- span_overhead`

**Dependencies:** Task 10

**Files:** `Cargo.toml` (root), `crates/kernels/Cargo.toml`, `src/matmul/mod.rs`,
`examples/trace.rs`, `benches/matmul.rs`

**Scope:** Medium

## Task 13: Profiling profile and README

**Description:**
- **Profile.** Add `[profile.profiling]` (inherits `release`, `debug = true`) to the
  root `Cargo.toml`.
- **`crates/kernels/README.md`:**
  - the "which tool answers which question" table;
  - all commands;
  - how to read the report (% of peak, roofline, p10/p90 spread);
  - `samply` and `cargo-show-asm` how-tos, including what vectorised code looks like
    (`fmla v0.4s, …`);
  - a noise checklist: mains power, closed apps, repeated runs.
- **Root README.** One-paragraph pointer to the crate README.

**Acceptance criteria:**
- [x] A `profiling` build shows function names in `samply`. If `samply` or
      `cargo-show-asm` isn't installed, ask Felix before installing.
- [x] Every README command runs as written.

Implemented; left uncommitted for review. `[profile.profiling]` (`inherits = "release"`,
`debug = true`) is in the root `Cargo.toml`. The profiling build has
`kernels::matmul::naive::matmul` in its symbol table. On macOS the DWARF stays in the
`.o` files (default `split-debuginfo = "unpacked"`), which samply should read; add
`split-debuginfo = "packed"` (a `.dSYM`) if it shows no source lines.
`crates/kernels/README.md` has the tool table, all commands, report flags, how to read
the report, samply and cargo-show-asm how-tos and a noise checklist. Commands that need
tasks not yet built are left out: `--threads` (Task 21) and `tiled` (Task 15) are
replaced by `naive`. The asm table was checked against `naive`'s real inner loop
(`objdump` of the profiling build): scalar `ldr s` / `fmul s` / `fadd s`, no FMA and no
vectorisation. The root README gets a `kernels/` tree line and a short section. Every
other README command ran as written: the three test commands, the three report commands
(full report 15 s), trace, `--save-baseline` then `--baseline` (17 `change:` lines),
`-- naive/256`, `span_overhead`, fmt, clippy and `cargo tree` (empty). Workspace-wide
`cargo fmt --check` is now clean.

Follow-up after Felix's OK: installed `samply 0.13.1` and `cargo-show-asm 0.2.65` with
`cargo install samply cargo-show-asm`. I ran both README commands as written; for a
headless check, `samply record` also got `--save-only --unstable-presymbolicate -o …`.
Samples resolve to names: `read_sum` 51%, `naive::matmul` 12%, `neon_chains::<16>` 11%,
`matrixmultiply` 4% (all threads, so the 6-thread bandwidth probe dominates). The symbol
file includes `kernels/src/matmul/naive.rs`, so source lines resolve with the default
`split-debuginfo`; no `.dSYM` needed. `cargo asm -p kernels --lib
"kernels::matmul::naive::matmul"` works, and its inner loop matches the README table
(`fmul s1, s1, s2` / `fadd s0, s0, s1`, and for `reordered`
`fmul.4s v1, v1, v0[0]` / `fadd.4s v1, v5, v1`). No README changes needed.

**Verification:** standard checks; README commands

**Dependencies:** Tasks 9–12

**Files:** `Cargo.toml` (root), `crates/kernels/README.md`, `README.md`

**Scope:** Small

### Checkpoint 3: Infrastructure complete
- [x] Spec success criteria 1–7 are met (walk through each).
- [x] `cargo test --workspace` passes.
- [x] Review with Felix.

Checkpoint audit (2026-12-12, current Task 18 tree; no commits):

1. **Pass.** `naive` remains registered and the default-feature workspace suite
   passes. The deliberate off-by-one check was already performed and reverted at
   Checkpoint 1; its recorded failures named the variant, shape and worst element.
   Task 18's release/all-features suite also passes, including 1024³ and tracing.
2. **Pass (fixed, uncommitted).** The correctness cases, criterion and report iterate
   `VARIANTS`. The literal name-list test `variants_are_registered_slowest_first`
   is replaced by `registry_is_well_formed`, which checks invariants instead:
   `VARIANTS[0]` is `naive` (the baseline `check_references` trusts), names are
   unique, non-empty and free of `,`, `/` and whitespace (`--variant a,b` and
   criterion ids), and `max_size > 0`. Checked by hand, then reverted: renaming
   `tiled` to `reordered` fails it ("registered twice"); adding one registry line
   `extra` (reusing `tiled::matmul`) passes the whole `kernels` suite without any
   test edits, and `cargo bench -- --list` shows 9 `/extra/` cases.
3. **Pass.** Fresh `report --quick` took 7.77 s including Cargo. Report
   `20261212T115010Z-85d41f7-dirty` has the machine header, peak/thread/bandwidth
   tables, all four variants and both references. JSON parses, and saved
   `summary.md` exactly matches the report's stdout before the final path notice.
4. **Pass.** Criterion lists all registered variants with FLOP throughput. Task 18
   saved `task18-before` before editing, then produced comparisons for existing
   `tiled` cases; baseline and change JSON files are present for 512³ and 1024³.
   New `packed` cases were measured without pretending they had a prior baseline.
5. **Pass.** Re-ran the trace example: 12 balanced `matmul` B/E pairs for
   `packed`, with the exact four shapes and all dimension fields, nested in three
   balanced `forward` pairs. Normal `cargo tree -p kernels -e normal` has no
   dependencies; the trace-feature bench lists direct/no-subscriber/registry
   overhead cases. Felix confirmed the trace opens in the Perfetto UI.
6. **Pass, load-sensitive.** Fresh SIMD peak: 129.4 GFLOP/s (sanity range 30–300);
   6 threads: 663.1 GFLOP/s, or 5.12×; 12 mixed P/E threads: 857.7 GFLOP/s.
   Single-thread read bandwidth steps down from 155.9 GB/s (64 KiB) through
   98.8–103.6 (1–8 MiB) to 68.3 (512 MiB). Do not require a noisy run always to
   exceed 5×: Task 18's quick/full runs gave 4.78×/5.48× respectively.
7. **Pass.** Task 18's unchanged Rust tree passed workspace fmt and all-target,
   all-feature clippy with warnings denied. The crate README explains correctness,
   A/B measurements, scoreboard/roofline, tracing, profiling and measurement noise;
   Task 13 records successful profiling and assembly-tool runs.

Only this audit text was changed for the checkpoint; the staged Task 18 work is
preserved. Felix signed off on Checkpoints 3–5.

Workspace clippy (Rust 1.97) flagged `derived_hash_with_manual_eq` on the tokenizer's
`PairOccurance`: `PartialEq` compares only `value` but `Hash` was derived over every
field. Fixed by hashing only `value`; workspace clippy is clean again.

---

## Phase 4: Memory hierarchy

## Task 14: `reordered` (i-k-j)

**Description:** New variant: for each row i of A and each p, broadcast `a[i,p]` and add
`a[i,p] · B[p,:]` into `C[i,:]`. C rows are zeroed first. The inner loop now streams
contiguous memory, so the compiler can auto-vectorise it. The doc comment explains
why. Registered with `max_size: 1024`.

**Acceptance criteria:**
- [x] Passes the correctness suite.
- [x] `cargo asm` shows `fmla …4s` in the inner loop, or the doc comment explains why not.
- [x] Criterion result against the `naive` baseline and the perf-log row are recorded.

Implemented; left uncommitted for review. `reordered.rs` zeroes C, then runs i-k-j with
`chunks_exact`/`zip`, so the inner loop has no bounds checks. k = 0 and n = 0 return
after the fill (`chunks_exact(0)` panics). RED first: a new
`variants_are_registered_slowest_first` test listed `["naive", "reordered"]` and failed
before registration. Debug and release suites pass (incl. 1024³), as does the
`trace` test, now that `DEFAULT` is `reordered`. `cargo-show-asm` isn't installed, so the asm
came from `objdump` of the profiling build. The inner loop does 16 floats per iteration
with `ldp q`, `fmul.4s v, v, v0[0]`, `fadd.4s` and `stp q`. There's no `fmla`, because
Rust doesn't contract `+=` of a product; the doc comment explains this and why the
variant plateaus. Criterion (saved baseline `before-reordered` for `naive`): about 10×
on every shape, e.g. 512³ 2.8 → 29.0 GFLOP/s, 1024³ 28.7. In the full report, 512³ is 29.6
GFLOP/s and 1024³ is 28.6 (23.4% / 22.6% of the logged 126.4 peak; the run's own
peak was 115.5 under load average ~3.8). The README asm table gets the
`fmul.4s` + `fadd.4s` row. Checkpoint 3's walk-through of criteria 1–7 hasn't been
done yet.

**Verification:** standard checks; criterion compare; `report -- --quick --variant naive,reordered`

**Dependencies:** Checkpoint 3

**Files:** `src/matmul/reordered.rs`, `src/matmul/mod.rs`, `docs/kernels/perf-log.md`

**Scope:** Small

## Task 15: `tiled` (cache blocking)

**Description:** New variant: block over i, k and j with constant block sizes, running
i-k-j inside each block so that blocks of B stay in L1/L2 and are reused. The doc
comment works out the reuse factor against 128 KiB L1d and 16 MiB L2. Try at most
three block-size sets and record each in the perf log; keep the best. Registered with
`max_size: 1024`.

**Acceptance criteria:**
- [x] Passes the correctness suite (block sizes that don't divide the shapes are covered
      by the edge shapes).
- [x] Measurably faster than `reordered` at 512³ and above (criterion), or the perf log
      explains why not.
- [x] Block-size attempts are recorded.

Implemented; left uncommitted for review. `tiled.rs` zeroes C, then loops i-tile →
k-tile → j-tile with `reordered`'s i-k-j loops inside a tile (per-row slices, so the
inner loop has no bounds checks; `cargo asm` shows the same 16-wide `fmul.4s`/`fadd.4s`
loop). RED first: `variants_are_registered_slowest_first` expected `tiled` and failed
before registration. Debug, release (incl. 1024³) and `--features trace` suites pass;
MB = KB = 64 is crossed by the edge sizes 65 and 127, NB = 256 by the random shapes
≤ 300 and 1024³. Three block sets, timed side by side as temporary registry entries
(removed again): 32 × 128 × 128, 64 × 64 × 256 and 64 × 64 × 64; kept 64 × 64 × 256.
Criterion `reordered` → `tiled`: 256³ 28.7 → 37.6, 512³ 29.0 → 33.3, stem 28.5 → 35.6,
mid 29.2 → 36.7, but 1024³ 29.2 → 25.5. The perf log explains 1024³: power-of-two n
maps the B tile's rows onto 32 of 128 L1 sets (1000³ and 1040³ gain 25%), which
packing fixes. One unexplained outlier (32 × 128 × 128 at 1040³) is noted there.

**Verification:** standard checks; criterion compare; `report -- --quick`

**Dependencies:** Task 14

**Files:** `src/matmul/tiled.rs`, `src/matmul/mod.rs`, `docs/kernels/perf-log.md`

**Scope:** Small

### Checkpoint 4: Memory hierarchy
- [x] Perf log shows `naive` → `reordered` → `tiled` against the milestone expectations.
- [x] Review with Felix.

Checkpoint audit (2026-12-12): the perf log contains the ladder, criterion comparisons,
all three tiled block-size attempts and the explanation for the 1024³ regression.
Same-run quick sanity check (`20261212T115010Z-85d41f7-dirty`, 129.4 GFLOP/s peak):

| variant | measured shape | GFLOP/s | % of peak | spec expectation at 1024³ |
|---|---|--:|--:|---|
| naive | 512³ (report cap; not a 1024³ result) | 2.76 | 2.1% | ~1–3% |
| reordered | 1024³ | 28.67 | 22.2% | ~10–20% |
| tiled | 1024³ | 25.67 | 19.8% | ~20–35% |

These are rough targets, not gates: `reordered` is slightly above its expected band,
`tiled` at the bottom of its band. Tiling improves 512³ (29.55 → 33.85 GFLOP/s) but
loses at 1024³. The logged power-of-two cache-set conflict explanation and the
recorded non-power-of-two results account for that; it is not an unreported win.
The newer packed report removes that dip. Technical review passes; Felix
signed off.

---

## Phase 5: Packed BLIS-style kernel

## Task 16: Packing functions

**Description:** `src/matmul/pack.rs`, not a variant yet:
- `pack_a::<MR>` copies a block of A into MR-row panels, column-major inside each
  panel.
- `pack_b::<NR>` copies a block of B into NR-column panels, row-major inside each
  panel.

Edges are padded with zeros. The doc comment explains why this order lets the
microkernel read both operands sequentially.

**Acceptance criteria:**
- [x] Unit tests check the exact packed layout on small hand-written matrices,
      including partial panels with zero padding.
- [x] Packing a sub-block (row, column and k offsets) is tested.

Implemented; left uncommitted for review. `pack.rs` has `pack_a::<MR>(a, lda, rows,
ks, out)`, `pack_b::<NR>(b, ldb, ks, cols, out)` and `packed_len(extent, tile, kc)`.
The pack functions write only the `packed_len` prefix of `out`, so one buffer sized for
MC × KC / KC × NC also serves edge blocks. They panic if the buffer is too short or the
block runs past the leading dimension. RED first: 13 of 14 tests failed against
`todo!()` stubs. The tests pack into NaN-filled buffers one float longer than needed. This
shows the zero padding is written and nothing past the prefix changes. They cover full
and partial panels, sub-blocks with row, column and k offsets, MR/NR larger than the
block, empty blocks, and both panics. The module is unused outside tests until Task 18,
so `mod pack;` carries `#[cfg_attr(not(test), expect(dead_code, ...))]`. Once `packed`
uses the module, the unmet expectation becomes a warning and clippy's `-D warnings`
fails, so the attribute can't be forgotten.

**Verification:** standard checks

**Dependencies:** Checkpoint 4

**Files:** `src/matmul/pack.rs`, `src/matmul/mod.rs`

**Scope:** Small

## Task 17: Scalar microkernel with edge tiles

**Description:** `microkernel_scalar::<MR, NR>(kc, a_panel, b_panel, c, ldc, rows, cols,
accumulate)` keeps an `[[f32; NR]; MR]` accumulator tile in locals. For each step of
kc it does a rank-1 update. It writes back only the valid `rows × cols` part: overwrite
on the first k-block, add on later ones. The microkernel interface is a trait or a
function type, so `neon` can replace it.

**Acceptance criteria:**
- [x] A full tile and edge tiles (rows < MR, cols < NR) match the f64 oracle.
- [x] Overwrite and accumulate modes are both tested.

Implemented; left uncommitted for review. The interface is a function type,
`Microkernel = fn(a_panel, b_panel, c, ldc, rows, cols, accumulate)`. The blocking
loops will take it together with MR/NR as const generics, so `neon` only swaps the
function. kc is not an argument: it comes from the exact panel lengths
(`a_panel.len() / MR`, asserted equal to `b_panel.len() / NR`). That keeps the function
at 7 arguments, so clippy's `too_many_arguments` doesn't fire. `microkernel_scalar::<MR, NR>`
runs kc rank-1 updates on an `[[f32; NR]; MR]` accumulator with `chunks_exact`/`zip`
(no bounds checks), then writes back only `rows × cols`. It panics if the tile is
larger than MR × NR or the panel depths differ. `mod packed;` has the same
`expect(dead_code)` as `pack` until Task 18. RED first: all 7 tests failed against a
`todo!()` stub. The `check_tile` helper takes any `Microkernel`, so Task 19 can reuse
it for `neon`. It packs real A/B through `pack_a`/`pack_b`, so the layout contract is
tested too. C has a NaN gap after each row and a NaN spare row. The tile is checked
against an f64 oracle under the suite's bound, with c0 counted as an extra term when
accumulating. Cases: 4×8 and 8×12; full, short rows, short columns, both, and 1×1 tiles;
both modes; kc = 37, 1 and 0. Checked by hand, then reverted: ignoring `accumulate`,
writing all NR columns, writing all MR rows and skipping step 0 each fail the tests.

**Verification:** standard checks

**Dependencies:** Task 16

**Files:** `src/matmul/packed.rs`, `src/matmul/mod.rs`

**Scope:** Small

## Task 18: `packed` variant — blocking loops

**Description:** The five BLIS loops: jc over NC; pc over KC (pack B); ic over MC
(pack A); jr over NR; ir over MR, calling the microkernel. Pack buffers are allocated
once per call, outside the loops. The loop function is generic over the microkernel
and MR/NR so `neon` can reuse it. MC, KC and NC are constants, and the doc comment
derives them from the cache sizes. Registered with `max_size: 2048`.

**Acceptance criteria:**
- [x] Passes the correctness suite.
- [x] Criterion and report against `tiled` are recorded, with a perf-log row.
- [x] No allocation inside the loops (checked by review).

Implemented; left uncommitted for review as requested. `packed` is registered with
`max_size: 2048` and is now the default. Shared `blocked::<MR, NR>` loops take a
`Microkernel` function; the scalar variant uses 4×8 tiles, MC = KC = 128 and NC = 1024.
Two buffers are allocated before the loops and reused for every block. The module
doc derives the cache sizes. Zero k overwrites C with zeros; empty m/n returns after
shape validation. Removed the temporary `dead_code` expectations on `pack`/`packed`.

RED first: the registry and block-boundary tests failed before registration. New
f64-oracle cases cover full blocks, partial blocks in all dimensions and three
k-blocks. A unit test also runs 6×10 register tiles (neither divides MC/NC) across
all block boundaries. Workspace tests with all features, release correctness
(including 1024³), workspace build, clippy and workspace `cargo fmt --check` pass.

Criterion saved `task18-before` for `tiled` before editing, then measured both
variants with `--baseline-lenient task18-before`. Same-run results at 1024³:
25.6 → 48.1 GFLOP/s. `report --quick` and a full `--variant tiled,packed` report
pass; full report gives 25.2 → 48.3 GFLOP/s at 1024³ and 47.6 at 2048³.
`stem` regresses (35.1 → 24.5); `mid` is tied. Results and tradeoffs are recorded
in `docs/kernels/perf-log.md`, report `20261212T114625Z-85d41f7-dirty`.

**Verification:** standard checks; criterion compare; `report -- --quick`

**Dependencies:** Task 17

**Files:** `src/matmul/packed.rs`, `src/matmul/mod.rs`, `docs/kernels/perf-log.md`

**Scope:** Small

### Checkpoint 5: Packed
- [x] `packed` is correct and measured; the structure is ready for a SIMD microkernel.
- [x] Review with Felix.

Checkpoint audit (2026-12-12): no blocking kernel defects found. Reviewed panel
slicing, padded edge blocks, first-pc overwrite versus later accumulation, zero/empty
shapes, and buffer allocation outside every blocking loop. The shared loop accepts
MR/NR and a microkernel function; its 6×10 test crosses blocks whose dimensions do
not divide that register tile. Default 4×8 tiles have f64-oracle coverage across
MC/KC/NC boundaries and the full release correctness suite.

The full Task 18 report remains the performance record: 48.3 GFLOP/s at 1024³,
1.92× `tiled`, with the `stem` regression explicitly logged. A fresh quick run was
noisy (`packed` stem 11.2 versus the logged 24.5 GFLOP/s); a targeted variant repeat,
`20261212T115102Z-85d41f7-dirty`, gave 24.1 on stem and 47.8 at 1024³. Do not treat
quick-run fluctuations as a new tuning result. The ≥50% peak milestone belongs to
`packed` plus NEON, not to this scalar step; it remains for Tasks 19–20. Technical
review passes; Felix signed off.

---

## Phase 6: SIMD

## Task 19: `neon` microkernel

**Description:** `src/matmul/neon.rs` (`cfg(target_arch = "aarch64")`) adds an 8×12
microkernel:
- 24 `float32x4_t` accumulators, with A broadcast via `vfmaq_laneq_f32`, so 29 of
  the 32 vector registers are in use;
- it reads the same packed layout;
- edge tiles go through a small stack tile.

The `neon` variant reuses the `packed` loops with this microkernel. Every `unsafe`
block has a `// SAFETY:` comment. The doc comment explains the register budget and
why 24 independent accumulators hide FMA latency.

**Acceptance criteria:**
- [x] The microkernel matches the scalar one on full and edge tiles (unit tests).
- [x] The `neon` variant passes the correctness suite and is registered behind
      `#[cfg(target_arch = "aarch64")]`.
- [x] Criterion and report against `packed` are recorded, with a perf-log row.

Implemented; left uncommitted for review. `neon.rs` (`mod neon` and its registry entry
are `#[cfg(target_arch = "aarch64")]`, `max_size: 2048`) calls `packed::blocked::<8, 12>`
with an 8 × 12 microkernel, so it is the default on aarch64. Each k step loads the A
column with `vld1q_f32` (2 vectors) and the B row (3 vectors), then does 24
`vfmaq_laneq_f32` into a `[[float32x4_t; 3]; 8]` tile. Full tiles are stored straight
to C (`vld1q`/`vaddq`/`vst1q` when accumulating). Edge tiles are stored to a stack
`[[f32; 12]; 8]` and written back by `packed::write_tile`, which the scalar kernel
now shares. Every `unsafe` block has a `// SAFETY:` comment. The intrinsics are
`#[target_feature(enable = "neon")]` fns, and the baseline target feature doesn't make
calling them safe, so a `const` assert that `cfg!(target_feature = "neon")` holds
backs those comments. The doc comment covers the register budget (24 + 2 + 3 = 29 of
32) and the latency/throughput argument (about 16 FMAs in flight needed, 24
independent chains).

Tests: `packed::tests::check_tile` (f64 oracle, NaN guard band around the tile) is
now shared. The NEON tests run every tile from 1 × 1 to 8 × 12, overwrite and
accumulate, kc = 37, 1 and 0, plus panics for oversized tiles, mismatched panels and
a too-short C. RED first: all 8 failed against a `todo!()` stub. Checked by hand, then
reverted: ignoring `accumulate` on full tiles and using the wrong FMA lane each fail
them. The block-boundary integration test now runs every variant built on the packed
loops (`packed`, `neon`); a new aarch64-only test checks `neon` is the default. The
correctness suite in debug and release (incl. 1024³), the `trace` feature tests,
workspace fmt and workspace clippy (`-D warnings`) pass. `cargo asm`: the microkernel
is inlined into `neon::matmul`; its inner loop is `ldp q` ×2, `ldr q`, 24 ×
`fmla.4s vN, vB, vA[lane]`, no spills.

Criterion (same run, baseline `task19`, load average 11–13): 1024³ 49.9 → 105.6
GFLOP/s, about 2× on every shape. Full `--variant packed,neon` report
`20261212T122301Z-85d41f7-dirty`: `neon` 107.9 GFLOP/s at 1024³ (83.3% of 129.6),
106.5 at 2048³, against `matrixmultiply` 112.5. Model-like shapes trail
`matrixmultiply` more (stem 48.5 vs 74.6). `report --quick` passes (7.7 s). Perf-log
row and notes added; the `packed.rs` doc now gives the 6 KiB B micro-panel for NR = 12.
The README's asm table could get a `fmla.4s` row; it isn't in this task's file list,
so it is left for review.

**Verification:** standard checks; criterion compare; `report -- --quick`

**Dependencies:** Checkpoint 5

**Files:** `src/matmul/neon.rs`, `src/matmul/packed.rs`, `src/matmul/mod.rs`,
`docs/kernels/perf-log.md`

**Scope:** Medium

## Task 20: `neon` tuning

**Description:** Tune for the M3 Pro, one change at a time, each measured with
criterion and recorded in the perf log whether it was kept or reverted:
- KC, MC and NC;
- unrolling the k loop by 4;
- packing-buffer alignment.

The goal is ≥ 50% of single-thread SIMD peak at 1024³, compared with
`matrixmultiply`.

**Acceptance criteria:**
- [x] Every attempt is in the perf log, with its result.
- [x] Final `neon` 1024³ result against the 50% target and `matrixmultiply` is recorded
      (meeting the target is not a gate).

Implemented; left uncommitted for review as requested. `blocked` now takes a `Blocks {
mc, kc, nc }` argument, so `packed` keeps 128 × 128 × 1024 and `neon` gets its own
128 × 1024 × 2040, derived in `neon.rs`'s module doc. Five attempts, one change each:
KC (kept, 1024), MC (no effect, stays 128), NC (kept, 2040 = 170 × NR, so n = 1024 is one
block), k-unroll by 2 and 4 (no gain, reverted) and pack-buffer alignment (no effect,
reverted). A temporary interleaved A/B example screened candidates, because plain runs
drifted up to 10% under load average 5–8. Kept changes were confirmed with criterion
in the same run, against the old blocks: 1024³ 105.4 → 110.9, 512³ 103.6 → 107.7,
mid +4%, deep +3%. Full report `20261214T142520Z-2d811ce-dirty`: `neon` 110.3 GFLOP/s at
1024³ = 85.1% of the 129.7 peak; `matrixmultiply` is at 113.2, and at 2048³ `neon` is
ahead, 111.1 vs 105.6. The model shapes still trail `matrixmultiply` by 15–30%; notes
in the perf log.

The full report caught a regression that the `neon`-only criterion runs missed. After
the `Blocks` refactor, the release binary inlined `microkernel_scalar` into
`packed::matmul` without vectorising it, and `packed` fell from 48 to 11.8 GFLOP/s.
It is now `#[inline(never)]`, and `packed` is back at 48.4. The boundary test gained
three shapes that cross `neon`'s KC and NC (129×1025×13, 9×2049×13, 9×3×2041).
Checked by hand, then reverted: breaking accumulation only for KC ≥ 1000, and stopping
the jc loop at 2040, each fail it for `neon` only. Standard checks, release tests,
workspace tests with all features and workspace clippy pass. `report --quick` takes
~7 s.

**Verification:** standard checks; criterion compare per attempt; full `report`

**Dependencies:** Task 19

**Files:** `src/matmul/neon.rs`, `src/matmul/packed.rs`, `docs/kernels/perf-log.md`

**Scope:** Small

### Checkpoint 6: SIMD
- [x] `neon` is correct; the perf log shows the tuning history and the % of peak.
- [x] Review with Felix. (Signed off 2026-12-17.)

Checkpoint audit (2026-12-17, clean tree at `a268f58`; done after Tasks 21–22, which
started before this sign-off). No code changes.

- **Correct.** Debug suite: 87 unit + 13 integration tests pass (1024³ ignored).
  Release with all features: 87 + 14 + the trace test pass, 1024³ included. The `neon`
  coverage is 8 microkernel unit tests: every tile from 1 × 1 to 8 × 12, overwrite and
  accumulate, kc = 37 / 1 / 0, and three panic cases. On top of those come the
  f64-oracle suite over every variant and `packed_loops_match_reference_across_block_boundaries`,
  which crosses `neon`'s KC = 1024 and NC = 2040. `neon_is_the_fastest_single_threaded_variant_on_aarch64`
  checks the registry. Each of the 5 `unsafe` blocks in `neon.rs` has a `// SAFETY:`
  comment, backed by the compile-time NEON assert. `cargo fmt --check` and
  clippy (`--all-targets --all-features -D warnings`) are clean.
- **Perf log.** It has the `neon` rows for Task 19 (untuned, 107.9 GFLOP/s = 83.3% at
  1024³) and Task 20 (tuned, 110.3 = 85.1%), plus the five tuning attempts (KC, MC,
  NC, k-unroll, alignment) with tables and kept/reverted status. It also covers the
  `packed` inlining regression and its fix, and the comparison with `matrixmultiply`
  (97% at 1024³, ahead at 2048³; model shapes 15–30% behind).
- **Fresh check.** `report --quick --variant packed,neon`, report
  `20261217T185602Z-a268f58`, load average ~3.3–4.2, 5.2 s. `neon` at 1024³: 114.0
  GFLOP/s. That reads as 98.3% of this run's peak, but the peak probe came in low
  (115.9 GFLOP/s), so against the logged 129.7 it is 87.9%. It is 1.05× `matrixmultiply`
  (108.4) and 2.4× `packed` (46.7). Model shapes match the log: stem 53.2 vs 77.3,
  mid 74.6 vs 95.6, pointwise 87.7 vs 103.0, deep 65.0 vs 78.9 (`neon` vs
  `matrixmultiply`). Milestone: ≥ 50% target and 75% stretch both met at 1024³.
- **README asm section fixed (after Felix's OK).** The table mixed standard ARM syntax
  (`fmla v0.4s, …`, `ld1 {v1.4s}`) with the Apple syntax `cargo asm` prints on
  macOS. It also lacked the by-element `fmla.4s vN, vB, vA[lane]` that `neon` emits.
  Now the table is all in macOS syntax, checked against `cargo asm` and against
  `objdump` of hand-assembled instructions, with a note on the Linux syntax. The
  by-element row comes first. There is a new `cargo asm` command for
  `kernels::matmul::neon::microkernel`, which is now its own symbol and no longer
  inlined into `neon::matmul` as Task 19 recorded. The section also shows the real
  inner loop and explains why the by-element form saves 8 `dup`s per k step.
- Not a regression, but known: the model shapes trail `matrixmultiply`. The perf log
  points to per-call packing/allocation and the edge-tile stack path; both are out of
  scope for this milestone.

---

## Phase 7: Threads

## Task 21: `parallel` variant and thread-count plumbing

**Description:**
- **Variant.** `parallel` uses `rayon` to run the ic (MC) blocks inside each pc
  iteration in parallel. Each worker has its own packed-A buffer; packed B is
  shared. Registered with `threaded: true`.
- **Report.** `--threads 1,2,4,6,12` builds one `rayon::ThreadPool` per count and runs
  threaded variants in it. A `speedup` column compares each count with 1 thread.

**Acceptance criteria:**
- [x] Passes the correctness suite under the default pool.
- [x] The report shows speedups for 1–12 threads; non-threaded variants run only at
      1 thread.
- [x] Perf-log row recorded.

Implemented; left uncommitted for review as requested. Started before Felix signed off
Checkpoint 6. `parallel.rs` has its own `blocked_parallel` loops with the `neon` kernel
and blocks (`packed`'s scalar ones off aarch64). `neon`'s `MR`/`NR`/`BLOCKS`/`microkernel`
and `packed`'s constants are now `pub(super)`. For each jc/pc step, B is packed once,
serially. Then `par_chunks_mut` pairs each MC-row slice of C with its own packed-A
buffer, so the code needs no `unsafe` and no locks. The buffers are allocated once per
call, m × KC floats in total. That is one buffer per ic block, not per worker, because
rayon doesn't say which worker runs which block. `blocked` is left untouched instead of
shared, so `neon`'s codegen can't regress (see Task 20's inlining surprise); the
jr/ir loops are duplicated (~15 lines). Registered last with `threaded: true`, so it is
now `matmul()`'s default. `kernels` gains `rayon` as a normal dependency (the spec lists
it), so `cargo tree -e normal` now shows rayon only.

RED first: a unit test runs `parallel` in pools of 1, 2 and 5 threads and checks it
against `neon` bit for bit (same FMAs in the same order). Its shapes cross MC, KC and
NC. It failed against a `todo!()` stub. The registry tests now check that `parallel` is
the default and `neon` the last single-threaded variant. The block-boundary test also
runs `parallel`. Checked by hand, then reverted: breaking accumulation for the second
k-block fails the bitwise test. Debug and release suites (incl. 1024³), workspace tests
with all features, workspace fmt, workspace clippy and build pass. Criterion lists 9
`/parallel/` cases (on the global pool).

Report: `--threads 1,6,12` (default 1, 2, 4, 6, 12; sorted, deduped; 0 or junk is
rejected). It builds one `ThreadPool` per count and runs threaded variants in it. The
new `threads` and `speedup` columns are in stdout, the summary and JSON, and perf-log
rows are labelled `parallel ×N`. % of peak and the roofline use the SIMD peak at the
row's own thread count, as the spec says, so the peak table now covers every
`--threads` count as well as 6 and 12. `measure` takes a `Row` (variant, reference,
threads). Full `--variant neon,parallel` report `20261214T163844Z-50f9245-dirty`
(35 s, load average ~6–7): 1024³ 111.3 → 400.6 / 482.9 GFLOP/s at 6 / 12 threads
(3.60× / 4.34×); 2048³ 4.80× / 5.55×. 1024 rows are only 8 ic blocks, which caps 6
threads at 4×. The model shapes (m ≤ 128) are one block and don't scale. Both are left
for Task 22. `report --quick --variant neon,parallel --threads 1,6,12` takes ~7 s.
README: the `--threads` command and flag, how threaded rows and `speedup` read, and
the `cargo tree` comment.

**Verification:** standard checks; `report -- --quick --variant neon,parallel --threads 1,6,12`

**Dependencies:** Checkpoint 6

**Files:** `src/matmul/parallel.rs`, `src/matmul/mod.rs`, `examples/report.rs`,
`docs/kernels/perf-log.md`

**Scope:** Medium

## Task 22: Scaling study

**Description:** Measure 1, 2, 4, 6 and 12 threads at 1024³ and 2048³. Investigate,
one change at a time:
- how finely the work is split (ic only vs a 2D ic × jc split);
- false sharing on C tiles;
- whether 12 threads (with E-cores) beats 6.

Record the findings and the final scaling table in the perf log's notes.

**Acceptance criteria:**
- [x] Scaling table recorded; 6-thread speedup compared with the ≥ 4.5× target.
- [x] Every change that was tried is recorded, kept or reverted.

Implemented; left uncommitted for review, like Tasks 20–21. Only `parallel.rs` changed.
There are two kept changes, screened one at a time with a scratch interleaved harness
(not committed):
- **Thread-aware ic blocks.** `block_rows` gives each thread at least 2 equal blocks
  (MC ≤ 128), never under `MIN_BLOCK_FLOPS` = 4 MFLOP per jc/pc step.
- **Parallel B packing.** B is packed in parallel whenever a step has more than one
  block.

Tried and recorded but not kept:
- fixed MC 64/32, and one block per thread;
- a 2D ic × jc split. It doubles `stem` but loses on pointwise and deep. It ties on
  square shapes. Doing it soundly would need a raw-pointer C in `packed::Microkernel`,
  so it is flagged for review;
- 1/2 MFLOP thresholds.

No false sharing was measurable, with NR-rounded or line-aligned column boundaries
alike. The threshold came from criterion. After the first two changes, the 12-thread
global pool showed 64³ −73%, stem −54% and pointwise −51%, which the best-of-burst
harness had hidden. 4 MFLOP is the only threshold never slower than one thread.

Results:
- Criterion against Task 21 (12 threads): 512³ +49%, 1024³ +52%, mid +32%, deep
  +12%, small shapes unchanged.
- Report `20261215T125741Z-771a0f3-dirty` (load average 9–10): 6 threads 4.59× at
  1024³ (was 3.60×) and 5.22× at 2048³ (was 4.80×), so the ≥ 4.5× target is met.
  12 threads: 5.15× and 6.18×.
- 12 threads beat 6 only at 1024³ and above. They lose on 512³ and the model shapes.

Tests:
- `block_rows` and `min_block_rows` unit tests, failing first against `todo!()` / a
  missing function.
- The bitwise test gained 300³, whose split depends on the thread count.
- Checked by hand, then reverted: dropping `jc` from the parallel B-pack offset, and
  ignoring the minimum. Each fails a test.
- Debug and release suites, workspace tests with all features, fmt, clippy and build
  pass.

**Verification:** standard checks; full `report`

**Dependencies:** Task 21

**Files:** `src/matmul/parallel.rs`, `docs/kernels/perf-log.md`

**Scope:** Small

### Checkpoint 7: Done
- [x] The spec's milestone table is filled in from the perf log (actual against
      expected).
- [x] All spec success criteria are met; `cargo test --workspace` passes.
- [x] `SPEC.md` status set to done, with a short outcome section.
- [x] Review with Felix. (Signed off 2026-12-17.)

Checkpoint audit (2026-12-17, `a268f58` plus the uncommitted README asm fix; no code
changes). `cargo test --workspace` passes. Walk-through of the success criteria:

1. **Pass.** I re-ran the off-by-one check by hand: `0..d.k.saturating_sub(1)` in
   `naive` fails the edge-shape and random-shape suites with a readable message, e.g.
   ``variant `naive` at m×k×n = 1×1×1: … worst C[0, 0] = 0, expected 0.329…``.
   Then I restored the file with `git checkout`.
2. **Pass.** No change since Checkpoint 3, which proved it with a one-line `extra`
   variant. Tasks 18–21 added `packed`, `neon` and `parallel` with no test or bench
   edits beyond new invariants. `parallel` also needed the `--threads` plumbing for
   `threaded`, which the spec asks for.
3. **Pass.** The full `report --quick` takes 9 s including Cargo. It has the header
   (M3 Pro, 6 + 6, 128 KiB / 16 MiB, rustc, release, commit + dirty), the peak and
   thread tables, bandwidth L1 → L2 → DRAM (162 → 104 → 73 GB/s), all 6 variants
   (`parallel` at 1, 2, 4, 6 and 12 threads) and both references. It wrote
   `results.json`, which parses, and `summary.md`.
4. **Pass.** `--list` shows 65 benches; `task22-before` baselines and `change/` dirs
   exist under `target/criterion`.
5. **Pass.** The trace example writes 24 `matmul` events (12 B/E pairs) inside 6
   `forward` events, with `variant, m, k, n` args. `cargo tree -e normal` shows only
   `rayon`. `span_overhead/{direct,no_subscriber,registry}` exist.
6. **Pass, load-sensitive.** SIMD peak 115–119 GFLOP/s, inside the 30–300 range.
   1 → 6 thread FMA scaling over 4 runs: 4.88×, 5.24×, 4.91×, 5.18×. These ran on
   battery, with an unrelated `dns_query_parse` at 100% of one core and load average
   3–5. Earlier quiet runs gave 5.12–5.31× (Checkpoints 2 and 3).
7. **Pass.** `cargo fmt --check`, kernels clippy and workspace clippy
   (`--all-targets --all-features -D warnings`) are clean. The README covers every tool.

The milestone table in `SPEC.md` uses the logged full reports. The same conditions
lowered `parallel`'s fresh 6-thread speedups: two full `--variant parallel --threads 1,6`
reports gave 4.01× / 3.99× at 1024³ and 4.47× / 4.61× at 2048³ (logged: 4.59× /
5.22×). HEAD's `parallel.rs` is identical to the Task 22 tree that was measured. The
spec's Outcome section records the caveat and the command to confirm on mains power.

Felix signed off on Checkpoints 1, 2 and 7 on 2026-12-17. All tasks and checkpoints are
complete.
