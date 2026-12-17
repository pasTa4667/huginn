# Spec: `kernels` crate — matmul and performance measurement

Status: **Done** (2026-12-17, commit `a268f58`). Plan: [tasks/plan.md](tasks/plan.md),
tasks: [tasks/todo.md](tasks/todo.md), results: [docs/kernels/perf-log.md](docs/kernels/perf-log.md).

## Outcome

All 22 tasks are delivered, and success criteria 1–7 pass. Criterion 6 is
load-sensitive; see below.

- **Single thread.** The ladder runs from `naive` at 2.8 GFLOP/s (512³) to `neon` at
  110.3 GFLOP/s at 1024³. That is 85.1% of the measured FMA peak and 97% of
  `matrixmultiply`, and `neon` is ahead of it at 2048³. Accelerate (AMX, reference
  only) reaches 430–1590 GFLOP/s, above the NEON peak.
- **Threads.** `parallel` scales 4.59× at 1024³ and 5.22× at 2048³ on 6 threads, and
  5.15× / 6.18× on 12 (mixed P/E). 12 threads beat 6 only at 1024³ and above.
- **Infrastructure.** Every variant is checked against the f64 oracle under the rigorous
  bound. criterion handles A/B runs. The report covers peaks, bandwidth, roofline,
  threads and JSON. There are the perf log, `trace` spans for Perfetto, and a
  profiling and assembly guide in `crates/kernels/README.md`.
- **Deviations.** `tests/trace.rs` tests the `trace` feature. With `parallel`, `kernels`
  gained `rayon` as its only normal dependency. Reference variants live in
  `support/reference.rs`, shared by the bench and the report.
- **Measurement caveat.** Checkpoint 7's re-check (2026-12-17) ran on battery, with an
  unrelated process at 100% of one core. It measured a SIMD peak of 115–119 GFLOP/s
  (logged: 126–130) and FMA scaling of 4.88–5.24× from 1 to 6 threads. `parallel`
  reached 4.0× at 1024³ and 4.5–4.6× at 2048³ on 6 threads. Those conditions break
  the README's noise checklist, so the numbers here come from the logged full reports.
  To confirm on mains power with other apps closed:
  `cargo run -p kernels --release --example report -- --variant parallel --threads 1,6`.
- **Left for the `vision` spec:**
  - the model-like shapes trail `matrixmultiply` by 15–30% on one thread (per-call
    allocation and packing, edge tiles through the stack path);
  - a 2D ic × jc split doubles `stem` on 6 threads, but needs a raw-pointer C in
    `packed::Microkernel`;
  - the thread count per call: on the 12-thread global pool, shapes below 1024³ run
    faster on 6 threads.

## Context

Huginn is a learning playground. The longer-term goal is a tiny vehicle model with
a classification head and a mask head. It is trained in PyTorch and runs on hand-written
Rust kernels. ONNX Runtime stays the production baseline, and the Rust engine
has to match or beat it. Capability map; each later module gets its own spec:

| Module id | Responsibility | Depends on |
|---|---|---|
| `kernels` | CPU compute kernels (matmul, later conv, activations, int8) plus measurement tooling | — |
| `vision` | Hard-coded tiny model: safetensors weights, forward pass, per-layer timings | `kernels` |
| `huginn-core` (exists) | PyO3 bindings, adds `huginn_core.vision` | `vision` |

Build order: `kernels` → `vision` → `huginn-core`. **This spec covers only `kernels`,
milestone 1: f32 matmul and the measurement infrastructure.**

## Objective

Learn how fast CPU kernels are built. Take f32 matrix multiplication from a naive
triple loop to near hardware peak, and measure every step. The measurement
infrastructure is reused for every later kernel.

Roles: the agent writes everything. Felix reviews each step and may take any step
over by hand. The Rust work is therefore delivered in small, single-concept steps
(see Delivery).

Measurement answers six questions:

| Question | Tool | Where |
|---|---|---|
| Is it correct? | Every variant compared with an f64 reference under a rigorous error bound | `tests/matmul.rs` |
| Did my change help? | criterion: statistical A/B with saved baselines | `benches/matmul.rs` |
| How fast *could* it be? | Measured FMA peak and memory bandwidth on this machine; % of peak, roofline bound | `src/measure/peak.rs` |
| How do variants compare, and over time? | `report`: scoreboard plus JSON; committed perf log | `examples/report.rs`, `docs/kernels/perf-log.md` |
| Where does the time go inside a kernel? | `samply` (sampling profiler), `cargo-show-asm` (did it vectorise?) | `crates/kernels/README.md` how-to |
| What happens at runtime in a bigger program? | `tracing` spans behind feature `trace`, viewed as a Perfetto timeline | `src/matmul/mod.rs`, `examples/trace.rs` |

Key metrics:
- **GFLOP/s** = 2·m·k·n / median seconds.
- **% of peak** is measured against this machine's SIMD FMA peak at the same thread count.
- **Arithmetic intensity** = FLOPs / compulsory bytes, where compulsory bytes =
  4·(mk + kn + mn).
- **Roofline bound** = min(peak, intensity × bandwidth). It says whether a shape is
  compute- or memory-bound.
- **Thread scaling** = speedup over 1 thread at 1, 2, 4, 6 and 12 threads.

Dev machine: Apple M3 Pro, 6 performance + 6 efficiency cores, P-core L1d 128 KiB,
shared L2 16 MiB. Rough expectation is about 130 GFLOP/s f32 FMA peak per P-core
(4 FMA pipes × 4 lanes × 2 × ~4 GHz). The measured value is what counts.

## Tech Stack

- Rust 2024 edition, toolchain 1.97. The crate joins the existing workspace (`crates/*`).
- SIMD with `std::arch::aarch64` NEON intrinsics (stable). Other architectures
  get scalar variants only (Decision 3).
- New workspace dependencies:

  | Crate | Use | Kind |
  |---|---|---|
  | `criterion` | statistical benchmarks, baselines, FLOP throughput | dev |
  | `matrixmultiply` | baseline: well-tuned pure-Rust BLIS-style sgemm | dev |
  | `tracing` | spans on public kernel entry points | optional, feature `trace` |
  | `tracing-subscriber`, `tracing-chrome` | `trace` example writes a Perfetto-viewable `trace.json` | dev |

  Existing workspace dependencies: `rayon` (parallel variant), `serde_json` (report
  JSON via `json!`), `anyhow` (report I/O).
- Accelerate `cblas_sgemm` is called through a short `extern "C"` block and appears as
  a **reference column on macOS only** in the report. It uses Apple's AMX coprocessor,
  so it can exceed NEON peak. It shows what the hardware can do; it is not a target
  and is never used by the library.
- A new workspace profile `[profile.profiling]` (inherits `release`,
  `debug = true`) gives profilers symbols without changing codegen.
- `kernels` is not a dependency of `huginn-core`, so the Docker image and the Python
  package stay unchanged.

## Commands

```sh
# Correctness
cargo test -p kernels
cargo test -p kernels --release              # includes the large-shape tests

# Did my change help? (criterion A/B)
cargo bench -p kernels --bench matmul -- --save-baseline before
cargo bench -p kernels --bench matmul -- --baseline before
cargo bench -p kernels --bench matmul -- tiled/1024   # filter by variant/shape

# Scoreboard: peak, bandwidth, variants × shapes × threads, % of peak
cargo run -p kernels --release --example report
cargo run -p kernels --release --example report -- --quick --variant tiled --threads 1,6
cargo run -p kernels --release --example report -- --peak-only

# Runtime timeline (open trace.json at https://ui.perfetto.dev)
cargo run -p kernels --release --features trace --example trace

# Profiling (optional tools: cargo install samply cargo-show-asm)
cargo build -p kernels --profile profiling --example report
samply record target/profiling/examples/report --quick --variant tiled
cargo asm -p kernels --lib "kernels::matmul::tiled::matmul"

# Lint
cargo fmt --check
cargo clippy -p kernels --all-targets --all-features -- -D warnings
cargo tree -p kernels -e normal       # without `trace`: no tracing dependency
```

## Project Structure

```
crates/kernels/
├── Cargo.toml           features: trace = ["dep:tracing"]
├── README.md            how to measure: commands, tools, reading the report
├── src/
│   ├── lib.rs
│   ├── matmul/
│   │   ├── mod.rs       Dims, MatmulFn, VARIANTS registry, matmul() entry point (+ span)
│   │   ├── naive.rs     one file per variant: reordered.rs, tiled.rs, packed.rs, ...
│   │   └── pack.rs      A/B packing shared by packed and neon
│   └── measure/
│       ├── mod.rs       shapes, FLOPs, intensity, roofline, seeded inputs, report id
│       ├── timing.rs    timing loop and sample stats (median, percentiles)
│       ├── peak.rs      FMA throughput (scalar and SIMD) and memory bandwidth probes
│       └── machine.rs   CPU, core counts, caches, rustc, git commit, target features
├── tests/
│   └── matmul.rs        every registered variant vs the f64 reference
├── benches/
│   └── matmul.rs        criterion: variant × shape, plus the matrixmultiply baseline
├── support/
│   └── reference.rs     matrixmultiply and Accelerate references + sanity check; included
│                        via #[path] by benches and examples, not part of the library
└── examples/
    ├── report.rs        stdout table + data/kernels/reports/<id>/{results.json,summary.md}
    └── trace.rs         model-like matmul sequence under a tracing-chrome layer
docs/kernels/perf-log.md committed history: one row per notable result
```

### Variant registry

Every implementation has the same signature and is listed once. Tests, benches and the
report all iterate over the list, so a new variant is tested, benchmarked and reported
as soon as it is added. `matmul()` dispatches to the last (fastest) entry available
on the target. The variant names below are the intended ladder:

| Variant | Step | Teaches |
|---|---|---|
| `naive` | i-j-k triple loop | baseline |
| `reordered` | i-k-j loop order | memory access patterns, auto-vectorisation |
| `tiled` | cache blocking | L1/L2 reuse |
| `packed` | packed A/B panels, scalar register-tiled microkernel | data layout, register blocking |
| `neon` | NEON FMA microkernel (aarch64) | SIMD, FMA latency vs throughput |
| `parallel` | `rayon` over macro tiles | scaling, P- vs E-cores, false sharing |

`packed` separates the portable parts (blocking loops, packing, edge handling) from
the **microkernel**, the small inner function that computes one register tile of C.
`neon` replaces only the microkernel. A later x86 AVX2 microkernel plugs into the
same place, so the CPU-specific code stays a few dozen lines per architecture.

### Shapes

- **Square:** 64, 128, 256, 512, 1024 (2048 only in the full report). Each variant has a
  size cap so `naive` doesn't run for minutes.
- **Model-like:** convolutions written as im2col matmuls (M = output channels,
  K = input channels × kernel area, N = output pixels). These are illustrative and
  get revised once the `vision` model is designed:

  | Name | Layer | m × k × n |
  |---|---|---|
  | `stem` | 3×3 conv, 3→16 at 112×112 | 16 × 27 × 12544 |
  | `mid` | 3×3 conv, 16→32 at 56×56 | 32 × 144 × 3136 |
  | `pointwise` | 1×1 conv, 64→128 at 14×14 | 128 × 64 × 196 |
  | `deep` | 3×3 conv, 128→128 at 7×7 | 128 × 1152 × 49 |

### Report

1. **Header:** machine info, git commit (with a dirty flag), rustc version, build profile.
2. **Peaks:** scalar and SIMD FMA GFLOP/s at 1, 6 and 12 threads. Memory bandwidth by
   working-set size (64 KiB, 1 MiB, 8 MiB, 64 MiB, 512 MiB), which shows the L1, L2 and
   DRAM levels.
3. **Results:** a table per variant × shape × thread count with median, p10 and p90
   time (thread counts above 1 only for variants marked `threaded`), GFLOP/s, % of peak, roofline bound and speedup over 1 thread. It includes the
   `matrixmultiply` and Accelerate reference rows.
4. **Perf-log rows:** markdown rows ready to paste into `docs/kernels/perf-log.md`,
   each with the report id, so the full local JSON can be found again.

Timing method:
- Buffers are allocated once, and inputs and outputs pass through
  `std::hint::black_box`.
- Warm up for at least 100 ms. Each sample repeats the call until it takes at least
  10 ms. Take 15 samples and report the median.
- Thread counts are set with a `rayon::ThreadPool` per count.
- macOS can't pin threads to P-cores, so 12 threads mix P- and E-cores. The report says
  so rather than hiding it.

Output goes to `data/kernels/reports/<UTC timestamp>-<short commit>/` (gitignored, like
the other artifacts). Only `perf-log.md` is committed.

### Tracing

With feature `trace`, `matmul()` gets a `trace`-level span with fields
`variant`, `m`, `k` and `n`. Spans only go on public entry points, never inside
loops, and variants never carry spans. The `trace` example runs the model-like
shapes in sequence and writes `trace.json`. A criterion case measures span overhead
on an 8×8×8 matmul with and without a subscriber, so the cost of instrumentation is
known and not guessed. Per-layer timing tables belong to the `vision` spec.

## Code Style

Follow the tokenizer crate: workspace-inherited package fields and dependencies,
default `rustfmt`, clippy clean, `anyhow` only for fallible I/O (report). Kernels
panic on shape mismatch: a mismatch is a programmer error, like an out-of-bounds
slice index. Every `unsafe` block gets a `// SAFETY:` comment, and a test covers its
edge shapes.

```rust
/// Matrix dimensions: A is m×k, B is k×n, C is m×n; all row-major and contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

impl Dims {
    pub fn flops(self) -> f64 {
        2.0 * (self.m * self.k * self.n) as f64
    }

    pub fn check(self, a: &[f32], b: &[f32], c: &[f32]) {
        assert_eq!(a.len(), self.m * self.k, "A must be m×k");
        assert_eq!(b.len(), self.k * self.n, "B must be k×n");
        assert_eq!(c.len(), self.m * self.n, "C must be m×n");
    }
}

/// C = A·B. Overwrites C. Every variant has this signature.
pub type MatmulFn = fn(a: &[f32], b: &[f32], c: &mut [f32], dims: Dims);

pub struct Variant {
    pub name: &'static str,
    pub run: MatmulFn,
    /// Largest square size the report and benches run, so slow variants stay quick.
    pub max_size: usize,
    /// Uses the current rayon pool; the report runs it at several thread counts.
    pub threaded: bool,
}

/// Every implementation, slowest first. Tests, benches and the report iterate this list.
pub const VARIANTS: &[Variant] = &[
    Variant { name: "naive", run: naive::matmul, max_size: 512, threaded: false },
];

/// Reference variant: one dot product per output element. Slow on purpose.
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    d.check(a, b, c);
    for i in 0..d.m {
        for j in 0..d.n {
            let mut sum = 0.0;
            for p in 0..d.k {
                sum += a[i * d.k + p] * b[p * d.n + j];
            }
            c[i * d.n + j] = sum;
        }
    }
}
```

## Testing Strategy

- **Oracle:** an f64 reference computed in the test, not the `naive` variant.
- **Error bound:** each element is checked against the deterministic float error bound
  `|c − ref| ≤ 2·k·ε·Σₚ|aᵢₚ|·|bₚⱼ|` (ε = `f32::EPSILON`). The bound is rigorous, so it
  is never flaky and never needs tuning.
- **Every registered variant runs on:**
  - edge shapes: m, k, n drawn from {1, 2, 3, 7, 8, 15, 16, 17, 31, 33, 64, 65, 127},
    including tile-boundary sizes;
  - `k = 0` (C must become all zeros) and `m = 0` / `n = 0` (no-op);
  - 50 seeded random shapes up to 300;
  - 1024³ in release mode only (`#[cfg_attr(debug_assertions, ignore)]`).
- **C is pre-filled with NaN,** so a variant that accumulates instead of overwriting fails.
- **Shape mismatches panic** (`#[should_panic]`, one test per argument).
- **Seeded inputs** in [−1, 1] come from an in-crate xorshift generator, with no `rand`
  dependency.
- **Measurement helpers** are unit-tested on synthetic data: median and percentiles,
  FLOPs, intensity and roofline arithmetic, report id format.
- **Peak probes are sanity-checked by the report, not unit tests.** It warns if
  single-thread SIMD peak is outside 30–300 GFLOP/s, which usually means the probe
  is latency-bound or was optimised away.
- No coverage quota. `cargo test` for the whole workspace keeps passing.

## Boundaries

- **Always:**
  - register every variant and pass the correctness suite before benchmarking it;
  - time only release builds;
  - record perf numbers together with commit and machine;
  - keep variants free of tracing and allocation in hot loops;
  - deliver Rust work in steps as described under Delivery, and stop for review after
    each step.
- **Ask first:**
  - dependencies beyond the table above;
  - global `rustflags` or `target-cpu=native`;
  - changes to `Dims` or `MatmulFn`;
  - exposing kernels to Python;
  - changing workspace profiles other than adding `profiling`.
- **Never:**
  - bundle several concepts into one step;
  - loosen the error bound to make a variant pass;
  - call BLAS or Accelerate from the library;
  - commit generated reports;
  - quote timings from debug builds.

## Success Criteria

Infrastructure:
1. `cargo test -p kernels` passes with `naive` registered. A deliberately wrong
   variant (for example an off-by-one in k) fails the suite. Check this once by hand.
2. Adding a variant needs only its file and one registry line. It then appears in
   the tests, `cargo bench` and the report without further changes.
3. `report` prints the header, peaks, bandwidth levels and the results table, and
   writes `results.json` and `summary.md`. `--quick` finishes in under 60 s.
4. criterion reports throughput in FLOP/s per variant × shape, and
   `--save-baseline` / `--baseline` comparisons work.
5. The `trace` example writes a `trace.json` that opens in Perfetto with one span per
   matmul. Without `trace`, `cargo tree` shows no `tracing`. The span-overhead bench
   exists.
6. The measured single-thread SIMD peak passes the sanity range, and the 1 → 6 thread
   FMA peak scales by at least 5×.
7. `cargo fmt --check` and `cargo clippy -p kernels --all-targets --all-features -- -D warnings`
   are clean. `crates/kernels/README.md` explains each tool in a few lines.

Performance milestones: rough expectations at 1024³ as % of measured SIMD peak
at the same thread count. They tell us when a step delivered, when to stop, and when
a measurement is suspect (for example, `naive` at 50% means the compiler deleted the
work). They are targets, not gates; model-like shapes will reach lower percentages:

| Variant | Expectation | Actual (perf log, 1024³ unless noted) |
|---|---|---|
| `naive` | ~1–3% | 2.2% at 512³ (2.8 GFLOP/s). Capped at 512, so no 1024³ run. **Met.** |
| `reordered` | ~10–20% (if auto-vectorised) | 24.7% (28.6 GFLOP/s); 22.6% of the 126.4 GFLOP/s reference peak. Vectorised as `fmul.4s` + `fadd.4s`, without `fmla`. **Slightly above.** |
| `tiled` | ~20–35% | 20.0% (25.8 GFLOP/s), slower than `reordered`: power-of-two cache-set conflicts. 26.2% at 512³, and +15–30% over `reordered` at 520³, 1000³ and 1040³. **Bottom of the band.** |
| `packed` (scalar step) | — | 41.8% (48.3 GFLOP/s), 1.9× `tiled`. |
| `packed` + `neon` | ≥ 50%, stretch 75%; match `matrixmultiply` | 85.1% (110.3 GFLOP/s), 97% of `matrixmultiply` (113.2). Ahead at 2048³ (111.1 vs 105.6). Model shapes trail it by 15–30%. **Met, including the stretch.** |
| `parallel` (6 threads) | ≥ 4.5× its single-thread result | 4.59× (492.2 GFLOP/s); 5.22× at 2048³. **Met**, load-sensitive (see Outcome). |

Percentages are of the SIMD peak measured in the same report run, as logged.

## Out of Scope

- conv2d, im2col, activations, int8: later `kernels` milestones.
- x86 SIMD (AVX2/FMA, AVX-512): scalar variants still compile there.
- The `vision` crate, PyO3 bindings, GPU.

## Delivery

- **One concept per step, one commit.** A step is typically ≤ ~150 lines of Rust
  excluding tests.
  - Infrastructure is split the same way: `Dims` + `naive` + tests, seeded inputs, timing
    stats, FMA peak probe, bandwidth probe, machine info, report table, report JSON,
    criterion bench, tracing.
  - Large variants get several steps. For example, `packed` is split into packing
    functions, then the scalar microkernel with edge tiles, then the blocking loops.
- **Every step explains itself.** The variant's file starts with a doc comment saying what
  changes versus the previous variant and why it should be faster. Performance steps
  include before/after numbers (criterion baseline comparison or report rows) in the
  commit message and a perf-log row.
- **Review gate.** Felix reviews each step before the next one starts. Any step can be
  done by hand instead; the tests and the report check it the same way.

## Decisions

1. **Roles:** the agent writes everything, in small reviewable steps (see Delivery).
2. **Perf log:** committed markdown (`docs/kernels/perf-log.md`), one row per notable
   result with the report id. Full JSON stays local in `data/kernels/reports/`. Reason:
   the log is read by people to follow progress. Per-run JSON is large, specific to
   one machine and noisy in diffs.
3. **Architecture:** NEON first. Nothing will be hosted soon, so x86 SIMD waits until a
   hosting target exists. If that target is x86_64, an AVX2 microkernel becomes a
   `kernels` milestone. On ARM (Graviton, Axion, Cobalt), the NEON kernels run
   unchanged.
4. **Milestones:** the performance expectations above are kept as targets.

## Open Questions

None.
