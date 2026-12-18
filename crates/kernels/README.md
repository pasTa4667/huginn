# kernels

CPU compute kernels (f32 matmul first) and the tooling to measure them. How the variants
work: [matmul variants](../../docs/kernels/matmul-variants.md). Targets and history of
results: [perf log](../../docs/kernels/perf-log.md).

Every matmul implementation is a `Variant` in `VARIANTS` (`src/matmul/mod.rs`). The tests,
the criterion bench and the report all iterate that list, so a new variant is checked and
measured as soon as it is registered.

## Which tool answers which question

| Question | Tool | Where |
|---|---|---|
| Is it correct? | every variant against an f64 reference, with a rigorous error bound | `tests/matmul.rs` |
| Did my change help? | criterion: statistical A/B with saved baselines | `benches/matmul.rs` |
| How fast *could* it be? | measured FMA peak and memory bandwidth; % of peak, roofline | `src/measure/peak.rs` |
| How do variants compare, and over time? | `report` scoreboard and JSON; committed perf log | `examples/report.rs`, `docs/kernels/perf-log.md` |
| Where does the time go inside a kernel? | `samply` (sampling profiler), `cargo-show-asm` | below |
| What happens at runtime in a bigger program? | `tracing` spans (feature `trace`) in Perfetto | `examples/trace.rs` |

## Commands

Run from the workspace root. Only time release builds; a debug report prints a warning.

```sh
# Correctness
cargo test -p kernels
cargo test -p kernels --release              # adds the 1024³ case
cargo test -p kernels --features trace       # adds the span test

# Did my change help? (criterion A/B)
cargo bench -p kernels --bench matmul -- --save-baseline before
# ... make the change ...
cargo bench -p kernels --bench matmul -- --baseline before
cargo bench -p kernels --bench matmul -- naive/256    # one case: <variant>/<shape>

# Scoreboard
cargo run -p kernels --release --example report
cargo run -p kernels --release --example report -- --quick --variant naive
cargo run -p kernels --release --example report -- --quick --variant neon,parallel --threads 1,6,12
cargo run -p kernels --release --example report -- --peak-only

# Runtime timeline: writes data/kernels/trace.json; open it at https://ui.perfetto.dev
cargo run -p kernels --release --features trace --example trace
cargo bench -p kernels --features trace --bench matmul -- span_overhead

# Profiling (optional tools: cargo install samply cargo-show-asm)
cargo build -p kernels --profile profiling --example report
samply record target/profiling/examples/report --quick --variant naive
cargo asm -p kernels --lib "kernels::matmul::naive::matmul"

# Lint
cargo fmt --check
cargo clippy -p kernels --all-targets --all-features -- -D warnings
cargo tree -p kernels -e normal              # only rayon: no tracing without `trace`
```

`report` flags: `--quick` (fewer, shorter samples; no 2048³), `--peak-only` (machine
header, peaks and bandwidth only), `--variant a,b` (only these variants; the reference
rows always run), `--threads 1,6,12` (thread counts for threaded variants; default
1, 2, 4, 6, 12), `--output-root <dir>` (default `data/kernels/reports`).

## Reading the report

The report prints markdown to stdout and writes the same text to `summary.md`, plus the
raw numbers to `results.json`, under `data/kernels/reports/<UTC time>-<commit>/`. Those
directories stay local; only the perf log is committed.

- **Header.** Machine, commit and build profile. A `-dirty` commit means uncommitted
  changes, so note what they were. The profile must say `release`.
- **FMA peak, 1 thread.** FMAs on 1–24 independent accumulator chains. Few chains are
  limited by FMA *latency* (each FMA waits for the previous one); enough chains reach
  *throughput*, where the numbers plateau. The best SIMD result is the "% of peak"
  denominator. Scalar should be about a quarter of SIMD (4 lanes per NEON register).
- **Thread scaling.** SIMD peak at 1, 6, 12 threads and every `--threads` count. macOS
  can't pin threads, so 12 threads mix performance and efficiency cores.
- **Read bandwidth.** GB/s by working-set size. The steps show L1 (64 KiB), L2
  (1–8 MiB) and DRAM (64–512 MiB).
- **Results**, one row per variant × thread count × shape. Threaded variants
  (`parallel`) run once per `--threads` count, each in its own rayon pool; everything
  else runs once, at 1 thread:
  - `median ms` is the time per call; `p10`/`p90` show the spread. If p90 is more
    than ~5% above p10, the machine was busy: rerun before trusting the row.
  - `GFLOP/s` = 2·m·k·n / median seconds. `% of peak` compares it with the SIMD
    peak at the row's thread count.
  - `FLOP/B` is arithmetic intensity: FLOPs per compulsory byte, 4·(mk + kn + mn).
  - `roofline GFLOP/s` = min(peak at the row's thread count, FLOP/B × 1-thread DRAM
    bandwidth). Below the peak, the shape is memory-bound: past that point, better
    caching can't help. When GFLOP/s is far below the roofline, the kernel itself is
    the bottleneck.
  - `speedup` is the 1-thread median over this one, for threaded variants. The target
    is ≥ 4.5× at 6 threads.
  - `(reference)` rows are `matrixmultiply` (tuned pure-Rust sgemm) and, on macOS,
    Accelerate. Accelerate runs on the AMX coprocessor and can exceed 100% of the NEON
    peak; it shows what the hardware can do, not a target.
- **Perf-log rows.** Paste the notable ones into `docs/kernels/perf-log.md` and fill in
  the `change` column.

The [milestones](../../docs/kernels/perf-log.md#milestones) say what % of peak each variant
should reach. A suspiciously fast result (`naive` at 50%) means the compiler removed work.

## Profiling with samply

`samply` samples the call stack while a program runs, then opens the
[Firefox Profiler](https://profiler.firefox.com) in the browser. The `profiling` profile
is `release` plus debug info, so the code is the same as the timed build but functions
and source lines have names.

```sh
cargo build -p kernels --profile profiling --example report
samply record target/profiling/examples/report --quick --variant naive
```

Use the call tree (invert it to see the hottest leaf functions first) or the flame graph.
Double-click a function to see time per source line. `kernels::matmul::naive::matmul`
should dominate the time outside the peak and bandwidth probes. Use `--peak-only` to
profile only the probes.

## Reading the assembly with cargo-show-asm

`cargo asm` prints the optimised assembly of one function. This answers "did it
vectorise?" without guessing. It builds in release mode by default.

```sh
cargo asm -p kernels --lib "kernels::matmul::naive::matmul"
cargo asm -p kernels --lib "kernels::matmul::neon::microkernel"
cargo asm -p kernels --lib                    # lists the function names it knows
```

Look at the inner loop (the instructions between a label and the backward branch to it).
On macOS, `cargo asm` prints Apple's syntax, with the lane shape on the mnemonic:
`fmla.4s v0, v1, v2`. On Linux, the standard ARM syntax puts it on each register:
`fmla v0.4s, v1.4s, v2.4s`. It is the same instruction. `v0`–`v31` are the 128-bit
NEON registers, and `.4s` means "4 single-precision (f32) lanes". `fmla` is "fused
multiply-add to accumulator": `acc += a · b` with one rounding. The table uses the
macOS syntax, slowest row last:

| You see | Meaning |
|---|---|
| `fmla.4s v0, v1, v2[1]` | vectorised FMA by element: lane 1 of `v2` times all 4 lanes of `v1`, added into `v0` (`v0[i] += v1[i] · v2[1]`). One instruction, 4 FMAs, no separate broadcast. `neon`'s microkernel (the goal) |
| `fmla.4s v0, v1, v2` | vectorised FMA lane by lane: `v0[i] += v1[i] · v2[i]`, 4 FMAs |
| `ldr q1, …` / `ldp q1, q2, …` / `ld1.4s { v1 }, …` | 128-bit vector loads (`ldp`: two registers at once) |
| `fmul.4s v1, v1, v0[0]` then `fadd.4s v1, v5, v1` | vectorised but not fused: two instructions per 4 FMAs |
| `fmadd s0, s1, s2, s0` | scalar FMA: one lane |
| `fmul s1, s1, s2` then `fadd s0, s0, s1` | scalar multiply and add, not even fused |

`naive` today is the last row: `ldr s1` / `ldr s2` / `fmul s1, s1, s2` /
`fadd s0, s0, s1`. Rust doesn't reorder float additions or fuse them into FMAs on its
own, because both change the rounding. So a dot-product reduction stays scalar. Loop
orders that need no reduction in the inner loop (`reordered`, i-k-j) let LLVM vectorise:
`reordered` is the `fmul.4s` by a broadcast lane plus `fadd.4s` row.

`neon` uses intrinsics (`vfmaq_laneq_f32`), so it doesn't depend on the auto-vectoriser.
It is the first row. Each k step of `neon::microkernel` adds an outer product, an
8-value column of A times a 12-value row of B, into the 8 × 12 tile of C. The inner loop is:

```
ldp q8, q9, [x10, #-16]        ; A column: 8 floats in v8, v9
ldp q10, q11, [x9, #-32]       ; B row: 12 floats in v10, v11, v12
ldr q12, [x9], #48
fmla.4s v29, v10, v8[0]        ; 24 of these: 3 B registers × 8 A lanes
…
fmla.4s v0, v12, v9[3]
add x10, x10, #32              ; advance the A pointer (B advanced in ldr above)
subs x8, x8, #1                ; loop counter
b.ne LBB…
```

The by-element form lets every A value multiply the B registers straight from its lane.
With only the lane-by-lane form, each of the 8 A values would first need a `dup`
into its own register. That costs 8 more instructions per step and registers the tile
needs. The 24 accumulators use 24 of the 32 registers. Extra instructions besides the
loads, `fmla`s, pointer updates and the loop counter, or `str q`/`ldr q` to `[sp, …]` (spills), would
mean the kernel lost its shape.

## Noise checklist

Laptop timings move by several percent from run to run. Before recording a number:

- Plug into mains power and turn off Low Power Mode.
- Close other apps, especially browsers, Docker/OrbStack and IDE indexers. Check
  `uptime`: a load average above ~2 skews the peaks, most of all at 6 and 12 threads.
- Let the machine cool down after long builds or benchmark runs.
- Run twice. Trust a result only when the runs agree and p10–p90 is narrow.
- For A/B decisions use criterion against a saved baseline, not two report runs.
