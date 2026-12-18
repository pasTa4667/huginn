# `kernels` perf log

One row per notable result, newest last. Rows come from the `## Perf-log rows` section
of the report; fill in the change column by hand. The report id names the local
directory `data/kernels/reports/<id>/` with the full `results.json` and `summary.md`.
Those stay on the machine that produced them and are not committed.

```sh
cargo run -p kernels --release --example report
```

Numbers are single-threaded release builds (median of 15 samples) unless a row says
otherwise; `parallel ×N` rows ran on N threads. GFLOP/s = 2·m·k·n / median seconds.
% of peak is against the SIMD FMA peak at the row's thread count (single-thread peak
below). A `-dirty` commit had uncommitted changes when the report ran.

## Machine and peaks

Apple M3 Pro, 6 P + 6 E cores, 128 KiB L1d (P-core), 16 MiB L2; macOS 27.2.1,
rustc 1.97.1. From report `20261210T115631Z-9df57a0-dirty`:

| ceiling | value |
|---|--:|
| SIMD FMA peak, 1 thread (16 chains) | 126.4 GFLOP/s |
| scalar FMA peak, 1 thread | 30.4 GFLOP/s |
| SIMD FMA peak, 6 threads | 652.8 GFLOP/s (5.16×) |
| SIMD FMA peak, 12 threads (mixed P/E) | 716.9 GFLOP/s (5.67×) |
| read bandwidth, 1 thread: L1 (64 KiB) / L2 (1–8 MiB) / DRAM (512 MiB) | 157 / 101–102 / 75 GB/s |

Peaks are load-sensitive: this run had a load average of ~7, which mostly costs the
12-thread figure (914.9 GFLOP/s on a quiet machine in Task 6). Every current shape is
compute-bound against 1-thread DRAM bandwidth.

## Milestones

Targets of milestone 1 (f32 matmul, done 2026-12-17), as % of the SIMD peak measured in
the same report run at the same thread count, at 1024³ unless noted. They say when a
step delivered and when a measurement is suspect: `naive` at 50% means the compiler
removed the work.

| Variant | Expectation | Actual |
|---|---|---|
| `naive` | ~1–3% | 2.2% at 512³ (capped at 512). **Met.** |
| `reordered` | ~10–20% if auto-vectorised | 24.7%, as `fmul.4s` + `fadd.4s` without `fmla`. **Slightly above.** |
| `tiled` | ~20–35% | 20.0%, slower than `reordered` (power-of-two set conflicts); +15–30% over it at 520³, 1000³, 1040³. **Bottom of the band.** |
| `packed` (scalar) | — | 41.8%, 1.9× `tiled`. |
| `neon` | ≥ 50%, stretch 75%; match `matrixmultiply` | 85.1%, 97% of `matrixmultiply`, ahead at 2048³. Model shapes trail it by 15–30%. **Met.** |
| `parallel` ×6 | ≥ 4.5× its 1-thread result | 4.59×, 5.22× at 2048³. **Met**, load-sensitive. |

The final re-check ran on battery with background load and measured 4.0× (1024³) and
4.5–4.6× (2048³) for `parallel` ×6. To confirm on mains power with other apps closed:
`cargo run -p kernels --release --example report -- --variant parallel --threads 1,6`.

## Results

| date | commit | variant | change | 512³ GFLOP/s | 1024³ GFLOP/s | stem | mid | pointwise | deep | report |
|---|---|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-10 | 9df57a0-dirty | naive | baseline i-j-k triple loop (unchanged since 9df57a0; only the report was dirty) | 2.8 (2.2%) | – | 4.3 | 3.0 | 3.9 | 2.8 | 20261210T115631Z-9df57a0-dirty |
| 2026-12-11 | e3f889f-dirty | reordered | i-k-j loop order: contiguous inner loop, auto-vectorised (`fmul.4s` + `fadd.4s`, no `fmla`) | 29.6 (25.6%) | 28.6 (24.7%) | 27.7 | 29.5 | 36.2 | 18.6 | 20261211T150255Z-e3f889f-dirty |
| 2026-12-12 | 070c0e0-dirty | tiled | cache blocking, MB × KB × NB = 64 × 64 × 256 (64 KiB B tile in L1); faster except at power-of-two n | 33.8 (26.2%) | 25.8 (20.0%) | 34.5 | 36.8 | 36.8 | 21.1 | 20261212T100320Z-070c0e0-dirty |
| 2026-12-12 | 85d41f7-dirty | packed | BLIS loops, MC × KC × NC = 128 × 128 × 1024, scalar 4×8 register tile; packing included | 49.0 (42.4%) | 48.3 (41.8%) | 24.5 | 35.5 | 39.9 | 36.6 | 20261212T114625Z-85d41f7-dirty |
| 2026-12-12 | 85d41f7-dirty | neon | `packed` loops (same MC × KC × NC) with an 8×12 NEON microkernel: 24 `fmla.4s` accumulators, untuned | 101.6 (78.4%) | 107.9 (83.3%) | 48.5 | 68.6 | 82.3 | 65.5 | 20261212T122301Z-85d41f7-dirty |
| 2026-12-14 | 2d811ce-dirty | neon | tuned blocks MC × KC × NC = 128 × 1024 × 2040 (was 128 × 128 × 1024); k-unroll and buffer alignment tried, no effect | 103.5 (79.8%) | 110.3 (85.1%) | 49.7 | 69.9 | 81.7 | 66.3 | 20261214T142520Z-2d811ce-dirty |
| 2026-12-14 | 50f9245-dirty | parallel ×1 | `neon` kernel and blocks, ic blocks over a rayon pool; 1 thread | 105.0 (92.2%) | 111.3 (97.7%) | 48.4 | 70.7 | 81.9 | 64.2 | 20261214T163844Z-50f9245-dirty |
| 2026-12-14 | 50f9245-dirty | parallel ×6 | same, 6 threads: 3.60× at 1024³, 4.80× at 2048³; m ≤ 128 shapes don't scale | 354.5 (54.0%) | 400.6 (61.0%) | 47.9 | 68.2 | 84.5 | 66.3 | 20261214T163844Z-50f9245-dirty |
| 2026-12-14 | 50f9245-dirty | parallel ×12 | same, 12 threads (mixed P/E): 4.34× at 1024³, 5.55× at 2048³ | 345.5 (41.4%) | 482.9 (57.9%) | 49.6 | 70.9 | 81.8 | 65.0 | 20261214T163844Z-50f9245-dirty |
| 2026-12-15 | 771a0f3-dirty | parallel ×1 | Task 22: thread-aware ic blocks (≥ 2 per thread, ≥ 4 MFLOP each) and parallel B packing; 1 thread unchanged; load average ~9–10 | 104.9 (82.1%) | 107.1 (83.8%) | 48.4 | 69.9 | 84.8 | 64.6 | 20261215T125741Z-771a0f3-dirty |
| 2026-12-15 | 771a0f3-dirty | parallel ×6 | same, 6 threads: 4.59× at 1024³ (was 3.60×), 5.22× at 2048³ (was 4.80×); mid and deep now scale | 486.5 (73.5%) | 492.2 (74.4%) | 48.0 | 179.9 | 84.1 | 104.3 | 20261215T125741Z-771a0f3-dirty |
| 2026-12-15 | 771a0f3-dirty | parallel ×12 | same, 12 threads (mixed P/E): 5.15× at 1024³, 6.18× at 2048³; slower than 6 threads below 1024³ | 422.9 (49.7%) | 551.7 (64.8%) | 49.4 | 92.0 | 81.8 | 84.6 | 20261215T125741Z-771a0f3-dirty |

`naive` stops at 512³ (`max_size`), so it has no 1024³ entry.

### Notes

**`reordered`** (`-dirty` = the uncommitted variant itself). About 10× `naive` on every
shape. That run measured the SIMD peak at 115.5 GFLOP/s (load average ~3.8), so its % of
peak is high; against the 126.4 above it is 23.4% at 512³ and 22.6% at 1024³. That is
at the top of the spec's 10–20% expectation. Criterion agrees (median Gelem/s, before →
after): 64³ 3.9 → 25.9, 128³ 3.3 → 37.0, 256³ 2.7 → 28.2, 512³ 2.8 → 29.0, 1024³ – →
28.7; stem 4.3 → 27.6, mid 3.2 → 28.6, pointwise 3.8 → 36.5, deep 2.8 → 18.6. The
plateau of ~29 GFLOP/s from 256³ up is the load/store limit described in
`reordered.rs`: C's row is reloaded and stored for every p, and `fmul` + `fadd` cap it at
half the FMA peak even in theory. 128³ and `pointwise` (n = 128–196) are fastest because
the C row and B stay in L1. `deep` (n = 49) is slowest: 48 columns go through the
16-wide loop, the last one through the scalar tail, and the per-p loop overhead is
large relative to 49 elements.

**`tiled`** (`-dirty` = the uncommitted variant itself; that run measured 129.2 GFLOP/s
peak, so against the 126.4 above it is 26.7% at 512³ and 20.4% at 1024³). Same inner
loop as `reordered` (checked with `cargo asm`), run over MB × KB × NB tiles in the order
i-tile → k-tile → j-tile, so a B tile is loaded into L1 once and used by MB rows.
Three block-size sets were tried, all with ~64 KiB B tiles except the last. GFLOP/s,
scratch timing (`quick` config, load average ~3), `reordered` alongside for reference:

| MB × KB × NB | B tile | 512³ | 520³ | 1000³ | 1024³ | 1040³ |
|---|--:|--:|--:|--:|--:|--:|
| `reordered` | – | 28.6–30.4 | 28.5–29.4 | 28.6–29.7 | 29.7–29.9 | 29.2–29.6 |
| 32 × 128 × 128 | 64 KiB | 27.8–28.4 | 31.3–33.1 | 32.4–32.8 | 24.4–24.6 | 18.9–19.2 |
| **64 × 64 × 256** (kept) | 64 KiB | 33.7–34.2 | 34.2–35.1 | 37.3–37.6 | 26.0–26.6 | 36.2–36.5 |
| 64 × 64 × 64 | 16 KiB | 23.3–24.1 | 24.3–25.6 | 25.2–25.8 | 20.8–20.9 | 25.4–26.1 |

On the model shapes (`report --quick`) 64 × 64 × 256 beat or tied the other sets: stem
36.0 / 35.7 / 26.2, mid 37.1 / 37.1 / 25.2, pointwise 37.6 / 33.0 / 23.7, deep 21.7 /
21.3 / 20.2 (kept / 32 × 128 × 128 / 64 × 64 × 64). Criterion, `reordered` → `tiled` in the same run (median
Gelem/s): 64³ 26.5 → 25.3, 128³ 37.7 → 36.5, 256³ 28.7 → 37.6, 512³ 29.0 → 33.3,
1024³ 29.2 → 25.5; stem 28.5 → 35.6, mid 29.2 → 36.7, pointwise 36.9 → 36.3, deep
19.0 → 21.0.

Why it isn't faster at 1024³: set conflicts. A B tile is KB rows of NB floats, 4n bytes
apart. With 128-byte lines (`hw.cachelinesize`) and assuming 8 ways (128 sets), a
power-of-two n maps those rows onto few sets. Counting lines per set for one tile: at
n = 1024 the kept tile's 512 lines land in 32 sets, 256 of them over the 8 ways; the
128 × 128 tile lands in 16 sets (also 32 sets at n = 512, which is why it loses there
too). At n = 520, 1000 or 1040 every tile spreads over all 128 sets with no overflow, and
tiling wins by 15–30%. The model doesn't explain 32 × 128 × 128 at 1040³ (19 GFLOP/s,
no predicted conflicts, reproducible); not investigated further. The fix is to copy
each tile into a contiguous buffer, which is `packed` (Tasks 16–18).

The ceiling is otherwise unchanged: tiling removes B's L2 misses (64 reuses per L2 load
instead of 1), but the C row is still loaded and stored for every p and the loop is still
`fmul` + `fadd`, so it tops out around 37 GFLOP/s (~29%). Shapes that already fit L1
(64³, 128³, `pointwise`) gain nothing and lose a little to the extra loop overhead.

**`packed`** (`-dirty` = the uncommitted blocking loops and registry entry). Uses the
existing scalar 4×8 microkernel, with MC × KC × NC = 128 × 128 × 1024: packed A
is at most 64 KiB, a B micro-panel is 4 KiB, and the packed B block is 512 KiB.
There are two allocations per nonempty call, both before the five loops; packing and
allocation are included in every timing. The loops take MR/NR and a microkernel
function, ready for NEON. No SIMD-specific kernel or block-size tuning in this step.

Criterion baseline saved before editing, then compared with both variants:

```sh
cargo bench -p kernels --bench matmul -- 'tiled/' --save-baseline task18-before
cargo bench -p kernels --bench matmul -- '(tiled|packed)/' --baseline-lenient task18-before
```

The lenient comparison checks existing `tiled` cases against the saved baseline and
measures new `packed` cases without a historical baseline. Same-run point estimates
(GFLOP/s), `tiled` → `packed`: 64³ 26.2 → 37.3, 128³ 36.7 → 42.6,
256³ 37.2 → 47.2, 512³ 33.1 → 47.7, 1024³ 25.6 → 48.1; stem 34.3 → 23.7,
mid 35.8 → 34.8, pointwise 35.5 → 40.0, deep 20.2 → 37.0. The unchanged
`tiled` moved by up to ~10% from the saved baseline, so use the same-run comparison
rather than attributing baseline drift to this change.

`report --quick` passes. The full `--variant tiled,packed` report above measures a
115.4 GFLOP/s peak: `packed` reaches 48.3 GFLOP/s at 1024³ (1.92× `tiled`,
41.8% of that run's peak; 38.2% of the 126.4 GFLOP/s reference peak above), and
47.6 GFLOP/s at 2048³. The power-of-two slowdown is gone. It is not a universal win:
`stem` falls from 35.1 to 24.5 GFLOP/s, consistent with packing overhead on its short
k = 27 and little reuse across m = 16 rows; `mid` is essentially tied. These
regressions are retained and recorded, not hidden behind shape-specific dispatch.

**`neon`** (`-dirty` = the uncommitted Task 19 tree). Same blocking loops and
MC × KC × NC = 128 × 128 × 1024 as `packed`; only the microkernel changes, to 8 × 12
with 24 `float32x4_t` accumulators (29 of 32 vector registers). `cargo asm` shows the
inner loop as 2 × `ldp q` + 1 × `ldr q` and 24 `fmla.4s vN, vB, vA[lane]` per k step,
with no spills. Edge tiles go through a stack tile. No tuning yet (Task 20).

Same-run criterion (`cargo bench -p kernels --bench matmul -- '/(packed|neon)/'`,
saved as baseline `task19`, load average 11–13), `packed` → `neon` GFLOP/s:
64³ 36.3 → 61.9, 128³ 41.1 → 80.2, 256³ 45.8 → 95.7, 512³ 49.2 → 103.9,
1024³ 49.9 → 105.6; stem 24.7 → 47.2, mid 36.0 → 67.0, pointwise 40.7 → 83.2,
deep 37.6 → 64.1. About 2× everywhere: four lanes per FMA, minus packing and
write-back that didn't get faster.

The full `--variant packed,neon` report above (129.6 GFLOP/s peak, load average ~7):
`neon` gives 107.9 GFLOP/s at 1024³ (83.3% of peak, 2.1× `packed`) and 106.5 at
2048³. That is already above the spec's ≥ 50% target and its 75% stretch, and 96% of
`matrixmultiply` in the same run (112.5 GFLOP/s, 86.8%). The model-like shapes trail
`matrixmultiply` by more: stem 48.5 vs 74.6, mid 68.6 vs 97.2, deep 65.5 vs 79.4.
Likely causes, not yet tested: stem has k = 27, so each tile does only 27 FMA steps
per load and store of C, and each packed B block is reused by only 16 rows of A. deep
has n = 49, so one of its five 12-column tile columns is an edge tile through the
stack path. Task 20 tunes from here.

**`neon` tuning** (Task 20; `-dirty` = the uncommitted tuning). Each attempt is one
change against the Task 19 kernel. Screening used a scratch interleaved A/B harness
(not committed): the candidates run round-robin, 15 rounds of 40 ms bursts, best call
per burst, median over rounds. At load average 5–8 it repeats to about ±1–2%, where
plain back-to-back runs drifted by up to 10%. Kept changes were then confirmed with
criterion, old and new in the same run.

Baseline saved before any change:

```sh
cargo bench -p kernels --bench matmul -- '/(neon|matrixmultiply)/' --save-baseline task20-before
```

1. **KC** (MC = 128, NC = 1020), GFLOP/s, scratch harness:

   | KC | 256³ | 512³ | 1024³ | 2048³ | stem | mid | deep |
   |--:|--:|--:|--:|--:|--:|--:|--:|
   | 128 (Task 19) | 98.5 | 105.5 | 106.8 | 103.6 | 49.6 | 69.4 | 66.4 |
   | 256 | 100.5 | 108.4 | 105.9 | 102.5 | 50.2 | 72.2 | 67.4 |
   | 512 | 100.4 | 110.6 | 108.1 | 107.3 | 50.1 | 71.2 | 67.3 |
   | 768 | 100.3 | 110.8 | 108.2 | 110.8 | 50.2 | 71.1 | 68.0 |
   | **1024** (kept) | 100.4 | 110.3 | 109.0 | 113.1 | 50.3 | 72.1 | 68.6 |

   Kept. A tile loads, adds and stores its 24 C vectors once per k-block. At KC = 128
   that happens every 128 FMA steps (~770 cycles), which is a few percent; KC = 1024
   amortises it 8× better. The B micro-panel (48 KiB) and an A micro-panel (32 KiB)
   still fit L1 together. 64³, 128³ and `pointwise` have k ≤ 128 and don't change.
2. **MC** at KC = 1024 (NC = 1020): 64 / 128 / 256 gave 109.6 / 109.8 / 109.5 at
   1024³ and 110.5 / 110.9 / 110.8 at 2048³, with the model shapes within 1%. MC = 96
   at KC = 512 was also the same. No effect, so MC stays 128 (512 KiB packed A in L2).
3. **NC** at KC = 1024 (MC = 128): 510 / 1020 / 2040 gave 108.7 / 109.8 / 111.9 at
   1024³ and 109.9 / 110.9 / 111.3 at 2048³. 510 also lost 4% at 512³ and 3% on mid.
   **2040** (kept, 170 × NR). Any n up to 2040 is then a single jc block. With NC = 1020,
   n = 1024 split into 1020 + 4 columns and A was packed a second time for the 4-column
   sliver. The packed B block is ~8 MiB, half the shared L2.
4. **Unroll the k loop by 2 and by 4** (inner `for u in 0..U` over a `chunks_exact(MR·U)`
   block plus a remainder loop). `cargo asm` confirmed 48 and 96 `fmla` per iteration.
   U = 1 / 2 / 4: 1024³ 112.6 / 111.1 / 111.3, 2048³ 112.5 / 111.6 / 111.3,
   512³ 111.1 / 107.7 / 107.8, mid 71.8 / 73.4 / 72.2. No gain, so it was **reverted**.
   The loop is 24 `fmla` + 3 loads + 3 loop instructions; on the M3's wide front end the
   loop overhead fits in issue slots the FMA pipes leave free anyway.
5. **Pack-buffer alignment** (start of packed A and B at the allocator's address /
   128-byte line / 16 KiB page / deliberately 4 bytes past a line): 1024³ 113.2 /
   113.8 / 114.2 / 113.6, 512³ 111.0 / 111.1 / 111.1 / 108.3. Two reruns of 64³, 512³
   and `pointwise` stayed within ±1.5% in random order. A one-off `pointwise` 91.5 for
   128-byte alignment didn't reproduce (86.2, 86.3). Even misaligned loads cost nothing
   measurable: the panels are read sequentially and the prefetcher keeps them in L1.
   **Reverted.**

Criterion, same run (`--baseline-lenient task20-before`, load average ~3–5), Task 19
blocks (temporary `neon_base`) → tuned `neon`: 256³ 94.2 → 97.0, 512³ 103.6 → 107.7,
1024³ 105.4 → 110.9; stem 48.1 → 48.7, mid 67.1 → 69.8, deep 64.4 → 66.4; 64³, 128³ and
pointwise tied. Against the saved baseline `neon` showed +16% at 1024³, but
`matrixmultiply` also moved +12% because the machine was quieter, so only the
same-run numbers count.

The full `--variant packed,neon` report above (129.7 GFLOP/s peak, load average ~3.5):
`neon` reaches 110.3 GFLOP/s at 1024³, **85.1% of single-thread peak**: above the
≥ 50% target and the 75% stretch. That is 97% of `matrixmultiply` in the same run
(113.2, 87.3%). At 2048³ `neon` is ahead, 111.1 vs 105.6. The model shapes still trail
`matrixmultiply` by 15–30% (stem 49.7 vs 76.0, mid 69.9 vs 97.3, pointwise 81.7 vs
97.3, deep 66.3 vs 78.8). Block sizes don't help there. The likely causes are per-call
overhead: zeroed allocation and packing of both operands even when one fits in cache,
and edge tiles through the stack path (deep: n = 49). None of these were in this task's
scope.

**Regression caught on the way.** `blocked` now takes its block sizes as an argument, so
`packed` and `neon` can use different ones. After that change the release build of
`packed::matmul` inlined the scalar microkernel without vectorising it, and `packed`
fell from 48 to 11.8 GFLOP/s. The `cargo asm --lib` build still looked vectorised; the
example binary didn't (probably a different codegen-unit split; not investigated
further). `microkernel_scalar` is now `#[inline(never)]`. Compiled on its own, it is
vectorised in both builds. `packed` is back at
48.4 at 1024³ in the report above. The NEON microkernel uses intrinsics, so it doesn't
depend on the auto-vectoriser; it was already compiled as a separate function.

**`parallel`** (Task 21; `-dirty` = the uncommitted variant and report changes). The
`neon` microkernel and blocks (128 × 1024 × 2040). For each k-block, B is packed once,
serially, and the MC-row blocks of A go to the rayon pool. Each block packs its own A
and writes its own rows of C. The result is bitwise identical to `neon` at any thread
count. Full `--variant neon,parallel` report above, load average ~6–7. Peaks in that
run: 113.9 / 233.2 / 447.2 / 656.2 / 834.1 GFLOP/s at 1 / 2 / 4 / 6 / 12 threads.

| threads | 1024³ GFLOP/s | speedup | 2048³ GFLOP/s | speedup |
|--:|--:|--:|--:|--:|
| 1 | 111.3 | 1.00× | 110.1 | 1.00× |
| 2 | 212.0 | 1.90× | 211.7 | 1.92× |
| 4 | 364.3 | 3.27× | 411.2 | 3.74× |
| 6 | 400.6 | 3.60× | 528.8 | 4.80× |
| 12 | 482.9 | 4.34× | 611.2 | 5.55× |

At 1 thread, `parallel` ties `neon` (111.3 vs 112.2 at 1024³), so the rayon overhead is
negligible. The split is coarse: 1024 rows are 8 ic blocks, so 6 threads need two
rounds (at most 4×) and 12 threads can't all be busy. 2048 rows are 16 blocks: three
rounds on 6 threads, at most 5.33×, and 4.80× is measured. That meets the ≥ 4.5×
target at 2048³ but not at 1024³. Every model shape has m ≤ 128, so it is a single ic
block and runs on one thread (speedup 0.99–1.07×). The serial B packing and the finer
splits (2D ic × jc, smaller MC) are Task 22's study.

**Scaling study** (Task 22; `-dirty` = the uncommitted change). Starting point: Task 21's
`parallel`, with fixed MC = 128 ic blocks and B packed serially. Screening used the same
kind of scratch interleaved harness as Task 20 (not committed). It runs candidates
round-robin in 40 ms bursts at each thread count, 8 rounds, with the median over rounds.
At first it took the fastest call per burst. The last screen took the median call,
for a reason explained under step 5. Load average was 4.5–7 throughout (OrbStack and
others in the background), so differences under ~4% are noise. Every candidate was
checked bitwise against `neon` before timing.

1. **How finely the work is split** (speedup over 1 thread, best call per burst, two
   runs):

   | split | 1024³ ×6 | 1024³ ×12 | 2048³ ×6 | 2048³ ×12 |
   |---|--:|--:|--:|--:|
   | MC = 128 (Task 21) | 3.66× / 3.67× | 4.53× / 4.52× | 4.75× / 4.88× | 5.91× / 5.93× |
   | MC = 64 | 4.63× | 5.93× | 4.83× | 6.13× |
   | MC = 32 | 4.68× / 4.74× | 5.83× / 5.79× | 5.08× / 5.02× | 6.13× / 6.39× |
   | T blocks or a multiple, MC ≤ 128 | 5.10× / 4.96× | 5.63× / 5.52× | 5.12× / 4.67× | 6.02× / 5.94× |
   | **≥ 2T blocks, MC ≤ 128** (kept) | 5.09× / 5.10× | 5.95× / 5.88× | 5.05× / 5.07× | 5.97× / 6.12× |

   **Kept** the last row: the smallest j ≥ 2 for which m splits into T·j blocks of at
   most 128 rows (`block_rows`). At 1024 rows and 6 threads that is 12 blocks of 88.
   Exactly one block per thread is as good at 6 threads but worse at 12, where E-cores
   join and a slow core holds up the whole round. Fixed small MC is worse at 6 threads
   because the rounds don't come out even (16 blocks of 64 on 6 threads take 3
   rounds). The model shapes with m ≥ 32 now get more than one block. At 6 threads,
   mid went 1.00× → 1.47×, pointwise 1.00× → 2.33× and deep 1.02× → 2.30×.
2. **Parallel B packing.** The NR-column panels of B are independent, so the pool packs
   them, at least 4 panels per task. 6 / 12 threads, before → after: 1024³ 4.95× → 5.38×
   / 5.84× → 6.46×, 2048³ 5.09× → 4.99× / 6.12× → 6.32×. Bigger gains on the model
   shapes, where packing B is a large share of the work: stem 0.89× → 1.55×, mid
   1.49× → 3.27×, pointwise 2.36× → 2.84× (6 threads). **Kept.**
3. **2D ic × jc split** (prototype, **not kept**). Phases: B packed in parallel, all A
   blocks packed in parallel, then one task per (ic block, column chunk), with enough
   column chunks for ≥ 2T tasks. Workers write disjoint column ranges of row-major C,
   which safe Rust can't express with the current microkernel: its C argument is a
   `&mut [f32]` running to the end of the tile's rows. So the prototype built
   overlapping `&mut` slices from a raw pointer. That is fine for timing, but not
   sound to commit. Results at 6 threads (12 in brackets), against step 2:

   | split | 1024³ | 2048³ | stem | mid | pointwise | deep |
   |---|--:|--:|--:|--:|--:|--:|
   | rows only (step 2) | 5.01× | 4.77× | 1.59× | 3.36× | 2.85× (2.13×) | 2.26× (2.63×) |
   | 2D, MC = 128 | 5.01× | 4.78× | 3.49× | 4.13× | 2.65× (1.75×) | 1.76× (1.61×) |
   | 2D, MC from step 1¹ | 4.96× | 5.07× | 3.04× | 4.14× | 2.45× (1.56×) | 2.22× (2.07×) |

   ¹ A separate run. Its rows-only numbers: 1024³ 4.89×, 2048³ 4.82×, stem 1.65×,
   mid 3.30×, pointwise 2.85× (2.15×), deep 2.21× (2.68×).

   Square shapes tie (2048³ has ≥ 2T row blocks, so the prototype doesn't split
   columns at all; its spread is noise). It pays only when m is small: stem (m = 16)
   doubles and mid gains 25%. pointwise and deep lose, mostly at 12 threads, to the
   extra fork-join for packing A. Keeping it would mean a raw-pointer C in
   `packed::Microkernel` (shared with `packed` and `neon`) plus a smarter rows/columns
   policy, which is a design change for review. Worth revisiting once the `vision`
   model's real shapes are known.
4. **False sharing on C.** With the row split, workers meet only at a block boundary
   between two rows, and C rows of 1024 or 2048 floats are whole cache lines. The 2D
   prototype was run with column chunks rounded to NR (a boundary every 12 floats, so
   one shared 128-byte line per row per boundary) and to 96 floats (line-aligned). No
   difference beyond noise anywhere, stem and mid included: 1024³ 5.01× vs 4.87×, stem
   3.49× vs 3.46×, mid 4.13× vs 4.03×. A tile of C is written once per k-block (every
   1024 FMA steps at most), so a shared line is touched too rarely to matter. Nothing to
   fix.
5. **Minimum work per block.** Criterion after steps 1–2 runs on the global pool (12
   threads) and showed regressions the burst harness had hidden: 64³ −73%, 128³ −42%,
   stem −54%, pointwise −51%. A 64³ call is 8 µs of work; splitting it 12 ways costs
   more in wake-ups and in waiting for the slowest (E-)core. The harness was switched to
   the median call per burst so that latency counts. Blocks of one jc/pc step must then
   be worth at least 1 / 2 / 4 MFLOP; a step with one block packs B serially and stays
   on the calling thread:

   | min block | 64³ ×12 | 128³ ×6 / ×12 | 256³ ×6 / ×12 | stem ×12 | mid ×6 | pointwise ×12 | deep ×6 |
   |---|--:|--:|--:|--:|--:|--:|--:|
   | none (steps 1–2) | 0.59× | 1.33× / 0.99× | 3.01× / 2.52× | 0.67× | 2.72× | 0.66× | 1.86× |
   | 1 MFLOP | 0.98× | 1.39× / 0.86× | 3.17× / 2.60× | 1.00× | 2.84× | 0.64× | 1.80× |
   | 2 MFLOP | 0.99× | 1.13× / 0.88× | 2.89× / 2.49× | 1.04× | 2.75× | 0.59× | 1.92× |
   | **4 MFLOP** (kept) | 0.99× | 1.00× / 1.00× | 2.75× / 1.75× | 0.99× | 2.64× | 1.00× | 1.58× |

   **Kept 4 MFLOP** (`MIN_BLOCK_FLOPS`, about 40 µs of one P-core). It is the only
   setting that is never slower than one thread on any shape and thread count, at the
   cost of some 6-thread gains on small shapes (128³, deep). 512³ and up don't change.

Criterion, Task 21 → final, same machine, global pool (12 threads), baseline
`task22-before`, load average 6–7, GFLOP/s: 64³ 61.4 → 63.0, 128³ 79.8 → 81.9, 256³
145.3 → 197.4 (+44%), 512³ 325.7 → 486.1 (+49%), 1024³ 390.2 → 627.9 (+52%); stem 47.2 →
48.4, mid 67.5 → 86.5 (+32%), pointwise 81.6 → 80.5, deep 64.6 → 72.8 (+12%).

Final scaling, full `--variant parallel` report `20261215T125741Z-771a0f3-dirty` (load
average 9–10, so 6 threads competed with background work for P-cores; the harness
measured 5.0–5.4× at 1024³ ×6 at load average ~5). SIMD peaks in that run: 127.9 / 225.8
/ 422.0 / 661.8 / 851.4 GFLOP/s.

| threads | 1024³ GFLOP/s | speedup | 2048³ GFLOP/s | speedup | Task 21 (1024³ / 2048³) |
|--:|--:|--:|--:|--:|--:|
| 1 | 107.1 | 1.00× | 108.6 | 1.00× | 1.00× / 1.00× |
| 2 | 211.8 | 1.98× | 219.2 | 2.02× | 1.90× / 1.92× |
| 4 | 384.1 | 3.58× | 420.8 | 3.87× | 3.27× / 3.74× |
| 6 | 492.2 | 4.59× | 567.1 | 5.22× | 3.60× / 4.80× |
| 12 | 551.7 | 5.15× | 671.5 | 6.18× | 4.34× / 5.55× |

**Against the ≥ 4.5× target at 6 threads:** met at both sizes, 4.59× at 1024³ in the
loaded report (5.0–5.4× in the quieter harness runs) and 5.22× at 2048³. For scale,
the FMA probe itself only scales 5.2–5.3× from 1 to 6 threads, because P-cores clock
lower when all are busy. 2048³ on 6 threads is at 85.7% of the 6-thread peak.

**12 threads vs 6** (mixed P/E): 12 wins only on long, evenly split calls: 1024³
+12%, 2048³ +18%. Below that, it loses: 512³ 422.9 vs 486.5, mid 92.0 vs 179.9, deep
84.6 vs 104.3 GFLOP/s. That is the E-cores and the extra wake-ups. The rayon global pool
has 12 threads here, so `matmul()` on small and medium shapes would do better on a
6-thread pool. Choosing the thread count per call is left for the `vision` spec, where
the real layer shapes are known.
