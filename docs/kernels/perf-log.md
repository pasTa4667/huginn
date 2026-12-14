# `kernels` perf log

One row per notable result, newest last. Rows come from the `## Perf-log rows` section
of the report; fill in the change column by hand. The report id names the local
directory `data/kernels/reports/<id>/` with the full `results.json` and `summary.md`.
Those stay on the machine that produced them and are not committed.

```sh
cargo run -p kernels --release --example report
```

Numbers are single-threaded release builds (median of 15 samples) unless a row says
otherwise. GFLOP/s = 2·m·k·n / median seconds. % of peak is against the single-thread
SIMD FMA peak below. A `-dirty` commit had uncommitted changes when the report ran.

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

## Results

| date | commit | variant | change | 512³ GFLOP/s | 1024³ GFLOP/s | stem | mid | pointwise | deep | report |
|---|---|---|---|--:|--:|--:|--:|--:|--:|---|
| 2026-12-10 | 9df57a0-dirty | naive | baseline i-j-k triple loop (unchanged since 9df57a0; only the report was dirty) | 2.8 (2.2%) | – | 4.3 | 3.0 | 3.9 | 2.8 | 20261210T115631Z-9df57a0-dirty |
| 2026-12-11 | e3f889f-dirty | reordered | i-k-j loop order: contiguous inner loop, auto-vectorised (`fmul.4s` + `fadd.4s`, no `fmla`) | 29.6 (25.6%) | 28.6 (24.7%) | 27.7 | 29.5 | 36.2 | 18.6 | 20261211T150255Z-e3f889f-dirty |
| 2026-12-12 | 070c0e0-dirty | tiled | cache blocking, MB × KB × NB = 64 × 64 × 256 (64 KiB B tile in L1); faster except at power-of-two n | 33.8 (26.2%) | 25.8 (20.0%) | 34.5 | 36.8 | 36.8 | 21.1 | 20261212T100320Z-070c0e0-dirty |
| 2026-12-12 | 85d41f7-dirty | packed | BLIS loops, MC × KC × NC = 128 × 128 × 1024, scalar 4×8 register tile; packing included | 49.0 (42.4%) | 48.3 (41.8%) | 24.5 | 35.5 | 39.9 | 36.6 | 20261212T114625Z-85d41f7-dirty |
| 2026-12-12 | 85d41f7-dirty | neon | `packed` loops (same MC × KC × NC) with an 8×12 NEON microkernel: 24 `fmla.4s` accumulators, untuned | 101.6 (78.4%) | 107.9 (83.3%) | 48.5 | 68.6 | 82.3 | 65.5 | 20261212T122301Z-85d41f7-dirty |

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
