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

`naive` stops at 512³ (`max_size`), so it has no 1024³ entry.
