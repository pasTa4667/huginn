//! Cache-blocking variant: `reordered`'s i-k-j loops, run one tile at a time.
//!
//! `reordered` streams all of B once per row of A. Above ~180² B no longer fits in the
//! 128 KiB L1d, so every row of A re-reads B from L2: at 1024³ that is 4 MiB × 1024 rows
//! = 4 GiB of L2 traffic, each B element used once per load.
//!
//! Here the loops are split into tiles of MB rows × KB depth × NB columns, in the order
//! i-tile → k-tile → j-tile, with the same i-k-j loops inside a tile. One tile touches:
//! - a B tile, KB × NB = 64 × 256 floats = 64 KiB: loaded into L1 once, then used by all
//!   MB = 64 rows of the A tile. That is 64 uses per L2 load instead of 1, so B's L2
//!   traffic at 1024³ drops from 4 GiB to 64 MiB;
//! - an A tile, MB × KB = 64 × 64 floats = 16 KiB: it stays in L1 while the j-tiles go by,
//!   so it is reused n / NB times;
//! - one row of the C tile at a time, NB floats = 1 KiB.
//!
//! About 81 KiB in total, leaving room in L1 for the C rows and stray lines. The 16 MiB L2
//! holds all of A, B and C up to 1024³ (12 MiB), so no second blocking level is needed
//! for this variant's sizes; that comes with `packed`'s MC/KC/NC.
//!
//! What doesn't change: the inner loop is `reordered`'s auto-vectorised `fmul.4s` +
//! `fadd.4s` loop, and the C row is still loaded and stored for every p. Tiling only takes
//! the L2 misses out from under it, so the gain is modest (~30 → ~35–37 GFLOP/s).
//!
//! Tiles are copied nowhere: a B tile is KB rows of NB floats, each 4n bytes apart. When n
//! is a power of two those rows map onto a few L1 sets and evict each other. At n = 1024
//! the 64 rows × 2 cache lines fall into 32 of the 128 sets (assuming 8 ways), so only a
//! quarter of L1 is usable and `tiled` is *slower* than `reordered`. Copying tiles into
//! contiguous buffers is `packed`'s job. Block-size attempts are in the perf log.

use super::Dims;

/// Rows of A and C per tile.
const MB: usize = 64;
/// Columns of A and rows of B per tile.
const KB: usize = 64;
/// Columns of B and C per tile.
const NB: usize = 256;

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    d.check(a, b, c);
    let Dims { m, k, n } = d;
    // Tiles over k accumulate into C, so it starts at zero; that is also the answer for k = 0.
    c.fill(0.0);
    for i0 in (0..m).step_by(MB) {
        let i1 = (i0 + MB).min(m);
        for p0 in (0..k).step_by(KB) {
            let p1 = (p0 + KB).min(k);
            for j0 in (0..n).step_by(NB) {
                let j1 = (j0 + NB).min(n);
                // One tile: C[i0..i1, j0..j1] += A[i0..i1, p0..p1] · B[p0..p1, j0..j1].
                for i in i0..i1 {
                    let a_row = &a[i * k + p0..i * k + p1];
                    let c_row = &mut c[i * n + j0..i * n + j1];
                    for (&a_ip, p) in a_row.iter().zip(p0..) {
                        let b_row = &b[p * n + j0..p * n + j1];
                        for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                            *c_ij += a_ip * b_pj;
                        }
                    }
                }
            }
        }
    }
}
