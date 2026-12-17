//! Parallel variant: the `neon` kernel and blocks, with the ic (MC) blocks of each k-block
//! spread over the current rayon pool.
//!
//! **What runs in parallel.** For one jc/pc step, B is packed first: its NR-column panels
//! are independent, so the pool packs them in parallel. The packed KC × NC block is then
//! shared and read-only. Each ic block of A is packed and multiplied independently, and
//! it writes only its own rows of C. Those rows are a contiguous slice of C, so
//! `par_chunks_mut` hands each worker its rows with no `unsafe` and no locking.
//!
//! **Granularity** (Task 22; every attempt is in `docs/kernels/perf-log.md`). The ic
//! blocks are not a fixed MC = 128. [`block_rows`] picks the rows per block from the
//! pool size: the fewest blocks that are a multiple of the thread count, at least two per
//! thread, and at most 128 rows (`neon`'s MC). A 1024-row C on 6 threads is then 12 blocks of
//! 88 rows, not 8 of 128, which would need two rounds on 6 threads and cap the speedup at
//! 4×. Two blocks per thread leave rayon room to balance uneven cores, which matters at
//! 12 threads, where E-cores join. MC between 64 and 128 measured the same on one thread
//! (Task 20), so smaller blocks cost nothing there.
//!
//! Small problems split the other way: a block must be worth at least
//! [`MIN_BLOCK_FLOPS`] of one jc/pc step. Below that, waking workers costs more than
//! they save. Without the minimum, 64³ and `stem` ran at about 0.6× of one thread on
//! 12 threads. A step with a single block packs B serially and never touches the pool.
//!
//! **False sharing.** Workers share a cache line of C only where one block's last row
//! meets the next one's first, and each tile of C is written once per k-block, so there
//! is nothing to measure. (A 2D split with unaligned column boundaries didn't show any
//! either; see the perf log.)
//!
//! **Packed A.** Every ic block gets its own packed-A buffer, allocated once per call
//! before the loops (about m × KC floats in total, 4 MiB at m = 1024). So no worker shares a
//! buffer, and nothing allocates inside the loops. One buffer per worker would need less
//! memory, but rayon doesn't say which worker runs which block.
//!
//! **Same result as `neon`.** Each element of C gets the same FMAs in the same order as
//! in the single-threaded loops, whatever the thread count, so the output is bitwise
//! identical to `neon` (tested).
//!
//! Threads come from the caller's rayon pool (`ThreadPool::install`), or the global
//! pool, which has one thread per core.

use rayon::prelude::*;

use super::Dims;
use super::pack::{pack_a, pack_b, packed_len};
use super::packed::{Blocks, Microkernel};

// On aarch64, the tuned NEON kernel and blocks; elsewhere `packed`'s scalar ones.
#[cfg(target_arch = "aarch64")]
use super::neon::{BLOCKS, MR, NR};
#[cfg(target_arch = "aarch64")]
const KERNEL: Microkernel = super::neon::microkernel;
#[cfg(not(target_arch = "aarch64"))]
use super::packed::{BLOCKS, MR, NR};
#[cfg(not(target_arch = "aarch64"))]
const KERNEL: Microkernel = super::packed::microkernel_scalar::<MR, NR>;

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    blocked_parallel::<MR, NR>(a, b, c, d, BLOCKS, KERNEL);
}

/// Least work worth a parallel task: about 40 µs for one P-core. Waking a worker (and
/// waiting for the slowest one) costs more than splitting smaller blocks saves.
const MIN_BLOCK_FLOPS: usize = 4_000_000;

/// Rows per ic block for `threads` workers, a multiple of `mr`.
///
/// m is split into `threads × j` blocks for the smallest j ≥ 2 whose rows fit in `max`
/// (`max ≥ mr`), so every thread gets at least two blocks of about equal size. Blocks
/// are never smaller than `min` rows, though, even if that leaves threads idle or
/// exceeds `max`.
fn block_rows(m: usize, threads: usize, mr: usize, max: usize, min: usize) -> usize {
    let split = (2..)
        .map(|j| m.div_ceil(threads * j).next_multiple_of(mr).max(mr))
        .find(|&rows| rows <= max)
        .expect("rows reach mr once threads × j ≥ m");
    split.max(min.next_multiple_of(mr))
}

/// Fewest rows, a multiple of `mr`, that give a block of one `kc × nc` step at least
/// [`MIN_BLOCK_FLOPS`]. `kc` and `nc` must be positive.
fn min_block_rows(kc: usize, nc: usize, mr: usize) -> usize {
    MIN_BLOCK_FLOPS.div_ceil(2 * kc * nc).next_multiple_of(mr)
}

/// `packed::blocked` with a parallel ic loop: jc → pc → (ic in parallel) → jr → ir.
fn blocked_parallel<const MR: usize, const NR: usize>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    d: Dims,
    blocks: Blocks,
    kernel: Microkernel,
) {
    d.check(a, b, c);
    let Dims { m, k, n } = d;
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    // `blocks.mc` caps the split; the pool size and the work of a full step decide it.
    let min = min_block_rows(k.min(blocks.kc), n.min(blocks.nc), MR);
    let mc_max = block_rows(m, rayon::current_num_threads(), MR, blocks.mc, min);
    // One packed-A buffer per ic block, each big enough for a full block.
    let a_len = packed_len(m.min(mc_max), MR, k.min(blocks.kc));
    let mut ap = vec![0.0; m.div_ceil(mc_max) * a_len];
    let mut bp = vec![0.0; packed_len(n.min(blocks.nc), NR, k.min(blocks.kc))];

    for jc in (0..n).step_by(blocks.nc) {
        let nc = (n - jc).min(blocks.nc);
        for pc in (0..k).step_by(blocks.kc) {
            let kc = (k - pc).min(blocks.kc);
            if m <= mc_max {
                // One ic block: the step is too small to be worth waking the pool.
                pack_b::<NR>(b, n, pc..pc + kc, jc..jc + nc, &mut bp);
            } else {
                // Panel p holds columns jc + p·NR ..; at least 4 panels per task.
                bp[..packed_len(nc, NR, kc)]
                    .par_chunks_mut(NR * kc)
                    .enumerate()
                    .with_min_len(4)
                    .for_each(|(p, panel)| {
                        let j0 = jc + p * NR;
                        pack_b::<NR>(b, n, pc..pc + kc, j0..(j0 + NR).min(jc + nc), panel);
                    });
            }
            let bp = &bp;
            // Chunk i is A buffer i and C rows i·mc_max .. (the last block may be short).
            ap.par_chunks_mut(a_len)
                .zip(c.par_chunks_mut(mc_max * n))
                .enumerate()
                .for_each(|(block, (ap, c_rows))| {
                    let ic = block * mc_max;
                    let mc = c_rows.len() / n;
                    pack_a::<MR>(a, k, ic..ic + mc, pc..pc + kc, ap);
                    for jr in (0..nc).step_by(NR) {
                        let b_panel = &bp[jr * kc..(jr + NR) * kc];
                        for ir in (0..mc).step_by(MR) {
                            let a_panel = &ap[ir * kc..(ir + MR) * kc];
                            kernel(
                                a_panel,
                                b_panel,
                                &mut c_rows[ir * n + jc + jr..],
                                n,
                                (mc - ir).min(MR),
                                (nc - jr).min(NR),
                                pc != 0,
                            );
                        }
                    }
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::random_matrix;

    /// Same blocks and microkernel, one thread: every element of C sees the same FMAs in
    /// the same order, so `parallel` must match it bit for bit.
    #[cfg(target_arch = "aarch64")]
    const SERIAL: super::super::MatmulFn = super::super::neon::matmul;
    #[cfg(not(target_arch = "aarch64"))]
    const SERIAL: super::super::MatmulFn = super::super::packed::matmul;

    #[test]
    fn block_rows_gives_each_thread_at_least_two_blocks() {
        // m, threads → rows per block (MR = 8, at most 128, no minimum).
        for (m, threads, rows) in [
            (1024, 6, 88),  // 12 blocks: 11 × 88 + 56
            (1024, 12, 48), // 24 → 22 blocks after rounding up to MR
            (1024, 4, 128), // 8 blocks already fit
            (1024, 1, 128), // single thread: the cap decides
            (2048, 6, 120), // 12 blocks would be 176 rows; 18 blocks fit
            (16, 6, 8),     // fewer rows than threads: one MR strip each
            (3, 4, 8),      // a single short strip
        ] {
            assert_eq!(
                block_rows(m, threads, 8, 128, 0),
                rows,
                "m = {m}, {threads} threads"
            );
        }
    }

    #[test]
    fn block_rows_respects_the_minimum_work_per_block() {
        // The minimum is rounded up to MR and wins over the split, and over the cap.
        assert_eq!(block_rows(1024, 6, 8, 128, 100), 104);
        assert_eq!(block_rows(1024, 6, 8, 128, 80), 88);
        assert_eq!(block_rows(256, 12, 8, 128, 1000), 1000);
    }

    #[test]
    fn min_block_rows_keeps_small_steps_in_one_block() {
        // One 64³ step is 0.5 MFLOP, under the minimum: one block, no parallel work.
        let rows = min_block_rows(64, 64, 8);
        assert!(rows >= 64, "{rows}");
        // A 1024³ step has room for blocks down to MR.
        assert_eq!(min_block_rows(1024, 1024, 8), 8);
    }

    #[test]
    fn matches_the_serial_twin_bitwise_at_any_thread_count() {
        // Several MC blocks (one short), several KC blocks and an NC edge, so every block
        // boundary is split between workers.
        for d in [
            Dims {
                m: 3 * 128 + 5,
                k: 1025,
                n: 13,
            },
            Dims {
                m: 260,
                k: 7,
                n: 2041,
            },
            // Over the minimum work per block, so the split depends on the thread count.
            Dims {
                m: 300,
                k: 300,
                n: 300,
            },
            Dims { m: 1, k: 1, n: 1 },
        ] {
            let a = random_matrix(d.m * d.k, 1);
            let b = random_matrix(d.k * d.n, 2);
            let mut want = vec![f32::NAN; d.m * d.n];
            SERIAL(&a, &b, &mut want, d);
            for threads in [1, 2, 5] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut got = vec![f32::NAN; d.m * d.n];
                pool.install(|| matmul(&a, &b, &mut got, d));
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(g, w)| g.to_bits() == w.to_bits()),
                    "{d:?} on {threads} threads differs from the serial result"
                );
            }
        }
    }
}
