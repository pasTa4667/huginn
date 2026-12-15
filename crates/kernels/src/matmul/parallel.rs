//! Parallel variant: the `neon` kernel and blocks, with the ic (MC) blocks of each k-block
//! spread over the current rayon pool.
//!
//! **What runs in parallel.** For one jc/pc step, the packed KC × NC block of B is shared
//! and read-only. Each MC-row block of A is packed and multiplied independently, and it
//! writes only its own MC rows of C. Those rows are a contiguous slice of C, so
//! `par_chunks_mut` hands each worker its rows with no `unsafe` and no locking. Workers
//! can share a cache line of C only where one block's last row meets the next one's first.
//! Packing B stays serial: it is about 1/(2·MC) of the FLOPs of the block it feeds.
//!
//! **Packed A.** Every ic block gets its own packed-A buffer, allocated once per call
//! before the loops (m × KC floats in total, 4 MiB at m = 1024). So no worker shares a
//! buffer, and nothing allocates inside the loops. One buffer per worker would need less
//! memory, but rayon doesn't say which worker runs which block.
//!
//! **Same result as `neon`.** Each element of C gets the same FMAs in the same order as
//! in the single-threaded loops, whatever the thread count, so the output is bitwise
//! identical to `neon` (tested).
//!
//! **Granularity.** With MC = 128, a 1024-row C has only 8 ic blocks, so 6 threads take
//! two rounds and 12 threads can't all be busy. Finer splits are Task 22's study.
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
    // One packed-A buffer per ic block, each big enough for a full MC × KC block.
    let a_len = packed_len(m.min(blocks.mc), MR, k.min(blocks.kc));
    let mut ap = vec![0.0; m.div_ceil(blocks.mc) * a_len];
    let mut bp = vec![0.0; packed_len(n.min(blocks.nc), NR, k.min(blocks.kc))];

    for jc in (0..n).step_by(blocks.nc) {
        let nc = (n - jc).min(blocks.nc);
        for pc in (0..k).step_by(blocks.kc) {
            let kc = (k - pc).min(blocks.kc);
            pack_b::<NR>(b, n, pc..pc + kc, jc..jc + nc, &mut bp);
            let bp = &bp;
            // Chunk i is A buffer i and C rows i·MC .. i·MC + mc (the last block may be short).
            ap.par_chunks_mut(a_len)
                .zip(c.par_chunks_mut(blocks.mc * n))
                .enumerate()
                .for_each(|(block, (ap, c_rows))| {
                    let ic = block * blocks.mc;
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
