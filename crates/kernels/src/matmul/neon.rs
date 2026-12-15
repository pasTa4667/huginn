//! NEON variant: the `packed` blocking loops with an 8 × 12 FMA microkernel.
//!
//! Only the microkernel and the block sizes are new. Packing, the blocking loops and the
//! overwrite-then-accumulate protocol are `packed`'s, so this file is all the
//! aarch64-specific code.
//!
//! **Register budget.** aarch64 has 32 128-bit vector registers. The 8 × 12 tile of C
//! is 8 rows × 3 vectors = 24 `float32x4_t` accumulators. Each step p loads the A column
//! (8 floats, 2 vectors) and the B row (12 floats, 3 vectors): 24 + 2 + 3 = 29
//! registers, so the whole tile stays in registers for all kc steps and C is touched
//! once per tile. A larger tile would spill; a smaller one does more loads per FMA.
//! `vfmaq_laneq_f32` multiplies a B vector by one lane of an A vector, so A never has to
//! be broadcast into registers of its own.
//!
//! **Latency vs throughput.** Each step issues 24 FMAs from 5 loads. An M3 P-core runs
//! 4 FMA pipes, each with a latency of about 4 cycles. To keep the pipes full, about
//! 4 × 4 = 16 FMAs must be in flight, and an FMA into the same accumulator must wait for
//! the previous one. With 24 independent accumulator chains, no FMA waits on its
//! predecessor, so the loop is bound by FMA throughput (24 FMAs ≈ 6 cycles per step),
//! not latency. One accumulator would run at a quarter of a single pipe.
//!
//! **Edges.** Full tiles are stored straight to C. Partial tiles (the last rows or
//! columns of a block) go through an 8 × 12 tile on the stack, then `write_tile` copies
//! out the valid corner, the same code the scalar kernel uses.
//!
//! **Block sizes** (tuned in Task 20; every attempt is in `docs/kernels/perf-log.md`).
//! - KC = 1024. A tile finishes kc FMA steps, then loads, adds and stores its 24 C
//!   vectors once per k-block. At KC = 128 that write-back came every 128 steps
//!   (~770 cycles), so it cost a few percent; KC = 1024 amortises it 8× better. The
//!   B micro-panel (KC × NR × 4 = 48 KiB) and one A micro-panel (KC × MR × 4 = 32 KiB)
//!   still fit the 128 KiB L1d together.
//! - MC = 128. The packed A block (MC × KC × 4 = 512 KiB) lives in L2. 64 and 256
//!   measured the same.
//! - NC = 2040 = 170 × NR. A full block has no edge tiles, and every n up to 2040 is a
//!   single block, so A is packed once per k-block. (NC = 1020 split n = 1024 into
//!   1020 + 4 and packed A a second time for a 4-column sliver.) The packed B block
//!   (KC × NC × 4 ≈ 8 MiB) fills half of the shared 16 MiB L2.
//!
//! Unrolling the k loop by 2 or 4 and aligning the pack buffers to 128-byte lines or
//! 16 KiB pages made no measurable difference, so neither is done.

use std::arch::aarch64::{
    float32x4_t, vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32,
};

use super::Dims;
use super::packed::{Blocks, blocked, write_tile};

pub(super) const MR: usize = 8;
pub(super) const NR: usize = 12;
/// f32 lanes per vector.
const LANES: usize = 4;

// The intrinsics are `#[target_feature(enable = "neon")]` functions. NEON is a baseline
// feature of every aarch64 target; this fails the build if it were ever turned off, so
// the `SAFETY` comments below can rely on it.
const _: () = assert!(cfg!(target_feature = "neon"));

/// Accumulators: `acc[i][j]` holds row i, columns `4j .. 4j + 4` of the tile.
type Tile = [[float32x4_t; NR / LANES]; MR];

/// Cache block sizes; derived in the module doc.
pub(super) const BLOCKS: Blocks = Blocks {
    mc: 128,
    kc: 1024,
    nc: 2040,
};

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    blocked::<MR, NR>(a, b, c, d, BLOCKS, microkernel);
}

/// `packed::Microkernel` for an 8 × 12 tile; same contract as `microkernel_scalar`.
pub(super) fn microkernel(
    a_panel: &[f32],
    b_panel: &[f32],
    c: &mut [f32],
    ldc: usize,
    rows: usize,
    cols: usize,
    accumulate: bool,
) {
    let kc = a_panel.len() / MR;
    assert!(
        a_panel.len() == MR * kc && b_panel.len() == kc * NR,
        "A and B panels must have the same depth"
    );
    assert!(rows <= MR && cols <= NR, "tile larger than MR × NR");
    assert!(
        rows == 0 || c.len() >= (rows - 1) * ldc + cols,
        "C too short for the tile"
    );

    let acc = multiply(a_panel, b_panel);
    if rows == MR && cols == NR {
        store_full(&acc, c, ldc, accumulate);
    } else {
        let mut tile = [[0.0f32; NR]; MR];
        for (row, acc_row) in tile.iter_mut().zip(&acc) {
            for (chunk, &v) in row.chunks_exact_mut(LANES).zip(acc_row) {
                // SAFETY: `chunk` is exactly 4 floats of `tile`, so the 4-float store is
                // in bounds; `vst1q_f32` only needs f32 alignment. NEON is enabled.
                unsafe { vst1q_f32(chunk.as_mut_ptr(), v) };
            }
        }
        write_tile(&tile, c, ldc, rows, cols, accumulate);
    }
}

/// The kc rank-1 updates: `acc += A column p ⊗ B row p` for every step p.
#[inline(always)]
fn multiply(a_panel: &[f32], b_panel: &[f32]) -> Tile {
    // SAFETY: NEON is enabled (checked at compile time above); no memory is accessed.
    let zero = unsafe { vdupq_n_f32(0.0) };
    let mut acc: Tile = [[zero; NR / LANES]; MR];
    for (a, b) in a_panel.chunks_exact(MR).zip(b_panel.chunks_exact(NR)) {
        let (a, b) = (a.as_ptr(), b.as_ptr());
        // SAFETY: `a` is a chunk of exactly MR = 8 floats and `b` of exactly NR = 12, so
        // the loads at offsets 0 and 4 of `a` and 0, 4 and 8 of `b` (4 floats each) are
        // in bounds; `vld1q_f32` only needs f32 alignment. NEON is enabled (see above).
        let (a_lo, a_hi, b) = unsafe {
            (
                vld1q_f32(a),
                vld1q_f32(a.add(4)),
                [vld1q_f32(b), vld1q_f32(b.add(4)), vld1q_f32(b.add(8))],
            )
        };
        fma_row::<0>(&mut acc[0], &b, a_lo);
        fma_row::<1>(&mut acc[1], &b, a_lo);
        fma_row::<2>(&mut acc[2], &b, a_lo);
        fma_row::<3>(&mut acc[3], &b, a_lo);
        fma_row::<0>(&mut acc[4], &b, a_hi);
        fma_row::<1>(&mut acc[5], &b, a_hi);
        fma_row::<2>(&mut acc[6], &b, a_hi);
        fma_row::<3>(&mut acc[7], &b, a_hi);
    }
    acc
}

/// One row of the tile: `acc_row += a[LANE] · b_row` (the lane is an immediate, so it
/// has to be a const generic).
#[inline(always)]
fn fma_row<const LANE: i32>(
    acc_row: &mut [float32x4_t; NR / LANES],
    b_row: &[float32x4_t; NR / LANES],
    a: float32x4_t,
) {
    for (acc, &b) in acc_row.iter_mut().zip(b_row) {
        // SAFETY: NEON is enabled (checked at compile time above); registers only.
        *acc = unsafe { vfmaq_laneq_f32::<LANE>(*acc, b, a) };
    }
}

/// Full tile: store (or load, add and store) each 4-float chunk of the 8 rows of C.
#[inline(always)]
fn store_full(acc: &Tile, c: &mut [f32], ldc: usize, accumulate: bool) {
    for (i, acc_row) in acc.iter().enumerate() {
        let c_row = &mut c[i * ldc..i * ldc + NR];
        for (chunk, &v) in c_row.chunks_exact_mut(LANES).zip(acc_row) {
            let p = chunk.as_mut_ptr();
            // SAFETY: `chunk` is exactly 4 floats of C (the slice above is bounds-checked),
            // so the 4-float load and store are in bounds; both only need f32 alignment.
            // NEON is enabled (see above).
            unsafe {
                let v = if accumulate {
                    vaddq_f32(vld1q_f32(p), v)
                } else {
                    v
                };
                vst1q_f32(p, v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::packed::tests::check_tile;
    use super::*;

    /// Every tile shape from 1 × 1 to MR × NR: the full-tile fast path and every edge.
    fn check_every_tile(kc: usize, accumulate: bool) {
        for rows in 1..=MR {
            for cols in 1..=NR {
                check_tile::<MR, NR>(microkernel, rows, kc, cols, accumulate);
            }
        }
    }

    #[test]
    fn neon_overwrites_full_and_edge_tiles() {
        check_every_tile(37, false);
    }

    #[test]
    fn neon_accumulates_into_full_and_edge_tiles() {
        check_every_tile(37, true);
    }

    #[test]
    fn neon_with_kc_zero_zeroes_or_keeps_the_tile() {
        check_every_tile(0, false);
        check_every_tile(0, true);
    }

    #[test]
    fn neon_with_kc_one_is_an_outer_product() {
        check_every_tile(1, false);
        check_every_tile(1, true);
    }

    #[test]
    #[should_panic(expected = "tile larger than MR × NR")]
    fn neon_rejects_rows_beyond_mr() {
        microkernel(
            &[0.0; MR],
            &[0.0; NR],
            &mut [0.0; 200],
            NR,
            MR + 1,
            NR,
            false,
        );
    }

    #[test]
    #[should_panic(expected = "tile larger than MR × NR")]
    fn neon_rejects_cols_beyond_nr() {
        microkernel(
            &[0.0; MR],
            &[0.0; NR],
            &mut [0.0; 200],
            NR + 1,
            MR,
            NR + 1,
            false,
        );
    }

    #[test]
    #[should_panic(expected = "A and B panels must have the same depth")]
    fn neon_rejects_mismatched_panels() {
        microkernel(
            &[0.0; 2 * MR],
            &[0.0; NR],
            &mut [0.0; 200],
            NR,
            MR,
            NR,
            false,
        );
    }

    #[test]
    #[should_panic(expected = "C too short for the tile")]
    fn neon_rejects_short_c() {
        // A full tile needs (MR − 1)·ldc + NR floats; one fewer must not reach the stores.
        let ldc = NR + 3;
        let mut c = vec![0.0; (MR - 1) * ldc + NR - 1];
        microkernel(&[0.0; MR], &[0.0; NR], &mut c, ldc, MR, NR, false);
    }
}
