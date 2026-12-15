//! Packed BLIS-style variant: five blocking loops around a register-tiled microkernel.
//!
//! The microkernel computes one MR × NR tile of C from an MR-row panel of packed A and an
//! NR-column panel of packed B (layouts in `pack`). It keeps the whole tile in an
//! `[[f32; NR]; MR]` accumulator and runs kc rank-1 updates on it: step p multiplies
//! column p of the A panel (MR floats) by row p of the B panel (NR floats) and adds the
//! outer product to the tile. Each loaded A value is used NR times and each B value MR
//! times, while C is read and written once per tile instead of once per step as in
//! `tiled`. That ratio, MR·NR FMAs per MR + NR loads, is what register blocking buys.
//!
//! Edge tiles cost nothing extra in the loop: packing pads short panels with zeros, so the
//! kernel always computes a full MR × NR tile, and only the valid `rows × cols` corner is
//! written back.
//!
//! The kernel overwrites C on the first k-block and adds to it on later ones (when kc < k
//! the blocking loops split k into several blocks). Overwriting on the first block means
//! C never has to be zeroed up front.
//!
//! Cache blocks target the M3 Pro P-core's 128 KiB L1d and 16 MiB L2:
//! MC × KC × 4 = 64 KiB of packed A plus KC × NR × 4 = 4 KiB of B per
//! micro-panel fits comfortably in L1, with room for C. KC × NC × 4 = 512 KiB
//! of packed B, reused across all MC-row blocks, fits in L2 alongside the A block
//! and MC × NC × 4 = 512 KiB C block. The loops take the block sizes as an argument;
//! `neon` uses its own, tuned ones.

use super::Dims;
use super::pack::{pack_a, pack_b, packed_len};

// Register tile for the scalar kernel; NEON can supply a different tile and kernel.
pub(super) const MR: usize = 4;
pub(super) const NR: usize = 8;

/// Cache block sizes for the blocking loops: an MC × KC block of A and a KC × NC block of
/// B are packed at a time. Each variant built on the loops supplies its own. Any positive
/// sizes are correct; they need not be multiples of MR or NR.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocks {
    pub mc: usize,
    pub kc: usize,
    pub nc: usize,
}

pub(super) const BLOCKS: Blocks = Blocks {
    mc: 128,
    kc: 128,
    nc: 1024,
};

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    blocked::<MR, NR>(a, b, c, d, BLOCKS, microkernel_scalar::<MR, NR>);
}

/// Shared jc → pc → ic → jr → ir loops. A new microkernel supplies its MR/NR, block
/// sizes and function; packing and edge handling stay the same.
///
/// Both pack buffers are allocated once per call, before any blocking loop. Only the
/// active packed prefixes are read, so edge blocks reuse the same storage.
pub(super) fn blocked<const MR: usize, const NR: usize>(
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
    let mut ap = vec![0.0; packed_len(m.min(blocks.mc), MR, k.min(blocks.kc))];
    let mut bp = vec![0.0; packed_len(n.min(blocks.nc), NR, k.min(blocks.kc))];

    for jc in (0..n).step_by(blocks.nc) {
        let nc = (n - jc).min(blocks.nc);
        for pc in (0..k).step_by(blocks.kc) {
            let kc = (k - pc).min(blocks.kc);
            pack_b::<NR>(b, n, pc..pc + kc, jc..jc + nc, &mut bp);
            for ic in (0..m).step_by(blocks.mc) {
                let mc = (m - ic).min(blocks.mc);
                pack_a::<MR>(a, k, ic..ic + mc, pc..pc + kc, &mut ap);
                for jr in (0..nc).step_by(NR) {
                    let b_panel = &bp[jr * kc..(jr + NR) * kc];
                    for ir in (0..mc).step_by(MR) {
                        let a_panel = &ap[ir * kc..(ir + MR) * kc];
                        kernel(
                            a_panel,
                            b_panel,
                            &mut c[(ic + ir) * n + jc + jr..],
                            n,
                            (mc - ir).min(MR),
                            (nc - jr).min(NR),
                            pc != 0,
                        );
                    }
                }
            }
        }
    }
}

/// Computes one tile of C from a packed A panel and a packed B panel.
///
/// Arguments: `(a_panel, b_panel, c, ldc, rows, cols, accumulate)`.
/// - `a_panel` is MR × kc and `b_panel` is kc × NR, packed by `pack_a::<MR>` and
///   `pack_b::<NR>`; their lengths give kc.
/// - `c` starts at the tile's top-left element and has row stride `ldc`.
/// - Only the top-left `rows × cols` of the tile is written (`rows ≤ MR`, `cols ≤ NR`):
///   overwritten if `accumulate` is false, added to if it is true.
///
/// A function type rather than a trait, so the blocking loops take any kernel, scalar or
/// NEON, together with its MR and NR as const generics.
pub(super) type Microkernel = fn(&[f32], &[f32], &mut [f32], usize, usize, usize, bool);

/// The portable microkernel: plain scalar code over an `[[f32; NR]; MR]` accumulator.
///
/// `inline(never)`: compiled on its own, LLVM vectorises the rank-1 update into
/// `fmul.4s` + `fadd.4s`. Inlined into the blocking loops, it sometimes doesn't: when
/// `blocked` started taking its block sizes as an argument (Task 20), the release build
/// of `packed::matmul` came out all scalar and ran at a quarter of the speed
/// (11.8 instead of 48 GFLOP/s at 1024³). One call per tile costs nothing measurable.
#[inline(never)]
pub(super) fn microkernel_scalar<const MR: usize, const NR: usize>(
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

    let mut acc = [[0.0f32; NR]; MR];
    // Step p: acc += (column p of the A panel) ⊗ (row p of the B panel).
    for (a_col, b_row) in a_panel.chunks_exact(MR).zip(b_panel.chunks_exact(NR)) {
        for (acc_row, &a_ip) in acc.iter_mut().zip(a_col) {
            for (acc_ij, &b_pj) in acc_row.iter_mut().zip(b_row) {
                *acc_ij += a_ip * b_pj;
            }
        }
    }

    write_tile(&acc, c, ldc, rows, cols, accumulate);
}

/// Writes the top-left `rows × cols` of a finished accumulator tile to C (row stride
/// `ldc`): overwrite, or add if `accumulate`. The padded rows and columns are dropped here.
/// Shared by every microkernel for its edge tiles.
pub(super) fn write_tile<const MR: usize, const NR: usize>(
    acc: &[[f32; NR]; MR],
    c: &mut [f32],
    ldc: usize,
    rows: usize,
    cols: usize,
    accumulate: bool,
) {
    for (i, acc_row) in acc[..rows].iter().enumerate() {
        let c_row = &mut c[i * ldc..i * ldc + cols];
        if accumulate {
            c_row.iter_mut().zip(acc_row).for_each(|(c, &v)| *c += v);
        } else {
            c_row.copy_from_slice(&acc_row[..cols]);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::pack::{pack_a, pack_b};
    use super::*;
    use crate::measure::random_matrix;

    /// Extra floats between C rows, so writes past `cols` show up.
    const GAP: usize = 3;

    /// Runs `kernel` on a `rows × kc` A and a `kc × cols` B, packed into panels of MR and
    /// NR, and checks the tile against an f64 oracle.
    ///
    /// C has row stride `cols + GAP` and one spare row; everything outside the tile is NaN
    /// and must stay NaN. With `accumulate`, the tile starts with random values c0 and the
    /// expected result is c0 + A·B. The bound is the suite's `2·k·ε·Σ|a||b|`, with c0
    /// counted as one more term (c0 · 1).
    pub(in crate::matmul) fn check_tile<const MR: usize, const NR: usize>(
        kernel: Microkernel,
        rows: usize,
        kc: usize,
        cols: usize,
        accumulate: bool,
    ) {
        let a = random_matrix(rows * kc, 1);
        let b = random_matrix(kc * cols, 2);
        let mut a_panel = vec![f32::NAN; MR * kc];
        let mut b_panel = vec![f32::NAN; kc * NR];
        pack_a::<MR>(&a, kc, 0..rows, 0..kc, &mut a_panel);
        pack_b::<NR>(&b, cols, 0..kc, 0..cols, &mut b_panel);

        let ldc = cols + GAP;
        let c0 = random_matrix(rows * cols, 3);
        let mut c = vec![f32::NAN; (rows + 1) * ldc];
        if accumulate {
            for i in 0..rows {
                c[i * ldc..i * ldc + cols].copy_from_slice(&c0[i * cols..(i + 1) * cols]);
            }
        }

        kernel(&a_panel, &b_panel, &mut c, ldc, rows, cols, accumulate);

        let eps = f32::EPSILON as f64;
        for i in 0..rows + 1 {
            for j in 0..ldc {
                let got = c[i * ldc + j];
                if i >= rows || j >= cols {
                    assert!(got.is_nan(), "wrote outside the tile at ({i}, {j})");
                    continue;
                }
                let (mut want, mut sum_abs, mut terms) = (0.0f64, 0.0f64, kc);
                for p in 0..kc {
                    let (aip, bpj) = (a[i * kc + p] as f64, b[p * cols + j] as f64);
                    want += aip * bpj;
                    sum_abs += (aip * bpj).abs();
                }
                if accumulate {
                    let c0_ij = c0[i * cols + j] as f64;
                    want += c0_ij;
                    sum_abs += c0_ij.abs();
                    terms += 1;
                }
                let err = (got as f64 - want).abs();
                let bound = 2.0 * terms as f64 * eps * sum_abs;
                assert!(
                    err <= bound,
                    "({i}, {j}) of {rows}×{kc}×{cols}: got {got}, want {want}, \
                     error {err:e} > bound {bound:e}"
                );
            }
        }
    }

    /// Every tile shape of interest for one MR × NR: full, short in rows, short in
    /// columns, both, and a single element.
    fn check_all_tiles<const MR: usize, const NR: usize>(kc: usize, accumulate: bool) {
        let kernel: Microkernel = microkernel_scalar::<MR, NR>;
        for (rows, cols) in [
            (MR, NR),
            (MR - 1, NR),
            (MR, NR - 1),
            (MR - 1, NR - 2),
            (1, 1),
        ] {
            check_tile::<MR, NR>(kernel, rows, kc, cols, accumulate);
        }
    }

    #[test]
    fn blocking_supports_a_different_register_tile() {
        // Neither MC nor NC is a multiple of this tile. Each block needs padding,
        // and all five loops must still cover every output exactly once per pc.
        let d = Dims {
            m: BLOCKS.mc + 1,
            k: BLOCKS.kc + 1,
            n: BLOCKS.nc + 1,
        };
        let a = vec![1.0; d.m * d.k];
        let b = vec![1.0; d.k * d.n];
        let mut c = vec![f32::NAN; d.m * d.n];
        blocked::<6, 10>(&a, &b, &mut c, d, BLOCKS, microkernel_scalar::<6, 10>);
        assert!(c.iter().all(|&value| value == d.k as f32));
    }

    #[test]
    fn scalar_overwrites_full_and_edge_tiles() {
        check_all_tiles::<4, 8>(37, false);
        check_all_tiles::<8, 12>(37, false);
    }

    #[test]
    fn scalar_accumulates_into_full_and_edge_tiles() {
        check_all_tiles::<4, 8>(37, true);
        check_all_tiles::<8, 12>(37, true);
    }

    #[test]
    fn scalar_with_kc_zero_zeroes_or_keeps_the_tile() {
        // Overwrite with an empty sum gives zeros; accumulate leaves c0 exactly.
        check_all_tiles::<4, 8>(0, false);
        check_all_tiles::<4, 8>(0, true);
    }

    #[test]
    fn scalar_with_kc_one_is_an_outer_product() {
        check_all_tiles::<4, 8>(1, false);
        check_all_tiles::<4, 8>(1, true);
    }

    #[test]
    #[should_panic(expected = "tile larger than MR × NR")]
    fn scalar_rejects_rows_beyond_mr() {
        microkernel_scalar::<2, 2>(&[0.0; 2], &[0.0; 2], &mut [0.0; 9], 3, 3, 2, false);
    }

    #[test]
    #[should_panic(expected = "tile larger than MR × NR")]
    fn scalar_rejects_cols_beyond_nr() {
        microkernel_scalar::<2, 2>(&[0.0; 2], &[0.0; 2], &mut [0.0; 9], 3, 2, 3, false);
    }

    #[test]
    #[should_panic(expected = "A and B panels must have the same depth")]
    fn scalar_rejects_mismatched_panels() {
        microkernel_scalar::<2, 2>(&[0.0; 4], &[0.0; 2], &mut [0.0; 4], 2, 2, 2, false);
    }
}
