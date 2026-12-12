//! Packed BLIS-style variant. So far: the microkernel interface and its scalar version;
//! the blocking loops that call it follow in Task 18.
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

    // Write back only the valid corner; padded rows and columns are dropped here.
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
mod tests {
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
    fn check_tile<const MR: usize, const NR: usize>(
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
        let kernel = microkernel_scalar::<MR, NR>;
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
