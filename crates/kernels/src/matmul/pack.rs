//! Packing: copy a block of A or B into the order the microkernel reads it.
//!
//! The microkernel computes one MR × NR tile of C as kc rank-1 updates. Step p needs
//! column p of an MR-row strip of A and row p of an NR-column strip of B. In the
//! row-major originals these are awkward: the A column is MR floats each `lda` apart,
//! and the B rows of a strip are `ldb` apart, which at power-of-two widths maps them onto
//! a few L1 sets (the 1024³ slowdown in `tiled`).
//!
//! Packing copies each strip into a *panel* laid out in exactly that reading order:
//! - `pack_a::<MR>`: MR-row panels, column-major inside a panel. Step p reads
//!   `panel[p·MR .. p·MR + MR]`.
//! - `pack_b::<NR>`: NR-column panels, row-major inside a panel. Step p reads
//!   `panel[p·NR .. p·NR + NR]`.
//!
//! So the microkernel walks both operands strictly forward, MR and NR floats per step:
//! two linear streams that use every cache line in full, are easy for the prefetcher,
//! and don't depend on the matrix width. Panels sit back to back, so a whole packed
//! block is one contiguous buffer.
//!
//! A last panel that is short of MR rows or NR columns is padded with zeros. The
//! microkernel then always runs a full MR × NR tile without branches in its loop; the
//! padded rows and columns of the tile come out as zeros and are simply not written back
//! to C. The copy costs O(mc·kc + kc·nc) per block, against O(mc·kc·nc) FLOPs that reuse
//! it.

use std::ops::Range;

/// Floats needed to pack `extent` rows (A) or columns (B) of depth `kc` into panels of
/// `tile`: the last panel is padded up to a full `tile`.
pub(super) const fn packed_len(extent: usize, tile: usize, kc: usize) -> usize {
    extent.div_ceil(tile) * tile * kc
}

/// Packs the block `A[rows, ks]` of a row-major A (row stride `lda`) into MR-row panels,
/// column-major inside each panel; the last panel is padded with zero rows.
///
/// Writes the first `packed_len(rows.len(), MR, ks.len())` floats of `out` and leaves the
/// rest alone, so one buffer sized for the largest block serves the smaller edge blocks.
pub(super) fn pack_a<const MR: usize>(
    a: &[f32],
    lda: usize,
    rows: Range<usize>,
    ks: Range<usize>,
    out: &mut [f32],
) {
    assert!(ks.end <= lda, "block columns exceed the leading dimension");
    let kc = ks.len();
    let len = packed_len(rows.len(), MR, kc);
    assert!(out.len() >= len, "pack buffer too small");
    // `chunks_exact_mut(0)` panics; an empty block has nothing to pack.
    if len == 0 {
        return;
    }
    let panels = out[..len].chunks_exact_mut(MR * kc);
    for (panel, i0) in panels.zip(rows.clone().step_by(MR)) {
        for r in 0..MR {
            // Row r of the panel lands at r, r + MR, r + 2·MR, …: one slot per step p.
            let dst = panel[r..].iter_mut().step_by(MR);
            let i = i0 + r;
            if i < rows.end {
                let src = &a[i * lda + ks.start..i * lda + ks.end];
                dst.zip(src).for_each(|(d, &s)| *d = s);
            } else {
                dst.for_each(|d| *d = 0.0);
            }
        }
    }
}

/// Packs the block `B[ks, cols]` of a row-major B (row stride `ldb`) into NR-column
/// panels, row-major inside each panel; the last panel is padded with zero columns.
///
/// Writes the first `packed_len(cols.len(), NR, ks.len())` floats of `out` and leaves the
/// rest alone.
pub(super) fn pack_b<const NR: usize>(
    b: &[f32],
    ldb: usize,
    ks: Range<usize>,
    cols: Range<usize>,
    out: &mut [f32],
) {
    assert!(
        cols.end <= ldb,
        "block columns exceed the leading dimension"
    );
    let kc = ks.len();
    let len = packed_len(cols.len(), NR, kc);
    assert!(out.len() >= len, "pack buffer too small");
    if len == 0 {
        return;
    }
    let panels = out[..len].chunks_exact_mut(NR * kc);
    for (panel, j0) in panels.zip(cols.clone().step_by(NR)) {
        let j1 = (j0 + NR).min(cols.end);
        for (dst, p) in panel.chunks_exact_mut(NR).zip(ks.clone()) {
            let (head, pad) = dst.split_at_mut(j1 - j0);
            head.copy_from_slice(&b[p * ldb + j0..p * ldb + j1]);
            pad.fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1, 2, 3, … so every element differs from the zero padding.
    fn counting(len: usize) -> Vec<f32> {
        (1..=len).map(|x| x as f32).collect()
    }

    /// Packs into a NaN-filled buffer one float longer than needed, checks the packed
    /// prefix and that nothing past it was written.
    fn check(pack: impl FnOnce(&mut [f32]), expected: &[f32]) {
        let mut out = vec![f32::NAN; expected.len() + 1];
        pack(&mut out);
        assert_eq!(&out[..expected.len()], expected);
        assert!(out[expected.len()].is_nan(), "wrote past the packed length");
    }

    #[test]
    fn packed_len_pads_the_last_panel() {
        assert_eq!(packed_len(4, 2, 3), 12);
        assert_eq!(packed_len(3, 2, 3), 12);
        assert_eq!(packed_len(0, 2, 3), 0);
        assert_eq!(packed_len(5, 8, 0), 0);
    }

    #[test]
    fn pack_a_full_panels_are_column_major() {
        // A = [ 1  2  3]
        //     [ 4  5  6]
        //     [ 7  8  9]
        //     [10 11 12]
        let a = counting(12);
        let expected = [1., 4., 2., 5., 3., 6., 7., 10., 8., 11., 9., 12.];
        check(|out| pack_a::<2>(&a, 3, 0..4, 0..3, out), &expected);
    }

    #[test]
    fn pack_a_pads_a_partial_panel_with_zeros() {
        // A = [1 2]
        //     [3 4]
        //     [5 6]
        let a = counting(6);
        let expected = [1., 3., 2., 4., 5., 0., 6., 0.];
        check(|out| pack_a::<2>(&a, 2, 0..3, 0..2, out), &expected);
    }

    #[test]
    fn pack_a_packs_a_sub_block() {
        // A is 4×4 counting from 1; the block is rows 1..4, columns 1..3:
        // [ 6  7]
        // [10 11]
        // [14 15]
        let a = counting(16);
        let expected = [6., 10., 7., 11., 14., 0., 15., 0.];
        check(|out| pack_a::<2>(&a, 4, 1..4, 1..3, out), &expected);
    }

    #[test]
    fn pack_a_with_mr_larger_than_the_block() {
        // A = [1 2], packed into one 4-row panel.
        let a = counting(2);
        let expected = [1., 0., 0., 0., 2., 0., 0., 0.];
        check(|out| pack_a::<4>(&a, 2, 0..1, 0..2, out), &expected);
    }

    #[test]
    fn pack_b_full_panels_are_row_major() {
        // B = [1 2 3 4]
        //     [5 6 7 8]
        let b = counting(8);
        let expected = [1., 2., 5., 6., 3., 4., 7., 8.];
        check(|out| pack_b::<2>(&b, 4, 0..2, 0..4, out), &expected);
    }

    #[test]
    fn pack_b_pads_a_partial_panel_with_zeros() {
        // B = [1 2 3]
        //     [4 5 6]
        let b = counting(6);
        let expected = [1., 2., 4., 5., 3., 0., 6., 0.];
        check(|out| pack_b::<2>(&b, 3, 0..2, 0..3, out), &expected);
    }

    #[test]
    fn pack_b_packs_a_sub_block() {
        // B is 4×4 counting from 1; the block is rows 1..3, columns 1..4:
        // [ 6  7  8]
        // [10 11 12]
        let b = counting(16);
        let expected = [6., 7., 10., 11., 8., 0., 12., 0.];
        check(|out| pack_b::<2>(&b, 4, 1..3, 1..4, out), &expected);
    }

    #[test]
    fn pack_b_with_nr_larger_than_the_block() {
        // B = [1]
        //     [2], packed into one 4-column panel.
        let b = counting(2);
        let expected = [1., 0., 0., 0., 2., 0., 0., 0.];
        check(|out| pack_b::<4>(&b, 1, 0..2, 0..1, out), &expected);
    }

    #[test]
    fn empty_blocks_write_nothing() {
        let a = counting(16);
        check(|out| pack_a::<2>(&a, 4, 0..4, 2..2, out), &[]);
        check(|out| pack_a::<2>(&a, 4, 3..3, 0..4, out), &[]);
        check(|out| pack_b::<2>(&a, 4, 2..2, 0..4, out), &[]);
        check(|out| pack_b::<2>(&a, 4, 0..4, 3..3, out), &[]);
    }

    #[test]
    #[should_panic(expected = "pack buffer too small")]
    fn pack_a_rejects_a_short_buffer() {
        let a = counting(6);
        pack_a::<2>(&a, 2, 0..3, 0..2, &mut [0.0; 7]);
    }

    #[test]
    #[should_panic(expected = "pack buffer too small")]
    fn pack_b_rejects_a_short_buffer() {
        let b = counting(6);
        pack_b::<2>(&b, 3, 0..2, 0..3, &mut [0.0; 7]);
    }

    #[test]
    #[should_panic(expected = "block columns exceed the leading dimension")]
    fn pack_a_rejects_k_past_the_row() {
        let a = counting(16);
        pack_a::<2>(&a, 4, 0..2, 2..5, &mut [0.0; 6]);
    }

    #[test]
    #[should_panic(expected = "block columns exceed the leading dimension")]
    fn pack_b_rejects_columns_past_the_row() {
        let b = counting(16);
        pack_b::<2>(&b, 4, 0..2, 2..5, &mut [0.0; 8]);
    }
}
