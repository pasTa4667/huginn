//! Reference sgemm implementations shared by the report and the criterion bench:
//! `matrixmultiply` everywhere, and Accelerate's `cblas_sgemm` on macOS. Each one has the
//! `MatmulFn` signature, so it can be timed like a variant.
//!
//! This file is not part of the library, which never calls BLAS. Examples and benches
//! include it with `#[path = "../support/reference.rs"] mod reference;`. It lives outside
//! `examples/` and `benches/` so Cargo doesn't treat it as a separate target.

use anyhow::{Result, bail};
use kernels::matmul::{Dims, VARIANTS, Variant};
use kernels::measure::random_matrix;

/// `matrixmultiply`: a tuned pure-Rust, BLIS-style sgemm.
pub const MATRIXMULTIPLY: Variant = Variant {
    name: "matrixmultiply",
    run: matrixmultiply_sgemm,
    max_size: usize::MAX,
    threaded: false,
};

/// Accelerate's `cblas_sgemm`. It runs on the AMX coprocessor, not the NEON units, so it
/// can beat the measured NEON peak. It shows what the chip can do; it is not a target.
#[cfg(target_os = "macos")]
pub const ACCELERATE: Variant = Variant {
    name: "accelerate",
    run: accelerate::sgemm,
    max_size: usize::MAX,
    threaded: false,
};

/// Every reference available on this platform. `max_size` is unlimited because they are fast.
pub const REFERENCES: &[Variant] = &[
    MATRIXMULTIPLY,
    #[cfg(target_os = "macos")]
    ACCELERATE,
];

/// `matrixmultiply`'s sgemm on row-major, contiguous slices.
fn matrixmultiply_sgemm(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    d.check(a, b, c);
    let (k, n) = (d.k as isize, d.n as isize);
    // SAFETY: `check` guarantees A is m×k, B is k×n and C is m×n, so every index
    // reached with these row strides (k, n, n) and unit column strides is in bounds.
    unsafe {
        matrixmultiply::sgemm(
            d.m,
            d.k,
            d.n,
            1.0,
            a.as_ptr(),
            k,
            1,
            b.as_ptr(),
            n,
            1,
            0.0,
            c.as_mut_ptr(),
            n,
            1,
        );
    }
}

#[cfg(target_os = "macos")]
mod accelerate {
    use kernels::matmul::Dims;

    // `CBLAS_ORDER` and `CBLAS_TRANSPOSE` values from `cblas.h`.
    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    /// C = A·B through `cblas_sgemm` (row-major, no transpose).
    pub fn sgemm(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
        d.check(a, b, c);
        let int = |x: usize| i32::try_from(x).expect("dimension exceeds i32");
        let (m, k, n) = (int(d.m), int(d.k), int(d.n));
        // SAFETY: `check` guarantees A is m×k, B is k×n and C is m×n, row-major and
        // contiguous, so the leading dimensions are k, n and n. BLAS requires each to be
        // at least 1 even for empty matrices, hence `max(1)`. With an empty matrix,
        // nothing is read or written.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                NO_TRANS,
                m,
                n,
                k,
                1.0,
                a.as_ptr(),
                k.max(1),
                b.as_ptr(),
                n.max(1),
                0.0,
                c.as_mut_ptr(),
                n.max(1),
            );
        }
    }
}

/// Fails unless every reference agrees with `VARIANTS[0]` on 64³, so a wrong FFI call or
/// stride can't produce plausible but wrong numbers.
///
/// Each result is within `2·k·ε·Σ|a||b|` of the exact product (the correctness suite's
/// bound), so two correct results are within twice that of each other.
pub fn check_references() -> Result<()> {
    let d = Dims {
        m: 64,
        k: 64,
        n: 64,
    };
    let a = random_matrix(d.m * d.k, 1);
    let b = random_matrix(d.k * d.n, 2);
    let mut want = vec![f32::NAN; d.m * d.n];
    (VARIANTS[0].run)(&a, &b, &mut want, d);
    let eps = f32::EPSILON as f64;
    for reference in REFERENCES {
        let mut got = vec![f32::NAN; d.m * d.n];
        (reference.run)(&a, &b, &mut got, d);
        for i in 0..d.m {
            for j in 0..d.n {
                let sum_abs: f64 = (0..d.k)
                    .map(|p| (a[i * d.k + p] as f64 * b[p * d.n + j] as f64).abs())
                    .sum();
                let bound = 2.0 * (2.0 * d.k as f64 * eps * sum_abs);
                let (g, w) = (got[i * d.n + j], want[i * d.n + j]);
                let err = (g as f64 - w as f64).abs();
                // NaN never compares greater, so it is checked explicitly.
                if err.is_nan() || err > bound {
                    bail!(
                        "reference {} disagrees with {} on 64³ at ({i}, {j}): \
                         {g} vs {w}, error {err:.3e} > bound {bound:.3e}",
                        reference.name,
                        VARIANTS[0].name
                    );
                }
            }
        }
    }
    Ok(())
}
