//! Reference variant: one dot product per output element, i-j-k order. Slow on purpose.
//!
//! The inner loop walks B down a column (stride n), so every step of k touches a new
//! cache line of B. This is the baseline every other variant is measured against.

use super::Dims;

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    d.check(a, b, c);
    for i in 0..d.m {
        for j in 0..d.n {
            let mut sum = 0.0;
            for p in 0..d.k {
                sum += a[i * d.k + p] * b[p * d.n + j];
            }
            c[i * d.n + j] = sum;
        }
    }
}
