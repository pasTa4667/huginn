//! Loop-order variant: i-k-j instead of `naive`'s i-j-k. Same arithmetic, same O(m·k·n).
//!
//! For each row i of A and each p, `a[i,p]` is broadcast and `a[i,p] · B[p,:]` is added
//! into `C[i,:]`. The inner loop now walks one row of B and one row of C, both contiguous
//! (stride 1), instead of walking B down a column (stride n). Every cache line of B that
//! is loaded is used in full, and the hardware prefetcher sees a plain linear stream.
//!
//! The inner loop is also the shape LLVM auto-vectorises well: no reduction into one
//! scalar, no dependence between j iterations, and with `chunks_exact`/`zip` no bounds
//! checks. On aarch64 (checked with `objdump` on the profiling build) the j loop handles
//! 16 floats per iteration: `ldp q` for B and C, four `fmul.4s v, v, v0[0]` (a[i,p] as a
//! lane broadcast), four `fadd.4s`, `stp q` back to C. A 4-wide and a scalar loop take
//! the remainder.
//!
//! It is *not* `fmla`: Rust never contracts `x += a * b` into a fused multiply-add,
//! because that changes rounding. A fused version needs `f32::mul_add`, which is a
//! different (more accurate) operation. On targets without hardware FMA it becomes a
//! slow libm call, so this variant keeps the plain multiply and add.
//!
//! Why it stops at roughly a quarter of peak:
//! - `fmul` + `fadd` are two FP instructions where `fmla` is one, so even a perfect
//!   schedule would reach only half the FMA peak.
//! - The row of C is loaded and stored again for every p: 8 vector loads and 4 vector
//!   stores per 32 FLOPs. The loop is bound by loads and stores, not by arithmetic.
//! - For large n a row of C (4n bytes) and B (4kn bytes) fall out of L1, so `C[i,:]` is
//!   re-read from L2 k times and B is streamed once per row of A. That is `tiled`'s job;
//!   keeping C in registers is `packed`'s.

use super::Dims;

pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
    d.check(a, b, c);
    // C is accumulated into, so it starts at zero. This is also the whole answer for k = 0.
    c.fill(0.0);
    // `chunks_exact(0)` panics; with k = 0 or n = 0 there is nothing left to add.
    if d.k == 0 || d.n == 0 {
        return;
    }
    for (a_row, c_row) in a.chunks_exact(d.k).zip(c.chunks_exact_mut(d.n)) {
        for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(d.n)) {
            for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                *c_ij += a_ip * b_pj;
            }
        }
    }
}
