//! f32 matrix multiplication: one file per variant, all behind the same signature.

mod naive;
#[cfg(target_arch = "aarch64")]
mod neon;
mod pack;
mod packed;
mod parallel;
mod reordered;
mod tiled;

/// Matrix dimensions: A is m×k, B is k×n, C is m×n; all row-major and contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

impl Dims {
    pub fn flops(self) -> f64 {
        2.0 * (self.m * self.k * self.n) as f64
    }

    /// Panics if a slice length doesn't match the dimensions.
    pub fn check(self, a: &[f32], b: &[f32], c: &[f32]) {
        assert_eq!(a.len(), self.m * self.k, "A must be m×k");
        assert_eq!(b.len(), self.k * self.n, "B must be k×n");
        assert_eq!(c.len(), self.m * self.n, "C must be m×n");
    }
}

/// C = A·B. Overwrites C. Every variant has this signature and panics on a shape mismatch.
pub type MatmulFn = fn(a: &[f32], b: &[f32], c: &mut [f32], dims: Dims);

pub struct Variant {
    pub name: &'static str,
    pub run: MatmulFn,
    /// Largest square size the report and benches run, so slow variants stay quick.
    pub max_size: usize,
    /// Uses the current rayon pool; the report runs it at several thread counts.
    pub threaded: bool,
}

/// Every implementation, slowest first. Tests, benches and the report iterate this list.
pub const VARIANTS: &[Variant] = &[
    Variant {
        name: "naive",
        run: naive::matmul,
        max_size: 512,
        threaded: false,
    },
    Variant {
        name: "reordered",
        run: reordered::matmul,
        max_size: 1024,
        threaded: false,
    },
    Variant {
        name: "tiled",
        run: tiled::matmul,
        max_size: 1024,
        threaded: false,
    },
    Variant {
        name: "packed",
        run: packed::matmul,
        max_size: 2048,
        threaded: false,
    },
    #[cfg(target_arch = "aarch64")]
    Variant {
        name: "neon",
        run: neon::matmul,
        max_size: 2048,
        threaded: false,
    },
    Variant {
        name: "parallel",
        run: parallel::matmul,
        max_size: 2048,
        threaded: true,
    },
];

/// The last (fastest) registered variant; indexing in a const fails the build if the list is empty.
const DEFAULT: &Variant = &VARIANTS[VARIANTS.len() - 1];

/// C = A·B with the fastest registered variant. Overwrites C; panics on a shape mismatch.
///
/// With feature `trace`, each call runs inside a `trace`-level `matmul` span with fields
/// `variant`, `m`, `k` and `n`. Variants themselves never carry spans.
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], dims: Dims) {
    #[cfg(feature = "trace")]
    let _span = tracing::trace_span!(
        "matmul",
        variant = %DEFAULT.name,
        m = dims.m,
        k = dims.k,
        n = dims.n
    )
    .entered();
    (DEFAULT.run)(a, b, c, dims)
}
