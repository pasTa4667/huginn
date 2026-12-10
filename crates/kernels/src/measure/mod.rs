//! Seeded inputs, timing and statistics for tests, benches and the report.

mod machine;
mod peak;
mod timing;

pub use machine::{Cpu, Machine, cpu_from_cpuinfo, cpu_from_sysctl, key_values, size_label};
pub use peak::{
    BANDWIDTH_SIZES, FmaPoint, SANE_SIMD_PEAK, SWEEP_CHAINS, bandwidth, best_scalar, best_simd,
    fma_peak_threads, fma_scalar, fma_simd, fma_sweep, single_thread_peak,
};
pub use timing::{Samples, TimingConfig, gflops, time};

use crate::matmul::Dims;

/// A named problem size for benches and the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub name: &'static str,
    pub dims: Dims,
}

const fn square(name: &'static str, size: usize) -> Shape {
    Shape {
        name,
        dims: Dims {
            m: size,
            k: size,
            n: size,
        },
    }
}

const fn model(name: &'static str, m: usize, k: usize, n: usize) -> Shape {
    Shape {
        name,
        dims: Dims { m, k, n },
    }
}

/// The largest square size; only the full report runs it.
pub const FULL_ONLY_SIZE: usize = 2048;

/// Square n×n×n shapes, named by size, smallest first.
pub const SQUARE_SHAPES: &[Shape] = &[
    square("64", 64),
    square("128", 128),
    square("256", 256),
    square("512", 512),
    square("1024", 1024),
    square("2048", FULL_ONLY_SIZE),
];

/// Convolutions as im2col matmuls: M = output channels, K = input channels × kernel
/// area, N = output pixels. Illustrative until the `vision` model is designed.
pub const MODEL_SHAPES: &[Shape] = &[
    model("stem", 16, 27, 12544),     // 3×3 conv, 3→16 at 112×112
    model("mid", 32, 144, 3136),      // 3×3 conv, 16→32 at 56×56
    model("pointwise", 128, 64, 196), // 1×1 conv, 64→128 at 14×14
    model("deep", 128, 1152, 49),     // 3×3 conv, 128→128 at 7×7
];

/// Square shapes up to `max_size` (2048 only if `full`), then every model-like shape.
pub fn report_shapes(max_size: usize, full: bool) -> Vec<Shape> {
    SQUARE_SHAPES
        .iter()
        .filter(|s| s.dims.m <= max_size && (full || s.dims.m < FULL_ONLY_SIZE))
        .chain(MODEL_SHAPES)
        .copied()
        .collect()
}

/// Arithmetic intensity in FLOP/byte: FLOPs over compulsory traffic, which reads A and B
/// and writes C once, 4·(mk + kn + mn) bytes. 0 for an empty problem.
pub fn intensity(dims: Dims) -> f64 {
    let Dims { m, k, n } = dims;
    let bytes = 4 * (m * k + k * n + m * n);
    if bytes == 0 {
        0.0
    } else {
        dims.flops() / bytes as f64
    }
}

/// Roofline bound in GFLOP/s: `min(peak, intensity × bandwidth)`, with `peak` in GFLOP/s
/// and `bandwidth` in GB/s. Below `peak`, the shape is memory-bound.
pub fn roofline(dims: Dims, peak: f64, bandwidth: f64) -> f64 {
    peak.min(intensity(dims) * bandwidth)
}

/// xorshift64* generator: deterministic for a seed, no `rand` dependency.
///
/// Good enough for test and benchmark inputs; not for anything statistical.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Any seed works, including 0: the seed is mixed (splitmix64) into a non-zero state.
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [−1, 1): the top 24 bits scaled by 2⁻²³, so every value is exact in f32.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }

    /// Uniform integer in `lo..=hi` (modulo bias is negligible for small ranges).
    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        assert!(lo <= hi, "empty range");
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }
}

/// `len` values in [−1, 1], the same for the same seed.
pub fn random_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..len).map(|_| rng.next_f32()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_shapes_match_the_spec() {
        let got: Vec<_> = MODEL_SHAPES
            .iter()
            .map(|s| (s.name, s.dims.m, s.dims.k, s.dims.n))
            .collect();
        assert_eq!(
            got,
            [
                ("stem", 16, 27, 12544),
                ("mid", 32, 144, 3136),
                ("pointwise", 128, 64, 196),
                ("deep", 128, 1152, 49),
            ]
        );
    }

    #[test]
    fn square_shapes_are_named_by_size() {
        let names: Vec<_> = SQUARE_SHAPES.iter().map(|s| s.name).collect();
        assert_eq!(names, ["64", "128", "256", "512", "1024", "2048"]);
        for s in SQUARE_SHAPES {
            assert_eq!(s.name, s.dims.m.to_string());
            assert!(s.dims.m == s.dims.k && s.dims.k == s.dims.n);
        }
    }

    #[test]
    fn report_shapes_cap_square_sizes_and_keep_model_shapes() {
        let names =
            |max, full| -> Vec<_> { report_shapes(max, full).iter().map(|s| s.name).collect() };
        assert_eq!(
            names(512, true),
            [
                "64",
                "128",
                "256",
                "512",
                "stem",
                "mid",
                "pointwise",
                "deep"
            ]
        );
        assert_eq!(names(4096, false)[..5], ["64", "128", "256", "512", "1024"]);
        assert_eq!(names(4096, false)[5], "stem");
        assert_eq!(names(4096, true)[5], "2048");
        assert_eq!(names(0, true), ["stem", "mid", "pointwise", "deep"]);
    }

    #[test]
    fn intensity_is_flops_per_compulsory_byte() {
        // 2·2·3·2 = 24 FLOPs over 4·(6 + 6 + 4) = 64 bytes.
        assert_eq!(intensity(Dims { m: 2, k: 3, n: 2 }), 0.375);
        // n³: 2n³ / 12n² = n / 6.
        let cube = |n| Dims { m: n, k: n, n };
        assert!((intensity(cube(64)) - 64.0 / 6.0).abs() < 1e-12);
        assert!((intensity(cube(1024)) - 1024.0 / 6.0).abs() < 1e-9);
        // deep: 14 450 688 FLOPs over 4·(147 456 + 56 448 + 6272) = 840 704 bytes.
        let deep = Dims {
            m: 128,
            k: 1152,
            n: 49,
        };
        assert!((intensity(deep) - 14_450_688.0 / 840_704.0).abs() < 1e-12);
    }

    #[test]
    fn intensity_of_empty_problems_is_zero() {
        assert_eq!(intensity(Dims { m: 0, k: 5, n: 3 }), 0.0);
        assert_eq!(intensity(Dims { m: 0, k: 0, n: 0 }), 0.0);
    }

    #[test]
    fn roofline_is_the_lower_of_compute_and_memory_bounds() {
        // Memory-bound: 0.375 FLOP/B × 50 GB/s = 18.75 GFLOP/s < 100.
        assert_eq!(roofline(Dims { m: 2, k: 3, n: 2 }, 100.0, 50.0), 18.75);
        // Compute-bound: 1024/6 FLOP/B × 50 GB/s ≈ 8533 GFLOP/s > 100.
        let cube = Dims {
            m: 1024,
            k: 1024,
            n: 1024,
        };
        assert_eq!(roofline(cube, 100.0, 50.0), 100.0);
    }

    #[test]
    fn same_seed_gives_same_values() {
        assert_eq!(random_matrix(1000, 42), random_matrix(1000, 42));
    }

    #[test]
    fn different_seeds_give_different_values() {
        assert_ne!(random_matrix(100, 1), random_matrix(100, 2));
        assert_ne!(random_matrix(100, 0), random_matrix(100, 1));
    }

    #[test]
    fn values_stay_in_range_and_cover_it() {
        let v = random_matrix(100_000, 7);
        assert!(v.iter().all(|x| (-1.0..=1.0).contains(x)));
        let (min, max) = v
            .iter()
            .fold((1.0f32, -1.0f32), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        assert!(min < -0.999 && max > 0.999, "min {min}, max {max}");
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        assert!(mean.abs() < 0.01, "mean {mean}");
    }

    #[test]
    fn range_is_inclusive_and_bounded() {
        let mut rng = Rng::new(3);
        let draws: Vec<usize> = (0..1000).map(|_| rng.range(1, 3)).collect();
        assert!(draws.iter().all(|x| (1..=3).contains(x)));
        assert!(draws.contains(&1) && draws.contains(&3));
        assert_eq!(rng.range(5, 5), 5);
    }
}
