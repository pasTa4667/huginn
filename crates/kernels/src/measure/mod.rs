//! Seeded inputs, timing and statistics for tests, benches and the report.

mod timing;

pub use timing::{Samples, TimingConfig, gflops, time};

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
