//! Wall-clock sampling: warm up, then average repeated calls within each sample.

use crate::matmul::Dims;
use std::time::{Duration, Instant};

/// Timing budgets. Each sample takes at least `min_sample_time`.
#[derive(Clone, Copy, Debug)]
pub struct TimingConfig {
    pub warm_up: Duration,
    pub min_sample_time: Duration,
    pub samples: usize,
}

impl Default for TimingConfig {
    fn default() -> Self {
        Self {
            warm_up: Duration::from_millis(100),
            min_sample_time: Duration::from_millis(10),
            samples: 15,
        }
    }
}

impl TimingConfig {
    /// Shorter budgets for a quick scoreboard run.
    pub fn quick() -> Self {
        Self {
            warm_up: Duration::from_millis(20),
            min_sample_time: Duration::from_millis(2),
            samples: 5,
        }
    }
}

/// Seconds per call, in collection order. Statistics panic on empty samples.
#[derive(Clone, Debug)]
pub struct Samples {
    pub seconds: Vec<f64>,
}

impl Samples {
    pub fn median(&self) -> f64 {
        self.percentile(50.0)
    }

    /// Linear interpolation at `(p / 100) * (len - 1)` in sorted samples.
    /// Panics unless `p` is in 0..=100. Does not reorder the stored samples.
    pub fn percentile(&self, p: f64) -> f64 {
        assert!(!self.seconds.is_empty(), "samples must not be empty");
        assert!((0.0..=100.0).contains(&p), "percentile must be in 0..=100");
        let mut sorted = self.seconds.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let rank = p / 100.0 * (sorted.len() - 1) as f64;
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo as f64)
    }

    pub fn min(&self) -> f64 {
        self.seconds
            .iter()
            .copied()
            .reduce(f64::min)
            .expect("samples must not be empty")
    }
}

/// Warm up `f`, then record elapsed seconds / call count for each sample.
/// Allocate buffers outside `f` and use `std::hint::black_box` on kernel inputs
/// and outputs at the call site. Use release builds for meaningful measurements.
/// Panics if the sample count or minimum sample time is zero.
pub fn time(config: TimingConfig, mut f: impl FnMut()) -> Samples {
    assert!(config.samples > 0, "sample count must be positive");
    assert!(
        !config.min_sample_time.is_zero(),
        "minimum sample time must be positive"
    );
    let mut seconds = Vec::with_capacity(config.samples);
    let start = Instant::now();
    while start.elapsed() < config.warm_up {
        f();
    }
    for _ in 0..config.samples {
        let start = Instant::now();
        let mut calls = 0;
        loop {
            f();
            calls += 1;
            let elapsed = start.elapsed();
            if elapsed >= config.min_sample_time {
                seconds.push(elapsed.as_secs_f64() / calls as f64);
                break;
            }
        }
    }
    Samples { seconds }
}

/// Billions of floating-point operations per second, for a positive `secs` per call.
pub fn gflops(dims: Dims, secs: f64) -> f64 {
    dims.flops() / secs / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::Dims;
    use std::time::{Duration, Instant};

    #[test]
    fn presets_match_the_timing_budget() {
        let default = TimingConfig::default();
        assert_eq!(default.warm_up, Duration::from_millis(100));
        assert_eq!(default.min_sample_time, Duration::from_millis(10));
        assert_eq!(default.samples, 15);

        let quick = TimingConfig::quick();
        assert_eq!(quick.warm_up, Duration::from_millis(20));
        assert_eq!(quick.min_sample_time, Duration::from_millis(2));
        assert_eq!(quick.samples, 5);
    }

    #[test]
    fn statistics_interpolate_unsorted_odd_samples() {
        let samples = Samples {
            seconds: vec![5.0, 1.0, 3.0],
        };
        assert_eq!(samples.min(), 1.0);
        assert_eq!(samples.median(), 3.0);
        assert_eq!(samples.percentile(0.0), 1.0);
        assert!((samples.percentile(10.0) - 1.4).abs() < 1e-12);
        assert!((samples.percentile(90.0) - 4.6).abs() < 1e-12);
        assert_eq!(samples.percentile(100.0), 5.0);
        assert_eq!(samples.seconds, [5.0, 1.0, 3.0]);
    }

    #[test]
    fn statistics_interpolate_even_samples() {
        let samples = Samples {
            seconds: vec![8.0, 2.0, 6.0, 4.0],
        };
        assert_eq!(samples.min(), 2.0);
        assert_eq!(samples.median(), 5.0);
        assert_eq!(samples.percentile(25.0), 3.5);
        assert_eq!(samples.percentile(75.0), 6.5);
    }

    #[test]
    fn statistics_accept_a_single_sample() {
        let samples = Samples { seconds: vec![2.5] };
        assert_eq!(samples.min(), 2.5);
        assert_eq!(samples.median(), 2.5);
        for p in [0.0, 10.0, 50.0, 90.0, 100.0] {
            assert_eq!(samples.percentile(p), 2.5);
        }
    }

    #[test]
    #[should_panic(expected = "samples must not be empty")]
    fn empty_median_panics() {
        Samples { seconds: vec![] }.median();
    }

    #[test]
    #[should_panic(expected = "samples must not be empty")]
    fn empty_percentile_panics() {
        Samples { seconds: vec![] }.percentile(10.0);
    }

    #[test]
    #[should_panic(expected = "samples must not be empty")]
    fn empty_min_panics() {
        Samples { seconds: vec![] }.min();
    }

    #[test]
    fn out_of_range_or_nan_percentiles_panic() {
        let samples = Samples { seconds: vec![1.0] };
        for p in [-1.0, 101.0, f64::NAN] {
            assert!(std::panic::catch_unwind(|| samples.percentile(p)).is_err());
        }
    }

    #[test]
    fn time_warms_up_and_returns_positive_samples() {
        let config = TimingConfig {
            warm_up: Duration::from_millis(2),
            min_sample_time: Duration::from_millis(1),
            samples: 3,
        };
        let mut calls = 0;
        let start = Instant::now();
        let samples = time(config, || calls += 1);
        assert_eq!(samples.seconds.len(), config.samples);
        assert!(samples.seconds.iter().all(|s| s.is_finite() && *s > 0.0));
        assert!(calls >= config.samples);
        assert!(start.elapsed() >= config.warm_up + config.min_sample_time * 3);
    }

    #[test]
    fn time_records_seconds_per_call_not_per_batch() {
        let config = TimingConfig {
            warm_up: Duration::ZERO,
            min_sample_time: Duration::from_millis(3),
            samples: 1,
        };
        let mut calls = 0;
        let start = Instant::now();
        let samples = time(config, || {
            calls += 1;
            std::thread::sleep(Duration::from_millis(1));
        });
        let batch_seconds = samples.seconds[0] * calls as f64;
        assert!(batch_seconds >= config.min_sample_time.as_secs_f64());
        assert!(batch_seconds <= start.elapsed().as_secs_f64());
    }

    #[test]
    #[should_panic(expected = "sample count must be positive")]
    fn zero_sample_count_panics() {
        time(
            TimingConfig {
                samples: 0,
                ..TimingConfig::quick()
            },
            || {},
        );
    }

    #[test]
    #[should_panic(expected = "minimum sample time must be positive")]
    fn zero_sample_time_panics() {
        time(
            TimingConfig {
                min_sample_time: Duration::ZERO,
                ..TimingConfig::quick()
            },
            || {},
        );
    }

    #[test]
    fn gflops_matches_hand_computed_throughput() {
        let dims = Dims {
            m: 1024,
            k: 1024,
            n: 1024,
        };
        assert!((gflops(dims, 1.0) - 2.147483648).abs() < 1e-12);
        assert!((gflops(dims, 0.5) - 4.294967296).abs() < 1e-12);
        assert_eq!(gflops(Dims { m: 0, ..dims }, 1.0), 0.0);
    }
}
