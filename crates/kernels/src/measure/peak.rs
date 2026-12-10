//! Hardware ceilings: FMA peak (how many floating-point operations per second cores can
//! retire) and memory bandwidth (how many bytes per second they can read).
//!
//! Each probe runs `CHAINS` independent accumulators through `acc ← acc + m·a`. One
//! chain is latency-bound: every FMA waits for the previous one. With enough chains
//! (≥ FMA latency × FMA pipes) the core issues an FMA on every pipe every cycle, which
//! is the throughput peak a matmul kernel can approach. The sweep over chain counts
//! shows that transition.
//!
//! Two details keep the probes honest:
//! - The accumulator is the *addend*. NEON's `fmla` overwrites its addend register, so
//!   `acc + m·a` updates in place; `acc·m + a` would need a register copy per FMA.
//! - Scalar accumulators pass through [`opaque`]. Otherwise LLVM's SLP vectoriser packs
//!   four scalar chains into one NEON `fmla.4s`, and the scalar probe measures SIMD.
//!
//! With m·a = 0.5 an accumulator reaches 50 000 per call: exact, finite, no denormals.
//!
//! The bandwidth probe read-sums a buffer of `u64`s. Integer addition is associative,
//! so LLVM vectorises the sum and splits it over several accumulators. An f32 sum would
//! be one serial chain of adds, bound by add latency, not by memory. The buffer is
//! filled with ones because a zeroed allocation can map every page to the shared zero
//! page, and then the reads never reach DRAM.

use super::timing::{TimingConfig, time};
use std::hint::black_box;
use std::ops::RangeInclusive;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

/// Chain counts swept by the report, from latency-bound (1) to throughput-bound.
pub const SWEEP_CHAINS: [usize; 7] = [1, 2, 4, 8, 12, 16, 24];

/// Single-thread SIMD peaks outside this range usually mean the probe is broken.
pub const SANE_SIMD_PEAK: RangeInclusive<f64> = 30.0..=300.0;

/// Bandwidth-probe working sets in bytes. On the M3 Pro they land in L1 (64 KiB),
/// L2 (1 MiB, 8 MiB) and DRAM (64 MiB, 512 MiB).
pub const BANDWIDTH_SIZES: [usize; 5] = [64 << 10, 1 << 20, 8 << 20, 64 << 20, 512 << 20];

/// Length of the shared measurement window in [`concurrent`].
const WINDOW: Duration = Duration::from_millis(100);

/// GFLOP/s at one chain count. `simd` is `None` where there is no SIMD probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmaPoint {
    pub chains: usize,
    pub scalar: f64,
    pub simd: Option<f64>,
}

/// FMA steps per chain in one timed call: ~100 µs at one chain, long enough that the
/// clock reads in the timing loop don't matter.
const ITERS: usize = 100_000;

/// Per-probe budget: about 30 ms, so the whole sweep stays well under a second.
const PROBE_TIMING: TimingConfig = TimingConfig {
    warm_up: Duration::from_millis(20),
    min_sample_time: Duration::from_millis(2),
    samples: 5,
};

/// Runs `$probe::<N>` for a runtime chain count; each count is its own monomorphisation
/// so the accumulators live in registers.
macro_rules! dispatch {
    ($probe:ident, $chains:expr) => {
        match $chains {
            1 => $probe::<1>(),
            2 => $probe::<2>(),
            4 => $probe::<4>(),
            8 => $probe::<8>(),
            12 => $probe::<12>(),
            16 => $probe::<16>(),
            24 => $probe::<24>(),
            other => panic!("unsupported chain count {other}; use one of {SWEEP_CHAINS:?}"),
        }
    };
}

/// Scalar and SIMD probes at every chain count in [`SWEEP_CHAINS`], single-threaded.
pub fn fma_sweep() -> Vec<FmaPoint> {
    SWEEP_CHAINS
        .iter()
        .map(|&chains| FmaPoint {
            chains,
            scalar: fma_scalar(chains),
            simd: fma_simd(chains),
        })
        .collect()
}

/// Scalar `f32::mul_add` GFLOP/s with `chains` accumulators (one of [`SWEEP_CHAINS`]).
pub fn fma_scalar(chains: usize) -> f64 {
    dispatch!(probe_scalar, chains)
}

/// NEON `vfmaq_f32` GFLOP/s with `chains` accumulators of 4 lanes; `None` off aarch64.
pub fn fma_simd(chains: usize) -> Option<f64> {
    #[cfg(target_arch = "aarch64")]
    return Some(dispatch!(probe_neon, chains));
    #[cfg(not(target_arch = "aarch64"))]
    {
        dispatch!(probe_none, chains);
        None
    }
}

/// Aggregate SIMD GFLOP/s on `threads` scoped workers, or `None` off aarch64.
///
/// Selects the best SIMD chain count with a single-thread sweep, then runs it on every
/// worker in a shared window ([`concurrent`]). Panics if `threads` is zero.
pub fn fma_peak_threads(threads: usize) -> Option<f64> {
    assert!(threads > 0, "thread count must be positive");
    let (chains, _) = best(
        SWEEP_CHAINS
            .iter()
            .filter_map(|&chains| Some((chains, fma_simd(chains)?))),
    )?;
    let flops = concurrent(threads, |_| {
        #[cfg(target_arch = "aarch64")]
        dispatch!(neon_step, chains);
        2.0 * (4 * chains * ITERS) as f64
    });
    Some(flops / 1e9)
}

/// Aggregate read bandwidth in GB/s (10⁹ bytes) for a total working set split evenly
/// over `threads` workers.
///
/// The working set is the total over all workers, so it picks the cache level. For
/// example, 8 MiB fits the shared L2 at any thread count. Each worker read-sums its own
/// slice in a shared window ([`concurrent`]). Panics if `threads` is zero or the
/// working set has less than one `u64` per thread.
pub fn bandwidth(working_set_bytes: usize, threads: usize) -> f64 {
    assert!(threads > 0, "thread count must be positive");
    let words = working_set_bytes / threads / size_of::<u64>();
    assert!(
        words > 0,
        "working set must hold at least one u64 per thread"
    );
    let buffer = vec![1u64; words * threads];
    let slices: Vec<&[u64]> = buffer.chunks_exact(words).collect();
    let bytes = concurrent(threads, |worker| {
        black_box(read_sum(black_box(slices[worker])));
        (words * size_of::<u64>()) as f64
    });
    bytes / 1e9
}

/// Summed rate, in units per second, of `call(worker)` running on `threads` scoped
/// workers. Each call returns the units of work it did (FLOPs, bytes).
///
/// Each worker warms up on its own. Then all workers start behind a barrier, run for
/// the same [`WINDOW`], and their rates are added. Taking each worker's best time on
/// its own would overstate the concurrent rate when workers move between cores.
/// Thread creation and warm-up are not measured. No core affinity is set.
fn concurrent(threads: usize, call: impl Fn(usize) -> f64 + Sync) -> f64 {
    assert!(threads > 0, "thread count must be positive");
    let barrier = Barrier::new(threads);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|worker| {
                let (barrier, call) = (&barrier, &call);
                scope.spawn(move || {
                    time(PROBE_TIMING, || {
                        call(worker);
                    });
                    barrier.wait();
                    let start = Instant::now();
                    let mut work = 0.0;
                    while start.elapsed() < WINDOW {
                        work += call(worker);
                    }
                    work / start.elapsed().as_secs_f64()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("probe worker panicked"))
            .sum()
    })
}

/// Words summed per step of [`read_sum`]: 16 NEON registers of 2 lanes, enough
/// independent adds that add latency doesn't cap L1 bandwidth.
const SUM_LANES: usize = 32;

/// Wrapping sum of every word: one read per word, vectorised by LLVM.
///
/// A plain `fold` vectorises to only 4 accumulators. At 2 cycles of add latency that
/// caps out at 32 B/cycle, which is below L1 bandwidth.
#[inline(never)]
fn read_sum(words: &[u64]) -> u64 {
    let chunks = words.chunks_exact(SUM_LANES);
    let tail = chunks
        .remainder()
        .iter()
        .fold(0, |s: u64, &w| s.wrapping_add(w));
    let mut acc = [0u64; SUM_LANES];
    for chunk in chunks {
        for (a, &w) in acc.iter_mut().zip(chunk) {
            *a = a.wrapping_add(w);
        }
    }
    acc.iter().fold(tail, |s, &a| s.wrapping_add(a))
}

/// The fastest scalar point as `(chains, GFLOP/s)`. Panics on an empty sweep.
pub fn best_scalar(sweep: &[FmaPoint]) -> (usize, f64) {
    best(sweep.iter().map(|p| (p.chains, p.scalar))).expect("sweep must not be empty")
}

/// The fastest SIMD point as `(chains, GFLOP/s)`, if the sweep has SIMD results.
pub fn best_simd(sweep: &[FmaPoint]) -> Option<(usize, f64)> {
    best(sweep.iter().filter_map(|p| Some((p.chains, p.simd?))))
}

/// The best result of either kind: the denominator for "% of peak".
pub fn single_thread_peak(sweep: &[FmaPoint]) -> f64 {
    let (_, scalar) = best_scalar(sweep);
    best_simd(sweep).map_or(scalar, |(_, simd)| simd.max(scalar))
}

fn best(points: impl Iterator<Item = (usize, f64)>) -> Option<(usize, f64)> {
    points.max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Best (minimum) seconds per call, as GFLOP/s for `fmas` fused multiply-adds per call.
fn probe(fmas: usize, f: impl FnMut()) -> f64 {
    let secs = time(PROBE_TIMING, f).min();
    2.0 * fmas as f64 / secs / 1e9
}

fn probe_scalar<const CHAINS: usize>() -> f64 {
    probe(CHAINS * ITERS, || {
        black_box(scalar_chains::<CHAINS>(
            black_box(ITERS),
            black_box(0.5),
            black_box(1.0),
        ));
    })
}

#[cfg(target_arch = "aarch64")]
fn probe_neon<const CHAINS: usize>() -> f64 {
    probe(4 * CHAINS * ITERS, neon_step::<CHAINS>)
}

/// One fixed-work SIMD call, shared by single- and multi-thread measurements.
#[cfg(target_arch = "aarch64")]
fn neon_step<const CHAINS: usize>() {
    // SAFETY: NEON is part of the aarch64 baseline, so every aarch64 CPU has it.
    black_box(unsafe { neon_chains::<CHAINS>(black_box(ITERS), black_box(0.5), black_box(1.0)) });
}

/// Validates the chain count off aarch64, so both targets panic on the same input.
#[cfg(not(target_arch = "aarch64"))]
fn probe_none<const CHAINS: usize>() {}

/// `iters` steps of `acc ← acc + m·a` on `CHAINS` independent scalar accumulators.
#[inline(never)]
fn scalar_chains<const CHAINS: usize>(iters: usize, m: f32, a: f32) -> [f32; CHAINS] {
    let mut acc = [0.0f32; CHAINS];
    for _ in 0..iters {
        for x in &mut acc {
            *x = opaque(m.mul_add(a, *x));
        }
    }
    acc
}

/// Returns `x` unchanged, through a comment-only `asm!` block the optimiser can't see into.
/// Costs no instructions, but stops LLVM from merging scalar chains into SIMD.
/// Other architectures have no SIMD probe, so their scalar result is best effort.
#[inline(always)]
fn opaque(mut x: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the block is only a comment; it claims to read and write `x` in a register.
    unsafe {
        std::arch::asm!("/* {x:s} */", x = inout(vreg) x, options(pure, nomem, nostack, preserves_flags));
    }
    x
}

/// The same recurrence on `CHAINS` NEON registers, 4 lanes each (`vfmaq_f32`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline(never)]
fn neon_chains<const CHAINS: usize>(iters: usize, m: f32, a: f32) -> [[f32; 4]; CHAINS] {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vst1q_f32};

    let (m, a) = (vdupq_n_f32(m), vdupq_n_f32(a));
    let mut acc = [vdupq_n_f32(0.0); CHAINS];
    for _ in 0..iters {
        for x in &mut acc {
            // vfmaq_f32(acc, b, c) = acc + b·c, fused like `mul_add`.
            *x = vfmaq_f32(*x, m, a);
        }
    }
    let mut out = [[0.0f32; 4]; CHAINS];
    for (lanes, x) in out.iter_mut().zip(acc) {
        // SAFETY: `lanes` is a valid, writable [f32; 4], exactly one vector wide.
        unsafe { vst1q_f32(lanes.as_mut_ptr(), x) };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(chains: usize, scalar: f64, simd: Option<f64>) -> FmaPoint {
        FmaPoint {
            chains,
            scalar,
            simd,
        }
    }

    #[test]
    fn scalar_chains_apply_one_fma_per_step() {
        // acc ← acc + 0.5·3: 0 → 1.5 → 3 → 4.5, exact in f32.
        assert_eq!(scalar_chains::<3>(3, 0.5, 3.0), [4.5; 3]);
        assert_eq!(scalar_chains::<1>(0, 0.5, 3.0), [0.0]);
    }

    #[test]
    fn scalar_chains_stay_exact_over_a_full_probe_call() {
        // The probe's inputs: 100 000 · 0.5 is exact, far from overflow and denormals.
        assert_eq!(scalar_chains::<2>(ITERS, 0.5, 1.0), [50_000.0; 2]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_chains_compute_the_same_values_as_scalar() {
        for iters in [0, 1, 3, 1000] {
            let scalar = scalar_chains::<4>(iters, 0.75, 0.25);
            // SAFETY: NEON is part of the aarch64 baseline.
            let neon = unsafe { neon_chains::<4>(iters, 0.75, 0.25) };
            for (s, lanes) in scalar.iter().zip(neon) {
                assert_eq!(lanes, [*s; 4], "iters {iters}");
            }
        }
    }

    #[test]
    fn probes_return_positive_gflops() {
        let scalar = fma_scalar(4);
        assert!(scalar.is_finite() && scalar > 0.0, "scalar {scalar}");
        let simd = fma_simd(4);
        assert_eq!(simd.is_some(), cfg!(target_arch = "aarch64"));
        assert!(
            simd.is_none_or(|g| g.is_finite() && g > 0.0),
            "simd {simd:?}"
        );
    }

    #[test]
    fn threaded_simd_probes_return_positive_gflops_when_available() {
        for threads in [1, 2] {
            let peak = fma_peak_threads(threads);
            assert_eq!(peak.is_some(), cfg!(target_arch = "aarch64"));
            assert!(
                peak.is_none_or(|g| g.is_finite() && g > 0.0),
                "threads {threads}: {peak:?}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "thread count must be positive")]
    fn threaded_peak_rejects_zero_threads() {
        fma_peak_threads(0);
    }

    #[test]
    fn read_sum_adds_every_word_with_wrapping() {
        assert_eq!(read_sum(&[]), 0);
        assert_eq!(read_sum(&[1, 2, 3, 4, 5]), 15);
        assert_eq!(read_sum(&[u64::MAX, 2]), 1);
        // Full chunks plus a remainder.
        let words: Vec<u64> = (1..=100).collect();
        assert_eq!(read_sum(&words), 5050);
    }

    #[test]
    fn bandwidth_returns_positive_gb_per_s() {
        for threads in [1, 2] {
            let gbs = bandwidth(64 * 1024, threads);
            assert!(gbs.is_finite() && gbs > 0.0, "threads {threads}: {gbs}");
        }
    }

    #[test]
    #[should_panic(expected = "thread count must be positive")]
    fn bandwidth_rejects_zero_threads() {
        bandwidth(1024, 0);
    }

    #[test]
    #[should_panic(expected = "working set must hold at least one u64 per thread")]
    fn bandwidth_rejects_a_working_set_smaller_than_the_threads() {
        bandwidth(15, 2);
    }

    #[test]
    #[should_panic(expected = "unsupported chain count 3")]
    fn unsupported_chain_count_panics() {
        fma_scalar(3);
    }

    #[test]
    fn best_picks_the_highest_point_per_kind() {
        let sweep = [
            point(1, 2.0, Some(8.0)),
            point(8, 9.0, Some(40.0)),
            point(16, 10.0, Some(35.0)),
        ];
        assert_eq!(best_scalar(&sweep), (16, 10.0));
        assert_eq!(best_simd(&sweep), Some((8, 40.0)));
        assert_eq!(single_thread_peak(&sweep), 40.0);
    }

    #[test]
    fn peak_falls_back_to_scalar_without_simd() {
        let sweep = [point(1, 2.0, None), point(8, 9.0, None)];
        assert_eq!(best_simd(&sweep), None);
        assert_eq!(single_thread_peak(&sweep), 9.0);
    }

    #[test]
    #[should_panic(expected = "sweep must not be empty")]
    fn empty_sweep_panics() {
        single_thread_peak(&[]);
    }
}
