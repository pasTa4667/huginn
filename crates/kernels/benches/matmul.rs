//! Criterion A/B benchmarks: every registered variant on every shape, plus the
//! `matrixmultiply` baseline. One group per shape; ids are `<shape>/<variant>/<shape>`, so
//! `-- naive/256` selects one case. Throughput is in FLOPs, so criterion's Gelem/s reads
//! as GFLOP/s.
//!
//! 2048³ is left to the full report: criterion needs many iterations per case, and at
//! that size they take too long to be useful for A/B runs.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use kernels::matmul::{Dims, MatmulFn, VARIANTS};
use kernels::measure::{random_matrix, report_shapes};

/// Shapes above this many FLOPs take ≥ ~10 ms per call in the slow variants; fewer
/// samples keep a full run to a few minutes.
const BIG_FLOPS: f64 = 1e8;

/// `matrixmultiply`'s sgemm on row-major, contiguous slices.
fn sgemm(a: &[f32], b: &[f32], c: &mut [f32], d: Dims) {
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

/// Panics unless `sgemm` agrees with the first variant on 64³, so a wrong stride can't
/// produce plausible but meaningless baseline numbers.
fn check_sgemm() {
    let d = Dims {
        m: 64,
        k: 64,
        n: 64,
    };
    let (a, b) = (random_matrix(64 * 64, 1), random_matrix(64 * 64, 2));
    let (mut want, mut got) = (vec![0.0; 64 * 64], vec![0.0; 64 * 64]);
    (VARIANTS[0].run)(&a, &b, &mut want, d);
    sgemm(&a, &b, &mut got, d);
    let worst = want
        .iter()
        .zip(&got)
        .map(|(w, g)| (w - g).abs())
        .fold(0.0, f32::max);
    assert!(
        worst < 1e-3,
        "matrixmultiply disagrees with {}: {worst}",
        VARIANTS[0].name
    );
}

fn matmul(crit: &mut Criterion) {
    check_sgemm();
    let baseline: (&str, MatmulFn, usize) = ("matrixmultiply", sgemm, usize::MAX);
    let cases: Vec<_> = VARIANTS
        .iter()
        .map(|v| (v.name, v.run, v.max_size))
        .chain([baseline])
        .collect();

    for shape in report_shapes(usize::MAX, false) {
        let d = shape.dims;
        let a = random_matrix(d.m * d.k, 1);
        let b = random_matrix(d.k * d.n, 2);
        let mut c = vec![0.0; d.m * d.n];

        let mut group = crit.benchmark_group(shape.name);
        group.throughput(Throughput::Elements(d.flops() as u64));
        if d.flops() > BIG_FLOPS {
            group.sample_size(20);
        }
        for &(name, run, max_size) in &cases {
            if !report_shapes(max_size, false).contains(&shape) {
                continue;
            }
            group.bench_function(BenchmarkId::new(name, shape.name), |bench| {
                bench.iter(|| run(black_box(&a), black_box(&b), black_box(&mut c), d))
            });
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = matmul
}
criterion_main!(benches);
