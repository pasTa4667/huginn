//! Criterion A/B benchmarks: every registered variant on every shape, plus the
//! `matrixmultiply` baseline. One group per shape; ids are `<shape>/<variant>/<shape>`, so
//! `-- naive/256` selects one case. Throughput is in FLOPs, so criterion's Gelem/s reads
//! as GFLOP/s.
//!
//! 2048³ is left to the full report: criterion needs many iterations per case, and at
//! that size they take too long to be useful for A/B runs.

#[path = "../support/reference.rs"]
mod reference;

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use kernels::matmul::VARIANTS;
use kernels::measure::{random_matrix, report_shapes};
use reference::{MATRIXMULTIPLY, check_references};

/// Shapes above this many FLOPs take ≥ ~10 ms per call in the slow variants; fewer
/// samples keep a full run to a few minutes.
const BIG_FLOPS: f64 = 1e8;

fn matmul(crit: &mut Criterion) {
    // A wrong stride or FFI call would give plausible but meaningless baseline numbers.
    check_references().expect("reference check failed");
    let cases: Vec<_> = VARIANTS.iter().chain([&MATRIXMULTIPLY]).collect();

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
        for case in &cases {
            if !report_shapes(case.max_size, false).contains(&shape) {
                continue;
            }
            group.bench_function(BenchmarkId::new(case.name, shape.name), |bench| {
                bench.iter(|| (case.run)(black_box(&a), black_box(&b), black_box(&mut c), d))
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
