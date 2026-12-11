//! Criterion A/B benchmarks: every registered variant on every shape, plus the
//! `matrixmultiply` baseline. One group per shape; ids are `<shape>/<variant>/<shape>`, so
//! `-- naive/256` selects one case. Throughput is in FLOPs, so criterion's Gelem/s reads
//! as GFLOP/s.
//!
//! 2048³ is left to the full report: criterion needs many iterations per case, and at
//! that size they take too long to be useful for A/B runs.
//!
//! With feature `trace`, the `span_overhead` group times an 8×8×8 `matmul()` three ways:
//! the variant called directly (no span), `matmul()` with no subscriber (span disabled),
//! and `matmul()` under a `Registry` subscriber (span created and entered). The
//! differences are the per-call cost of the instrumentation.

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

#[cfg(feature = "trace")]
fn span_overhead(crit: &mut Criterion) {
    use kernels::matmul::{Dims, matmul};

    let d = Dims { m: 8, k: 8, n: 8 };
    let a = random_matrix(64, 1);
    let b = random_matrix(64, 2);
    let mut c = vec![0.0; 64];
    let direct = VARIANTS[VARIANTS.len() - 1].run;

    // Order matters: once any subscriber has existed, the span's cached callsite interest
    // is no longer "never", so a later no-subscriber run pays a dispatcher lookup too.
    // Filter to a single case to time it in isolation.
    let mut group = crit.benchmark_group("span_overhead");
    group.bench_function("direct", |bench| {
        bench.iter(|| direct(black_box(&a), black_box(&b), black_box(&mut c), d))
    });
    group.bench_function("no_subscriber", |bench| {
        bench.iter(|| matmul(black_box(&a), black_box(&b), black_box(&mut c), d))
    });
    tracing::subscriber::with_default(tracing_subscriber::registry(), || {
        group.bench_function("registry", |bench| {
            bench.iter(|| matmul(black_box(&a), black_box(&b), black_box(&mut c), d))
        });
    });
    group.finish();
}

#[cfg(not(feature = "trace"))]
fn span_overhead(_: &mut Criterion) {}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = matmul, span_overhead
}
criterion_main!(benches);
