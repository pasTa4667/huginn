use kernels::matmul::{Dims, VARIANTS, Variant, matmul};
use kernels::measure::{Rng, random_matrix};

const D: Dims = Dims { m: 2, k: 3, n: 2 };

#[test]
fn matmul_matches_hand_computed_product() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [f32::NAN; 4];
    matmul(&a, &b, &mut c, D);
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
}

/// Registry invariants, not its membership: adding a variant must not require editing
/// this test (spec success criterion 2).
#[test]
fn registry_is_well_formed() {
    // `naive` is the trusted baseline: the reference checks compare against `VARIANTS[0]`.
    assert_eq!(VARIANTS[0].name, "naive");
    for (i, v) in VARIANTS.iter().enumerate() {
        // Names select variants in `--variant a,b` and form criterion ids `<shape>/<name>/…`.
        assert!(
            !v.name.is_empty()
                && !v.name.contains([',', '/'])
                && !v.name.contains(char::is_whitespace),
            "variant name {:?} must be non-empty without ',', '/' or whitespace",
            v.name
        );
        assert!(
            VARIANTS[..i].iter().all(|w| w.name != v.name),
            "variant {:?} is registered twice",
            v.name
        );
        assert!(v.max_size > 0, "variant {:?} has max_size 0", v.name);
    }
}

#[test]
fn flops_counts_one_multiply_and_one_add_per_term() {
    assert_eq!(D.flops(), 24.0);
}

#[test]
#[should_panic(expected = "A must be m×k")]
fn wrong_a_length_panics() {
    matmul(&[0.0; 5], &[0.0; 6], &mut [0.0; 4], D);
}

#[test]
#[should_panic(expected = "B must be k×n")]
fn wrong_b_length_panics() {
    matmul(&[0.0; 6], &[0.0; 7], &mut [0.0; 4], D);
}

#[test]
#[should_panic(expected = "C must be m×n")]
fn wrong_c_length_panics() {
    matmul(&[0.0; 6], &[0.0; 6], &mut [0.0; 3], D);
}

// ---------------------------------------------------------------------------
// Correctness suite: every registered variant against an f64 oracle.

/// Edge sizes, including tile boundaries (7/8, 15/16/17, 31/33, 64/65).
const EDGE_SIZES: [usize; 13] = [1, 2, 3, 7, 8, 15, 16, 17, 31, 33, 64, 65, 127];

/// f64 reference C = A·B, plus Σₚ|aᵢₚ|·|bₚⱼ| per element for the error bound.
fn reference(a: &[f32], b: &[f32], d: Dims) -> (Vec<f64>, Vec<f64>) {
    let mut c = vec![0.0f64; d.m * d.n];
    let mut abs = vec![0.0f64; d.m * d.n];
    for i in 0..d.m {
        for p in 0..d.k {
            let aip = a[i * d.k + p] as f64;
            for j in 0..d.n {
                let bpj = b[p * d.n + j] as f64;
                c[i * d.n + j] += aip * bpj;
                abs[i * d.n + j] += aip.abs() * bpj.abs();
            }
        }
    }
    (c, abs)
}

/// Checks `|c − ref| ≤ 2·k·ε·Σ|a||b|` for every element; reports the worst one on failure.
fn assert_within_bound(name: &str, d: Dims, c: &[f32], reference: &[f64], abs: &[f64]) {
    let eps = f32::EPSILON as f64;
    let mut failures = 0;
    // (ratio of error to bound, index, got, expected, error, bound)
    let mut worst: Option<(f64, usize, f32, f64, f64, f64)> = None;
    for (idx, ((&got, &want), &sum_abs)) in c.iter().zip(reference).zip(abs).enumerate() {
        let err = (got as f64 - want).abs();
        let bound = 2.0 * d.k as f64 * eps * sum_abs;
        // NaN never compares greater, so it is checked explicitly.
        if err.is_nan() || err > bound {
            failures += 1;
            let ratio = if err.is_nan() || bound == 0.0 {
                f64::INFINITY
            } else {
                err / bound
            };
            if worst.is_none_or(|w| ratio > w.0) {
                worst = Some((ratio, idx, got, want, err, bound));
            }
        }
    }
    if let Some((_, idx, got, want, err, bound)) = worst {
        panic!(
            "variant `{name}` at m×k×n = {}×{}×{}: {failures} of {} elements outside the error bound; \
             worst C[{}, {}] = {got}, expected {want}, |error| {err:e} > bound {bound:e}",
            d.m,
            d.k,
            d.n,
            c.len(),
            idx / d.n,
            idx % d.n,
        );
    }
}

/// Runs `variant` on seeded inputs with C pre-filled with NaN and checks the result.
fn check(variant: &Variant, d: Dims, seed: u64) {
    let a = random_matrix(d.m * d.k, seed);
    let b = random_matrix(d.k * d.n, seed.wrapping_add(1));
    let mut c = vec![f32::NAN; d.m * d.n];
    (variant.run)(&a, &b, &mut c, d);
    let (want, abs) = reference(&a, &b, d);
    assert_within_bound(variant.name, d, &c, &want, &abs);
}

fn seed_for(d: Dims) -> u64 {
    (d.m as u64) << 40 | (d.k as u64) << 20 | d.n as u64
}

#[test]
fn every_variant_matches_reference_on_edge_shapes() {
    for variant in VARIANTS {
        for &m in &EDGE_SIZES {
            for &k in &EDGE_SIZES {
                for &n in &EDGE_SIZES {
                    let d = Dims { m, k, n };
                    check(variant, d, seed_for(d));
                }
            }
        }
    }
}

#[test]
fn every_variant_writes_zeros_when_k_is_zero() {
    for variant in VARIANTS {
        for (m, n) in [(1, 1), (3, 5), (17, 33)] {
            let d = Dims { m, k: 0, n };
            let mut c = vec![f32::NAN; m * n];
            (variant.run)(&[], &[], &mut c, d);
            assert!(
                c.iter().all(|&x| x == 0.0),
                "variant `{}` at {d:?}: {c:?}",
                variant.name
            );
        }
    }
}

#[test]
fn every_variant_accepts_empty_m_or_n() {
    for variant in VARIANTS {
        for d in [
            Dims { m: 0, k: 5, n: 3 },
            Dims { m: 4, k: 5, n: 0 },
            Dims { m: 0, k: 0, n: 0 },
        ] {
            check(variant, d, seed_for(d));
        }
    }
}

#[test]
fn every_variant_matches_reference_on_random_shapes() {
    let mut rng = Rng::new(2024);
    let shapes: Vec<Dims> = (0..50)
        .map(|_| Dims {
            m: rng.range(1, 300),
            k: rng.range(1, 300),
            n: rng.range(1, 300),
        })
        .collect();
    for variant in VARIANTS {
        for &d in &shapes {
            check(variant, d, seed_for(d));
        }
    }
}

#[test]
fn packed_loops_match_reference_across_block_boundaries() {
    // Every variant built on the packed loops: full blocks, a short last block in every
    // dimension, and three k-blocks to exercise repeated accumulation. `packed` uses
    // MC × KC × NC = 128 × 128 × 1024, `neon` and `parallel` 128 × 1024 × 2040; each shape is
    // small in the dimensions it doesn't test, so debug runs stay fast.
    let blocked: Vec<_> = VARIANTS
        .iter()
        .filter(|v| ["packed", "neon", "parallel"].contains(&v.name))
        .collect();
    assert!(!blocked.is_empty(), "no variant uses the packed loops");
    for d in [
        Dims {
            m: 128,
            k: 128,
            n: 1024,
        },
        Dims {
            m: 129,
            k: 129,
            n: 1025,
        },
        Dims { m: 5, k: 257, n: 9 },
        // neon: short last block in k, then three k-blocks, then in n.
        Dims {
            m: 129,
            k: 1025,
            n: 13,
        },
        Dims {
            m: 9,
            k: 2049,
            n: 13,
        },
        Dims {
            m: 9,
            k: 3,
            n: 2041,
        },
    ] {
        for v in &blocked {
            check(v, d, seed_for(d));
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn neon_is_the_fastest_single_threaded_variant_on_aarch64() {
    let serial: Vec<_> = VARIANTS.iter().filter(|v| !v.threaded).collect();
    assert_eq!(serial.last().unwrap().name, "neon");
}

#[test]
fn parallel_is_the_default() {
    assert_eq!(VARIANTS.last().unwrap().name, "parallel");
    assert!(VARIANTS.last().unwrap().threaded);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "1024³ runs in release only")]
fn every_variant_matches_reference_at_1024() {
    let d = Dims {
        m: 1024,
        k: 1024,
        n: 1024,
    };
    for variant in VARIANTS {
        check(variant, d, 1024);
    }
}
