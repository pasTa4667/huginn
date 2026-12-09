use kernels::matmul::{Dims, matmul};

const D: Dims = Dims { m: 2, k: 3, n: 2 };

#[test]
fn matmul_matches_hand_computed_product() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [f32::NAN; 4];
    matmul(&a, &b, &mut c, D);
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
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
