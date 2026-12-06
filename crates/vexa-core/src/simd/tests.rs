//! Differential tests: every kernel set against the scalar reference.
//!
//! Tolerance (D008): two summations of the same `n` terms in different orders (and with or
//! without FMA) each differ from the exact sum by at most about `n * eps * sum(|term|)`, so
//! they differ from each other by at most `2 * (n + 2) * eps * sum(|term|)`. The test uses that
//! bound, with `sum(|term|)` computed in `f64`, plus the smallest normal float to absorb
//! denormal rounding.

use super::*;
use proptest::prelude::*;

fn tolerance(terms_abs_sum: f64, n: usize) -> f64 {
    2.0 * (n as f64 + 2.0) * f64::from(f32::EPSILON) * terms_abs_sum + f64::from(f32::MIN_POSITIVE)
}

fn dot_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) * f64::from(y)).abs())
        .sum()
}

fn l2_abs(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum()
}

fn check(k: &Kernels, a: &[f32], b: &[f32]) -> Result<(), TestCaseError> {
    let n = a.len();
    let (r, s) = ((SCALAR.dot)(a, b), (k.dot)(a, b));
    let tol = tolerance(dot_abs(a, b), n);
    prop_assert!(
        (f64::from(r) - f64::from(s)).abs() <= tol,
        "{} dot n={n}: scalar {r} vs {s} (tol {tol})",
        k.name
    );
    let (r, s) = ((SCALAR.l2_sq)(a, b), (k.l2_sq)(a, b));
    // subtraction adds one rounding per term, covered by the +2 in the bound
    let tol = tolerance(l2_abs(a, b), n) * 1.5;
    prop_assert!(
        (f64::from(r) - f64::from(s)).abs() <= tol,
        "{} l2 n={n}: scalar {r} vs {s} (tol {tol})",
        k.name
    );
    Ok(())
}

fn component() -> impl Strategy<Value = f32> {
    prop_oneof![
        8 => -10.0f32..10.0,
        1 => Just(0.0f32),
        1 => (-1.0e-38f32..1.0e-38).prop_map(|x| x * 1e-3), // denormals
        1 => -1.0e15f32..1.0e15,                            // large magnitudes
    ]
}

fn pair() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
    (1usize..=2048).prop_flat_map(|n| {
        (
            prop::collection::vec(component(), n),
            prop::collection::vec(component(), n),
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]
    // Too slow under Miri; the deterministic tests below cover every tail length there.
    #[cfg_attr(miri, ignore)]
    #[test]
    fn kernels_match_scalar((a, b) in pair()) {
        for k in available() {
            check(k, &a, &b)?;
        }
    }
}

#[test]
fn every_small_dimension_and_tail() {
    let mut rng = crate::rng::SeededRng::new(11);
    for n in 0..=130 {
        let a: Vec<f32> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        for k in available() {
            check(k, &a, &b).unwrap();
        }
    }
}

#[test]
fn known_values() {
    let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let b = [9.0f32, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    for k in available() {
        assert!(((k.dot)(&a, &b) - 165.0).abs() < 1e-4, "{}", k.name);
        assert!(((k.l2_sq)(&a, &b) - 240.0).abs() < 1e-4, "{}", k.name);
        assert!((k.dot)(&[], &[]).abs() < f32::MIN_POSITIVE);
    }
}

#[test]
fn mismatched_lengths_use_the_shorter() {
    let a = [1.0f32; 37];
    let b = [2.0f32; 20];
    for k in available() {
        assert!(((k.dot)(&a, &b) - 40.0).abs() < 1e-4, "{}", k.name);
        assert!(((k.l2_sq)(&b, &a) - 20.0).abs() < 1e-4, "{}", k.name);
    }
}

#[test]
fn dispatch_is_stable_and_named() {
    let names: Vec<&str> = available().iter().map(|k| k.name).collect();
    assert!(names.starts_with(&["scalar", "autovec"]));
    assert_eq!(best().name, *names.last().unwrap());
    assert!(std::ptr::eq(best(), best()));
    assert!(by_name("scalar").is_some());
    assert!(by_name("nonexistent").is_none());
    prefetch(&[1.0; 64]);
    prefetch(&[]);
}

/// When AVX2+FMA are enabled at compile time (as in the second Miri pass of `scripts/miri.sh`),
/// detection must report them, so the intrinsic kernels are what the other tests exercise.
#[test]
fn avx2_is_used_when_compiled_in() {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    assert_eq!(best().name, "avx2-fma");
    #[cfg(target_arch = "aarch64")]
    assert_eq!(best().name, "neon");
}
