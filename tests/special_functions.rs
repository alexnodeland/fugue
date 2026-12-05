//! The special functions of `core::numerical` against high-precision
//! reference values.
//!
//! The tables in `tests/refs/special_functions.rs` are written by
//! `tests/gen_special_function_refs.py`, which sums the same functions in
//! 50-digit arithmetic and cross-checks those sums against mpmath's own
//! implementations and against exact finite sums before it writes anything.
//! The bounds asserted here are the accuracy stated in the functions' docs:
//! change one and the other must follow.

#[path = "refs/special_functions.rs"]
mod refs;

use fugue::core::numerical::{
    erf, erfc, regularized_beta, regularized_beta_complement, regularized_gamma_p,
    regularized_gamma_q, standard_normal_cdf, standard_normal_quantile,
};

/// Relative error; a reference of exactly 0 or 1 must be met exactly or to
/// rounding respectively.
fn rel(got: f64, want: f64) -> f64 {
    if want == 0.0 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    }
}

// --- erf, erfc ---------------------------------------------------------------

#[test]
fn erf_and_erfc_match_reference() {
    for &(x, want_erf, want_erfc) in refs::ERF {
        assert!(
            rel(erf(x), want_erf) < 4e-16,
            "erf({x}) = {:e}, want {want_erf:e}",
            erf(x)
        );
        assert!(
            rel(erfc(x), want_erfc) < 4e-16,
            "erfc({x}) = {:e}, want {want_erfc:e}",
            erfc(x)
        );
    }
}

#[test]
fn erf_edges_and_symmetry() {
    assert_eq!(erf(0.0), 0.0);
    assert_eq!(erfc(0.0), 1.0);
    assert_eq!(erf(f64::INFINITY), 1.0);
    assert_eq!(erf(f64::NEG_INFINITY), -1.0);
    assert_eq!(erfc(f64::INFINITY), 0.0);
    assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
    assert!(erf(f64::NAN).is_nan() && erfc(f64::NAN).is_nan());
    for i in 0..200 {
        let x = i as f64 * 0.05;
        assert_eq!(erf(-x), -erf(x));
        assert!((erfc(-x) - (2.0 - erfc(x))).abs() < 1e-15);
        assert!((erf(x) + erfc(x) - 1.0).abs() < 1e-15);
    }
    // The tail that 1 − erf cannot represent.
    assert_eq!(1.0 - erf(10.0), 0.0);
    assert!(erfc(10.0) > 2.0e-45 && erfc(10.0) < 2.1e-45);
}

// --- regularized incomplete gamma ----------------------------------------------

#[test]
fn gamma_p_and_q_match_reference() {
    let mut worst = (0.0f64, 0.0, 0.0);
    for &(a, x, want_p, want_q) in refs::GAMMA_P_Q {
        let error =
            rel(regularized_gamma_p(a, x), want_p).max(rel(regularized_gamma_q(a, x), want_q));
        assert!(!error.is_nan(), "NaN at a = {a:e}, x = {x:e}");
        if error > worst.0 {
            worst = (error, a, x);
        }
    }
    assert!(refs::GAMMA_P_Q.len() > 300);
    // Stated bound: 3e-13 for 1e-6 ≤ a ≤ 1e6. Measured worst: 1.1e-13.
    assert!(
        worst.0 < 3e-13,
        "worst relative error {:.2e} at a = {:e}, x = {:e}",
        worst.0,
        worst.1,
        worst.2
    );
}

#[test]
fn gamma_closed_forms() {
    for i in 1..400 {
        let x = i as f64 * 0.05;
        // Shape 1: the exponential distribution.
        assert!(
            rel(regularized_gamma_p(1.0, x), -(-x).exp_m1()) < 5e-15,
            "P(1, {x})"
        );
        assert!(
            rel(regularized_gamma_q(1.0, x), (-x).exp()) < 5e-14,
            "Q(1, {x})"
        );
        // Shape ½: P(½, x) = erf(√x), Q(½, x) = erfc(√x).
        assert!(
            rel(regularized_gamma_p(0.5, x), erf(x.sqrt())) < 5e-14,
            "P(½, {x})"
        );
        assert!(
            rel(regularized_gamma_q(0.5, x), erfc(x.sqrt())) < 5e-14,
            "Q(½, {x})"
        );
        // Integer shape: Q(n, x) is a finite Poisson sum.
        for n in [2u32, 5, 17] {
            let (mut term, mut sum) = ((-x).exp(), (-x).exp());
            for k in 1..n {
                term *= x / k as f64;
                sum += term;
            }
            assert!(
                rel(regularized_gamma_q(n as f64, x), sum) < 5e-14,
                "Q({n}, {x})"
            );
        }
    }
}

#[test]
fn gamma_edges_and_domain() {
    for a in [1e-6, 0.5, 1.0, 7.0, 1e5] {
        assert_eq!(regularized_gamma_p(a, 0.0), 0.0);
        assert_eq!(regularized_gamma_q(a, 0.0), 1.0);
        assert_eq!(regularized_gamma_p(a, f64::INFINITY), 1.0);
        assert_eq!(regularized_gamma_q(a, f64::INFINITY), 0.0);
        assert!(regularized_gamma_p(a, -1.0).is_nan());
        assert!(regularized_gamma_q(a, f64::NAN).is_nan());
    }
    for a in [0.0, -2.0, f64::INFINITY, f64::NAN] {
        assert!(regularized_gamma_p(a, 1.0).is_nan());
        assert!(regularized_gamma_q(a, 1.0).is_nan());
    }
}

#[test]
fn gamma_p_is_monotone_and_complements_q() {
    for a in [1e-3, 0.3, 1.0, 4.5, 60.0, 5e3] {
        let mut previous = 0.0;
        for i in 1..=600 {
            // A grid across the bulk, crossing the series / continued-fraction
            // switch at x = a + 1.
            let x = (a + 1.0) * i as f64 / 200.0;
            let (p, q) = (regularized_gamma_p(a, x), regularized_gamma_q(a, x));
            assert!((0.0..=1.0).contains(&p) && (0.0..=1.0).contains(&q));
            assert!((p + q - 1.0).abs() < 4e-15, "P + Q at a = {a}, x = {x}");
            // Non-decreasing, to within the stated accuracy.
            assert!(p >= previous * (1.0 - 1e-12), "P({a}, x) fell at x = {x}");
            previous = p;
        }
    }
}

// --- regularized incomplete beta -------------------------------------------------

#[test]
fn beta_matches_reference() {
    // (smallest shape at least, largest shape at most, bound, worst measured)
    let mut classes = [
        // Measured worst: 1.1e-13, 3.8e-13 and 1.3e-12.
        (0.1, 1e4, 3e-13, 0.0f64, (0.0, 0.0, 0.0)),
        (0.1, 1e6, 1e-12, 0.0, (0.0, 0.0, 0.0)),
        (1e-3, 1e6, 5e-12, 0.0, (0.0, 0.0, 0.0)),
    ];
    for &(a, b, x, want, want_complement) in refs::BETA_I {
        let error = rel(regularized_beta(a, b, x), want)
            .max(rel(regularized_beta_complement(a, b, x), want_complement));
        assert!(!error.is_nan(), "NaN at a = {a:e}, b = {b:e}, x = {x:e}");
        for class in classes.iter_mut() {
            if a.min(b) >= class.0 && a.max(b) <= class.1 && error > class.3 {
                class.3 = error;
                class.4 = (a, b, x);
            }
        }
    }
    assert!(refs::BETA_I.len() > 1000);
    for (low, high, bound, worst, at) in classes {
        assert!(
            worst < bound,
            "shapes in [{low:e}, {high:e}]: worst relative error {worst:.2e} at {at:?}, bound {bound:e}"
        );
    }
}

#[test]
fn beta_closed_forms_and_symmetry() {
    for i in 1..200 {
        let x = i as f64 / 200.0;
        assert!(rel(regularized_beta(1.0, 1.0, x), x) < 5e-15);
        for a in [0.25, 2.0, 7.5, 80.0] {
            // I_x(a, 1) = xᵃ and 1 − I_x(1, a) = (1 − x)ᵃ.
            assert!(
                rel(regularized_beta(a, 1.0, x), x.powf(a)) < 5e-14,
                "I_{x}({a}, 1)"
            );
            assert!(
                rel(regularized_beta_complement(1.0, a, x), (1.0 - x).powf(a)) < 3e-13,
                "1 − I_{x}(1, {a})"
            );
            for b in [0.5, 3.0, 40.0] {
                let (lower, upper) = (
                    regularized_beta(a, b, x),
                    regularized_beta_complement(a, b, x),
                );
                assert!((lower + upper - 1.0).abs() < 4e-15);
                // I_x(a, b) = 1 − I_{1−x}(b, a).
                assert!(
                    rel(regularized_beta(b, a, 1.0 - x), upper) < 2e-13,
                    "symmetry at ({a}, {b}, {x})"
                );
            }
        }
    }
    // I_x(a, a) = ½ at x = ½.
    for a in [1e-3, 0.5, 3.0, 250.0, 1e5] {
        assert!((regularized_beta(a, a, 0.5) - 0.5).abs() < 1e-14);
    }
}

#[test]
fn beta_edges_and_domain() {
    for (a, b) in [(1e-3, 2.0), (0.5, 0.5), (3.0, 9.0), (1e4, 2e4)] {
        assert_eq!(regularized_beta(a, b, 0.0), 0.0);
        assert_eq!(regularized_beta(a, b, 1.0), 1.0);
        assert_eq!(regularized_beta_complement(a, b, 0.0), 1.0);
        assert_eq!(regularized_beta_complement(a, b, 1.0), 0.0);
        for x in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(regularized_beta(a, b, x).is_nan());
            assert!(regularized_beta_complement(a, b, x).is_nan());
        }
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(regularized_beta(bad, 1.0, 0.5).is_nan());
        assert!(regularized_beta(1.0, bad, 0.5).is_nan());
        assert!(regularized_beta_complement(bad, 1.0, 0.5).is_nan());
    }
}

#[test]
fn beta_is_monotone() {
    for (a, b) in [
        (0.2, 0.2),
        (0.5, 3.0),
        (2.0, 5.0),
        (30.0, 0.7),
        (400.0, 900.0),
        (1e4, 1.5),
    ] {
        let mut previous = 0.0;
        for i in 1..1000 {
            let x = i as f64 / 1000.0;
            let lower = regularized_beta(a, b, x);
            assert!((0.0..=1.0).contains(&lower));
            assert!(
                lower >= previous * (1.0 - 1e-12),
                "I_x({a}, {b}) fell at x = {x}"
            );
            previous = lower;
        }
    }
}

// --- standard normal ---------------------------------------------------------------

#[test]
fn standard_normal_quantile_matches_reference() {
    for &(p, want) in refs::STANDARD_NORMAL_QUANTILE {
        let got = standard_normal_quantile(p);
        assert!(
            (got - want).abs() <= 1e-15 * want.abs() + 2e-16,
            "quantile({p:e}) = {got:e}, want {want:e}"
        );
    }
}

#[test]
fn standard_normal_round_trips_and_edges() {
    assert_eq!(standard_normal_cdf(0.0), 0.5);
    assert_eq!(standard_normal_cdf(f64::NEG_INFINITY), 0.0);
    assert_eq!(standard_normal_cdf(f64::INFINITY), 1.0);
    assert_eq!(standard_normal_quantile(0.0), f64::NEG_INFINITY);
    assert_eq!(standard_normal_quantile(1.0), f64::INFINITY);
    assert_eq!(standard_normal_quantile(0.5), 0.0);
    for bad in [-1e-300, 1.000_000_1, f64::NAN, f64::INFINITY] {
        assert!(standard_normal_quantile(bad).is_nan());
    }
    // Φ⁻¹(Φ(z)) = z down the whole lower tail, where Φ(z) determines z.
    let mut z = -37.0;
    while z < 0.0 {
        let back = standard_normal_quantile(standard_normal_cdf(z));
        assert!(
            (back - z).abs() < 1e-13 * z.abs().max(1.0),
            "z = {z}: back = {back}"
        );
        z += 0.37;
    }
    // Antisymmetric about ½, and increasing.
    let mut previous = f64::NEG_INFINITY;
    for i in 1..1000 {
        let p = i as f64 / 1000.0;
        let q = standard_normal_quantile(p);
        assert!(q > previous);
        assert!((q + standard_normal_quantile(1.0 - p)).abs() < 1e-12);
        previous = q;
    }
}
