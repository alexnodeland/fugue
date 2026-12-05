//! `NegativeBinomial`, `BetaBinomial` and `HalfNormal`.
//!
//! The count distributions are checked against exact sums of their mass
//! functions (total mass, mean, variance), against closed forms that do not
//! go through the same code (binomial coefficients built by multiplication,
//! the geometric and uniform special cases, the Poisson and Binomial
//! limits), and against their own samplers. `HalfNormal` is checked against
//! `Normal`, against quadrature of its density, and against its sampler.

use fugue::runtime::interpreters::PriorHandler;
use fugue::runtime::trace::Trace;
use fugue::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn rel(got: f64, want: f64) -> f64 {
    ((got - want) / want).abs()
}

/// `(total mass, mean, variance)` of a count distribution from its mass
/// function, summed over `0..=upto`.
fn moments_from_pmf(dist: &impl Distribution<u64>, upto: u64) -> (f64, f64, f64) {
    let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
    for k in 0..=upto {
        let p = dist.log_prob(&k).exp();
        mass += p;
        first += k as f64 * p;
        second += (k as f64) * (k as f64) * p;
    }
    (mass, first, second - first * first)
}

/// `C(n, k)` by multiplication, exact in `f64` for the sizes used here.
fn binomial_coefficient(n: u64, k: u64) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// Sample mean and variance of `n` seeded draws.
fn sample_moments<T: Copy + Into<f64>>(draws: &[T]) -> (f64, f64) {
    let n = draws.len() as f64;
    let mean = draws.iter().map(|&x| x.into()).sum::<f64>() / n;
    let var = draws
        .iter()
        .map(|&x| (x.into() - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    (mean, var)
}

// --- NegativeBinomial ----------------------------------------------------------

#[test]
fn negative_binomial_mass_sums_to_one_with_the_right_moments() {
    for (r, p) in [
        (0.3, 0.2),
        (1.0, 0.5),
        (2.5, 0.35),
        (7.0, 0.9),
        (40.0, 0.6),
        (150.0, 0.25),
    ] {
        let d = NegativeBinomial::new(r, p).unwrap();
        let (mean, variance) = (r * (1.0 - p) / p, r * (1.0 - p) / (p * p));
        // Far enough that the remaining mass is below 1e-15.
        let upto = (mean + 60.0 * variance.sqrt() + 400.0) as u64;
        let (mass, got_mean, got_variance) = moments_from_pmf(&d, upto);
        assert!((mass - 1.0).abs() < 1e-12, "NB({r}, {p}): mass {mass}");
        assert!(rel(got_mean, mean) < 1e-11, "NB({r}, {p}): mean {got_mean}");
        assert!(
            rel(got_variance, variance) < 1e-9,
            "NB({r}, {p}): variance {got_variance}"
        );
        assert!(rel(d.mean(), mean) < 1e-14);
    }
}

#[test]
fn negative_binomial_matches_closed_forms() {
    // Integer r: P(X = k) = C(k + r − 1, k)·pʳ·(1 − p)ᵏ.
    for (r, p) in [(1u64, 0.3), (2, 0.5), (5, 0.8), (12, 0.1)] {
        let d = NegativeBinomial::new(r as f64, p).unwrap();
        for k in 0..60u64 {
            let want =
                binomial_coefficient(k + r - 1, k) * p.powi(r as i32) * (1.0 - p).powi(k as i32);
            assert!(
                rel(d.log_prob(&k).exp(), want) < 1e-12,
                "NB({r}, {p}) at {k}"
            );
        }
    }
    // r = 1 is geometric: ln P(X = k) = ln p + k·ln(1 − p), far into the tail.
    let geometric = NegativeBinomial::new(1.0, 0.25).unwrap();
    for k in [0u64, 1, 17, 1000, 1_000_000] {
        let want = 0.25f64.ln() + k as f64 * 0.75f64.ln();
        assert!(
            (geometric.log_prob(&k) - want).abs() <= 1e-13 * want.abs(),
            "geometric at {k}"
        );
    }
    // P(X = 0) = pʳ for any r.
    for (r, p) in [(0.01, 0.5), (3.7, 1e-6), (2e5, 0.999)] {
        let d = NegativeBinomial::new(r, p).unwrap();
        assert!((d.log_prob(&0) - r * p.ln()).abs() <= 1e-13 * (r * p.ln()).abs());
    }
}

#[test]
fn negative_binomial_from_mean_is_the_same_distribution() {
    let (mean, r) = (6.0, 1.5);
    let by_mean = NegativeBinomial::from_mean(mean, r).unwrap();
    let by_p = NegativeBinomial::new(r, r / (r + mean)).unwrap();
    assert!(rel(by_mean.p(), by_p.p()) < 1e-15);
    assert_eq!(by_mean.r(), r);
    assert!(rel(by_mean.mean(), mean) < 1e-14);
    for k in 0..80u64 {
        assert!(
            (by_mean.log_prob(&k) - by_p.log_prob(&k)).abs() < 1e-12,
            "at {k}"
        );
    }
    // Variance mean·(1 + mean/r), from the mass function.
    let (_, _, variance) = moments_from_pmf(&by_mean, 3000);
    assert!(rel(variance, mean * (1.0 + mean / r)) < 1e-9);
    // A mean of zero is the point mass at 0.
    let zero = NegativeBinomial::from_mean(0.0, 2.0).unwrap();
    assert_eq!(
        (zero.log_prob(&0), zero.log_prob(&1)),
        (0.0, f64::NEG_INFINITY)
    );
    // A tiny mean keeps its digits: P(X = 1) ≈ mean.
    let tiny = NegativeBinomial::from_mean(1e-30, 2.0).unwrap();
    assert!(rel(tiny.log_prob(&1).exp(), 1e-30) < 1e-12);
    assert!(rel(tiny.mean(), 1e-30) < 1e-14);
}

#[test]
fn negative_binomial_approaches_poisson_for_a_large_shape() {
    // With mean fixed and r → ∞ the difference in log-pmf is O(1/r).
    let mean = 12.5;
    let poisson = Poisson::new(mean).unwrap();
    for r in [1e8, 1e11, 1e14] {
        let d = NegativeBinomial::from_mean(mean, r).unwrap();
        for k in [0u64, 3, 12, 30, 80] {
            let gap = (d.log_prob(&k) - poisson.log_prob(&k)).abs();
            let bound = 2.0 * ((k as f64 - mean).powi(2) + k as f64) / r + 1e-9;
            assert!(
                gap < bound,
                "r = {r:e}, k = {k}: gap {gap:e}, bound {bound:e}"
            );
        }
    }
}

#[test]
fn negative_binomial_edges_and_validation() {
    // p = 1: all mass on 0, and no NaN from 0·ln 0.
    let certain = NegativeBinomial::new(4.0, 1.0).unwrap();
    assert_eq!(certain.log_prob(&0), 0.0);
    assert_eq!(certain.log_prob(&3), f64::NEG_INFINITY);
    let mut rng = StdRng::seed_from_u64(5);
    assert!((0..100).all(|_| certain.sample(&mut rng) == 0));
    // Never NaN, whatever the count.
    for (r, p) in [(1e-8, 1e-8), (1e-3, 0.999_999), (1e9, 1e-9), (5.0, 0.5)] {
        let d = NegativeBinomial::new(r, p).unwrap();
        for k in [0u64, 1, 2, 1000, u64::MAX / 2, u64::MAX] {
            let lp = d.log_prob(&k);
            assert!(!lp.is_nan() && lp <= 0.0, "NB({r}, {p}) at {k}: {lp}");
        }
    }
    for (r, p) in [
        (0.0, 0.5),
        (-1.0, 0.5),
        (f64::NAN, 0.5),
        (f64::INFINITY, 0.5),
    ] {
        let e = NegativeBinomial::new(r, p).unwrap_err();
        assert_eq!(e.code(), ErrorCode::InvalidShape);
    }
    for p in [0.0, -0.1, 1.000_001, f64::NAN, f64::INFINITY] {
        let e = NegativeBinomial::new(2.0, p).unwrap_err();
        assert_eq!(e.code(), ErrorCode::InvalidProbability);
    }
    for mean in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            NegativeBinomial::from_mean(mean, 2.0).unwrap_err().code(),
            ErrorCode::InvalidMean
        );
    }
    assert!(NegativeBinomial::from_mean(1.0, 0.0).is_err());
    // A mean so large that p underflows is refused rather than stored as p = 0.
    assert!(NegativeBinomial::from_mean(1e300, 1e-300).is_err());
}

#[test]
fn negative_binomial_sampler_matches_the_mass_function() {
    let n = 60_000usize;
    for (seed, r, p) in [
        (1u64, 0.7, 0.3),
        (2, 3.0, 0.5),
        (3, 25.0, 0.1),
        (4, 400.0, 0.8),
    ] {
        let d = NegativeBinomial::new(r, p).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let draws: Vec<f64> = (0..n).map(|_| d.sample(&mut rng) as f64).collect();
        let (mean, variance) = (r * (1.0 - p) / p, r * (1.0 - p) / (p * p));
        let (got_mean, got_variance) = sample_moments(&draws);
        assert!(
            (got_mean - mean).abs() < 5.0 * (variance / n as f64).sqrt(),
            "NB({r}, {p}): sample mean {got_mean}, want {mean}"
        );
        assert!(
            rel(got_variance, variance) < 0.12,
            "NB({r}, {p}): sample variance {got_variance}"
        );
        // Frequencies of the likeliest counts against the mass function.
        let mode = if r > 1.0 {
            ((r - 1.0) * (1.0 - p) / p).floor() as u64
        } else {
            0
        };
        for k in [mode, mode + 1, mode + 3] {
            let prob = d.log_prob(&k).exp();
            let frequency = draws.iter().filter(|&&x| x == k as f64).count() as f64 / n as f64;
            let se = (prob * (1.0 - prob) / n as f64).sqrt();
            assert!(
                (frequency - prob).abs() < 5.0 * se,
                "NB({r}, {p}) at {k}: {frequency} vs {prob}"
            );
        }
    }
    // A tiny shape and a huge scale: draws are valid counts, mostly zero.
    let sparse = NegativeBinomial::new(1e-9, 1e-12).unwrap();
    let mut rng = StdRng::seed_from_u64(9);
    let zeros = (0..2000).filter(|_| sparse.sample(&mut rng) == 0).count();
    assert!(zeros > 1990);
}

// --- BetaBinomial --------------------------------------------------------------

#[test]
fn beta_binomial_mass_sums_to_one_with_the_right_moments() {
    for (n, a, b) in [
        (1u64, 0.5, 0.5),
        (10, 1.0, 1.0),
        (25, 0.2, 3.0),
        (60, 4.0, 2.5),
        (300, 80.0, 40.0),
    ] {
        let d = BetaBinomial::new(n, a, b).unwrap();
        let (mass, mean, variance) = moments_from_pmf(&d, n);
        let nf = n as f64;
        let want_mean = nf * a / (a + b);
        let want_variance = nf * a * b * (a + b + nf) / ((a + b).powi(2) * (a + b + 1.0));
        assert!((mass - 1.0).abs() < 1e-12, "BB({n}, {a}, {b}): mass {mass}");
        assert!(
            rel(mean, want_mean) < 1e-11,
            "BB({n}, {a}, {b}): mean {mean}"
        );
        assert!(
            rel(variance, want_variance) < 1e-10,
            "BB({n}, {a}, {b}): variance {variance}"
        );
        assert_eq!(d.log_prob(&(n + 1)), f64::NEG_INFINITY);
        assert_eq!(d.log_prob(&u64::MAX), f64::NEG_INFINITY);
    }
}

#[test]
fn beta_binomial_matches_closed_forms() {
    // α = β = 1: uniform on {0, …, n}.
    for n in [0u64, 1, 7, 1000] {
        let d = BetaBinomial::new(n, 1.0, 1.0).unwrap();
        for k in [0, n / 3, n] {
            assert!(
                (d.log_prob(&k) + ((n + 1) as f64).ln()).abs() < 1e-12,
                "n = {n}, k = {k}"
            );
        }
    }
    // Integer shapes: C(n, k)·B(k + a, n − k + b)/B(a, b) with B from factorials.
    let ln_factorial = |m: u64| (1..=m).map(|i| (i as f64).ln()).sum::<f64>();
    let ln_beta =
        |a: u64, b: u64| ln_factorial(a - 1) + ln_factorial(b - 1) - ln_factorial(a + b - 1);
    for (n, a, b) in [(6u64, 2u64, 3u64), (30, 5, 1), (45, 7, 11)] {
        let d = BetaBinomial::new(n, a as f64, b as f64).unwrap();
        for k in 0..=n {
            let want = binomial_coefficient(n, k).ln() + ln_beta(k + a, n - k + b) - ln_beta(a, b);
            assert!(
                (d.log_prob(&k) - want).abs() < 1e-11,
                "BB({n}, {a}, {b}) at {k}"
            );
        }
    }
    // The distribution and the conjugate marginal are the same function.
    let d = BetaBinomial::new(40, 0.7, 2.2).unwrap();
    for k in 0..=40u64 {
        assert_eq!(
            d.log_prob(&k),
            beta_binomial_log_marginal(0.7, 2.2, k, 40).unwrap()
        );
    }
    // n = 0: the only outcome is 0.
    let none = BetaBinomial::new(0, 2.0, 3.0).unwrap();
    assert!(none.log_prob(&0).abs() < 1e-15);
}

#[test]
fn beta_binomial_approaches_binomial_for_a_concentrated_prior() {
    let (n, p) = (30u64, 0.3);
    let binomial = Binomial::new(n, p).unwrap();
    for scale in [1e8, 1e11] {
        let d = BetaBinomial::new(n, p * scale, (1.0 - p) * scale).unwrap();
        for k in [0u64, 4, 9, 15, 30] {
            let gap = (d.log_prob(&k) - binomial.log_prob(&k)).abs();
            assert!(
                gap < 2e3 / scale + 1e-10,
                "scale {scale:e}, k = {k}: gap {gap:e}"
            );
        }
    }
}

#[test]
fn beta_binomial_validation_and_accessors() {
    let d = BetaBinomial::new(12, 2.0, 5.0).unwrap();
    assert_eq!((d.n(), d.alpha(), d.beta()), (12, 2.0, 5.0));
    for (a, b) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (-2.0, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
    ] {
        let e = BetaBinomial::new(5, a, b).unwrap_err();
        assert_eq!(e.code(), ErrorCode::InvalidShape);
    }
    // Never NaN across extreme shapes.
    for (n, a, b) in [
        (50u64, 1e-9, 1e-9),
        (50, 1e9, 1e-9),
        (u64::MAX, 2.0, 3.0),
        (10, 1e15, 1e15),
    ] {
        let d = BetaBinomial::new(n, a, b).unwrap();
        for k in [0, 1, n / 2, n] {
            let lp = d.log_prob(&k);
            assert!(!lp.is_nan() && lp <= 1e-9, "BB({n}, {a}, {b}) at {k}: {lp}");
        }
    }
}

#[test]
fn beta_binomial_sampler_matches_the_mass_function() {
    let draws_per_case = 60_000usize;
    for (seed, n, a, b) in [
        (1u64, 1u64, 0.5, 1.5),
        (2, 12, 1.0, 1.0),
        (3, 40, 3.0, 9.0),
        (4, 200, 30.0, 6.0),
    ] {
        let d = BetaBinomial::new(n, a, b).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let draws: Vec<f64> = (0..draws_per_case)
            .map(|_| d.sample(&mut rng) as f64)
            .collect();
        assert!(draws.iter().all(|&x| x <= n as f64));
        let nf = n as f64;
        let mean = nf * a / (a + b);
        let variance = nf * a * b * (a + b + nf) / ((a + b).powi(2) * (a + b + 1.0));
        let (got_mean, got_variance) = sample_moments(&draws);
        assert!(
            (got_mean - mean).abs() < 5.0 * (variance / draws_per_case as f64).sqrt(),
            "BB({n}, {a}, {b}): sample mean {got_mean}, want {mean}"
        );
        assert!(
            rel(got_variance, variance) < 0.08,
            "BB({n}, {a}, {b}): sample variance {got_variance}"
        );
        for k in [0, mean.round() as u64, n] {
            let prob = d.log_prob(&k).exp();
            let frequency =
                draws.iter().filter(|&&x| x == k as f64).count() as f64 / draws_per_case as f64;
            let se = (prob * (1.0 - prob) / draws_per_case as f64).sqrt();
            assert!(
                (frequency - prob).abs() < 5.0 * se + 1e-9,
                "BB({n}, {a}, {b}) at {k}: {frequency} vs {prob}"
            );
        }
    }
    // Shapes so small that the Beta draw underflows: all-or-nothing, in the
    // right proportion α/(α + β) = ¼.
    let extreme = BetaBinomial::new(8, 1e-300, 3e-300).unwrap();
    let mut rng = StdRng::seed_from_u64(77);
    let draws: Vec<u64> = (0..4000).map(|_| extreme.sample(&mut rng)).collect();
    assert!(draws.iter().all(|&k| k == 0 || k == 8));
    let all = draws.iter().filter(|&&k| k == 8).count() as f64 / 4000.0;
    assert!(
        (all - 0.25).abs() < 5.0 * (0.25 * 0.75 / 4000.0f64).sqrt(),
        "share at n: {all}"
    );
}

// --- HalfNormal ------------------------------------------------------------------

#[test]
fn half_normal_density_is_twice_the_normal_on_the_half_line() {
    for sigma in [1e-6, 0.3, 1.0, 40.0, 1e8] {
        let d = HalfNormal::new(sigma).unwrap();
        let normal = Normal::new(0.0, sigma).unwrap();
        for z in [0.0, 1e-9, 0.5, 1.0, 3.0, 12.0, 38.0] {
            let x = sigma * z;
            let want = normal.log_prob(&x) + std::f64::consts::LN_2;
            assert!(
                (d.log_prob(&x) - want).abs() <= 1e-14 * want.abs().max(1.0),
                "σ = {sigma}, z = {z}"
            );
        }
        assert_eq!(d.log_prob(&(-sigma)), f64::NEG_INFINITY);
        assert_eq!(d.log_prob(&-1e-300), f64::NEG_INFINITY);
        assert_eq!(d.log_prob(&f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(d.log_prob(&f64::NAN), f64::NEG_INFINITY);
        // The mode is at zero, with density √(2/π)/σ.
        let at_zero = (2.0 / std::f64::consts::PI).sqrt() / sigma;
        assert!(rel(d.log_prob(&0.0).exp(), at_zero) < 1e-14);
        assert_eq!(d.sigma(), sigma);
    }
}

#[test]
fn half_normal_integrates_to_one_with_the_right_moments() {
    for sigma in [0.2, 1.0, 7.5] {
        let d = HalfNormal::new(sigma).unwrap();
        // Composite Simpson on [0, 12σ]; the tail beyond is below 1e-32.
        let steps = 12_000;
        let h = 12.0 * sigma / steps as f64;
        let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
        for i in 0..=steps {
            let x = i as f64 * h;
            let weight = if i == 0 || i == steps {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let density = d.log_prob(&x).exp() * weight * h / 3.0;
            mass += density;
            first += x * density;
            second += x * x * density;
        }
        let mean = sigma * (2.0 / std::f64::consts::PI).sqrt();
        let variance = sigma * sigma * (1.0 - 2.0 / std::f64::consts::PI);
        assert!((mass - 1.0).abs() < 1e-11, "σ = {sigma}: mass {mass}");
        assert!(rel(first, mean) < 1e-11, "σ = {sigma}: mean {first}");
        assert!(
            rel(second - first * first, variance) < 1e-10,
            "σ = {sigma}: variance"
        );
    }
}

#[test]
fn half_normal_sampler_and_support() {
    let n = 80_000usize;
    for (seed, sigma) in [(1u64, 0.05), (2, 1.0), (3, 300.0)] {
        let d = HalfNormal::new(sigma).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let draws: Vec<f64> = (0..n).map(|_| d.sample(&mut rng)).collect();
        assert!(draws.iter().all(|&x| x >= 0.0 && x.is_finite()));
        let mean = sigma * (2.0 / std::f64::consts::PI).sqrt();
        let variance = sigma * sigma * (1.0 - 2.0 / std::f64::consts::PI);
        let (got_mean, got_variance) = sample_moments(&draws);
        assert!(
            (got_mean - mean).abs() < 5.0 * (variance / n as f64).sqrt(),
            "σ = {sigma}: mean {got_mean}"
        );
        assert!(
            rel(got_variance, variance) < 0.05,
            "σ = {sigma}: variance {got_variance}"
        );
        // The median is σ·Φ⁻¹(¾) = 0.6744897501960817·σ.
        let below = draws
            .iter()
            .filter(|&&x| x <= 0.674_489_750_196_081_7 * sigma)
            .count() as f64
            / n as f64;
        assert!(
            (below - 0.5).abs() < 5.0 * (0.25 / n as f64).sqrt(),
            "σ = {sigma}: median share {below}"
        );
    }
    assert!(matches!(
        HalfNormal::new(2.0).unwrap().support(),
        Support::Positive
    ));
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            HalfNormal::new(sigma).unwrap_err().code(),
            ErrorCode::InvalidVariance
        );
    }
}

// --- as distributions in the library ------------------------------------------------

#[test]
fn validate_agrees_with_the_constructors() {
    assert!(NegativeBinomial::new(2.0, 0.3).unwrap().validate().is_ok());
    assert!(NegativeBinomial::from_mean(5.0, 0.4)
        .unwrap()
        .validate()
        .is_ok());
    assert!(NegativeBinomial::new(2.0, 1.0).unwrap().validate().is_ok());
    assert!(BetaBinomial::new(9, 0.5, 4.0).unwrap().validate().is_ok());
    assert!(HalfNormal::new(0.1).unwrap().validate().is_ok());
}

#[test]
fn recognisable_and_clonable_behind_the_trait_object() {
    let nb: Box<dyn Distribution<u64>> = Box::new(NegativeBinomial::new(2.0, 0.3).unwrap());
    let found = nb.downcast_ref::<NegativeBinomial>().expect("as_any");
    assert_eq!((found.r(), found.p()), (2.0, 0.3));
    assert!(nb.downcast_ref::<BetaBinomial>().is_none());
    assert_eq!(nb.clone_box().log_prob(&4), nb.log_prob(&4));

    let bb: Box<dyn Distribution<u64>> = Box::new(BetaBinomial::new(9, 0.5, 4.0).unwrap());
    assert_eq!(bb.downcast_ref::<BetaBinomial>().expect("as_any").n(), 9);
    assert_eq!(bb.clone_box().log_prob(&4), bb.log_prob(&4));

    let hn: Box<dyn Distribution<f64>> = Box::new(HalfNormal::new(0.1).unwrap());
    assert_eq!(
        hn.downcast_ref::<HalfNormal>().expect("as_any").sigma(),
        0.1
    );
    assert_eq!(hn.clone_box().log_prob(&0.2), hn.log_prob(&0.2));

    // WithMeta wraps them like any other distribution.
    let tagged = WithMeta::new(NegativeBinomial::new(2.0, 0.3).unwrap(), "visits");
    assert_eq!(tagged.log_prob(&4), nb.log_prob(&4));
}

#[test]
fn usable_as_sample_and_observe_sites() {
    // A scale prior, an overdispersed count likelihood and a beta-binomial
    // likelihood in one model: the trace scores each with the distribution's
    // own log-probability.
    let model = || {
        sample(addr!("scale"), HalfNormal::new(2.0).unwrap()).bind(|scale| {
            sample(
                addr!("visits"),
                NegativeBinomial::from_mean(3.0, 1.5).unwrap(),
            )
            .bind(move |visits| {
                observe(
                    addr!("y"),
                    NegativeBinomial::from_mean(scale + 1.0, 4.0).unwrap(),
                    6u64,
                )
                .bind(move |_| {
                    observe(
                        addr!("wins"),
                        BetaBinomial::new(10, 2.0, 2.0).unwrap(),
                        4u64,
                    )
                })
                .map(move |_| (scale, visits))
            })
        })
    };
    let mut rng = StdRng::seed_from_u64(42);
    let ((scale, visits), trace) = runtime::handler::run(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        model(),
    );
    assert!(scale >= 0.0);
    let prior = HalfNormal::new(2.0).unwrap().log_prob(&scale)
        + NegativeBinomial::from_mean(3.0, 1.5)
            .unwrap()
            .log_prob(&visits);
    let likelihood = NegativeBinomial::from_mean(scale + 1.0, 4.0)
        .unwrap()
        .log_prob(&6)
        + BetaBinomial::new(10, 2.0, 2.0).unwrap().log_prob(&4);
    assert!((trace.log_prior - prior).abs() < 1e-12);
    assert!((trace.log_likelihood - likelihood).abs() < 1e-12);
}
