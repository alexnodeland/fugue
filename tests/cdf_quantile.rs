//! `Cdf`: cumulative probabilities, survival functions and quantiles of
//! Normal, Gamma, Beta, StudentT, Poisson and Binomial.
//!
//! Reference values come from `tests/gen_special_function_refs.py` (50-digit
//! arithmetic, in this crate's parametrization: Gamma by shape and rate,
//! StudentT by degrees of freedom, location and scale). Beside them: round
//! trips, monotonicity, tails against closed forms, the edges of the
//! support, and agreement with each distribution's own sampler.

#[path = "refs/special_functions.rs"]
mod refs;

use fugue::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn rel(got: f64, want: f64) -> f64 {
    if want == 0.0 {
        got.abs()
    } else {
        ((got - want) / want).abs()
    }
}

/// Assert `cdf` and `survival` against a reference row.
fn check_tails<T: std::fmt::Debug>(
    dist: &impl Cdf<T>,
    x: T,
    want_cdf: f64,
    want_survival: f64,
    bound: f64,
    what: &str,
) {
    let (got_cdf, got_survival) = (dist.cdf(&x), dist.survival(&x));
    assert!(
        rel(got_cdf, want_cdf) < bound,
        "{what} cdf({x:?}) = {got_cdf:e}, want {want_cdf:e}"
    );
    assert!(
        rel(got_survival, want_survival) < bound,
        "{what} survival({x:?}) = {got_survival:e}, want {want_survival:e}"
    );
}

// --- reference values ------------------------------------------------------------

#[test]
fn normal_matches_reference() {
    for &(mu, sigma, x, cdf, survival) in refs::NORMAL_CDF {
        let d = Normal::new(mu, sigma).unwrap();
        // The far tail carries z²·1e-16 from rounding (x − μ)/σ once.
        check_tails(
            &d,
            x,
            cdf,
            survival,
            1e-13,
            &format!("Normal({mu}, {sigma})"),
        );
    }
    for &(mu, sigma, p, want) in refs::NORMAL_QUANTILE {
        let got = Normal::new(mu, sigma).unwrap().quantile(p).unwrap();
        assert!(
            (got - want).abs() <= 1e-14 * want.abs() + 1e-15 * sigma,
            "Normal({mu}, {sigma}).quantile({p:e}) = {got:e}, want {want:e}"
        );
    }
}

#[test]
fn gamma_matches_reference() {
    for &(shape, rate, x, cdf, survival) in refs::GAMMA_CDF {
        let d = Gamma::new(shape, rate).unwrap();
        check_tails(
            &d,
            x,
            cdf,
            survival,
            3e-13,
            &format!("Gamma({shape}, {rate})"),
        );
    }
    for &(shape, rate, p, want) in refs::GAMMA_QUANTILE {
        let got = Gamma::new(shape, rate).unwrap().quantile(p).unwrap();
        assert!(
            rel(got, want) < 1e-12,
            "Gamma({shape}, {rate}).quantile({p:e}) = {got:e}, want {want:e}"
        );
    }
    assert!(refs::GAMMA_QUANTILE.len() > 40);
}

#[test]
fn beta_matches_reference() {
    for &(a, b, x, cdf, survival) in refs::BETA_CDF {
        let d = Beta::new(a, b).unwrap();
        check_tails(&d, x, cdf, survival, 3e-13, &format!("Beta({a}, {b})"));
    }
    for &(a, b, p, want, _) in refs::BETA_QUANTILE {
        let got = Beta::new(a, b).unwrap().quantile(p).unwrap();
        assert!(
            rel(got, want) < 1e-12,
            "Beta({a}, {b}).quantile({p:e}) = {got:e}, want {want:e}"
        );
    }
    assert!(refs::BETA_QUANTILE.len() > 40);
}

#[test]
fn student_t_matches_reference() {
    for &(df, loc, scale, x, cdf, survival) in refs::STUDENT_T_CDF {
        let d = StudentT::new(df, loc, scale).unwrap();
        check_tails(
            &d,
            x,
            cdf,
            survival,
            3e-13,
            &format!("StudentT({df}, {loc}, {scale})"),
        );
    }
    for &(df, loc, scale, p, want) in refs::STUDENT_T_QUANTILE {
        let got = StudentT::new(df, loc, scale).unwrap().quantile(p).unwrap();
        assert!(
            (got - want).abs() <= 1e-12 * want.abs() + 1e-15 * scale,
            "StudentT({df}, {loc}, {scale}).quantile({p:e}) = {got:e}, want {want:e}"
        );
    }
}

#[test]
fn poisson_matches_reference() {
    for &(lambda, k, cdf, survival) in refs::POISSON_CDF {
        let d = Poisson::new(lambda).unwrap();
        check_tails(&d, k, cdf, survival, 3e-13, &format!("Poisson({lambda})"));
    }
    for &(lambda, p, want) in refs::POISSON_QUANTILE {
        let got = Poisson::new(lambda).unwrap().quantile(p).unwrap();
        assert_eq!(got, want, "Poisson({lambda}).quantile({p:e})");
    }
}

#[test]
fn binomial_matches_reference() {
    for &(n, p, k, cdf, survival) in refs::BINOMIAL_CDF {
        let d = Binomial::new(n, p).unwrap();
        check_tails(&d, k, cdf, survival, 3e-13, &format!("Binomial({n}, {p})"));
    }
    for &(n, p, prob, want) in refs::BINOMIAL_QUANTILE {
        let got = Binomial::new(n, p).unwrap().quantile(prob).unwrap();
        assert_eq!(got, want, "Binomial({n}, {p}).quantile({prob:e})");
    }
}

// --- quantile(cdf(x)) = x ---------------------------------------------------------

/// Round trips through whichever tail is the small one: `quantile(cdf(x))`
/// below the median, and the same through `1 − survival(x)` only where that
/// still determines `x`.
fn check_round_trip(dist: &impl Cdf<f64>, x: f64, what: &str) {
    let p = dist.cdf(&x);
    // Above this, p has too few digits of 1 − p left to determine x.
    if p > 0.0 && p < 0.999 {
        let back = dist.quantile(p).unwrap();
        // The conditioning of the round trip is p's rounding over the
        // density; 1e-10 covers p up to 0.999.
        assert!(
            (back - x).abs() <= 1e-10 * x.abs().max(1e-300),
            "{what}: quantile(cdf({x:e})) = {back:e}"
        );
        // And the definition, cdf(quantile(p)) = p, in the bulk: deep in a
        // tail the last bit of the quantile already moves p further.
        if p > 1e-3 {
            assert!(
                rel(dist.cdf(&back), p) < 1e-10,
                "{what}: cdf(quantile({p:e}))"
            );
        }
    }
}

#[test]
fn continuous_quantile_inverts_cdf() {
    for (mu, sigma) in [(0.0, 1.0), (-40.0, 0.01), (3e5, 2e3)] {
        let d = Normal::new(mu, sigma).unwrap();
        let mut z = -36.0;
        while z < 3.0 {
            // Next to the mean the round trip is conditioned on μ, not on z.
            let x = mu + sigma * z;
            let back = d.quantile(d.cdf(&x)).unwrap();
            assert!(
                (back - x).abs() <= 1e-12 * sigma * z.abs().max(1.0),
                "Normal({mu}, {sigma}): quantile(cdf({x})) = {back}"
            );
            z += 0.173;
        }
    }
    for (shape, rate) in [
        (0.05, 1.0),
        (0.5, 4.0),
        (1.0, 0.2),
        (2.5, 1.0),
        (30.0, 7.0),
        (4e4, 100.0),
    ] {
        let d = Gamma::new(shape, rate).unwrap();
        let mean = shape / rate;
        for k in -60..=60 {
            check_round_trip(
                &d,
                mean * (k as f64 / 6.0).exp(),
                &format!("Gamma({shape}, {rate})"),
            );
        }
    }
    for (a, b) in [
        (0.3, 0.3),
        (0.5, 2.0),
        (1.0, 1.0),
        (2.0, 5.0),
        (60.0, 3.0),
        (2e3, 5e3),
    ] {
        let d = Beta::new(a, b).unwrap();
        for i in 1..200 {
            check_round_trip(&d, i as f64 / 200.0, &format!("Beta({a}, {b})"));
        }
        for k in 1..40 {
            check_round_trip(&d, 10f64.powi(-k), &format!("Beta({a}, {b})"));
        }
    }
    for (df, loc, scale) in [
        (0.4, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (3.0, 10.0, 0.5),
        (25.0, -2.0, 4.0),
        (800.0, 0.0, 1.0),
    ] {
        let d = StudentT::new(df, loc, scale).unwrap();
        for k in -30..=30 {
            let z = -(k as f64 / 5.0).exp(); // −e⁻⁶ … −e⁶, the lower tail
            let x = loc + scale * z;
            let p = d.cdf(&x);
            if p < f64::MIN_POSITIVE {
                continue; // the tail has underflowed: nothing to invert
            }
            let back = d.quantile(p).unwrap();
            assert!(
                (back - x).abs() <= 1e-10 * scale * z.abs() + 1e-13 * loc.abs(),
                "StudentT({df}, {loc}, {scale}): quantile(cdf({x})) = {back}"
            );
        }
    }
}

#[test]
fn discrete_quantile_inverts_cdf() {
    // quantile(cdf(k)) = k wherever the mass at k is large enough to move
    // the cumulative sum by more than its rounding error.
    for lambda in [0.02, 0.7, 4.5, 33.0, 900.0, 2e5] {
        let d = Poisson::new(lambda).unwrap();
        let sd = f64::sqrt(lambda);
        let (low, high) = (
            (lambda - 6.0 * sd).max(0.0) as u64,
            (lambda + 6.0 * sd) as u64 + 2,
        );
        let step = ((high - low) / 400).max(1);
        let mut k = low;
        while k <= high {
            if d.log_prob(&k) > -23.0 && d.cdf(&k) < 1.0 - 1e-9 {
                assert_eq!(
                    d.quantile(d.cdf(&k)).unwrap(),
                    k,
                    "Poisson({lambda}) at {k}"
                );
            }
            k += step;
        }
    }
    for (n, p) in [
        (1u64, 0.4),
        (12, 0.5),
        (60, 0.03),
        (60, 0.97),
        (5000, 0.21),
        (3_000_000, 0.5),
    ] {
        let d = Binomial::new(n, p).unwrap();
        let (mean, sd) = (n as f64 * p, f64::sqrt(n as f64 * p * (1.0 - p)));
        let (low, high) = (
            (mean - 6.0 * sd).max(0.0) as u64,
            ((mean + 6.0 * sd) as u64 + 1).min(n),
        );
        let step = ((high - low) / 400).max(1);
        let mut k = low;
        while k <= high {
            if d.log_prob(&k) > -23.0 && d.cdf(&k) < 1.0 - 1e-9 {
                assert_eq!(
                    d.quantile(d.cdf(&k)).unwrap(),
                    k,
                    "Binomial({n}, {p}) at {k}"
                );
            }
            k += step;
        }
    }
}

#[test]
fn discrete_quantile_is_the_smallest_count_reaching_p() {
    let probabilities = [
        1e-12,
        1e-4,
        0.03,
        0.25,
        0.5,
        0.6180339887,
        0.9,
        0.999,
        1.0 - 1e-11,
    ];
    for lambda in [0.02, 1.0, 12.5, 4000.0] {
        let d = Poisson::new(lambda).unwrap();
        for p in probabilities {
            let k = d.quantile(p).unwrap();
            assert!(d.cdf(&k) >= p, "Poisson({lambda}): cdf({k}) < {p}");
            assert!(
                k == 0 || d.cdf(&(k - 1)) < p,
                "Poisson({lambda}): {k} is not the smallest for {p}"
            );
        }
    }
    for (n, q) in [(1u64, 0.5), (9, 0.1), (200, 0.5), (100_000, 0.999)] {
        let d = Binomial::new(n, q).unwrap();
        for p in probabilities {
            let k = d.quantile(p).unwrap();
            assert!(k <= n);
            assert!(d.cdf(&k) >= p, "Binomial({n}, {q}): cdf({k}) < {p}");
            assert!(
                k == 0 || d.cdf(&(k - 1)) < p,
                "Binomial({n}, {q}): {k} is not the smallest for {p}"
            );
        }
    }
}

// --- monotonicity -----------------------------------------------------------------

/// `cdf` non-decreasing and `survival` non-increasing along `xs`, to within
/// the stated accuracy, with `cdf + survival = 1`.
fn check_monotone<T: Copy + std::fmt::Debug>(
    dist: &impl Cdf<T>,
    xs: impl Iterator<Item = T>,
    what: &str,
) {
    let (mut last_cdf, mut last_survival) = (0.0f64, 1.0f64);
    for x in xs {
        let (cdf, survival) = (dist.cdf(&x), dist.survival(&x));
        assert!(
            (0.0..=1.0).contains(&cdf) && (0.0..=1.0).contains(&survival),
            "{what} at {x:?}"
        );
        assert!(
            (cdf + survival - 1.0).abs() < 4e-15,
            "{what}: cdf + survival at {x:?}"
        );
        assert!(cdf >= last_cdf * (1.0 - 1e-12), "{what}: cdf fell at {x:?}");
        assert!(
            survival <= last_survival * (1.0 + 1e-12),
            "{what}: survival rose at {x:?}"
        );
        (last_cdf, last_survival) = (cdf, survival);
    }
}

#[test]
fn cdf_is_monotone_and_complements_survival() {
    let grid =
        |low: f64, high: f64| (0..=2000).map(move |i| low + (high - low) * i as f64 / 2000.0);
    check_monotone(&Normal::new(1.0, 2.0).unwrap(), grid(-90.0, 90.0), "Normal");
    for (shape, rate) in [(0.2, 1.0), (1.0, 3.0), (7.5, 0.5), (900.0, 2.0)] {
        let d = Gamma::new(shape, rate).unwrap();
        check_monotone(&d, grid(-1.0, 6.0 * (shape + 3.0) / rate), "Gamma");
    }
    for (a, b) in [(0.3, 0.6), (1.0, 1.0), (4.0, 2.0), (350.0, 120.0)] {
        check_monotone(&Beta::new(a, b).unwrap(), grid(-0.2, 1.2), "Beta");
    }
    for df in [0.3, 1.0, 2.0, 9.0, 1e3, 1e6] {
        check_monotone(
            &StudentT::new(df, 0.5, 1.5).unwrap(),
            grid(-300.0, 300.0),
            "StudentT",
        );
    }
    for lambda in [0.1, 3.0, 250.0] {
        check_monotone(&Poisson::new(lambda).unwrap(), 0..1200u64, "Poisson");
    }
    for (n, p) in [(1u64, 0.3), (40, 0.5), (1000, 0.02), (1000, 0.98)] {
        check_monotone(&Binomial::new(n, p).unwrap(), 0..=n + 3, "Binomial");
    }
}

#[test]
fn quantile_is_monotone_in_p() {
    let ps = || (0..=1000).map(|i| i as f64 / 1000.0);
    fn increasing<T: PartialOrd + Copy + std::fmt::Debug>(
        dist: &impl Cdf<T>,
        ps: impl Iterator<Item = f64>,
    ) {
        let mut last: Option<T> = None;
        for p in ps {
            let q = dist.quantile(p).unwrap();
            if let Some(previous) = last {
                assert!(q >= previous, "quantile({p}) = {q:?} is below {previous:?}");
            }
            last = Some(q);
        }
    }
    increasing(&Normal::new(-1.0, 3.0).unwrap(), ps());
    increasing(&Gamma::new(0.4, 2.0).unwrap(), ps());
    increasing(&Gamma::new(55.0, 0.1).unwrap(), ps());
    increasing(&Beta::new(0.5, 0.5).unwrap(), ps());
    increasing(&Beta::new(8.0, 3.0).unwrap(), ps());
    increasing(&StudentT::new(2.5, 1.0, 2.0).unwrap(), ps());
    increasing(&Poisson::new(6.5).unwrap(), ps());
    increasing(&Binomial::new(30, 0.35).unwrap(), ps());
}

// --- tails against closed forms -------------------------------------------------------

#[test]
fn tails_keep_their_relative_accuracy() {
    // Normal: Mills-ratio asymptote, 1 − Φ(z) ≈ φ(z)/z·(1 − 1/z² + 3/z⁴ − 15/z⁶).
    let n = Normal::standard();
    for z in [12.0f64, 20.0, 30.0, 37.0] {
        let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let z2 = z * z;
        let asymptote = density / z * (1.0 - 1.0 / z2 + 3.0 / (z2 * z2) - 15.0 / (z2 * z2 * z2));
        assert!(
            rel(n.survival(&z), asymptote) < 2e-5,
            "Normal survival({z})"
        );
        assert_eq!(n.survival(&z), n.cdf(&-z));
        assert_eq!(
            1.0 - n.cdf(&z),
            0.0,
            "the subtraction has nothing left at {z}"
        );
    }

    // Gamma(1, r) is Exponential(r): survival e^(−r·x), cdf −expm1(−r·x).
    let g = Gamma::new(1.0, 2.5).unwrap();
    for x in [1e-200f64, 1e-12, 0.3, 40.0, 270.0] {
        assert!(
            rel(g.survival(&x), (-2.5 * x).exp()) < 1e-13,
            "Gamma survival({x})"
        );
        assert!(
            rel(g.cdf(&x), -(-2.5 * x).exp_m1()) < 1e-13,
            "Gamma cdf({x})"
        );
    }
    assert!(g.survival(&270.0) < 1e-290 && g.survival(&270.0) > 0.0);

    // Beta(a, 1): cdf xᵃ. Beta(1, b): survival (1 − x)ᵇ.
    let b = Beta::new(6.0, 1.0).unwrap();
    assert!(rel(b.cdf(&1e-40), 1e-240) < 1e-12);
    let b = Beta::new(1.0, 30.0).unwrap();
    assert!(
        rel(
            b.survival(&0.999_999),
            (1e-6f64 * (1.0 + 2.87e-11)).powi(30)
        ) < 1e-8
    );
    assert!(rel(b.survival(&0.5), 0.5f64.powi(30)) < 1e-13);

    // StudentT(1) is Cauchy: P(T > t) = atan(1/t)/π. StudentT(2):
    // P(T > t) = ½ − t/(2·√(2 + t²)), which is ½/(t²·(1 + …)) far out.
    let cauchy = StudentT::new(1.0, 0.0, 1.0).unwrap();
    for t in [0.1f64, 1.0, 50.0, 1e8, 1e150, 1e300] {
        let want = (1.0 / t).atan() / std::f64::consts::PI;
        assert!(
            rel(cauchy.survival(&t), want) < 1e-13,
            "Cauchy survival({t:e})"
        );
        assert!(rel(cauchy.cdf(&-t), want) < 1e-13, "Cauchy cdf(−{t:e})");
    }
    let t2 = StudentT::new(2.0, 0.0, 1.0).unwrap();
    for t in [1e3f64, 1e9, 1e100] {
        let want = 0.5 / (t * t) * (1.0 - 1.5 / (t * t));
        assert!(rel(t2.survival(&t), want) < 1e-11, "t₂ survival({t:e})");
    }
    assert!(rel(t2.cdf(&1.0), 0.5 + 1.0 / (2.0 * 3f64.sqrt())) < 1e-14);
    // Many degrees of freedom: the normal tail, to O(1/ν).
    let wide = StudentT::new(1e9, 0.0, 1.0).unwrap();
    assert!(rel(wide.cdf(&-3.0), n.cdf(&-3.0)) < 1e-7);

    // Poisson: P(X > k) far out is dominated by the next mass term.
    let p = Poisson::new(2.0).unwrap();
    let mut tail = 0.0;
    for k in (81..=140u64).rev() {
        tail += p.log_prob(&k).exp();
    }
    assert!(rel(p.survival(&80), tail) < 1e-12);
    assert!(p.survival(&80) < 1e-90);
    assert!(rel(p.cdf(&0), (-2.0f64).exp()) < 1e-15);

    // Binomial: both ends in closed form.
    let d = Binomial::new(400, 0.1).unwrap();
    assert!(rel(d.cdf(&0), 0.9f64.powi(400)) < 1e-13);
    // 0.1⁴⁰⁰ is below the smallest f64.
    assert_eq!(d.survival(&399), 0.0);
    let d = Binomial::new(120, 0.1).unwrap();
    assert!(rel(d.survival(&119), 1e-120) < 1e-12);
    assert!(rel(d.survival(&118), 1e-120 + 120.0 * 0.9 * 1e-119) < 1e-12);
}

// --- the edges of the support, and bad probabilities -------------------------------------

#[test]
fn outside_the_support_cdf_is_zero_or_one() {
    let g = Gamma::new(2.0, 1.0).unwrap();
    assert_eq!((g.cdf(&-1.0), g.survival(&-1.0)), (0.0, 1.0));
    assert_eq!((g.cdf(&0.0), g.survival(&0.0)), (0.0, 1.0));
    assert_eq!(
        (g.cdf(&f64::INFINITY), g.survival(&f64::INFINITY)),
        (1.0, 0.0)
    );
    let b = Beta::new(2.0, 3.0).unwrap();
    assert_eq!((b.cdf(&-0.5), b.survival(&-0.5)), (0.0, 1.0));
    assert_eq!((b.cdf(&0.0), b.cdf(&1.0)), (0.0, 1.0));
    assert_eq!((b.cdf(&7.0), b.survival(&7.0)), (1.0, 0.0));
    let n = Normal::new(0.0, 1.0).unwrap();
    assert_eq!(
        (n.cdf(&f64::NEG_INFINITY), n.cdf(&f64::INFINITY)),
        (0.0, 1.0)
    );
    let t = StudentT::new(3.0, 0.0, 1.0).unwrap();
    assert_eq!(
        (t.cdf(&f64::NEG_INFINITY), t.cdf(&f64::INFINITY)),
        (0.0, 1.0)
    );
    assert_eq!((t.cdf(&0.0), t.survival(&0.0)), (0.5, 0.5));
    let bin = Binomial::new(10, 0.3).unwrap();
    assert_eq!((bin.cdf(&10), bin.survival(&10)), (1.0, 0.0));
    assert_eq!((bin.cdf(&u64::MAX), bin.survival(&u64::MAX)), (1.0, 0.0));
    let p = Poisson::new(3.0).unwrap();
    assert_eq!((p.cdf(&u64::MAX), p.survival(&u64::MAX)), (1.0, 0.0));

    // NaN in, NaN out.
    assert!(n.cdf(&f64::NAN).is_nan() && n.survival(&f64::NAN).is_nan());
    assert!(g.cdf(&f64::NAN).is_nan() && g.survival(&f64::NAN).is_nan());
    assert!(b.cdf(&f64::NAN).is_nan() && b.survival(&f64::NAN).is_nan());
    assert!(t.cdf(&f64::NAN).is_nan() && t.survival(&f64::NAN).is_nan());
}

#[test]
fn quantile_at_zero_and_one_is_the_end_of_the_support() {
    let n = Normal::new(2.0, 3.0).unwrap();
    assert_eq!(n.quantile(0.0).unwrap(), f64::NEG_INFINITY);
    assert_eq!(n.quantile(1.0).unwrap(), f64::INFINITY);
    assert_eq!(n.quantile(0.5).unwrap(), 2.0);
    let g = Gamma::new(2.0, 3.0).unwrap();
    assert_eq!(g.quantile(0.0).unwrap(), 0.0);
    assert_eq!(g.quantile(1.0).unwrap(), f64::INFINITY);
    let b = Beta::new(2.0, 3.0).unwrap();
    assert_eq!(
        (b.quantile(0.0).unwrap(), b.quantile(1.0).unwrap()),
        (0.0, 1.0)
    );
    let t = StudentT::new(4.0, -1.0, 2.0).unwrap();
    assert_eq!(t.quantile(0.0).unwrap(), f64::NEG_INFINITY);
    assert_eq!(t.quantile(1.0).unwrap(), f64::INFINITY);
    assert_eq!(t.quantile(0.5).unwrap(), -1.0);
    let p = Poisson::new(3.0).unwrap();
    assert_eq!(
        (p.quantile(0.0).unwrap(), p.quantile(1.0).unwrap()),
        (0, u64::MAX)
    );
    let bin = Binomial::new(10, 0.3).unwrap();
    assert_eq!(
        (bin.quantile(0.0).unwrap(), bin.quantile(1.0).unwrap()),
        (0, 10)
    );
    // A Binomial with p of 0 or 1 is a point mass.
    for prob in [0.0, 0.3, 1.0] {
        assert_eq!(Binomial::new(10, 0.0).unwrap().quantile(prob).unwrap(), 0);
        assert_eq!(Binomial::new(10, 1.0).unwrap().quantile(prob).unwrap(), 10);
    }
    assert_eq!(Binomial::new(10, 1.0).unwrap().cdf(&9), 0.0);
    assert_eq!(Binomial::new(10, 0.0).unwrap().cdf(&0), 1.0);
    // A quantile too small for an f64 comes back as 0, not as garbage.
    assert_eq!(Gamma::new(0.01, 1.0).unwrap().quantile(1e-10).unwrap(), 0.0);
    assert_eq!(Beta::new(0.01, 1.0).unwrap().quantile(1e-10).unwrap(), 0.0);
}

#[test]
fn quantile_rejects_a_probability_outside_the_unit_interval() {
    fn rejects<T: std::fmt::Debug>(dist: &impl Cdf<T>) {
        for bad in [
            -1e-9,
            1.000_000_001,
            -1.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            match dist.quantile(bad) {
                Err(e) => assert_eq!(e.code(), ErrorCode::InvalidProbability, "quantile({bad})"),
                Ok(q) => panic!("quantile({bad}) returned {q:?}"),
            }
        }
    }
    rejects(&Normal::standard());
    rejects(&Gamma::new(2.0, 1.0).unwrap());
    rejects(&Beta::new(2.0, 1.0).unwrap());
    rejects(&StudentT::new(2.0, 0.0, 1.0).unwrap());
    rejects(&Poisson::new(2.0).unwrap());
    rejects(&Binomial::new(5, 0.5).unwrap());
}

// --- the trait itself --------------------------------------------------------------------

#[test]
fn with_meta_delegates() {
    let bare = Gamma::new(3.0, 2.0).unwrap();
    let tagged = WithMeta::new(bare, "rate");
    assert_eq!(tagged.cdf(&1.2), bare.cdf(&1.2));
    assert_eq!(tagged.survival(&1.2), bare.survival(&1.2));
    assert_eq!(tagged.quantile(0.3).unwrap(), bare.quantile(0.3).unwrap());
    assert!(tagged.quantile(3.0).is_err());
    let counts = WithMeta::new(Poisson::new(4.0).unwrap(), 7u8);
    assert_eq!(counts.quantile(0.5).unwrap(), 4);
}

#[test]
fn usable_through_a_generic_bound() {
    fn central_interval<D: Cdf<f64>>(dist: &D, mass: f64) -> (f64, f64) {
        let tail = 0.5 * (1.0 - mass);
        (
            dist.quantile(tail).unwrap(),
            dist.quantile(1.0 - tail).unwrap(),
        )
    }
    let (lo, hi) = central_interval(&Normal::new(10.0, 2.0).unwrap(), 0.95);
    assert!((lo - (10.0 - 2.0 * 1.959_963_984_540_054)).abs() < 1e-12);
    assert!((hi - (10.0 + 2.0 * 1.959_963_984_540_054)).abs() < 1e-12);
    let (lo, hi) = central_interval(&Beta::new(3.0, 9.0).unwrap(), 0.9);
    assert!(lo < 0.25 && 0.25 < hi);
}

// --- agreement with the samplers -------------------------------------------------------

/// The CDF of a draw is uniform on (0, 1): its mean is ½ and its mean
/// square ⅓. A CDF in the wrong parametrization (rate for scale, say) fails
/// this by hundreds of standard errors.
#[test]
fn cdf_of_a_sample_is_uniform() {
    fn check(dist: &impl Cdf<f64>, seed: u64, what: &str) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = 40_000;
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for _ in 0..n {
            let u = dist.cdf(&dist.sample(&mut rng));
            sum += u;
            sum_sq += u * u;
        }
        let (mean, mean_sq) = (sum / n as f64, sum_sq / n as f64);
        // Standard errors: √(1/12n) for the mean, √(4/45n) for the mean square.
        let n = n as f64;
        assert!(
            (mean - 0.5).abs() < 5.0 * (1.0 / (12.0 * n)).sqrt(),
            "{what}: mean {mean}"
        );
        assert!(
            (mean_sq - 1.0 / 3.0).abs() < 5.0 * (4.0 / (45.0 * n)).sqrt(),
            "{what}: mean square {mean_sq}"
        );
    }
    check(&Normal::new(-3.0, 0.2).unwrap(), 1, "Normal");
    check(&Gamma::new(2.5, 40.0).unwrap(), 2, "Gamma");
    check(&Gamma::new(0.3, 0.01).unwrap(), 3, "Gamma, small shape");
    check(&Beta::new(0.6, 4.0).unwrap(), 4, "Beta");
    check(&StudentT::new(3.5, 12.0, 0.3).unwrap(), 5, "StudentT");
}

/// For a count, the empirical frequency of `X ≤ k` matches `cdf(k)`.
#[test]
fn discrete_cdf_matches_sample_frequencies() {
    fn check(dist: &impl Cdf<u64>, ks: &[u64], seed: u64, what: &str) {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = 40_000;
        let draws: Vec<u64> = (0..n).map(|_| dist.sample(&mut rng)).collect();
        for &k in ks {
            let frequency = draws.iter().filter(|&&x| x <= k).count() as f64 / n as f64;
            let p = dist.cdf(&k);
            let se = (p * (1.0 - p) / n as f64).sqrt();
            assert!(
                (frequency - p).abs() < 5.0 * se + 1e-9,
                "{what}: P(X ≤ {k}) = {p}, frequency {frequency}"
            );
        }
    }
    check(&Poisson::new(4.5).unwrap(), &[0, 2, 4, 6, 9], 11, "Poisson");
    check(
        &Binomial::new(30, 0.4).unwrap(),
        &[6, 10, 12, 15, 18],
        12,
        "Binomial",
    );
}
