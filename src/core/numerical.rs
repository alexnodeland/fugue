//!Numerical utilities for stable probabilistic computation.
//!
//! This module provides numerically stable implementations of common operations in probabilistic programming.
//! Proper numerical stability is crucial for reliable inference, especially when dealing with extreme probabilities.

/// Map a `NaN` log-weight to `-∞`; every other value passes through unchanged.
///
/// A `NaN` log-density is an *invalid* term, and the only interpretation under
/// which every consumer stays well-defined is "probability zero" (FG-N2):
/// added into an accumulator it would otherwise poison the whole trace weight,
/// inside [`log_sum_exp`] it would make a particle population's normalizer
/// `NaN` (so SMC's ESS becomes non-finite and the tempering ladder silently
/// jumps to `β = 1` with uniform weights), and in a Metropolis ratio it makes
/// every comparison false so the chain can never move. The accumulation points
/// (`factor`, the `on_factor`/`on_observe_*` handler methods) and the log-space
/// reductions all route through this.
///
/// ```rust
/// # use fugue::core::numerical::nan_to_neg_inf;
/// assert_eq!(nan_to_neg_inf(f64::NAN), f64::NEG_INFINITY);
/// assert_eq!(nan_to_neg_inf(-2.5), -2.5);
/// assert_eq!(nan_to_neg_inf(f64::INFINITY), f64::INFINITY);
/// ```
#[inline]
pub fn nan_to_neg_inf(logw: f64) -> f64 {
    if logw.is_nan() {
        f64::NEG_INFINITY
    } else {
        logw
    }
}

/// Compute log(sum(exp(x_i))) stably by factoring out the max; returns -∞ if all inputs are -∞.
///
/// `NaN` inputs are treated as `-∞` (a zero-probability term, FG-N2) rather
/// than propagating, so a single invalid log-weight cannot turn the normalizer
/// of a whole population into `NaN`.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::log_sum_exp;
/// let xs = [-1.0, -2.0, -3.0];
/// let y = log_sum_exp(&xs);
/// assert!((y - (-0.5914)).abs() < 1e-2);
/// ```
pub fn log_sum_exp(log_values: &[f64]) -> f64 {
    if log_values.is_empty() {
        return f64::NEG_INFINITY;
    }

    // Find maximum value
    let max_val = log_values
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &x| acc.max(x));

    // Handle case where all values are -∞
    if max_val.is_infinite() && max_val < 0.0 {
        return f64::NEG_INFINITY;
    }

    // Compute sum(exp(x_i - max)) stably. `f64::max` already ignores NaN when
    // picking `max_val`; map NaN terms to −∞ here so they contribute exp(−∞) = 0.
    let sum_exp: f64 = log_values
        .iter()
        .map(|&x| (nan_to_neg_inf(x) - max_val).exp())
        .sum();

    if sum_exp == 0.0 {
        f64::NEG_INFINITY
    } else {
        max_val + sum_exp.ln()
    }
}

/// Compute log(sum(w_i * exp(x_i))) stably for weighted log-sum-exp.
///
/// This generalizes log_sum_exp to handle weighted sums, commonly needed in importance sampling and particle filtering.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::weighted_log_sum_exp;
/// let log_values = vec![-1.0, -2.0, -3.0];
/// let weights = vec![0.5, 0.3, 0.2];
/// let result = weighted_log_sum_exp(&log_values, &weights);
/// ```
pub fn weighted_log_sum_exp(log_values: &[f64], weights: &[f64]) -> f64 {
    assert_eq!(log_values.len(), weights.len());

    if log_values.is_empty() {
        return f64::NEG_INFINITY;
    }

    let max_val = log_values
        .iter()
        .fold(f64::NEG_INFINITY, |acc, &x| acc.max(x));

    if max_val.is_infinite() && max_val < 0.0 {
        return f64::NEG_INFINITY;
    }

    let weighted_sum: f64 = log_values
        .iter()
        .zip(weights.iter())
        .map(|(&x, &w)| w * (nan_to_neg_inf(x) - max_val).exp())
        .sum();

    if weighted_sum == 0.0 {
        f64::NEG_INFINITY
    } else {
        max_val + weighted_sum.ln()
    }
}

/// Normalize log-probabilities to linear probabilities stably.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::normalize_log_probs;
/// let log_probs = vec![-1.0, -2.0, -3.0];
/// let normalized = normalize_log_probs(&log_probs);
/// ```
pub fn normalize_log_probs(log_probs: &[f64]) -> Vec<f64> {
    let log_sum = log_sum_exp(log_probs);
    log_probs.iter().map(|&lp| (lp - log_sum).exp()).collect()
}

/// Compute log(1 + exp(x)) stably to avoid overflow.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::log1p_exp;
/// let x = -100.0;
/// let y = log1p_exp(x);
/// assert!(y.abs() < 1e-40);
/// ```
pub fn log1p_exp(x: f64) -> f64 {
    if x > 33.3 {
        // For large x, 1 + exp(x) ≈ exp(x), so log(1 + exp(x)) ≈ x
        x
    } else if x > -37.0 {
        // Use built-in log1p for stability
        x.exp().ln_1p()
    } else {
        // For very negative x, exp(x) ≈ 0, so log(1 + exp(x)) ≈ log(1) = 0
        x.exp()
    }
}

/// Safe logarithm that handles edge cases gracefully, returns -∞ for non-positive inputs instead of NaN or panicking.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::safe_ln;
/// let x = 1.0;
/// let y = safe_ln(x);
/// assert_eq!(y, 0.0);
/// ```
pub fn safe_ln(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        f64::NEG_INFINITY
    } else {
        x.ln()
    }
}

/// Numerically stable computation of log(Γ(x)) for gamma function.
///
/// Example:
/// ```rust
/// # use fugue::core::numerical::log_gamma;
/// let x = 1.0;
/// let y = log_gamma(x);
/// assert!((y - 0.0).abs() < 1e-10);
/// ```
pub fn log_gamma(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        f64::NAN
    } else {
        libm::lgamma(x)
    }
}

// =============================================================================
// Special functions
//
// The error function, the regularized incomplete gamma and beta functions,
// and their inverses: what the cumulative distribution functions and
// quantiles in `core::distribution` are made of.
//
// Conventions. Every function returns a value in its mathematical range for
// arguments in its domain and `NaN` for arguments outside it (a non-positive
// or non-finite shape, an `x` outside the interval, a `NaN`). The two
// "complement" functions (`erfc`, `regularized_gamma_q`,
// `regularized_beta_complement`) are computed directly, not as `1 − …`, so
// both tails keep their relative accuracy: use them, not a subtraction, for a
// probability near 1.
//
// Accuracy. The bounds quoted on each function are the largest relative
// errors measured against 40-digit reference values (see
// `tests/special_functions.rs` and the generator beside it), over the stated
// parameter ranges. They are measurements over a grid, not proofs.
// =============================================================================

/// The error function, `erf(x) = (2/√π)·∫₀ˣ e^(−t²) dt`.
///
/// This is `libm`'s implementation, accurate to under 1 ulp. For `1 − erf(x)`
/// use [`erfc`], which does not cancel.
///
/// ```rust
/// # use fugue::core::numerical::erf;
/// assert_eq!(erf(0.0), 0.0);
/// assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
/// assert_eq!(erf(-1.0), -erf(1.0));
/// assert_eq!(erf(f64::INFINITY), 1.0);
/// ```
#[inline]
pub fn erf(x: f64) -> f64 {
    libm::erf(x)
}

/// The complementary error function, `erfc(x) = 1 − erf(x)`, accurate in the
/// tail: `erfc(10)` is about `2·10⁻⁴⁵`, where `1 − erf(10)` is `0`.
///
/// This is `libm`'s implementation, accurate to under 1 ulp.
///
/// ```rust
/// # use fugue::core::numerical::erfc;
/// assert_eq!(erfc(0.0), 1.0);
/// assert!((erfc(10.0) / 2.088_487_583_762_544_7e-45 - 1.0).abs() < 1e-14);
/// assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
/// ```
#[inline]
pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}

/// The standard normal cumulative distribution function,
/// `Φ(z) = ½·erfc(−z/√2)`.
///
/// Accurate in both tails (`Φ(−30)` is about `4.9·10⁻¹⁹⁸`, not `0`): the
/// relative error is a few ulps for `|z| ≤ 5` and grows as `z²·10⁻¹⁶` in the
/// far lower tail, because `z/√2` is rounded once before `erfc` sees it
/// (about `2·10⁻¹⁴` at `z = −20`). For the upper tail `1 − Φ(z)` call it at
/// `−z`.
///
/// ```rust
/// # use fugue::core::numerical::standard_normal_cdf;
/// assert_eq!(standard_normal_cdf(0.0), 0.5);
/// assert!((standard_normal_cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-15);
/// assert!(standard_normal_cdf(-30.0) > 0.0);
/// ```
#[inline]
pub fn standard_normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// The standard normal quantile function (the probit), `Φ⁻¹(p)`: the `z` with
/// [`standard_normal_cdf`]`(z) = p`.
///
/// `p = 0` gives `-∞`, `p = 1` gives `+∞`, and a `p` outside `[0, 1]` (or
/// `NaN`) gives `NaN`. A starting value from a rational approximation is
/// polished by Halley steps on `Φ` itself, so the result inherits `erfc`'s
/// accuracy: the error is below `10⁻¹⁵` relative, or `2·10⁻¹⁶` absolute where
/// that is larger (next to `p = ½`, where half an ulp of `p` already moves the
/// answer that far), for `p` from `10⁻³⁰⁰` up to `1 − 10⁻¹⁵`. Past `p = ½` the
/// answer is `−Φ⁻¹(1 − p)`, so a `p` within rounding of 1 has only the digits
/// that `1 − p` has.
///
/// ```rust
/// # use fugue::core::numerical::standard_normal_quantile;
/// assert_eq!(standard_normal_quantile(0.5), 0.0);
/// assert!((standard_normal_quantile(0.975) - 1.959_963_984_540_054).abs() < 1e-14);
/// assert_eq!(standard_normal_quantile(0.0), f64::NEG_INFINITY);
/// assert!(standard_normal_quantile(1.5).is_nan());
/// ```
pub fn standard_normal_quantile(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.5 {
        return -standard_normal_quantile(1.0 - p);
    }
    if p == 0.5 {
        return 0.0;
    }
    // Abramowitz & Stegun 26.2.23: absolute error below 4.5e-4.
    let t = (-2.0 * p.ln()).sqrt();
    let mut z = -(t
        - (2.515_517 + t * (0.802_853 + t * 0.010_328))
            / (1.0 + t * (1.432_788 + t * (0.189_269 + t * 0.001_308))));
    // Halley's method on Φ(z) − p. With e = (Φ(z) − p)/φ(z) the step is
    // e / (1 + z·e/2); it converges cubically, so three steps from an error
    // of 4.5e-4 are more than enough.
    const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
    for _ in 0..4 {
        let density = (-0.5 * z * z - LN_SQRT_2PI).exp();
        if density == 0.0 {
            break;
        }
        let e = (standard_normal_cdf(z) - p) / density;
        let step = e / (1.0 + 0.5 * z * e);
        z -= step;
        if step.abs() <= 1e-16 * z.abs() {
            break;
        }
    }
    z
}

/// `ln(1 + u) − u`, without the cancellation of forming it that way for
/// small `u`. For `|u| ≥ ½` the direct form is fine; below, with
/// `r = u/(2 + u)`, `ln(1 + u) = 2·atanh(r)` gives
/// `ln(1 + u) − u = −u·r + 2·r³·(1/3 + r²/5 + r⁴/7 + …)`.
fn log1pmx(u: f64) -> f64 {
    if u.abs() >= 0.5 {
        return u.ln_1p() - u;
    }
    let r = u / (2.0 + u);
    let r2 = r * r;
    // |r| ≤ 1/3, so r² ≤ 1/9 and 18 terms reach 1e-17.
    let mut series = 0.0;
    for k in (0..18).rev() {
        series = 1.0 / (2 * k + 3) as f64 + r2 * series;
    }
    -u * r + 2.0 * r * r2 * series
}

/// `ln(ratio) − u` where `ratio = 1 + u` and the caller has both: `ratio`
/// formed as a quotient, `u` formed as a difference. Near `ratio = 1` the
/// logarithm must come from `u` ([`log1pmx`]); far from it, from `ratio`,
/// because `1 + u` rounds away a `ratio` that is tiny.
fn ln_ratio_minus_excess(ratio: f64, u: f64) -> f64 {
    if u.abs() < 0.5 {
        log1pmx(u)
    } else {
        ratio.ln() - u
    }
}

/// The Stirling correction `lnΓ(z) − [(z − ½)·ln z − z + ½·ln 2π]` for
/// `z ≥ 10`, where seven terms of the asymptotic series are accurate to
/// better than 1e-16.
fn stirling_correction(z: f64) -> f64 {
    let y = 1.0 / (z * z);
    (1.0 / 12.0
        - y * (1.0 / 360.0
            - y * (1.0 / 1260.0
                - y * (1.0 / 1680.0 - y * (1.0 / 1188.0 - y * (691.0 / 360_360.0 - y / 156.0))))))
        / z
}

/// Shapes at and above this use Stirling forms; below it `lgamma` directly.
const STIRLING_FROM: f64 = 10.0;

/// `lnΓ(1 + a)` for `0 < a < 1`, accurate relative to its own (small) size:
/// `libm::lgamma(1.0 + a)` first rounds `1 + a`, which costs every digit of a
/// tiny `a`. Below `a = 0.1` the Taylor series
/// `−γ·a + Σₖ₌₂ (−1)ᵏ·ζ(k)/k·aᵏ` is used.
fn ln_gamma_1p(a: f64) -> f64 {
    if a >= 0.1 {
        return libm::lgamma(1.0 + a);
    }
    // (−1)ᵏ·ζ(k)/k for k = 1 (read as −γ) ..= 18.
    const C: [f64; 18] = [
        -0.577_215_664_901_532_9,
        0.822_467_033_424_113_2,
        -0.400_685_634_386_531_4,
        0.270_580_808_427_784_55,
        -0.207_385_551_028_673_99,
        0.169_557_176_997_408_2,
        -0.144_049_896_768_846_1,
        0.125_509_669_524_743_04,
        -0.111_334_265_869_564_69,
        0.100_099_457_512_781_8,
        -0.090_954_017_145_829_04,
        0.083_353_840_546_109,
        -0.076_932_516_411_352_2,
        0.071_432_946_295_361_34,
        -0.066_668_705_882_420_47,
        0.062_500_955_141_213_04,
        -0.058_823_978_658_684_58,
        0.055_555_767_627_403_61,
    ];
    let mut sum = 0.0;
    for &c in C.iter().rev() {
        sum = c + a * sum;
    }
    a * sum
}

/// `xᵃ·e⁻ˣ / Γ(a + 1)` for `a > 0`, `x > 0`: the factor in front of both
/// expansions of the incomplete gamma function.
///
/// Formed as `exp(a·ln x − x − lnΓ(a + 1))` it loses digits at large `a`,
/// where the three terms are of order `a·ln a` and nearly cancel. From
/// Stirling's formula it is instead
/// `exp(a·(ln μ − μ + 1) − S(a)) / √(2πa)` with `μ = x/a` and `S` the
/// Stirling correction, and `ln μ − μ + 1` is [`ln_ratio_minus_excess`].
fn gamma_power_term(a: f64, x: f64) -> f64 {
    if a < STIRLING_FROM {
        let ln_gamma_a1 = if a < 1.0 {
            ln_gamma_1p(a)
        } else {
            libm::lgamma(a + 1.0)
        };
        (a * x.ln() - x - ln_gamma_a1).exp()
    } else {
        (a * ln_ratio_minus_excess(x / a, (x - a) / a) - stirling_correction(a)).exp()
            / (2.0 * std::f64::consts::PI * a).sqrt()
    }
}

/// Iterations allowed to an expansion whose terms decay over about `√scale`
/// steps: generous, and still finite for a huge argument.
fn iteration_cap(scale: f64) -> usize {
    (500.0 + 40.0 * scale.max(0.0).sqrt()).min(5e7) as usize
}

/// `(P(a, x), Q(a, x))` for `a > 0` and `0 < x < ∞`, each computed without
/// subtracting the other from 1 whenever it is the smaller one.
fn gamma_p_q(a: f64, x: f64) -> (f64, f64) {
    if x < a + 1.0 {
        // P by its power series,
        // P = xᵃ·e⁻ˣ/Γ(a + 1) · Σₙ xⁿ / ((a + 1)···(a + n)).
        let (mut term, mut sum, mut comp) = (1.0, 1.0, 0.0);
        let mut ap = a;
        for _ in 0..iteration_cap(a) {
            ap += 1.0;
            term *= x / ap;
            // Neumaier summation: near x = a there are about 8·√a terms.
            let t = sum + term;
            comp += if sum >= term {
                (sum - t) + term
            } else {
                (term - t) + sum
            };
            sum = t;
            if term < sum * 1e-17 {
                break;
            }
        }
        let p = (gamma_power_term(a, x) * (sum + comp)).min(1.0);
        if p <= 0.5 || a >= 1.0 {
            // For a ≥ 1 and x < a + 1, Q is above 0.13 and 1 − P is accurate.
            return (p, 1.0 - p);
        }
        // a < 1 with P above ½: Q can be tiny (of order a), and 1 − P would
        // lose its digits. Compute Q directly.
        (p, gamma_q_small_shape(a, x))
    } else {
        let q = gamma_q_continued_fraction(a, x);
        (1.0 - q, q)
    }
}

/// `Q(a, x)` by the Legendre continued fraction
/// `Γ(a, x) = xᵃ·e⁻ˣ · 1/(x + 1 − a − 1·(1 − a)/(x + 3 − a − 2·(2 − a)/(x + 5 − a − …)))`,
/// evaluated by the modified Lentz method.
fn gamma_q_continued_fraction(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / if b.abs() < TINY { TINY } else { b };
    let mut h = d;
    let cap = iteration_cap(a.max(1.0 / x) * 16.0);
    for i in 1..=cap {
        let i = i as f64;
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (gamma_power_term(a, x) * a * h).clamp(0.0, 1.0)
}

/// `Q(a, x)` for `0 < a < 1` and `0 < x < 2`, where `P` is close to 1.
///
/// From `x = 1` the continued fraction converges well and is used. Below it,
/// with `u = a·ln x − lnΓ(a + 1)` and the alternating series
/// `s = Σₙ₌₁ (−x)ⁿ·a / ((a + n)·n!)`, `P = eᵘ·(1 + s)` and so
/// `Q = −expm1(u) − eᵘ·s`: two terms of one sign, each accurate.
fn gamma_q_small_shape(a: f64, x: f64) -> f64 {
    if x >= 1.0 {
        return gamma_q_continued_fraction(a, x);
    }
    let u = a * x.ln() - ln_gamma_1p(a);
    let (mut power, mut s) = (1.0, 0.0);
    for n in 1..60 {
        let n = n as f64;
        power *= -x / n;
        let term = power * a / (a + n);
        s += term;
        if term.abs() < 1e-18 * s.abs() {
            break;
        }
    }
    (-u.exp_m1() - u.exp() * s).clamp(0.0, 1.0)
}

fn gamma_arguments_are_valid(a: f64, x: f64) -> bool {
    a > 0.0 && a.is_finite() && x >= 0.0
}

/// The regularized lower incomplete gamma function,
/// `P(a, x) = γ(a, x)/Γ(a) = (1/Γ(a))·∫₀ˣ t^(a−1)·e^(−t) dt`, for `a > 0` and
/// `x ≥ 0`. It is the CDF at `x` of a Gamma distribution with shape `a` and
/// rate 1.
///
/// `P(a, 0) = 0` and `P(a, +∞) = 1`; other arguments outside the domain give
/// `NaN`. Computed from the power series for `x < a + 1` and from a continued
/// fraction for `Q` otherwise, with the common factor `xᵃ·e⁻ˣ/Γ(a + 1)` taken
/// from Stirling's formula at large `a` so that it does not cancel.
///
/// **Accuracy.** Relative error below `3·10⁻¹³` for `10⁻⁶ ≤ a ≤ 10⁶`
/// wherever `P ≥ 10⁻³⁰⁰`, including the far lower tail (the largest error
/// measured over the reference grid is `1.1·10⁻¹³`; typical errors are near
/// `10⁻¹⁵`). Where `P` is within rounding of 1 the error is absolute, about
/// `10⁻¹⁶`: use [`regularized_gamma_q`] there. Cost grows as `√a` near
/// `x = a`.
///
/// ```rust
/// # use fugue::core::numerical::regularized_gamma_p;
/// // Shape 1 is the exponential distribution: P(1, x) = 1 − e⁻ˣ.
/// assert!((regularized_gamma_p(1.0, 2.0) - (1.0 - (-2.0f64).exp())).abs() < 1e-15);
/// // A far lower tail keeps its relative accuracy: P(3, 1e-10) = x³/6·(1 − …).
/// let tail = regularized_gamma_p(3.0, 1e-10);
/// assert!((tail / (1e-30 / 6.0) - 1.0).abs() < 1e-9);
/// assert_eq!(regularized_gamma_p(2.5, 0.0), 0.0);
/// assert!(regularized_gamma_p(-1.0, 1.0).is_nan());
/// ```
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if !gamma_arguments_are_valid(a, x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    gamma_p_q(a, x).0
}

/// The regularized upper incomplete gamma function,
/// `Q(a, x) = Γ(a, x)/Γ(a) = 1 − P(a, x)`, for `a > 0` and `x ≥ 0`: the
/// survival function of a Gamma distribution with shape `a` and rate 1, and
/// `Q(k + 1, λ)` is the Poisson CDF at `k`.
///
/// It is computed directly, so the upper tail keeps its relative accuracy:
/// `Q(2, 100)` is about `3.8·10⁻⁴²`, where `1 − P(2, 100)` is `0`.
///
/// **Accuracy.** As for [`regularized_gamma_p`], with the roles of the tails
/// exchanged: relative error below `3·10⁻¹³` for `10⁻⁶ ≤ a ≤ 10⁶` wherever
/// `Q ≥ 10⁻³⁰⁰`.
///
/// ```rust
/// # use fugue::core::numerical::regularized_gamma_q;
/// assert!((regularized_gamma_q(1.0, 2.0) - (-2.0f64).exp()).abs() < 1e-16);
/// // Q(2, x) = (1 + x)·e⁻ˣ, far into the tail.
/// let tail = regularized_gamma_q(2.0, 100.0);
/// assert!((tail / (101.0 * (-100.0f64).exp()) - 1.0).abs() < 1e-13);
/// assert_eq!(regularized_gamma_q(2.5, 0.0), 1.0);
/// ```
pub fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if !gamma_arguments_are_valid(a, x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    gamma_p_q(a, x).1
}

/// `lnΓ(big + small) − lnΓ(big)` for `big ≥ STIRLING_FROM` and `small > 0`,
/// from a Stirling-series difference rather than two large `lnΓ` values.
fn ln_gamma_increment(big: f64, small: f64) -> f64 {
    let top = big + small;
    (top - 0.5) * (small / big).ln_1p()
        + small * (big.ln() - 1.0)
        + (stirling_correction(top) - stirling_correction(big))
}

/// `ln B(a, b)` when at least one of `a`, `b` is below [`STIRLING_FROM`].
fn ln_beta_one_small(a: f64, b: f64) -> f64 {
    let (small, big) = if a < b { (a, b) } else { (b, a) };
    if big < STIRLING_FROM {
        libm::lgamma(small) + libm::lgamma(big) - libm::lgamma(small + big)
    } else {
        libm::lgamma(small) - ln_gamma_increment(big, small)
    }
}

/// `xᵃ·yᵇ / B(a, b)` for `a, b > 0` and `x, y > 0` with `x + y = 1`: the
/// factor in front of the incomplete beta continued fraction.
///
/// With both shapes large the plain logarithm is a difference of terms of
/// order `a·ln a`. From Stirling's formula, with `d = x·b − y·a`,
///
/// ```text
/// xᵃ·yᵇ / B(a, b) = √(a·b / (2π·(a + b)))
///                   · exp(a·L(d/a) + b·L(−d/b) + S(a + b) − S(a) − S(b))
/// ```
///
/// where `L(u) = ln(1 + u) − u` ([`ln_ratio_minus_excess`]) and `S` is the
/// Stirling correction: every term is the size of the result.
fn beta_power_term(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a >= STIRLING_FROM && b >= STIRLING_FROM {
        let total = a + b;
        let d = x * b - y * a;
        let exponent = a * ln_ratio_minus_excess(x * total / a, d / a)
            + b * ln_ratio_minus_excess(y * total / b, -d / b)
            + (stirling_correction(total) - stirling_correction(a) - stirling_correction(b));
        (a / total * b / (2.0 * std::f64::consts::PI)).sqrt() * exponent.exp()
    } else {
        // ln x and ln y from whichever of the pair is the small one.
        let ln_x = if y < 0.5 { (-y).ln_1p() } else { x.ln() };
        let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };
        (a * ln_x + b * ln_y - ln_beta_one_small(a, b)).exp()
    }
}

/// The continued fraction of the incomplete beta function in the form of
/// DiDonato and Morris (ACM TOMS 18, 1992, eq. 9; the one Boost.Math and
/// TOMS 708 use):
///
/// ```text
/// I_x(a, b) = xᵃ·yᵇ/B(a, b) · 1/(β₀ + α₁/(β₁ + α₂/(β₂ + …)))
/// αₘ = (a + m − 1)·(a + b + m − 1)·m·(b − m)·x² / (a + 2m − 1)²
/// βₘ = m + m·(b − m)·x/(a + 2m − 1) + (a + m)·(a·y − b·x + 1 + m·(1 + y))/(a + 2m + 1)
/// ```
///
/// Unlike the textbook fraction in `x` alone, it takes `y = 1 − x` as an
/// argument and meets `x` only as a factor, so a caller that knows a small
/// `y` accurately (a Student-t with many degrees of freedom) gets an
/// accurate answer although `x` has rounded to nearly 1.
///
/// Returns the value of the fraction and whether it converged within `cap`
/// terms. It converges quickly for `x ≤ (a + 1)/(a + b + 2)`.
fn beta_continued_fraction(a: f64, b: f64, x: f64, y: f64, cap: usize) -> (f64, bool) {
    const TINY: f64 = 1e-300;
    let lambda_plus_1 = a * y - b * x + 1.0;
    let mut f = a * lambda_plus_1 / (a + 1.0);
    if f.abs() < TINY {
        f = TINY;
    }
    let mut c = f;
    let mut d = 0.0;
    for m in 1..=cap {
        let m = m as f64;
        let odd = a + 2.0 * m - 1.0;
        let alpha = (a + m - 1.0) * (a + b + m - 1.0) * m * (b - m) * x * x / (odd * odd);
        let beta =
            m + m * (b - m) * x / odd + (a + m) * (lambda_plus_1 + m * (1.0 + y)) / (odd + 2.0);
        d = beta + alpha * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = beta + alpha / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 2e-16 {
            return (f, true);
        }
    }
    (f, false)
}

/// `I_x(a, b)` from the continued fraction in `x`, and whether it converged.
fn beta_lower(a: f64, b: f64, x: f64, y: f64, cap: usize) -> (f64, bool) {
    let (fraction, converged) = beta_continued_fraction(a, b, x, y, cap);
    (
        (beta_power_term(a, b, x, y) / fraction).clamp(0.0, 1.0),
        converged,
    )
}

/// `(I_x(a, b), 1 − I_x(a, b))` for `a, b > 0` and `x, y` in `(0, 1)` with
/// `x + y = 1`. Taking both `x` and `y` lets a caller that knows the small
/// one exactly (a tail) pass it without rounding `1 − x`.
///
/// The continued fraction is run on the side where it converges quickly,
/// which gives one of the two values. The other is its complement, unless
/// the computed value is so close to 1 that the subtraction would cost more
/// than two digits: then the other side's fraction is tried too, and used if
/// it converges (where it does not, the complement is the best there is).
pub(crate) fn beta_i_and_complement(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let fast = iteration_cap((a.max(b) + 1e3) * 16.0);
    let slow = iteration_cap(a.max(b) + 1e3);
    let pair = |a: f64, b: f64, x: f64, y: f64| {
        let (direct, _) = beta_lower(a, b, x, y, fast);
        if direct > 0.99 {
            let (other, converged) = beta_lower(b, a, y, x, slow);
            if converged {
                return (direct, other);
            }
        }
        (direct, 1.0 - direct)
    };
    if x <= (a + 1.0) / (a + b + 2.0) {
        pair(a, b, x, y)
    } else {
        let (upper, lower) = pair(b, a, y, x);
        (lower, upper)
    }
}

fn beta_arguments_are_valid(a: f64, b: f64, x: f64) -> bool {
    a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite() && (0.0..=1.0).contains(&x)
}

/// The regularized incomplete beta function,
/// `I_x(a, b) = (1/B(a, b))·∫₀ˣ t^(a−1)·(1 − t)^(b−1) dt`, for `a, b > 0` and
/// `0 ≤ x ≤ 1`. It is the CDF at `x` of a Beta distribution with parameters
/// `(a, b)`, and it gives the binomial and Student-t CDFs.
///
/// Arguments outside the domain give `NaN`. Computed from the continued
/// fraction of DiDonato and Morris on whichever of `I_x(a, b)` and
/// `I_{1−x}(b, a)` converges quickly, with the factor `xᵃ·(1 − x)ᵇ/B(a, b)`
/// taken from Stirling's formula when both shapes are large.
///
/// **Accuracy.** Relative error below `3·10⁻¹³` for shapes in `[0.1, 10⁴]`,
/// below `10⁻¹²` for shapes up to `10⁶`, and below `5·10⁻¹²` for shapes down
/// to `10⁻³`, wherever the value is at least `10⁻³⁰⁰`, including the far
/// lower tail (largest errors measured over the reference grid: `1.1·10⁻¹³`,
/// `3.8·10⁻¹³` and `1.3·10⁻¹²`; typical errors are near `10⁻¹⁵`). Where the
/// value is within rounding of 1 the error is absolute, about `10⁻¹⁶`: use
/// [`regularized_beta_complement`] there.
///
/// ```rust
/// # use fugue::core::numerical::regularized_beta;
/// // I_x(1, 1) = x, and I_x(2, 1) = x².
/// assert!((regularized_beta(1.0, 1.0, 0.3) - 0.3).abs() < 1e-15);
/// assert!((regularized_beta(2.0, 1.0, 0.3) - 0.09).abs() < 1e-15);
/// // Symmetry: I_x(a, b) = 1 − I_{1−x}(b, a).
/// let (a, b, x) = (2.5, 4.0, 0.35);
/// assert!((regularized_beta(a, b, x) + regularized_beta(b, a, 1.0 - x) - 1.0).abs() < 1e-14);
/// assert_eq!(regularized_beta(a, b, 0.0), 0.0);
/// assert_eq!(regularized_beta(a, b, 1.0), 1.0);
/// ```
pub fn regularized_beta(a: f64, b: f64, x: f64) -> f64 {
    if !beta_arguments_are_valid(a, b, x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    beta_i_and_complement(a, b, x, 1.0 - x).0
}

/// The complement of the regularized incomplete beta function,
/// `1 − I_x(a, b) = I_{1−x}(b, a)`, computed directly so that an upper tail
/// keeps its relative accuracy.
///
/// Domain, method and accuracy are those of [`regularized_beta`]. When the
/// tail of interest is at `x` near 1, note that `x` itself then carries few
/// digits of `1 − x`; if you have `1 − x` exactly, call
/// `regularized_beta(b, a, 1.0 - x)` on it instead.
///
/// ```rust
/// # use fugue::core::numerical::regularized_beta_complement;
/// // 1 − I_x(1, b) = (1 − x)ᵇ: tiny, and still accurate.
/// let tail = regularized_beta_complement(1.0, 40.0, 0.999);
/// assert!((tail / 1e-120 - 1.0).abs() < 1e-10);
/// assert_eq!(regularized_beta_complement(2.0, 3.0, 0.0), 1.0);
/// ```
pub fn regularized_beta_complement(a: f64, b: f64, x: f64) -> f64 {
    if !beta_arguments_are_valid(a, b, x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 0.0;
    }
    beta_i_and_complement(a, b, x, 1.0 - x).1
}

/// Find the root of an increasing function by Newton's method, kept inside a
/// bracket by bisection.
///
/// `f(t)` returns `(value, derivative)`; the root is where the value crosses
/// zero. `lo` and `hi` bound it (`value(lo) ≤ 0 ≤ value(hi)` is assumed, not
/// checked) and `start` is the first iterate. A Newton step that leaves the
/// bracket, or is not finite, is replaced by the midpoint. Stops when the
/// step is within a few ulps of the iterate or the bracket has closed.
fn solve_increasing(
    mut f: impl FnMut(f64) -> (f64, f64),
    mut lo: f64,
    mut hi: f64,
    start: f64,
) -> f64 {
    let mut t = if start > lo && start < hi {
        start
    } else {
        0.5 * (lo + hi)
    };
    for _ in 0..200 {
        let (value, slope) = f(t);
        if value == 0.0 {
            return t;
        }
        if value > 0.0 {
            hi = t;
        } else if value < 0.0 {
            lo = t;
        } else {
            // NaN: nothing more can be learned here.
            return t;
        }
        let newton = t - value / slope;
        let next = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        let moved = (next - t).abs();
        t = next;
        if moved <= 4.0 * f64::EPSILON * t.abs().max(f64::MIN_POSITIVE)
            || (hi - lo) <= 2.0 * f64::EPSILON * t.abs().max(f64::MIN_POSITIVE)
        {
            break;
        }
    }
    t
}

/// `ln(f64::MIN_POSITIVE)`: the logarithm of the smallest normal `f64`.
const LN_MIN_POSITIVE: f64 = -708.396_418_532_264_1;

/// The `x` with `P(a, x) = p`, given both `p` and `q = 1 − p` (the caller
/// passes whichever is small exactly). Requires `a > 0` and `0 < p, q < 1`.
///
/// The equation is solved in the tail that `p` is in, on a logarithmic scale
/// so that a far tail is as well conditioned as the middle: for `p ≤ ½`,
/// `ln P(a, eᵘ) = ln p` in `u = ln x` (linear in `u` in the lower tail, where
/// `P ≈ xᵃ/Γ(a + 1)`); for `p > ½`, `ln Q(a, x) = ln q` in `x` (close to
/// linear in the upper tail, where `Q` decays like `e⁻ˣ`). A root below the
/// smallest normal `f64` is returned as `0`.
pub(crate) fn inverse_gamma_p(a: f64, p: f64, q: f64) -> f64 {
    // Wilson–Hilferty: the cube root of a Gamma variate is close to normal.
    let z = if p <= 0.5 {
        standard_normal_quantile(p)
    } else {
        -standard_normal_quantile(q)
    };
    let cube_root = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * a.sqrt());
    let wilson_hilferty = a * cube_root * cube_root * cube_root;
    if p <= 0.5 {
        // Lower tail, in u = ln x.
        let small_x = (p.ln() + libm::lgamma(a + 1.0)) / a; // from P ≈ xᵃ/Γ(a + 1)
        let start = if cube_root > 0.0 && wilson_hilferty > 0.0 && a > 0.5 {
            wilson_hilferty.ln().min(small_x.max(wilson_hilferty.ln()))
        } else {
            small_x
        };
        let target = p.ln();
        // A quantile below the smallest normal f64 is reported as 0.
        if gamma_p_q(a, f64::MIN_POSITIVE).0 >= p {
            return 0.0;
        }
        // ln x is above ln(f64::MIN_POSITIVE) and below ln(a + 40·√a + 40).
        let (lo, hi) = (LN_MIN_POSITIVE, (a + 40.0 * a.sqrt() + 40.0).ln());
        let u = solve_increasing(
            |u| {
                let x = u.exp();
                let (lower, _) = gamma_p_q(a, x);
                if lower == 0.0 {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                }
                // d ln P / du = x·pdf(x)/P, and x·pdf(x) = a·xᵃe⁻ˣ/Γ(a + 1).
                (lower.ln() - target, a * gamma_power_term(a, x) / lower)
            },
            lo,
            hi,
            start.clamp(lo, hi),
        );
        u.exp()
    } else {
        // Upper tail, in x; −ln Q is increasing.
        let target = -q.ln();
        let mut hi = (a + 40.0 * a.sqrt() + 40.0).max(2.0 * target + 2.0 * a);
        while gamma_p_q(a, hi).1 > q {
            hi *= 2.0;
        }
        let start = if cube_root > 0.0 && wilson_hilferty > 0.0 {
            wilson_hilferty
        } else {
            a + 1.0
        };
        solve_increasing(
            |x| {
                let (_, upper) = gamma_p_q(a, x);
                if upper == 0.0 {
                    return (f64::INFINITY, f64::INFINITY);
                }
                // d(−ln Q)/dx = pdf(x)/Q.
                (
                    -upper.ln() - target,
                    a * gamma_power_term(a, x) / (x * upper),
                )
            },
            0.0,
            hi,
            start,
        )
    }
}

/// `(x, 1 − x)` with `I_x(a, b) = p`, given both `p` and `q = 1 − p`.
/// Requires `a, b > 0` and `0 < p, q < 1`.
///
/// Whichever of `x` and `1 − x` is at most ½ is the unknown, so the small
/// one of the pair is found directly and is accurate however close the other
/// is to 1. It is solved for on a logarithmic scale, in the tail that the
/// target probability is in (see [`inverse_gamma_p`]).
pub(crate) fn inverse_beta(a: f64, b: f64, p: f64, q: f64) -> (f64, f64) {
    let (at_half, _) = beta_i_and_complement(a, b, 0.5, 0.5);
    if at_half >= p {
        let x = inverse_beta_lower_half(a, b, p, q);
        (x, 1.0 - x)
    } else {
        let y = inverse_beta_lower_half(b, a, q, p);
        (1.0 - y, y)
    }
}

/// The `x ≤ ½` with `I_x(a, b) = p`, known to exist; `0` if it is below the
/// smallest normal `f64`.
fn inverse_beta_lower_half(a: f64, b: f64, p: f64, q: f64) -> f64 {
    let hi = -std::f64::consts::LN_2;
    let lo = LN_MIN_POSITIVE;
    // A root below the smallest normal f64 is reported as 0.
    if beta_i_and_complement(a, b, f64::MIN_POSITIVE, 1.0).0 >= p {
        return 0.0;
    }
    // From I_x ≈ xᵃ/(a·B(a, b)) at small x, capped at the mean.
    let ln_a_beta = if a >= STIRLING_FROM && b >= STIRLING_FROM {
        libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b) + a.ln()
    } else {
        ln_beta_one_small(a, b) + a.ln()
    };
    let start = ((p.ln() + ln_a_beta) / a).min((a / (a + b)).ln());
    let lower_tail = p <= 0.5;
    let target = if lower_tail { p.ln() } else { -q.ln() };
    let u = solve_increasing(
        |u| {
            let x = u.exp();
            let y = -u.exp_m1();
            let (lower, upper) = beta_i_and_complement(a, b, x, y);
            // x·pdf(x) = xᵃ·yᵇ / (B(a, b)·y).
            let x_density = beta_power_term(a, b, x, y) / y;
            if lower_tail {
                if lower == 0.0 {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                }
                (lower.ln() - target, x_density / lower)
            } else {
                if upper == 0.0 {
                    return (f64::INFINITY, f64::INFINITY);
                }
                (-upper.ln() - target, x_density / upper)
            }
        },
        lo,
        hi,
        start.clamp(lo, hi),
    );
    u.exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_sum_exp_stability() {
        // FG-32: exact value, not just finiteness.
        // 701 + ln(e^-1 + 1 + e^-2) = 701.4076059644444
        assert!((log_sum_exp(&[700.0, 701.0, 699.0]) - 701.4076059644444).abs() < 1e-9);

        // Single-element input returns the element exactly.
        assert_eq!(log_sum_exp(&[5.0]), 5.0);

        // Test with small values
        let small_vals = vec![-700.0, -701.0, -699.0];
        let result = log_sum_exp(&small_vals);
        assert!(result.is_finite());

        // Extreme spread: the small term underflows, ln(1 + e^-1000) == 0.
        assert_eq!(log_sum_exp(&[0.0, -1000.0]), 0.0);

        // Test empty case
        assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);

        // Test all -∞
        assert_eq!(
            log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn test_normalize_log_probs() {
        let log_probs = vec![-1.0, -2.0, -3.0];
        let probs = normalize_log_probs(&log_probs);

        // Should sum to 1.0
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-10);

        // FG-32: exact softmax values and ratios, not merely ordering.
        assert!((probs[0] - 0.6652409557748219).abs() < 1e-9);
        assert!((probs[1] - 0.24472847105479764).abs() < 1e-9);
        assert!((probs[2] - 0.09003057317038043).abs() < 1e-9);
        // Adjacent ratio is exp(-1 - (-2)) = e.
        assert!((probs[0] / probs[1] - std::f64::consts::E).abs() < 1e-9);
    }

    #[test]
    fn test_log1p_exp_stability() {
        // FG-32: exact values at hand-computable points.
        assert!((log1p_exp(0.0) - std::f64::consts::LN_2).abs() < 1e-9); // ln(2)
        assert!((log1p_exp(2.0) - 2.1269280110429727).abs() < 1e-9); // ln(1 + e^2)
        assert!((log1p_exp(50.0) - 50.0).abs() < 1e-10);
        assert!((log1p_exp(-50.0) - 1.9287498479639178e-22).abs() < 1e-31);
        assert_eq!(log1p_exp(-1000.0), 0.0);
    }

    // FG-N2: a NaN term is a zero-probability term, not a poison pill.
    #[test]
    fn test_log_sum_exp_treats_nan_as_neg_inf() {
        assert_eq!(log_sum_exp(&[f64::NAN, 0.0]), 0.0);
        assert_eq!(log_sum_exp(&[0.0, f64::NAN, 0.0]), 2.0_f64.ln());
        assert_eq!(log_sum_exp(&[f64::NAN]), f64::NEG_INFINITY);
        assert_eq!(
            log_sum_exp(&[f64::NAN, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
        assert_eq!(
            weighted_log_sum_exp(&[f64::NAN, 0.0], &[0.5, 0.5]),
            0.5_f64.ln()
        );
        assert_eq!(
            weighted_log_sum_exp(&[f64::NAN, f64::NAN], &[0.5, 0.5]),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn test_weighted_log_sum_exp_more_edges() {
        // Mixed signs and zeros
        let logs = vec![-1000.0, 0.0, -10.0];
        let weights = vec![0.0, 1.0, 0.0];
        let res = weighted_log_sum_exp(&logs, &weights);
        assert!((res - 0.0).abs() < 1e-12);

        let weights2 = vec![0.5, 0.5, 0.0];
        let res2 = weighted_log_sum_exp(&logs, &weights2);
        assert!(res2.is_finite());
    }

    #[test]
    fn test_safe_ln_edges() {
        assert_eq!(safe_ln(-1.0), f64::NEG_INFINITY);
        assert_eq!(safe_ln(f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(safe_ln(1.0), 0.0);
    }

    // --- special-function helpers ---------------------------------------------

    #[test]
    fn log1pmx_is_ln_1p_minus_u_without_the_cancellation() {
        // Leading term −u²/2 + u³/3 for tiny u, where the direct form has no digits.
        for u in [1e-10f64, -1e-10, 3e-6, -3e-6] {
            let want = -u * u / 2.0 + u * u * u / 3.0 - u.powi(4) / 4.0;
            assert!(((log1pmx(u) - want) / want).abs() < 1e-11, "u = {u}");
        }
        // Agrees with the direct form where that is accurate, across the switch.
        for u in [-0.9, -0.5, -0.499, -0.3, 0.2, 0.499, 0.5, 3.0, 1e6] {
            let direct = f64::ln_1p(u) - u;
            assert!(((log1pmx(u) - direct) / direct).abs() < 2e-15, "u = {u}");
        }
        assert_eq!(log1pmx(0.0), 0.0);
        // The ratio form takes over where 1 + u would round a tiny ratio away.
        let ratio = 1e-30;
        assert!((ln_ratio_minus_excess(ratio, ratio - 1.0) - (ratio.ln() + 1.0)).abs() < 1e-13);
    }

    #[test]
    fn stirling_correction_matches_lgamma() {
        for z in [10.0f64, 12.5, 40.0, 1e3, 1e7] {
            let stirling =
                (z - 0.5) * z.ln() - z + 0.918_938_533_204_672_7 + stirling_correction(z);
            let want = libm::lgamma(z);
            assert!(((stirling - want) / want).abs() < 4e-16, "z = {z}");
        }
        // lnΓ(big + small) − lnΓ(big), against the two-lgamma difference.
        for (big, small) in [(10.0, 0.5), (25.0, 3.0), (1e3, 1e-3), (1e5, 0.25)] {
            let want = libm::lgamma(big + small) - libm::lgamma(big);
            assert!(
                (ln_gamma_increment(big, small) - want).abs() < 4e-16 * libm::lgamma(big),
                "({big}, {small})"
            );
        }
    }

    #[test]
    fn ln_gamma_1p_keeps_the_digits_of_a_small_argument() {
        // lnΓ(1 + a) = −γ·a + (π²/12)·a² − … : relative accuracy for tiny a.
        let gamma = 0.577_215_664_901_532_9;
        for a in [1e-300f64, 1e-20, 1e-9] {
            assert!(
                (ln_gamma_1p(a) / (-gamma * a) - 1.0).abs() < 1e-8,
                "a = {a}"
            );
        }
        // Continuous with lgamma(1 + a) across the switch at 0.1.
        for a in [0.01, 0.05, 0.099_999, 0.1, 0.5, 0.99] {
            let want = libm::lgamma(1.0 + a);
            assert!(
                (ln_gamma_1p(a) - want).abs() < 3e-17 + 2e-15 * want.abs(),
                "a = {a}"
            );
        }
    }

    #[test]
    fn inverses_undo_the_incomplete_functions() {
        for a in [0.2, 1.0, 6.5, 300.0] {
            for p in [1e-200, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-9] {
                let x = inverse_gamma_p(a, p, 1.0 - p);
                if x == 0.0 {
                    // Below the smallest normal f64, by design.
                    assert!(gamma_p_q(a, f64::MIN_POSITIVE).0 >= p);
                    continue;
                }
                let (lower, upper) = gamma_p_q(a, x);
                if p <= 0.5 {
                    assert!((lower / p - 1.0).abs() < 1e-11, "P({a}, {x}) for p = {p}");
                } else {
                    assert!(
                        (upper / (1.0 - p) - 1.0).abs() < 1e-11,
                        "Q({a}, {x}) for p = {p}"
                    );
                }
            }
        }
        for (a, b) in [(0.3, 0.3), (1.0, 4.0), (12.0, 2.0), (500.0, 800.0)] {
            for p in [1e-200, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-9] {
                let (x, y) = inverse_beta(a, b, p, 1.0 - p);
                if x == 0.0 {
                    assert!(beta_i_and_complement(a, b, f64::MIN_POSITIVE, 1.0).0 >= p);
                    continue;
                }
                assert!(x > 0.0 && y > 0.0 && (x + y - 1.0).abs() < 1e-15);
                let (lower, upper) = beta_i_and_complement(a, b, x, y);
                if p <= 0.5 {
                    assert!(
                        (lower / p - 1.0).abs() < 1e-10,
                        "I({a}, {b}, {x}) for p = {p}"
                    );
                } else {
                    assert!(
                        (upper / (1.0 - p) - 1.0).abs() < 1e-10,
                        "1 − I({a}, {b}, {x}) for p = {p}"
                    );
                }
            }
        }
    }
}
