#!/usr/bin/env python3
"""Reference values for tests/special_functions.rs and tests/cdf_quantile.rs.

Writes tests/refs/special_functions.rs: tables of 40-digit values, rounded
to 17 significant digits, of the regularized incomplete gamma and beta
functions, the standard normal quantile, and the CDF, survival function and
quantiles of the Normal, Gamma, Beta, Student-t, Poisson and Binomial
distributions in this crate's parametrization.

Nothing here runs the code under test, and nothing is computed in double
precision. The incomplete gamma and beta functions are summed from their
series and continued fractions in 50-digit arithmetic, where neither the
prefactor nor a long sum loses anything, and those sums are checked here,
before anything is written, against two independent sources: mpmath's own
`gammainc` and `betainc` wherever they converge, and the exact finite sums
`Q(n, x) = sum_{k<n} e^-x x^k / k!` and
`I_x(a, b) = sum_{j>=a} C(a+b-1, j) x^j (1-x)^(a+b-1-j)` for integer shapes
up to 10^5. The normal quantile is a root search on mpmath's `erfc`; the
Student-t tail is the incomplete beta sum, checked against quadrature of its
density; the Poisson and Binomial probabilities are sums of exact mass
terms; quantiles are bisection on those.

Needs mpmath. Run it in a throwaway environment, from the repository root:

    uv run --with mpmath python tests/gen_special_function_refs.py
    cargo fmt --all

The second command lays the tables out the way the committed file has them;
after it, an unchanged generator leaves `git status` clean.
"""
import math
import os

import mpmath as mp

mp.mp.dps = 50
TOL = mp.mpf(10) ** -45
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs", "special_functions.rs")


def lit(v):
    """A Rust f64 literal for an mpf or float: 17 significant digits."""
    v = mp.mpf(v)
    if v == mp.inf:
        return "f64::INFINITY"
    if v == -mp.inf:
        return "f64::NEG_INFINITY"
    s = mp.nstr(v, 17, min_fixed=-1, max_fixed=1, strip_zeros=False)
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def exact(x):
    """A Rust literal that parses back to exactly the Python float `x`."""
    if x == math.inf:
        return "f64::INFINITY"
    s = repr(float(x))
    if "e" not in s and "." not in s and "inf" not in s:
        s += ".0"
    return s


def table(name, kind, rows):
    lines = [f"pub const {name}: &[{kind}] = &["]
    for row in rows:
        lines.append("    (" + ", ".join(row) + "),")
    lines.append("];")
    return "\n".join(lines)


def representable(v):
    """Whether a probability is worth a relative-error check in f64."""
    return v == 0 or v > mp.mpf("1e-300")


# --- regularized incomplete gamma ------------------------------------------
def gamma_p_q(a, x):
    """(P(a, x), Q(a, x)) in working precision: series below a + 1, continued fraction above."""
    a, x = mp.mpf(a), mp.mpf(x)
    front = mp.exp(a * mp.log(x) - x - mp.loggamma(a + 1))  # x^a e^-x / Gamma(a + 1)
    if x < a + 1:
        term = total = mp.mpf(1)
        ap = a
        while term > total * TOL:
            ap += 1
            term *= x / ap
            total += term
        p = front * total
        return p, 1 - p
    tiny = mp.mpf(10) ** -400
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    i = 0
    while True:
        i += 1
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if d == 0 else d
        c = b + an / c
        c = tiny if c == 0 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < TOL:
            break
    q = front * a * h
    return 1 - q, q


def check_gamma():
    """The sums above against mpmath's gammainc and against exact Poisson sums."""
    checked = 0
    for a in [1e-6, 1e-3, 0.5, 1.0, 2.5, 10.0, 37.5, 100.0]:
        for x in [1e-20, 1e-3, 0.24, 0.5, 1.0, a + 0.999, a + 1.001, 2.0, 5.0, 20.0, 100.0]:
            p, q = gamma_p_q(a, x)
            # mpmath forms a small tail by subtraction, so ask it for many more digits than the tail is small.
            with mp.workdps(450):
                want_p = mp.gammainc(mp.mpf(a), 0, mp.mpf(x), regularized=True)
                want_q = mp.gammainc(mp.mpf(a), mp.mpf(x), mp.inf, regularized=True)
            assert abs(p / want_p - 1) < 1e-35 and abs(q / want_q - 1) < 1e-35, (a, x)
            checked += 1
    for n in [1, 7, 1000, 100000]:
        for x in [n * 0.9, n + 0.5, n + 2.0, n * 1.02 + 3]:
            mx = mp.mpf(x)
            term = total = mp.exp(-mx)
            for k in range(1, n):
                term *= mx / k
                total += term
            p, q = gamma_p_q(n, x)
            # The finite sum is Q; it says nothing about a P far below its last digit.
            assert abs(q / total - 1) < 1e-35, (n, x)
            assert 1 - total < 1e-10 or abs(p / (1 - total) - 1) < 1e-35, (n, x)
            checked += 1
    return checked


def gamma_rows():
    rows = []
    shapes = [1e-6, 1e-3, 0.1, 0.5, 0.999, 1.0, 2.5, 9.5, 10.0, 37.5, 100.0, 1e3, 1e4, 1e5, 1e6]
    for a in shapes:
        xs = set()
        for k in [-30, -12, -6, -3, -1.5, -0.5, 0, 0.5, 1.5, 3, 6, 12, 30, 60]:
            x = a * (1 + k / math.sqrt(a)) if a >= 1 else a + 0.37 * (k + 30.5)
            if x > 0:
                xs.add(x)
        xs.update([1e-300, 1e-100, 1e-20, 1e-5, 1e-3, 0.1, 0.24, 0.26, 0.5, 1.0, a + 1.0, a + 1.0 - 1e-9])
        xs.update([2.0, 5.0, 20.0, 100.0, 700.0] if a < 100 else [a / 2, a / 10, 2 * a, 3 * a])
        for x in sorted(xs):
            p, q = gamma_p_q(a, x)
            if representable(p) and representable(q):
                rows.append((exact(a), exact(x), lit(p), lit(q)))
    return rows


# --- regularized incomplete beta ---------------------------------------------
def beta_fraction(a, b, x):
    """The continued fraction of I_x(a, b) by the modified Lentz method."""
    tiny = mp.mpf(10) ** -400
    c = mp.mpf(1)
    d = 1 - (a + b) * x / (a + 1)
    d = 1 / (tiny if d == 0 else d)
    h = d
    m = 0
    while True:
        m += 1
        for num in (m * (b - m) * x / ((a - 1 + 2 * m) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1 + 2 * m))):
            d = 1 + num * d
            d = 1 / (tiny if d == 0 else d)
            c = 1 + num / c
            c = tiny if c == 0 else c
            delta = d * c
            h *= delta
        if abs(delta - 1) < TOL:
            return h


def beta_i(a, b, x, y=None):
    """(I_x(a, b), 1 - I_x(a, b)) in working precision, for x in (0, 1).

    `y` is 1 - x; pass it when it is too small to survive the subtraction.
    """
    a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
    y = 1 - x if y is None else mp.mpf(y)
    ln_x = mp.log1p(-y) if y < mp.mpf(1) / 2 else mp.log(x)
    ln_y = mp.log1p(-x) if x < mp.mpf(1) / 2 else mp.log(y)
    front = mp.exp(a * ln_x + b * ln_y - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)))
    if x <= (a + 1) / (a + b + 2):
        lower = front * beta_fraction(a, b, x) / a
        return lower, 1 - lower
    upper = front * beta_fraction(b, a, y) / b
    return 1 - upper, upper


def check_beta():
    """The fraction above against mpmath's betainc and against exact binomial sums."""
    checked = 0
    for a in [1e-3, 0.5, 1.0, 2.5, 10.0, 100.0]:
        for b in [1e-3, 0.5, 1.0, 2.5, 10.0, 100.0]:
            for x in [1e-10, 1e-3, 0.2, 0.5, 0.8, 1 - 1e-3]:
                lower, upper = beta_i(a, b, x)
                with mp.workdps(450):
                    want_lower = mp.betainc(mp.mpf(a), mp.mpf(b), 0, mp.mpf(x), regularized=True)
                    want_upper = mp.betainc(mp.mpf(a), mp.mpf(b), mp.mpf(x), 1, regularized=True)
                assert abs(lower / want_lower - 1) < 1e-30, (a, b, x)
                assert abs(upper / want_upper - 1) < 1e-30, (a, b, x)
                checked += 1
    for a, b in [(1, 1), (3, 8), (700, 300), (2000, 100000), (100000, 100000)]:
        n = a + b - 1
        for f in [0.9, 1.0, 1.03]:
            x = min(a / (a + b) * f, 0.999)
            mx = mp.mpf(x)
            # I_x(a, b) = P(Binomial(n, x) >= a); summed over the shorter tail.
            term = mp.exp(mp.loggamma(n + 1) - mp.loggamma(a + 1) - mp.loggamma(n - a + 1)
                          + a * mp.log(mx) + (n - a) * mp.log1p(-mx))
            ratio = mx / (1 - mx)
            upper_sum, t = mp.mpf(0), term
            for j in range(a, n + 1):
                upper_sum += t
                t *= ratio * (n - j) / (j + 1)
            lower, _ = beta_i(a, b, x)
            assert abs(lower / upper_sum - 1) < 1e-30, (a, b, x)
            checked += 1
    return checked


def beta_rows():
    rows = []
    shapes = [1e-3, 0.1, 0.5, 1.0, 2.5, 10.0, 100.0, 1e3, 1e4, 1e6]
    pairs = [(a, b) for a in shapes for b in shapes if max(a, b) / min(a, b) <= 1e7]
    for a, b in pairs:
        mean = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        xs = {1e-300, 1e-50, 1e-10, 1e-3, 0.25, 0.5, 0.75, 1 - 1e-3, 1 - 1e-10}
        for k in [-8, -4, -2, -1, -0.3, 0, 0.3, 1, 2, 4, 8]:
            x = mean + k * sd
            if 0 < x < 1:
                xs.add(x)
        for x in sorted(xs):
            lower, upper = beta_i(a, b, x)
            if representable(lower) and representable(upper):
                rows.append((exact(a), exact(b), exact(x), lit(lower), lit(upper)))
    return rows


# --- error function -------------------------------------------------------------
def erf_rows():
    xs = [1e-300, 1e-20, 1e-8, 1e-3, 0.1, 0.46875, 0.5, 0.84375, 1.0, 1.25, 2.0, 2.857, 3.5, 5.0, 6.0,
          10.0, 20.0, 26.0]
    rows = []
    for x in xs:
        for sign in (1, -1):
            rows.append((exact(sign * x), lit(mp.erf(sign * mp.mpf(x))), lit(mp.erfc(sign * mp.mpf(x)))))
    return rows


# --- standard normal ----------------------------------------------------------
def ncdf(z):
    return mp.erfc(-z / mp.sqrt(2)) / 2


def nquantile(p):
    p = mp.mpf(p)
    if p == mp.mpf(1) / 2:
        return mp.mpf(0)
    # Solve on the log scale so that far tails converge.
    if p < mp.mpf(1) / 2:
        guess = -mp.sqrt(-2 * mp.log(p))
        return mp.findroot(lambda z: mp.log(ncdf(z)) - mp.log(p), guess)
    q = 1 - p
    guess = mp.sqrt(-2 * mp.log(q))
    return mp.findroot(lambda z: mp.log(ncdf(-z)) - mp.log(q), guess)


NORMAL_PS = [
    1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-10, 1e-5, 1e-3, 0.01, 0.025, 0.1, 0.25, 0.4, 0.49,
    0.4999999, 0.5, 0.5000001, 0.6, 0.9, 0.975, 0.999, 1 - 1e-10, 1 - 1e-15,
]


def normal_quantile_rows():
    return [(exact(p), lit(nquantile(p))) for p in NORMAL_PS]


# --- distributions, in the crate's parametrization -------------------------------
def find_quantile(cdf, sf, p, lo, hi):
    """Geometric bisection on [lo, hi], lo > 0, for cdf(x) = p, on the smaller tail.

    Bisecting the logarithm finds a quantile of 1e-200 as surely as one of
    1e+6. 1 - p is formed from the double p, exactly as the code under test
    is handed it.
    """
    p = mp.mpf(p)
    use_upper = p > mp.mpf(1) / 2
    lo, hi = mp.log(lo), mp.log(hi)
    while hi - lo > mp.mpf(10) ** -30:
        mid = (lo + hi) / 2
        x = mp.exp(mid)
        below = (sf(x) > 1 - p) if use_upper else (cdf(x) < p)
        if below:
            lo = mid
        else:
            hi = mid
    return mp.exp((lo + hi) / 2)


FLOOR = mp.mpf("1e-400")  # below every quantile that a double can hold


QUANTILE_PS = [1e-30, 1e-8, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-8]


def normal_rows():
    cdf_rows, q_rows = [], []
    for mu, sigma in [(0.0, 1.0), (-3.5, 0.25), (1e6, 40.0)]:
        for z in [-38.0, -10.0, -3.0, -1.0, -0.1, 0.0, 0.5, 2.0, 6.0, 20.0]:
            x = mu + sigma * z
            zz = (mp.mpf(x) - mp.mpf(mu)) / mp.mpf(sigma)
            cdf_rows.append((exact(mu), exact(sigma), exact(x), lit(ncdf(zz)), lit(ncdf(-zz))))
        for p in QUANTILE_PS:
            q_rows.append((exact(mu), exact(sigma), exact(p), lit(mp.mpf(mu) + mp.mpf(sigma) * nquantile(p))))
    return cdf_rows, q_rows


def gamma_dist_rows():
    cdf_rows, q_rows = [], []
    for shape, rate in [(0.05, 1.0), (0.5, 2.0), (1.0, 0.25), (3.0, 3.0), (40.0, 0.01), (2500.0, 50.0)]:
        k, r = mp.mpf(shape), mp.mpf(rate)
        cdf = lambda x: gamma_p_q(k, r * x)[0]
        sf = lambda x: gamma_p_q(k, r * x)[1]
        mean = shape / rate
        for f in [1e-12, 1e-3, 0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 5.0, 30.0]:
            x = mean * f
            lower, upper = cdf(mp.mpf(x)), sf(mp.mpf(x))
            if representable(lower) and representable(upper):
                cdf_rows.append((exact(shape), exact(rate), exact(x), lit(lower), lit(upper)))
        for p in QUANTILE_PS:
            hi = mp.mpf(mean) * 1000 + 1000 / r
            x = find_quantile(cdf, sf, p, FLOOR, hi)
            if x > mp.mpf("1e-300"):
                q_rows.append((exact(shape), exact(rate), exact(p), lit(x)))
    return cdf_rows, q_rows


def beta_dist_rows():
    cdf_rows, q_rows = [], []
    for a, b in [(0.05, 0.05), (0.5, 0.5), (1.0, 3.0), (2.0, 5.0), (30.0, 0.7), (400.0, 900.0)]:
        cdf = lambda x: beta_i(a, b, x)[0]
        sf = lambda x: beta_i(a, b, x)[1]
        for x in [1e-12, 1e-3, 0.05, 0.2, 0.3, 0.5, 0.7, 0.95, 0.999, 1 - 1e-12]:
            lower, upper = cdf(mp.mpf(x)), sf(mp.mpf(x))
            if representable(lower) and representable(upper):
                cdf_rows.append((exact(a), exact(b), exact(x), lit(lower), lit(upper)))
        half = mp.mpf(1) / 2
        for p in QUANTILE_PS:
            # Search for whichever of x and 1 - x is at most 1/2.
            if cdf(half) >= mp.mpf(p):
                x = find_quantile(cdf, sf, p, FLOOR, half)
                y = 1 - x
            else:
                y = find_quantile(lambda y: beta_i(b, a, y)[0], lambda y: beta_i(b, a, y)[1], 1 - mp.mpf(p), FLOOR, half)
                x = 1 - y
            if x > mp.mpf("1e-300") and y > mp.mpf("1e-300"):
                q_rows.append((exact(a), exact(b), exact(p), lit(x), lit(y)))
    return cdf_rows, q_rows


def student_tail(df, t):
    """P(T > t) for t > 0: half of I_x(df/2, 1/2) at x = df/(df + t^2), with 1 - x formed exactly."""
    v, t = mp.mpf(df), mp.mpf(t)
    return beta_i(v / 2, mp.mpf(1) / 2, v / (v + t * t), t * t / (v + t * t))[0] / 2


def check_student():
    """The tail above against quadrature of the density, mapped to (0, 1] by s = t/w."""
    checked = 0
    for df in [0.5, 1.0, 4.5, 30.0]:
        v = mp.mpf(df)
        norm = mp.gamma((v + 1) / 2) / (mp.gamma(v / 2) * mp.sqrt(v * mp.pi))
        pdf = lambda s: norm * (1 + s * s / v) ** (-(v + 1) / 2)
        for t in [0.25, 1.0, 3.0, 12.0]:
            t = mp.mpf(t)
            want = mp.quad(lambda w: pdf(t / w) * t / (w * w), mp.linspace(0, 1, 9))
            assert abs(student_tail(df, t) / want - 1) < 1e-25, (df, t)
            checked += 1
    return checked


def student_rows():
    cdf_rows, q_rows = [], []
    for df, loc, scale in [(0.5, 0.0, 1.0), (1.0, 2.0, 3.0), (2.0, 0.0, 1.0), (4.5, -1.0, 0.1), (30.0, 0.0, 1.0), (1e4, 5.0, 2.0)]:
        for z in [-1e6, -50.0, -6.0, -2.0, -0.5, 0.0, 0.25, 1.0, 3.0, 12.0, 400.0]:
            x = loc + scale * z
            t = (mp.mpf(x) - mp.mpf(loc)) / mp.mpf(scale)
            if t == 0:
                lower = upper = mp.mpf(1) / 2
            else:
                tail = student_tail(df, abs(t))
                lower, upper = (tail, 1 - tail) if t < 0 else (1 - tail, tail)
            if representable(lower) and representable(upper):
                cdf_rows.append((exact(df), exact(loc), exact(scale), exact(x), lit(lower), lit(upper)))
        for p in [1e-8, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-8]:
            if p == 0.5:
                t = mp.mpf(0)
            else:
                # Geometric bisection on the tail: quantiles span many decades at small df.
                tail = mp.mpf(p) if p < 0.5 else 1 - mp.mpf(p)
                lo, hi = mp.log(mp.mpf("1e-30")), mp.log(mp.mpf("1e60"))
                while hi - lo > mp.mpf(10) ** -30:
                    mid = (lo + hi) / 2
                    if student_tail(df, mp.exp(mid)) > tail:
                        lo = mid
                    else:
                        hi = mid
                t = mp.exp((lo + hi) / 2) * (-1 if p < 0.5 else 1)
            q_rows.append((exact(df), exact(loc), exact(scale), exact(p), lit(mp.mpf(loc) + mp.mpf(scale) * t)))
    return cdf_rows, q_rows


def cumulative(pmf, upto):
    """Exact partial sums of a mass function: lower[k] = P(X <= k)."""
    total, lower = mp.mpf(0), []
    for k in range(upto + 1):
        total += pmf(k)
        lower.append(total)
    return lower


def discrete_rows(pmf, upto, ks, ps, label):
    lower = cumulative(pmf, upto)
    # Upper tails by summing from the far end, so they keep their digits.
    upper, total = [mp.mpf(0)] * (upto + 1), mp.mpf(0)
    for k in range(upto, 0, -1):
        total += pmf(k)
        upper[k - 1] = total
    cdf_rows = [label + (str(k), lit(lower[k]), lit(upper[k])) for k in ks if k <= upto]
    q_rows = []
    for p in ps:
        k = next(i for i, c in enumerate(lower) if c >= mp.mpf(p))
        q_rows.append(label + (exact(p), str(k)))
    return cdf_rows, q_rows


def poisson_rows():
    cdf_rows, q_rows = [], []
    for lam, upto in [(0.01, 60), (1.0, 120), (4.5, 200), (60.0, 600), (2500.0, 6000)]:
        l = mp.mpf(lam)
        pmf = lambda k: mp.exp(k * mp.log(l) - l - mp.loggamma(k + 1))
        ks = sorted({0, 1, 2, int(lam), int(lam) + 1, int(lam + 3 * math.sqrt(lam)) + 1,
                     max(int(lam - 3 * math.sqrt(lam)), 0), int(lam + 12 * math.sqrt(lam)) + 2})
        c, q = discrete_rows(pmf, upto, ks, [0.0, 1e-12, 0.01, 0.3, 0.5, 0.77, 0.99, 1 - 1e-9], (exact(lam),))
        cdf_rows += c
        q_rows += q
    return cdf_rows, q_rows


def binomial_rows():
    cdf_rows, q_rows = [], []
    for n, p in [(1, 0.3), (10, 0.5), (40, 0.02), (40, 0.98), (1000, 0.37), (20000, 0.5)]:
        pp = mp.mpf(p)
        pmf = lambda k: mp.binomial(n, k) * pp ** k * (1 - pp) ** (n - k)
        mean, sd = n * p, math.sqrt(n * p * (1 - p))
        ks = sorted({0, 1, n // 2, n - 1, n, int(mean), int(mean) + 1,
                     min(max(int(mean - 4 * sd), 0), n), min(int(mean + 4 * sd) + 1, n)})
        c, q = discrete_rows(pmf, n, ks, [0.0, 1e-12, 0.01, 0.3, 0.5, 0.77, 0.99, 1 - 1e-9], (str(n), exact(p)))
        cdf_rows += c
        q_rows += q
    return cdf_rows, q_rows


def main():
    print("cross-checked", check_gamma(), "gamma,", check_beta(), "beta and", check_student(), "Student-t values")
    parts = [
        "// Generated by tests/gen_special_function_refs.py (mpmath, 50 digits). Do not edit.",
        "// Shared by several test files, each of which reads some of the tables.",
        "#![allow(dead_code, clippy::excessive_precision, clippy::approx_constant)]",
        "",
        "/// (x, erf(x), erfc(x))",
        table("ERF", "(f64, f64, f64)", erf_rows()),
        "",
        "/// (a, x, P(a, x), Q(a, x))",
        table("GAMMA_P_Q", "(f64, f64, f64, f64)", gamma_rows()),
        "",
        "/// (a, b, x, I_x(a, b), 1 - I_x(a, b))",
        table("BETA_I", "(f64, f64, f64, f64, f64)", beta_rows()),
        "",
        "/// (p, z) with Phi(z) = p",
        table("STANDARD_NORMAL_QUANTILE", "(f64, f64)", normal_quantile_rows()),
    ]
    for name, rows_fn, cdf_kind, q_kind, cdf_doc, q_doc in [
        ("NORMAL", normal_rows, "(f64, f64, f64, f64, f64)", "(f64, f64, f64, f64)",
         "(mu, sigma, x, cdf, sf)", "(mu, sigma, p, quantile)"),
        ("GAMMA", gamma_dist_rows, "(f64, f64, f64, f64, f64)", "(f64, f64, f64, f64)",
         "(shape, rate, x, cdf, sf)", "(shape, rate, p, quantile)"),
        ("BETA", beta_dist_rows, "(f64, f64, f64, f64, f64)", "(f64, f64, f64, f64, f64)",
         "(alpha, beta, x, cdf, sf)", "(alpha, beta, p, quantile, 1 - quantile)"),
        ("STUDENT_T", student_rows, "(f64, f64, f64, f64, f64, f64)", "(f64, f64, f64, f64, f64)",
         "(df, loc, scale, x, cdf, sf)", "(df, loc, scale, p, quantile)"),
        ("POISSON", poisson_rows, "(f64, u64, f64, f64)", "(f64, f64, u64)",
         "(lambda, k, cdf, sf)", "(lambda, p, quantile)"),
        ("BINOMIAL", binomial_rows, "(u64, f64, u64, f64, f64)", "(u64, f64, f64, u64)",
         "(n, p, k, cdf, sf)", "(n, p, prob, quantile)"),
    ]:
        cdf_rows, q_rows = rows_fn()
        parts += ["", f"/// {cdf_doc}", table(f"{name}_CDF", cdf_kind, cdf_rows),
                  "", f"/// {q_doc}", table(f"{name}_QUANTILE", q_kind, q_rows)]
    with open(OUT, "w") as f:
        f.write("\n".join(parts) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
