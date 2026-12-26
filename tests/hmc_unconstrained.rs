//! HMC on unconstrained coordinates, for densities and for models.

use fugue::inference::convergence::{mcse_mean, rank_normalized_r_hat};
use fugue::*;
use rand::{rngs::StdRng, SeedableRng};

const UNIT: Support = Support::Bounded {
    lower: 0.0,
    upper: 1.0,
};

/// `k ~ Gamma(3, 2)`, `p ~ Beta(1/2, 4)`, `z ~ N(0, 1)`, `u ~ Beta(2, 3)` stretched over -1 to 5.
#[derive(Clone)]
struct Four;

impl LogDensity for Four {
    fn dim(&self) -> usize {
        4
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        assert!(
            x[0] > 0.0 && x[1] > 0.0 && x[1] < 1.0 && x[3] > -1.0 && x[3] < 5.0,
            "asked at {x:?}"
        );
        2.0 * x[0].ln() - 2.0 * x[0] - 0.5 * x[1].ln() + 3.0 * (1.0 - x[1]).ln() - 0.5 * x[2] * x[2]
            + (x[3] + 1.0).ln()
            + 2.0 * (5.0 - x[3]).ln()
    }
    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        out[0] = 2.0 / x[0] - 2.0;
        out[1] = -0.5 / x[1] - 3.0 / (1.0 - x[1]);
        out[2] = -x[2];
        out[3] = 1.0 / (x[3] + 1.0) - 2.0 / (5.0 - x[3]);
    }
}

fn four() -> Unconstrained<Four> {
    let wide = Support::Bounded {
        lower: -1.0,
        upper: 5.0,
    };
    Unconstrained::new(Four, vec![Support::Positive, UNIT, Support::Real, wide]).unwrap()
}

/// The mean of each column over four chains is `want`, within four of its standard errors.
fn hold(chains: &[Vec<Vec<f64>>], want: &[f64]) {
    for (i, want) in want.iter().enumerate() {
        let x: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|r| r[i]).collect())
            .collect();
        let all = x.concat();
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        let (error, r_hat) = (mcse_mean(&x), rank_normalized_r_hat(&x));
        assert!(r_hat < 1.02, "number {i}: R-hat {r_hat}");
        assert!(
            (mean - want).abs() < 4.0 * error && error < 0.03 * (1.0 + want),
            "number {i}: {mean} ± {error}, not {want}"
        );
    }
}

#[test]
fn the_values_are_distributed_as_the_density_says() {
    let d = four();
    let start = d.unconstrain(&[1.0, 0.5, 0.0, 0.0]).unwrap();
    let config = HMCConfig {
        n_leapfrog: 7,
        ..HMCConfig::default()
    };
    let chain = |s| {
        let ys = hmc_density_chain(&mut StdRng::seed_from_u64(s), &d, &start, 4000, 800, config)
            .unwrap();
        ys.iter()
            .map(|y| {
                let x = d.constrain(y);
                vec![
                    x[0],
                    x[0] * x[0],
                    x[1],
                    x[1] * x[1],
                    x[2] * x[2],
                    (x[3] + 1.0) / 6.0,
                ]
            })
            .collect()
    };
    let chains: Vec<_> = (0..4).map(chain).collect();
    hold(
        &chains,
        &[1.5, 3.0, 1.0 / 9.0, 1.0 / 9.0 * 1.5 / 5.5, 1.0, 0.4],
    );
}

#[test]
fn the_gradient_is_that_of_the_density_with_its_slope() {
    let d = four();
    for y in [
        [0.3, -1.2, 0.7, 2.0],
        [-3.0, 4.0, -2.0, -5.0],
        [2.0, 0.0, 0.0, 0.0],
    ] {
        let mut g = [0.0; 4];
        d.gradient(&y, &mut g);
        for i in 0..4 {
            let at = |h: f64| {
                let mut y = y;
                y[i] += h;
                d.log_density(&y)
            };
            let by_difference = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!(
                (g[i] - by_difference).abs() < 1e-6 * (1.0 + g[i].abs()),
                "{y:?} {i}: {} {by_difference}",
                g[i]
            );
        }
        let back = d.unconstrain(&d.constrain(&y)).unwrap();
        assert!(
            back.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-9),
            "{back:?}"
        );
    }
    // where a value rounds to a bound the density is not asked, and the position is rejected
    for y in [
        [-800.0, 0.0, 0.0, 0.0],
        [800.0, 0.0, 0.0, 0.0],
        [0.0, 60.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -60.0],
    ] {
        assert_eq!(d.log_density(&y), f64::NEG_INFINITY, "{y:?}");
    }
}

#[test]
fn what_is_no_support_or_not_inside_one_is_an_error() {
    let of = |supports| {
        Unconstrained::new(Four, supports)
            .map(|_| ())
            .unwrap_err()
            .code()
    };
    assert_eq!(of(vec![UNIT; 3]), ErrorCode::InvalidCount);
    for (lower, upper) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (0.0, f64::INFINITY),
        (f64::NAN, 1.0),
    ] {
        assert_eq!(
            of(vec![Support::Bounded { lower, upper }; 4]),
            ErrorCode::InvalidRange,
            "{lower} {upper}"
        );
    }
    let d = four();
    for x in [
        vec![0.0, 0.5, 0.0, 0.0],
        vec![1.0, 1.0, 0.0, 0.0],
        vec![1.0, 0.5, 0.0, 6.0],
        vec![1.0, 0.5],
    ] {
        assert_eq!(
            d.unconstrain(&x).unwrap_err().code(),
            ErrorCode::InvalidRange,
            "{x:?}"
        );
    }
}

/// A model whose scale is a site, and whose `b` lies between 0 and `a`; `Normal::new(..).unwrap()` ends the
/// test if the scale is ever negative.
fn model() -> Model<Vec<f64>> {
    sample(addr!("a"), Gamma::new(3.0, 1.0).unwrap()).bind(|a| {
        sample(addr!("b"), Uniform::new(0.0, a).unwrap()).bind(move |b| {
            sample(addr!("up"), Bernoulli::new(0.5).unwrap()).bind(move |_| {
                observe(addr!("y"), Normal::new(b, a).unwrap(), 2.5).map(move |_| vec![a, b, a * b])
            })
        })
    })
}

/// The means of the model's result by a plain grid, 1,500 by 400 midpoints.
fn by_grid() -> Vec<f64> {
    let (mut all, mut sums) = (0.0, [0.0; 3]);
    for i in 0..1500 {
        let a = (i as f64 + 0.5) * 0.02;
        for j in 0..400 {
            let b = a * (j as f64 + 0.5) / 400.0;
            // the density of `b` is 1/a and a cell is a/400 wide, so `a` leaves
            let w = a * a * (-a).exp() / a * (-0.5 * ((2.5 - b) / a).powi(2)).exp();
            all += w;
            for (s, x) in sums.iter_mut().zip([a, b, a * b]) {
                *s += w * x;
            }
        }
    }
    sums.map(|s| s / all).to_vec()
}

#[test]
fn a_model_moves_inside_its_support_also_when_one_bound_is_another_site() {
    let config = HMCConfig {
        n_leapfrog: 6,
        ..HMCConfig::default()
    };
    let chain = |s| {
        let samples =
            hmc_chain_unconstrained(&mut StdRng::seed_from_u64(s), model, 4000, 800, config);
        for (x, t) in samples.iter().step_by(100) {
            assert!(x[1] > 0.0 && x[1] < x[0]);
            assert_eq!(
                (t.get_f64(&addr!("a")), t.get_f64(&addr!("b"))),
                (Some(x[0]), Some(x[1]))
            );
            // the weights are the model's own, with no slope in them
            let own = Gamma::new(3.0, 1.0).unwrap().log_prob(&x[0])
                + Uniform::new(0.0, x[0]).unwrap().log_prob(&x[1])
                + 0.5f64.ln()
                + Normal::new(x[1], x[0]).unwrap().log_prob(&2.5);
            assert!((t.total_log_weight() - own).abs() < 1e-9);
        }
        samples.into_iter().map(|(x, _)| x).collect()
    };
    hold(&(0..4).map(chain).collect::<Vec<_>>(), &by_grid());
}

#[test]
fn a_model_without_bounds_moves_as_before() {
    let model = || {
        sample(addr!("m"), Normal::new(0.0, 1.0).unwrap())
            .bind(|m| observe(addr!("y"), Normal::new(m, 1.0).unwrap(), 2.0).map(move |_| m))
    };
    let (mut a, mut b) = (StdRng::seed_from_u64(4), StdRng::seed_from_u64(4));
    let before = hmc_chain(&mut a, model, 50, 50, HMCConfig::default());
    let now = hmc_chain_unconstrained(&mut b, model, 50, 50, HMCConfig::default());
    assert!(before.iter().zip(&now).all(|((x, _), (y, _))| x == y));
    // and one with nothing continuous has nothing to move
    let coin = || sample(addr!("c"), Bernoulli::new(0.5).unwrap());
    assert_eq!(
        hmc_chain_unconstrained(&mut a, coin, 5, 5, HMCConfig::default()).len(),
        5
    );
}
