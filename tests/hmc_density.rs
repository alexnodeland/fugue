//! HMC over a density that the caller supplies with its gradient.

use fugue::inference::convergence::{mcse_mean, rank_normalized_r_hat};
use fugue::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Two standard normals with correlation 0.9, and a gradient that is `wrong` times the true one.
struct Correlated {
    wrong: f64,
}

impl LogDensity for Correlated {
    fn dim(&self) -> usize {
        2
    }
    fn log_density(&self, q: &[f64]) -> f64 {
        -(q[0] * q[0] - 1.8 * q[0] * q[1] + q[1] * q[1]) / 0.38
    }
    fn gradient(&self, q: &[f64], out: &mut [f64]) {
        out[0] = -self.wrong * (2.0 * q[0] - 1.8 * q[1]) / 0.38;
        out[1] = -self.wrong * (2.0 * q[1] - 1.8 * q[0]) / 0.38;
    }
}

/// `mu ~ N(0, 1)`, `log s ~ N(0, 0.5)`, five observations of `N(mu, s)`: the model, and its density by hand.
const Y: [f64; 5] = [0.3, 1.2, -0.4, 2.0, 0.9];

fn model() -> Model<(f64, f64)> {
    sample(addr!("a_mu"), Normal::new(0.0, 1.0).unwrap()).bind(|mu| {
        sample(addr!("b_ls"), Normal::new(0.0, 0.5).unwrap()).bind(move |ls| {
            plate!(i in 0..5 => observe(addr!("y", i), Normal::new(mu, ls.exp()).unwrap(), Y[i])).map(move |_| (mu, ls))
        })
    })
}

struct ByHand;

impl LogDensity for ByHand {
    fn dim(&self) -> usize {
        2
    }
    fn log_density(&self, q: &[f64]) -> f64 {
        let square: f64 = Y.iter().map(|y| (y - q[0]).powi(2)).sum();
        -0.5 * q[0] * q[0] - 2.0 * q[1] * q[1] - 5.0 * q[1] - 0.5 * square * (-2.0 * q[1]).exp()
    }
    fn gradient(&self, q: &[f64], out: &mut [f64]) {
        let w = (-2.0 * q[1]).exp();
        out[0] = -q[0] + w * Y.iter().map(|y| y - q[0]).sum::<f64>();
        out[1] = -4.0 * q[1] - 5.0 + w * Y.iter().map(|y| (y - q[0]).powi(2)).sum::<f64>();
    }
}

/// An exponential distribution of rate 2; its gradient does not know of the wall at 0.
struct Wall;

impl LogDensity for Wall {
    fn dim(&self) -> usize {
        1
    }
    fn log_density(&self, q: &[f64]) -> f64 {
        if q[0] < 0.0 {
            f64::NEG_INFINITY
        } else {
            -2.0 * q[0]
        }
    }
    fn gradient(&self, _: &[f64], out: &mut [f64]) {
        out[0] = -2.0;
    }
}

/// A function of the position and its true mean.
type Mean<'a> = (&'a dyn Fn(&[f64]) -> f64, f64);

/// Four chains; for each function its mean must be the true one within four of its standard errors.
fn means(d: &impl LogDensity, start: &[f64], config: HMCConfig, of: &[Mean]) {
    let chains: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|s| {
            hmc_density_chain(&mut StdRng::seed_from_u64(s), d, start, 3000, 600, config).unwrap()
        })
        .collect();
    for (i, (f, want)) in of.iter().enumerate() {
        let x: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|q| f(q)).collect())
            .collect();
        let mean = x.concat().iter().sum::<f64>() / 12_000.0;
        let (error, r_hat) = (mcse_mean(&x), rank_normalized_r_hat(&x));
        assert!(r_hat < 1.02, "number {i}: R-hat {r_hat}");
        assert!(
            (mean - want).abs() < 4.0 * error && error < 0.05,
            "number {i}: {mean} ± {error}, not {want}"
        );
    }
}

#[test]
fn a_known_density_is_sampled_also_with_a_wrong_gradient() {
    for wrong in [1.0, 0.7] {
        for adapt_mass in [false, true] {
            // a path shorter than a period in either direction
            let config = HMCConfig {
                n_leapfrog: if adapt_mass { 4 } else { 8 },
                adapt_mass,
                ..HMCConfig::default()
            };
            means(
                &Correlated { wrong },
                &[1.0, -1.0],
                config,
                &[
                    (&|q| q[0], 0.0),
                    (&|q| q[1] * q[1], 1.0),
                    (&|q| q[0] * q[1], 0.9),
                ],
            );
        }
    }
}

#[test]
fn outside_the_support_nothing_is_accepted() {
    means(&Wall, &[1.0], HMCConfig::default(), &[(&|q| q[0], 0.5)]);
    let mut rng = StdRng::seed_from_u64(3);
    let config = HMCConfig {
        init_step_size: Some(0.5),
        ..HMCConfig::default()
    };
    let mut s = HmcDensitySession::new(&mut rng, &Wall, &[1.0], 0, config).unwrap();
    let steps: Vec<_> = (0..200)
        .map(|_| (s.step(&mut rng, &Wall), s.position()[0]))
        .collect();
    assert!(steps
        .iter()
        .any(|(i, _)| i.divergent && !i.accepted && i.accept_prob == 0.0));
    assert!(steps.iter().all(|(_, x)| *x >= 0.0));
}

/// From the same state and the same random numbers, the model's chain with finite differences and the
/// density's with its own gradient go the same way.
#[test]
fn a_model_and_its_density_make_the_same_chain() {
    let config = HMCConfig {
        init_step_size: Some(0.2),
        adapt_mass: true,
        ..HMCConfig::default()
    };
    let mut of_model = StdRng::seed_from_u64(9);
    let mut a = HmcSession::new(&mut of_model, &model, 0, config);
    let mut of_density = of_model.clone();
    let mut b = HmcDensitySession::new(&mut of_density, &ByHand, a.position(), 0, config).unwrap();
    let constant = a.trace().total_log_weight() - b.log_density();
    let mut accepted = 0;
    for i in 0..300 {
        let (x, y) = (
            a.step_recorded(&mut of_model, &model),
            b.step_recorded(&mut of_density, &ByHand),
        );
        assert_eq!(
            (x.accepted, x.trajectory.len()),
            (y.accepted, y.trajectory.len()),
            "step {i}"
        );
        for (p, q) in a.position().iter().zip(b.position()) {
            assert!((p - q).abs() < 1e-5, "step {i}: {p} {q}");
        }
        assert!((a.trace().total_log_weight() - b.log_density() - constant).abs() < 1e-4);
        accepted += usize::from(y.accepted);
    }
    assert!(accepted > 200, "{accepted}");
    assert_eq!(
        (b.iterations(), b.is_warming_up(), b.step_size()),
        (300, false, 0.2)
    );
}

#[test]
fn a_start_that_cannot_be_left_is_an_error() {
    let mut rng = StdRng::seed_from_u64(1);
    let mut of = |start: &[f64]| {
        hmc_density_chain(&mut rng, &Wall, start, 5, 5, HMCConfig::default())
            .map(|c| c.len())
            .map_err(|e| e.code())
    };
    assert_eq!(of(&[-1.0]), Err(ErrorCode::InvalidProbability));
    assert_eq!(of(&[]), Err(ErrorCode::InvalidCount));
    assert_eq!(of(&[1.0, 2.0]), Err(ErrorCode::InvalidCount));
    assert_eq!(of(&[1.0]), Ok(5));
}

/// Twenty steps are one period of the wider direction: the chain comes back to where it was. Paths of
/// different lengths do not.
#[test]
fn a_path_of_varying_length_does_not_come_back_to_its_start() {
    let r_hat = |vary: bool| {
        let chain = |seed: u64| -> Vec<f64> {
            let mut rng = StdRng::seed_from_u64(seed);
            let d = Correlated { wrong: 1.0 };
            let config = HMCConfig {
                n_leapfrog: 20,
                init_step_size: Some(0.433),
                ..HMCConfig::default()
            };
            let mut s = HmcDensitySession::new(&mut rng, &d, &[1.0, -1.0], 0, config).unwrap();
            let mut next = || {
                if vary {
                    s.set_n_leapfrog(rng.gen_range(1..=20u32) as usize);
                }
                s.step(&mut rng, &d);
                s.position()[0]
            };
            (0..2000).map(|_| next()).collect()
        };
        rank_normalized_r_hat(&(0..4).map(chain).collect::<Vec<_>>())
    };
    assert!(r_hat(false) > 1.05, "{}", r_hat(false));
    assert!(r_hat(true) < 1.01, "{}", r_hat(true));
}

#[test]
fn a_session_over_a_model_obeys_its_controls() {
    let mut rng = StdRng::seed_from_u64(5);
    // defined everywhere, so no size that is tried can be too large for it
    let model = || {
        sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap())
            .bind(|mu| observe(addr!("y"), Normal::new(mu, 1.0).unwrap(), 0.7).map(move |_| mu))
    };
    let mut s = HmcSession::new(&mut rng, &model, 50, HMCConfig::default());
    assert_eq!((s.iterations(), s.is_warming_up()), (0, true));
    // in warmup the step size moves with every transition
    let mut sizes = vec![s.step_size()];
    for _ in 0..3 {
        s.step(&mut rng, &model);
        sizes.push(s.step_size());
    }
    assert!(sizes.windows(2).all(|w| w[0] != w[1]), "{sizes:?}");
    // a size that is set ends the warmup, and stays
    s.set_step_size(0.125);
    s.set_n_leapfrog(3);
    assert_eq!((s.iterations(), s.is_warming_up()), (3, false));
    for _ in 0..5 {
        let info = s.step_recorded(&mut rng, &model);
        assert_eq!((info.step_size, s.step_size()), (0.125, 0.125));
        // the start, and one point for each step of the path
        assert_eq!(info.trajectory.len(), 4);
    }
    assert_eq!(s.iterations(), 8);
    // a path has at least one step, and a size is above zero
    s.set_n_leapfrog(0);
    s.set_step_size(0.0);
    assert_eq!(s.step_recorded(&mut rng, &model).trajectory.len(), 2);
    assert!(s.step_size() > 0.0);
}

#[test]
fn a_model_with_nothing_continuous_is_drawn_from_its_prior() {
    let coin = || sample(addr!("heads"), Bernoulli::new(0.25).unwrap());
    let mut rng = StdRng::seed_from_u64(6);
    let mut s = HmcSession::new(&mut rng, &coin, 10, HMCConfig::default());
    assert!(s.sites().is_empty() && s.position().is_empty());
    let mut heads = 0;
    for i in 1..=4000 {
        let info = s.step(&mut rng, &coin);
        assert!(info.accepted && !info.divergent && info.accept_prob == 1.0);
        assert_eq!(s.iterations(), i);
        let p: f64 = if *s.result() { 0.25 } else { 0.75 };
        assert!((s.trace().total_log_weight() - p.ln()).abs() < 1e-12);
        heads += u32::from(*s.result());
    }
    // four standard errors of a rate of a quarter
    assert!((f64::from(heads) / 4000.0 - 0.25).abs() < 0.028, "{heads}");
}
