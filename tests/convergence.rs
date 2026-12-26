//! Diagnostics on plain chains, against ArviZ and against what they are for.
//!
//! The reference values come from `tests/gen_convergence_refs.py`, which never
//! runs the code under test.

use fugue::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Chains made by the recurrence of the generator, and what ArviZ says of them: split R-hat, rank-normalized
/// R-hat; effective sample sizes in bulk, of the mean and of the quantiles at 5, 50 and 95%; the standard
/// errors of the mean and of the quantiles at 5 and 50%.
pub struct Case {
    name: &'static str,
    shape: &'static str,
    draws: usize,
    /// Seed, how much of a value is kept, shift, scale.
    chains: &'static [(u64, f64, f64, f64)],
    expected: [f64; 10],
}

mod refs {
    use super::Case;
    include!("refs/convergence.rs");
}

fn chains(case: &Case) -> Vec<Vec<f64>> {
    let of = |&(seed, keep, shift, scale): &(u64, f64, f64, f64)| {
        let (mut s, mut x) = (seed, 0.0);
        let mut next = || {
            s = s * 48271 % 2_147_483_647;
            x = keep * x + s as f64 / 2_147_483_647.0 - 0.5;
            let y = shift + scale * x;
            match case.shape {
                "as is" => y,
                "heavy" => (3.0 * y).tan(),
                "whole" => (4.0 * y).floor(),
                "yes or no" => f64::from(y > 0.3),
                other => panic!("{other}"),
            }
        };
        (0..case.draws).map(|_| next()).collect()
    };
    case.chains.iter().map(of).collect()
}

#[test]
fn every_diagnostic_is_that_of_arviz() {
    for case in refs::CASES {
        let c = chains(case);
        let got = [
            split_r_hat(&c),
            rank_normalized_r_hat(&c),
            ess_bulk(&c),
            ess_mean(&c),
            ess_quantile(&c, 0.05),
            ess_quantile(&c, 0.5),
            ess_quantile(&c, 0.95),
            mcse_mean(&c),
            mcse_quantile(&c, 0.05),
            mcse_quantile(&c, 0.5),
        ];
        for (i, (got, want)) in got.iter().zip(case.expected).enumerate() {
            assert!(
                (got.is_nan() && want.is_nan()) || (got / want - 1.0).abs() < 1e-8 || *got == want,
                "{}, number {i}: {got}, and ArviZ has {want}",
                case.name
            );
        }
        // a NaN at one end leaves the other
        let [low, _, high] = [case.expected[4], case.expected[5], case.expected[6]];
        assert!((ess_tail(&c) / low.min(high) - 1.0).abs() < 1e-8);
    }
}

#[test]
fn what_cannot_be_judged_is_nan() {
    let good = vec![0.1, 0.4, 0.2, 0.7, 0.5];
    let bad: [(&str, Vec<Vec<f64>>); 6] = [
        ("no chain", vec![]),
        ("three draws", vec![vec![1.0, 2.0, 3.0]; 2]),
        ("unequal lengths", vec![good.clone(), good[..4].to_vec()]),
        (
            "an infinite draw",
            vec![good.clone(), vec![0.1, f64::INFINITY, 0.2, 0.7, 0.5]],
        ),
        (
            "a draw that is no number",
            vec![good.clone(), vec![0.1, f64::NAN, 0.2, 0.7, 0.5]],
        ),
        ("draws all the same", vec![vec![2.0; 50]; 4]),
    ];
    for (name, c) in &bad {
        let all = [
            split_r_hat(c),
            rank_normalized_r_hat(c),
            ess_bulk(c),
            ess_tail(c),
            ess_mean(c),
            ess_quantile(c, 0.5),
            mcse_mean(c),
            mcse_quantile(c, 0.5),
        ];
        assert!(all.iter().all(|x| x.is_nan()), "{name}: {all:?}");
    }
    for p in [-0.1, 1.1, f64::NAN] {
        assert!(ess_quantile(&[&good], p).is_nan() && mcse_quantile(&[&good], p).is_nan());
    }
}

#[test]
fn chains_that_stand_still_apart_do_not_pass() {
    let stuck = [vec![1.0; 20], vec![2.0; 20]];
    assert_eq!(rank_normalized_r_hat(&stuck), f64::INFINITY);
    assert_eq!(split_r_hat(&stuck), f64::INFINITY);
    assert!(ess_bulk(&stuck) < 4.0);
}

#[test]
fn ranks_see_a_difference_in_spread_that_the_draws_do_not() {
    let mut rng = StdRng::seed_from_u64(5);
    let mut chain =
        |wide: f64| -> Vec<f64> { (0..1000).map(|_| wide * (rng.gen::<f64>() - 0.5)).collect() };
    let c = [chain(1.0), chain(1.0), chain(1.0), chain(5.0)];
    assert!(split_r_hat(&c) < 1.01);
    assert!(rank_normalized_r_hat(&c) > 1.1);
}

/// The standard errors are those of the draws: over many sets of chains of a known process, a summary is as
/// far from the truth as they say.
#[test]
fn the_standard_errors_are_as_large_as_the_errors() {
    let (keep, sets) = (0.6f64, 400);
    let sd = (1.0 / (1.0 - keep * keep)).sqrt();
    let upper = sd * core::numerical::standard_normal_quantile(0.9);
    let mut rng = StdRng::seed_from_u64(17);
    let (mut of_mean, mut of_quantile) = (0.0, 0.0);
    for _ in 0..sets {
        let c: Vec<Vec<f64>> = (0..4)
            .map(|_| {
                let mut x = sd * Normal::new(0.0, 1.0).unwrap().sample(&mut rng);
                let mut next = || {
                    x = keep * x + Normal::new(0.0, 1.0).unwrap().sample(&mut rng);
                    x
                };
                (0..300).map(|_| next()).collect()
            })
            .collect();
        let mut all = c.concat();
        all.sort_by(f64::total_cmp);
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        of_mean += (mean / mcse_mean(&c)).powi(2) / sets as f64;
        of_quantile += ((all[1079] - upper) / mcse_quantile(&c, 0.9)).powi(2) / sets as f64;
    }
    // the mean square of a standard normal is 1; over 400 sets its own standard error is 0.07
    assert!((of_mean - 1.0).abs() < 0.3, "{of_mean}");
    assert!((of_quantile - 1.0).abs() < 0.35, "{of_quantile}");
}
