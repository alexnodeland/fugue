//! Convergence diagnostics on plain chains of numbers.
//!
//! The functions of [`crate::inference::diagnostics`] read one address out of
//! traces. These take the draws themselves, one slice per chain, so they serve
//! any quantity computed from a trace (a difference of two rates, a predicted
//! count) and chains that never were traces.
//!
//! They are the definitions of Vehtari, Gelman, Simpson, Carpenter and Bürkner
//! (2021), *Rank-normalization, folding, and localization: an improved R-hat*,
//! as the R package `posterior` and ArviZ compute them:
//!
//! | function | question |
//! | --- | --- |
//! | [`rank_normalized_r_hat`] | Do the chains agree, in location and in spread, also when the variance is infinite? Below 1.01 is the paper's advice. |
//! | [`split_r_hat`] | The same on the raw draws; it can miss chains that differ only in spread. |
//! | [`ess_bulk`], [`ess_tail`] | How many independent draws are these worth, in the middle and in the 5% tails? At least 400 over four chains is the paper's advice. |
//! | [`ess_mean`], [`ess_quantile`] | The same for one summary. |
//! | [`mcse_mean`], [`mcse_quantile`] | How far can that summary be from the posterior's, because the draws are finite? |
//!
//! A diagnostic that cannot be computed is NaN and never a number that looks
//! good: fewer than four draws in a chain, chains of unequal length, a draw
//! that is not finite, or draws that are all the same. Compare so that NaN
//! fails: `r_hat < 1.01`, not `!(r_hat > 1.01)`.
//!
//! An effective sample size here can be larger than the number of draws, for
//! chains whose neighbours are negatively correlated, as those of a well-tuned
//! HMC often are. `effective_sample_size_multichain` stops at the number of
//! draws.
//!
//! ```rust
//! use fugue::inference::convergence::*;
//! use fugue::*;
//! use rand::{rngs::StdRng, SeedableRng};
//!
//! let model = || {
//!     sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap())
//!         .bind(|mu| observe(addr!("y"), Normal::new(mu, 0.5).unwrap(), 2.0).map(move |_| mu))
//! };
//! let chains: Vec<Vec<f64>> = (0..4)
//!     .map(|seed| {
//!         let mut rng = StdRng::seed_from_u64(seed);
//!         // any function of the draws, here the square of `mu`
//!         adaptive_mcmc_chain(&mut rng, model, 500, 200)
//!             .into_iter()
//!             .map(|(mu, _)| mu * mu)
//!             .collect()
//!     })
//!     .collect();
//!
//! assert!(rank_normalized_r_hat(&chains) < 1.1);
//! assert!(ess_bulk(&chains) > 50.0);
//! assert!(mcse_mean(&chains) < 0.3);
//! ```

use crate::core::distribution::{Beta, Cdf};
use crate::core::numerical::standard_normal_quantile;

/// The chains as slices, where a diagnostic of them can mean anything.
fn checked<C: AsRef<[f64]>>(chains: &[C]) -> Option<Vec<&[f64]>> {
    let chains: Vec<&[f64]> = chains.iter().map(AsRef::as_ref).collect();
    let first = *chains.first()?;
    let whole = first.len() >= 4
        && chains.iter().all(|c| c.len() == first.len())
        && chains.iter().all(|c| c.iter().all(|x| x.is_finite()));
    let moves = || chains.iter().any(|c| c.iter().any(|x| *x != first[0]));
    (whole && moves()).then_some(chains)
}

/// The first and the last half of each chain; the middle draw of an odd number is left out.
fn halves(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    let half = chains[0].len() / 2;
    chains
        .iter()
        .flat_map(|c| [c[..half].to_vec(), c[c.len() - half..].to_vec()])
        .collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// The unbiased variance.
fn variance(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64
}

fn pooled(chains: &[impl AsRef<[f64]>]) -> Vec<f64> {
    chains
        .iter()
        .flat_map(|c| c.as_ref().iter().copied())
        .collect()
}

fn sorted(mut x: Vec<f64>) -> Vec<f64> {
    x.sort_unstable_by(f64::total_cmp);
    x
}

/// Linear between the two nearest order statistics (type 7, the default of R and NumPy).
fn quantile_of(sorted: &[f64], p: f64) -> f64 {
    let at = p * (sorted.len() - 1) as f64;
    let (below, above) = (sorted[at.floor() as usize], sorted[at.ceil() as usize]);
    below + (above - below) * at.fract()
}

/// Each draw by the normal quantile of its rank among all draws; equal draws share the mean of their ranks.
fn rank_normalized(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let all = sorted(pooled(chains));
    let score = |x: &f64| {
        let below = all.partition_point(|y| y < x);
        let to = all.partition_point(|y| y <= x);
        let rank = 0.5 * (below + 1 + to) as f64;
        standard_normal_quantile((rank - 0.375) / (all.len() as f64 + 0.25))
    };
    chains
        .iter()
        .map(|c| c.iter().map(score).collect())
        .collect()
}

/// The potential scale reduction of these chains as they stand.
fn r_hat_of(chains: &[Vec<f64>]) -> f64 {
    let n = chains[0].len() as f64;
    let means: Vec<f64> = chains.iter().map(|c| mean(c)).collect();
    let within = chains.iter().map(|c| variance(c)).sum::<f64>() / chains.len() as f64;
    ((n - 1.0) / n + variance(&means) / within).sqrt()
}

/// The effective sample size of these chains as they stand: Geyer's initial monotone sequence over the
/// autocorrelations of all chains together.
fn ess_of(chains: &[Vec<f64>]) -> f64 {
    let (m, n) = (chains.len() as f64, chains[0].len());
    let nf = n as f64;
    let means: Vec<f64> = chains.iter().map(|c| mean(c)).collect();
    // averaged over the chains, with the denominator `n` at every lag
    let autocovariance = |lag: usize| {
        let of = |(c, mu): (&Vec<f64>, &f64)| {
            c.iter()
                .zip(&c[lag..])
                .map(|(a, b)| (a - mu) * (b - mu))
                .sum::<f64>()
                / nf
        };
        chains.iter().zip(&means).map(of).sum::<f64>() / m
    };
    let within = autocovariance(0) * nf / (nf - 1.0);
    let mut total = within * (nf - 1.0) / nf;
    if chains.len() > 1 {
        total += variance(&means);
    }
    if total.is_nan() || total <= 0.0 {
        return f64::NAN;
    }
    let rho = |lag: usize| 1.0 - (within - autocovariance(lag)) / total;

    // sums of neighbours, for as long as they are positive, and never larger than the one before; of the pair
    // at which that ends, the first counts once if it is positive
    let (mut even, mut odd) = (1.0, rho(1));
    let (mut sum, mut least, mut lag) = (0.0, f64::INFINITY, 1);
    while lag + 3 < n && even + odd > 0.0 {
        least = least.min(even + odd);
        sum += least;
        (even, odd) = (rho(lag + 1), rho(lag + 2));
        lag += 2;
    }
    let tau = -1.0 + 2.0 * sum + even.max(0.0);
    let draws = m * nf;
    // chains that alternate can be worth more than their draws, but no more than this
    draws / tau.max(1.0 / draws.log10())
}

/// Split R-hat of the raw draws.
///
/// Each chain is halved, so one chain is enough to see a drift. For most uses
/// [`rank_normalized_r_hat`] is the better question.
pub fn split_r_hat<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    checked(chains).map_or(f64::NAN, |c| r_hat_of(&halves(&c)))
}

/// Rank-normalized split R-hat: the larger of that of the draws' ranks and that of the ranks of their
/// distances from the median.
///
/// The first sees chains in different places, the second chains of different
/// spread. Infinite when each half-chain stands still at its own value.
pub fn rank_normalized_r_hat<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    let Some(chains) = checked(chains) else {
        return f64::NAN;
    };
    let split = halves(&chains);
    let median = quantile_of(&sorted(pooled(&split)), 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|c| c.iter().map(|x| (x - median).abs()).collect())
        .collect();
    let bulk = r_hat_of(&rank_normalized(&split));
    let tail = r_hat_of(&rank_normalized(&folded));
    // draws that are all as far from the median as each other have no spread to compare, and `max` passes over
    // that NaN; the draws themselves must have moved
    if bulk.is_nan() {
        bulk
    } else {
        bulk.max(tail)
    }
}

/// The effective sample size in the bulk of the distribution: that of the draws' normalized ranks.
pub fn ess_bulk<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    checked(chains).map_or(f64::NAN, |c| ess_of(&rank_normalized(&halves(&c))))
}

/// The effective sample size in the tails: the smaller of those of the 5% and the 95% quantile.
///
/// Of a quantity with few values one of these can be its largest value, where
/// there is nothing to count; the other then stands alone.
pub fn ess_tail<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    ess_quantile(chains, 0.05).min(ess_quantile(chains, 0.95))
}

/// The effective sample size for the mean.
pub fn ess_mean<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    checked(chains).map_or(f64::NAN, |c| ess_of(&halves(&c)))
}

/// The effective sample size for the quantile at `p`, that of "the draw is no larger than it".
///
/// NaN when `p` is not within 0 and 1, or when no draw is larger.
pub fn ess_quantile<C: AsRef<[f64]>>(chains: &[C], p: f64) -> f64 {
    let Some(chains) = checked(chains).filter(|_| (0.0..=1.0).contains(&p)) else {
        return f64::NAN;
    };
    let q = quantile_of(&sorted(pooled(&chains)), p);
    let below: Vec<Vec<f64>> = halves(&chains)
        .iter()
        .map(|c| c.iter().map(|x| f64::from(*x <= q)).collect())
        .collect();
    ess_of(&below)
}

/// The Monte Carlo standard error of the mean: the draws' standard deviation over the square root of
/// [`ess_mean`].
///
/// It means nothing for a distribution without a variance.
pub fn mcse_mean<C: AsRef<[f64]>>(chains: &[C]) -> f64 {
    checked(chains).map_or(f64::NAN, |c| {
        (variance(&pooled(&c)) / ess_of(&halves(&c))).sqrt()
    })
}

/// The Monte Carlo standard error of the quantile at `p`: half the width of a 68% interval for it, between
/// two of the draws.
pub fn mcse_quantile<C: AsRef<[f64]>>(chains: &[C], p: f64) -> f64 {
    let ess = ess_quantile(chains, p);
    if ess.is_nan() {
        return f64::NAN;
    }
    let all = sorted(pooled(chains));
    let share = Beta::new(ess * p + 1.0, ess * (1.0 - p) + 1.0).expect("both are at least 1");
    let at = |q: f64| share.quantile(q).expect("q is a probability") * all.len() as f64 - 1.0;
    let (low, high) = (at(0.1586553), at(0.8413447));
    let last = (all.len() - 1) as f64;
    0.5 * (all[high.min(last).ceil() as usize] - all[low.max(0.0).floor() as usize])
}
