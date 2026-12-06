//! `enumerate_posterior`: exact inference for models whose sample sites all
//! have finite support, against posteriors worked out by hand.

use fugue::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-12 * want.abs().max(1.0)
}

/// A finite distribution on `i64` given by its values and their
/// probabilities. `claimed` is the support size it reports: the length of
/// `values` for a correct implementation, more for one that breaks the
/// listing contract.
#[derive(Clone)]
struct Listed {
    values: Vec<(i64, f64)>,
    claimed: u64,
}

impl Listed {
    fn new(values: Vec<(i64, f64)>) -> Self {
        let claimed = values.len() as u64;
        Listed { values, claimed }
    }
}

impl Distribution<i64> for Listed {
    fn sample(&self, _rng: &mut dyn rand::RngCore) -> i64 {
        unreachable!("enumeration never samples a site")
    }
    fn log_prob(&self, x: &i64) -> f64 {
        self.values
            .iter()
            .find(|(value, _)| value == x)
            .map_or(f64::NEG_INFINITY, |(_, p)| p.ln())
    }
    fn clone_box(&self) -> Box<dyn Distribution<i64>> {
        Box::new(self.clone())
    }
    fn support_size(&self) -> Option<u64> {
        Some(self.claimed)
    }
    fn support_value(&self, index: u64) -> Option<i64> {
        let index = usize::try_from(index).ok()?;
        self.values.get(index).map(|(value, _)| *value)
    }
}

// --- hand-computed posteriors -----------------------------------------------------

#[test]
fn a_prior_alone_enumerates_to_itself() {
    let probs = vec![0.1, 0.2, 0.3, 0.4];
    let model = {
        let probs = probs.clone();
        move || sample(addr!("z"), Categorical::new(probs.clone()).unwrap())
    };
    let exact = enumerate_posterior(model, 100).unwrap();
    assert_eq!(exact.len(), 4);
    assert!(!exact.is_empty());
    // No observation: the evidence is 1 and the posterior is the prior.
    assert!(exact.log_evidence().abs() < 1e-12);
    let posterior = exact.posterior();
    for (i, &p) in probs.iter().enumerate() {
        assert!(close(posterior[&i], p), "P(z = {i})");
    }
    // In enumeration order, with the trace of each run.
    for (i, a) in exact.assignments().iter().enumerate() {
        assert_eq!(*a.value(), i);
        assert!(close(a.probability(), probs[i]));
        assert!(close(a.log_weight(), probs[i].ln()));
        assert_eq!(a.trace().choices[&addr!("z")].value, ChoiceValue::Usize(i));
        assert!(close(a.trace().log_prior, probs[i].ln()));
    }
}

#[test]
fn bayes_rule_for_a_diagnostic_test() {
    // Prevalence 1%, sensitivity 95%, false-positive rate 8%; the test is positive.
    let model = || {
        sample(addr!("ill"), Bernoulli::new(0.01).unwrap()).bind(|ill| {
            let positive = if ill { 0.95 } else { 0.08 };
            observe(addr!("test"), Bernoulli::new(positive).unwrap(), true).map(move |_| ill)
        })
    };
    let exact = enumerate_posterior(model, 10).unwrap();
    let evidence: f64 = 0.01 * 0.95 + 0.99 * 0.08;
    assert!(close(exact.log_evidence(), evidence.ln()));
    assert!(close(
        exact.probability_that(|&ill| ill),
        0.01 * 0.95 / evidence
    ));
    let posterior = exact.posterior();
    assert!(close(posterior[&true] + posterior[&false], 1.0));
    assert!(close(posterior[&false], 0.99 * 0.08 / evidence));
}

#[test]
fn a_binomial_count_observed_through_a_second_stage() {
    // k ~ Binomial(4, 0.3); then 2 successes out of k + 1 trials at rate 0.5.
    // Posterior ∝ C(4, k)·0.3ᵏ·0.7⁴⁻ᵏ · C(k + 1, 2)·0.5ᵏ⁺¹.
    let model = || {
        sample(addr!("k"), Binomial::new(4, 0.3).unwrap())
            .bind(|k| observe(addr!("y"), Binomial::new(k + 1, 0.5).unwrap(), 2u64).map(move |_| k))
    };
    let exact = enumerate_posterior(model, 100).unwrap();
    let choose = |n: u64, r: u64| (0..r).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64);
    let weight = |k: u64| {
        let prior = choose(4, k) * 0.3f64.powi(k as i32) * 0.7f64.powi(4 - k as i32);
        let likelihood = if k + 1 >= 2 {
            choose(k + 1, 2) * 0.5f64.powi(k as i32 + 1)
        } else {
            0.0
        };
        prior * likelihood
    };
    let evidence: f64 = (0..=4).map(weight).sum();
    assert!(close(exact.log_evidence(), evidence.ln()));
    let posterior = exact.posterior();
    // k = 0 gives one trial, which cannot produce 2 successes: it is dropped.
    assert!(!posterior.contains_key(&0));
    assert_eq!(exact.len(), 4);
    for k in 1..=4u64 {
        assert!(close(posterior[&k], weight(k) / evidence), "P(k = {k})");
    }
    let mean: f64 = (1..=4).map(|k| k as f64 * weight(k)).sum::<f64>() / evidence;
    assert!(close(exact.expectation(|&k| k as f64), mean));
}

#[test]
fn a_hidden_markov_chain_matches_the_forward_algorithm() {
    // Three hidden binary states with sticky transitions and noisy emissions.
    let stay = 0.8;
    let emit = |state: bool| if state { 0.9 } else { 0.25 };
    let observations = [true, true, false];
    let model = move || {
        sample(addr!("s", 0), Bernoulli::new(0.5).unwrap()).bind(move |s0| {
            observe(
                addr!("y", 0),
                Bernoulli::new(emit(s0)).unwrap(),
                observations[0],
            )
            .bind(move |_| {
                let p1 = if s0 { stay } else { 1.0 - stay };
                sample(addr!("s", 1), Bernoulli::new(p1).unwrap()).bind(move |s1| {
                    observe(
                        addr!("y", 1),
                        Bernoulli::new(emit(s1)).unwrap(),
                        observations[1],
                    )
                    .bind(move |_| {
                        let p2 = if s1 { stay } else { 1.0 - stay };
                        sample(addr!("s", 2), Bernoulli::new(p2).unwrap()).bind(move |s2| {
                            observe(
                                addr!("y", 2),
                                Bernoulli::new(emit(s2)).unwrap(),
                                observations[2],
                            )
                            .map(move |_| [s0, s1, s2])
                        })
                    })
                })
            })
        })
    };
    let exact = enumerate_posterior(model, 100).unwrap();
    assert_eq!(exact.len(), 8);

    // Forward algorithm, by hand: alpha[state] after each observation.
    let likelihood = |state: bool, seen: bool| if seen { emit(state) } else { 1.0 - emit(state) };
    let mut alpha = [
        0.5 * likelihood(false, observations[0]),
        0.5 * likelihood(true, observations[0]),
    ];
    for &seen in &observations[1..] {
        let to_false = alpha[0] * stay + alpha[1] * (1.0 - stay);
        let to_true = alpha[0] * (1.0 - stay) + alpha[1] * stay;
        alpha = [
            to_false * likelihood(false, seen),
            to_true * likelihood(true, seen),
        ];
    }
    let evidence = alpha[0] + alpha[1];
    assert!(close(exact.log_evidence(), evidence.ln()));
    // The filtered distribution of the last state.
    assert!(close(exact.probability_that(|s| s[2]), alpha[1] / evidence));
    // The marginal of the last state via posterior_by sums to one.
    let last = exact.posterior_by(|s| s[2]);
    assert!(close(last[&true] + last[&false], 1.0));
    assert!(close(last[&true], alpha[1] / evidence));
    // Assignments come out in lexicographic order, false before true.
    let order: Vec<[bool; 3]> = exact.assignments().iter().map(|a| *a.value()).collect();
    assert_eq!(order[0], [false, false, false]);
    assert_eq!(order[1], [false, false, true]);
    assert_eq!(order[7], [true, true, true]);
}

#[test]
fn factors_and_continuous_observations_weigh_assignments() {
    // A discrete mean with a continuous likelihood and a soft constraint.
    let data = [0.9, 1.4, 0.2];
    let model = move || {
        sample(addr!("mu"), DiscreteUniform::new(-1, 2).unwrap()).bind(move |mu| {
            let likelihood = data.iter().enumerate().fold(pure(()), |m, (i, &y)| {
                m.bind(move |_| observe(addr!("y", i), Normal::new(mu as f64, 1.0).unwrap(), y))
            });
            likelihood.bind(move |_| factor(-0.5 * (mu as f64).abs()).map(move |_| mu))
        })
    };
    let exact = enumerate_posterior(model, 100).unwrap();
    let weight = |mu: i64| {
        let normal = Normal::new(mu as f64, 1.0).unwrap();
        let log_likelihood: f64 = data.iter().map(|y| normal.log_prob(y)).sum();
        (0.25f64.ln() + log_likelihood - 0.5 * (mu as f64).abs()).exp()
    };
    let evidence: f64 = (-1..=2).map(weight).sum();
    assert!(close(exact.log_evidence(), evidence.ln()));
    let posterior = exact.posterior();
    for mu in -1..=2i64 {
        assert!(close(posterior[&mu], weight(mu) / evidence), "P(mu = {mu})");
    }
    // The trace separates the three parts of the weight.
    let at_one = exact
        .assignments()
        .iter()
        .find(|a| *a.value() == 1)
        .unwrap();
    assert!(close(at_one.trace().log_prior, 0.25f64.ln()));
    assert!(close(at_one.trace().log_factors, -0.5));
    assert!(close(at_one.log_weight(), weight(1).ln()));
}

#[test]
fn an_addressed_factor_is_scored_as_a_factor() {
    // The same soft constraint, once anonymous and once with an address.
    let weights = [-0.3, -1.2, -2.0];
    let plain = move || {
        sample(addr!("k"), Categorical::uniform(3).unwrap())
            .bind(move |k| factor(weights[k]).map(move |_| k))
    };
    let addressed = move || {
        sample(addr!("k"), Categorical::uniform(3).unwrap())
            .bind(move |k| factor_at(addr!("constraint"), weights[k]).map(move |_| k))
    };
    let want = enumerate_posterior(plain, 10).unwrap();
    let got = enumerate_posterior(addressed, 10).unwrap();
    assert_eq!(got.log_evidence(), want.log_evidence());
    assert_eq!(got.posterior(), want.posterior());
    // The weight is filed under the trace's factors, as `run` files it, and
    // not under its likelihood.
    for (a, w) in got.assignments().iter().zip(want.assignments()) {
        assert_eq!(a.trace().log_factors, weights[*a.value()]);
        assert_eq!(a.trace().log_likelihood, 0.0);
        assert_eq!(a.trace().log_factors, w.trace().log_factors);
        assert_eq!(a.log_weight(), w.log_weight());
    }

    // An addressed factor of weight zero drops its branch.
    let gated = || {
        sample(addr!("coin"), Bernoulli::new(0.5).unwrap()).bind(|heads| {
            let logw = if heads { 0.0 } else { f64::NEG_INFINITY };
            factor_at(addr!("gate"), logw).map(move |_| heads)
        })
    };
    let exact = enumerate_posterior(gated, 10).unwrap();
    assert_eq!(exact.len(), 1);
    assert!(*exact.assignments()[0].value());
    assert!(close(exact.log_evidence(), 0.5f64.ln()));
}

#[test]
fn observed_categories_and_signed_counts_weigh_assignments() {
    // Which bag a marble came from, given its colour (an observed usize).
    // P(second bag | colour 2) = 0.3·0.6 / (0.3·0.6 + 0.7·0.1) = 0.72.
    let bags = || {
        sample(addr!("second"), Bernoulli::new(0.3).unwrap()).bind(|second| {
            let colours = if second {
                vec![0.1, 0.3, 0.6]
            } else {
                vec![0.7, 0.2, 0.1]
            };
            observe(addr!("colour"), Categorical::new(colours).unwrap(), 2usize)
                .map(move |_| second)
        })
    };
    let exact = enumerate_posterior(bags, 10).unwrap();
    assert!(close(exact.log_evidence(), 0.25f64.ln()));
    assert!(close(exact.probability_that(|&second| second), 0.72));

    // Which die was rolled, a d4 or a d6, given two rolls (observed i64s).
    // P(d6 | 3, 4) = ½·(1/6)² / (½·(1/6)² + ½·(1/4)²) = 4/13.
    let dice = |rolls: [i64; 2]| {
        move || {
            sample(addr!("d6"), Bernoulli::new(0.5).unwrap()).bind(move |d6| {
                let die = DiscreteUniform::new(1, if d6 { 6 } else { 4 }).unwrap();
                observe(addr!("roll", 0), die, rolls[0])
                    .bind(move |_| observe(addr!("roll", 1), die, rolls[1]))
                    .map(move |_| d6)
            })
        }
    };
    let exact = enumerate_posterior(dice([3, 4]), 10).unwrap();
    let evidence: f64 = 0.5 / 36.0 + 0.5 / 16.0;
    assert!(close(exact.log_evidence(), evidence.ln()));
    assert!(close(exact.probability_that(|&d6| d6), 4.0 / 13.0));
    assert!(close(
        exact.assignments()[1].trace().log_likelihood,
        2.0 * (1.0f64 / 6.0).ln()
    ));
    // A 5 is off the d4's support: only the d6 is left.
    let exact = enumerate_posterior(dice([3, 5]), 10).unwrap();
    assert_eq!(exact.len(), 1);
    assert!(close(exact.posterior()[&true], 1.0));
    assert!(close(exact.log_evidence(), (0.5f64 / 36.0).ln()));
}

#[test]
fn branching_models_enumerate_each_path() {
    // The second site exists only on one branch, with a support that
    // depends on the first.
    let model = || {
        sample(
            addr!("kind"),
            Categorical::new(vec![0.5, 0.3, 0.2]).unwrap(),
        )
        .bind(|kind| {
            if kind == 0 {
                pure((kind, 0i64))
            } else {
                sample(
                    addr!("level"),
                    DiscreteUniform::new(1, kind as i64 + 1).unwrap(),
                )
                .map(move |level| (kind, level))
            }
        })
    };
    let exact = enumerate_posterior(model, 100).unwrap();
    // 1 + 2 + 3 leaves.
    assert_eq!(exact.len(), 6);
    let posterior = exact.posterior();
    assert!(close(posterior[&(0, 0)], 0.5));
    assert!(close(posterior[&(1, 1)], 0.15));
    assert!(close(posterior[&(1, 2)], 0.15));
    assert!(close(posterior[&(2, 3)], 0.2 / 3.0));
    assert!(close(posterior.values().sum::<f64>(), 1.0));
    // Only the branch that has the site records it.
    let first = &exact.assignments()[0];
    assert_eq!(first.trace().choices.len(), 1);
    assert_eq!(exact.assignments()[5].trace().choices.len(), 2);
}

#[test]
fn zero_probability_values_are_skipped_and_never_run() {
    // The continuation would panic on the value that has no mass.
    let model = || {
        sample(addr!("z"), Categorical::new(vec![0.25, 0.0, 0.75]).unwrap()).map(|z| {
            assert_ne!(z, 1, "a value of probability zero reached the model");
            z
        })
    };
    let exact = enumerate_posterior(model, 10).unwrap();
    assert_eq!(exact.len(), 2);
    assert!(close(exact.posterior()[&2], 0.75));

    // A degenerate Binomial lists five values and has one.
    let certain = || sample(addr!("k"), Binomial::new(4, 1.0).unwrap());
    let exact = enumerate_posterior(certain, 10).unwrap();
    assert_eq!(exact.len(), 1);
    assert_eq!(*exact.assignments()[0].value(), 4);

    // An assignment ruled out by an observation stops there: the code after
    // the observation does not run for it.
    let pruned = || {
        sample(addr!("a"), Bernoulli::new(0.5).unwrap()).bind(|a| {
            observe(
                addr!("seen"),
                Bernoulli::new(if a { 1.0 } else { 0.0 }).unwrap(),
                true,
            )
            .map(move |_| {
                assert!(a, "the ruled-out branch kept running");
                a
            })
        })
    };
    let exact = enumerate_posterior(pruned, 10).unwrap();
    assert_eq!(exact.len(), 1);
    assert!(close(exact.log_evidence(), 0.5f64.ln()));
}

#[test]
fn a_site_with_no_value_of_positive_probability_drops_its_branch() {
    // On heads the model reaches a site with an empty support, or one whose
    // listed values all have probability zero: that branch has weight zero,
    // and the posterior is all on tails.
    for dead_end in [Listed::new(vec![]), Listed::new(vec![(1, 0.0), (2, 0.0)])] {
        let model = {
            let dead_end = dead_end.clone();
            move || {
                let dead_end = dead_end.clone();
                sample(addr!("coin"), Bernoulli::new(0.4).unwrap()).bind(move |heads| {
                    if heads {
                        sample(addr!("value"), dead_end)
                    } else {
                        pure(0)
                    }
                })
            }
        };
        let exact = enumerate_posterior(model, 10).unwrap();
        assert_eq!(exact.len(), 1);
        assert!(close(exact.posterior()[&0], 1.0));
        assert!(close(exact.log_evidence(), 0.6f64.ln()));
        assert_eq!(exact.assignments()[0].trace().choices.len(), 1);

        // Reached on every path, it leaves nothing to normalize.
        let always = move || sample(addr!("value"), dead_end.clone());
        assert_eq!(
            enumerate_posterior(always, 10).unwrap_err(),
            EnumerationError::ZeroEvidence
        );
    }
}

#[test]
fn posterior_agrees_with_a_sampler() {
    // The same model by exact enumeration and by weighted prior sampling.
    let model = || {
        sample(addr!("n"), Binomial::new(6, 0.4).unwrap()).bind(|n| {
            sample(addr!("flag"), Bernoulli::new(0.3).unwrap()).bind(move |flag| {
                let rate = if flag {
                    0.2 + 0.1 * n as f64
                } else {
                    0.9 - 0.1 * n as f64
                };
                observe(addr!("y"), Bernoulli::new(rate).unwrap(), true).map(move |_| (n, flag))
            })
        })
    };
    let exact = enumerate_posterior(model, 1_000).unwrap();
    assert_eq!(exact.len(), 14);

    let mut rng = StdRng::seed_from_u64(7);
    let draws = 200_000;
    let (mut total, mut flagged, mut mean_n) = (0.0, 0.0, 0.0);
    for _ in 0..draws {
        let ((n, flag), trace) = runtime::handler::run(
            runtime::interpreters::PriorHandler {
                rng: &mut rng,
                trace: runtime::trace::Trace::default(),
            },
            model(),
        );
        let weight = trace.log_likelihood.exp();
        total += weight;
        flagged += if flag { weight } else { 0.0 };
        mean_n += weight * n as f64;
    }
    assert!((total / draws as f64 - exact.log_evidence().exp()).abs() < 5e-3);
    assert!((flagged / total - exact.probability_that(|&(_, flag)| flag)).abs() < 5e-3);
    assert!((mean_n / total - exact.expectation(|&(n, _)| n as f64)).abs() < 2e-2);
}

// --- refusals -------------------------------------------------------------------------

#[test]
fn continuous_and_unbounded_sites_are_refused_with_their_address() {
    let continuous = || {
        sample(addr!("coin"), Bernoulli::new(0.5).unwrap())
            .bind(|_| sample(addr!("x"), Normal::new(0.0, 1.0).unwrap()))
    };
    match enumerate_posterior(continuous, 100) {
        Err(EnumerationError::InfiniteSupport { address }) => assert_eq!(address, addr!("x")),
        other => panic!("expected InfiniteSupport, got {:?}", other.map(|e| e.len())),
    }
    let unbounded = || sample(addr!("count"), Poisson::new(2.0).unwrap());
    let error = enumerate_posterior(unbounded, 100).unwrap_err();
    assert_eq!(
        error,
        EnumerationError::InfiniteSupport {
            address: addr!("count")
        }
    );
    assert!(error.to_string().contains("count"));
    let _: &dyn std::error::Error = &error;

    // A continuous site that is only reached on some paths is still refused.
    let sometimes = || {
        sample(addr!("coin"), Bernoulli::new(0.5).unwrap()).bind(|heads| {
            if heads {
                sample(addr!("x"), Uniform::new(0.0, 1.0).unwrap()).map(|x| x > 0.5)
            } else {
                pure(false)
            }
        })
    };
    assert!(matches!(
        enumerate_posterior(sometimes, 100),
        Err(EnumerationError::InfiniteSupport { .. })
    ));

    // Continuous observations are fine: they are not enumerated.
    let observed = || {
        sample(addr!("coin"), Bernoulli::new(0.5).unwrap()).bind(|heads| {
            observe(
                addr!("y"),
                Normal::new(if heads { 1.0 } else { -1.0 }, 1.0).unwrap(),
                0.3,
            )
            .map(move |_| heads)
        })
    };
    assert!(enumerate_posterior(observed, 100).is_ok());
}

#[test]
fn a_distribution_that_lists_fewer_values_than_it_claims_is_refused() {
    // It promises three values and lists two: its support is not listed, so
    // the site is refused rather than enumerated short.
    let broken = || {
        sample(
            addr!("site"),
            Listed {
                values: vec![(1, 0.5), (2, 0.5)],
                claimed: 3,
            },
        )
    };
    assert_eq!(
        enumerate_posterior(broken, 10).unwrap_err(),
        EnumerationError::InfiniteSupport {
            address: addr!("site")
        }
    );
    // The same values, listed honestly, enumerate.
    let honest = || sample(addr!("site"), Listed::new(vec![(1, 0.5), (2, 0.5)]));
    assert!(close(
        enumerate_posterior(honest, 10).unwrap().posterior()[&2],
        0.5
    ));
}

#[test]
fn the_number_of_assignments_is_capped() {
    // Ten fair coins: 1024 assignments.
    fn coins(i: usize, heads: u32) -> Model<u32> {
        if i == 10 {
            pure(heads)
        } else {
            sample(addr!("coin", i), Bernoulli::new(0.5).unwrap())
                .bind(move |h| coins(i + 1, heads + h as u32))
        }
    }
    let exact = enumerate_posterior(|| coins(0, 0), 1024).unwrap();
    assert_eq!(exact.len(), 1024);
    // Binomial(10, ½): P(5 heads) = 252/1024.
    assert!(close(exact.posterior()[&5], 252.0 / 1024.0));

    let error = enumerate_posterior(|| coins(0, 0), 1023).unwrap_err();
    assert_eq!(error, EnumerationError::TooManyAssignments { limit: 1023 });
    assert!(error.to_string().contains("more than 1023 assignments"));
    assert_eq!(
        enumerate_posterior(|| coins(0, 0), 0).unwrap_err(),
        EnumerationError::TooManyAssignments { limit: 0 }
    );

    // One site with more values than the cap is refused before it is walked,
    // even when its support is astronomically large.
    let wide = || sample(addr!("k"), Binomial::new(u64::MAX, 0.5).unwrap());
    assert_eq!(
        enumerate_posterior(wide, 1_000).unwrap_err(),
        EnumerationError::TooManyAssignments { limit: 1_000 }
    );
    let everything = || {
        sample(
            addr!("i"),
            DiscreteUniform::new(i64::MIN, i64::MAX).unwrap(),
        )
    };
    assert!(matches!(
        enumerate_posterior(everything, 1_000),
        Err(EnumerationError::TooManyAssignments { limit: 1_000 })
    ));
    let die = || sample(addr!("die"), DiscreteUniform::new(1, 6).unwrap());
    assert!(enumerate_posterior(die, 6).is_ok());
    assert!(enumerate_posterior(die, 5).is_err());
}

#[test]
fn zero_and_infinite_evidence_are_errors() {
    let impossible = || {
        sample(addr!("a"), Bernoulli::new(0.5).unwrap())
            .bind(|a| factor(f64::NEG_INFINITY).map(move |_| a))
    };
    let error = enumerate_posterior(impossible, 10).unwrap_err();
    assert_eq!(error, EnumerationError::ZeroEvidence);
    assert!(error.to_string().contains("the evidence is zero"));

    // A NaN weight is an invalid term and counts as zero.
    let invalid = || {
        sample(addr!("a"), Bernoulli::new(0.5).unwrap()).bind(|a| factor(f64::NAN).map(move |_| a))
    };
    assert_eq!(
        enumerate_posterior(invalid, 10).unwrap_err(),
        EnumerationError::ZeroEvidence
    );

    let infinite = || {
        sample(addr!("a"), Bernoulli::new(0.5).unwrap())
            .bind(|a| factor(f64::INFINITY).map(move |_| a))
    };
    let error = enumerate_posterior(infinite, 10).unwrap_err();
    assert_eq!(error, EnumerationError::InfiniteWeight);
    assert!(error.to_string().contains("infinite weight"));
}

#[test]
fn a_reused_sample_address_is_an_error() {
    let model = || {
        sample(addr!("x"), Bernoulli::new(0.5).unwrap())
            .bind(|a| sample(addr!("x"), Bernoulli::new(0.5).unwrap()).map(move |b| (a, b)))
    };
    let error = enumerate_posterior(model, 10).unwrap_err();
    assert_eq!(
        error,
        EnumerationError::DuplicateAddress {
            address: addr!("x")
        }
    );
    assert!(error.to_string().contains("`x` is used twice"));
}

#[test]
fn a_model_that_changes_between_runs_is_reported() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = AtomicUsize::new(0);
    // The first site's address depends on how often the closure has run.
    let model = || {
        let run = calls.fetch_add(1, Ordering::SeqCst);
        sample(addr!("first", run.min(1)), Bernoulli::new(0.5).unwrap())
            .bind(|a| sample(addr!("second"), Bernoulli::new(0.5).unwrap()).map(move |b| (a, b)))
    };
    let error = enumerate_posterior(model, 10).unwrap_err();
    assert_eq!(
        error,
        EnumerationError::NotDeterministic {
            expected: addr!("first", 0),
            found: Some(addr!("first", 1)),
        }
    );
    let message = error.to_string();
    assert!(message.contains(&format!("expected sample site `{}`", addr!("first", 0))));
    assert!(message.contains(&format!("reached `{}`", addr!("first", 1))));

    // The first run lists three values for the site; later runs list one, so
    // the second run cannot replay the value its path records.
    let calls = AtomicUsize::new(0);
    let shrinking = || {
        let probs = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            vec![0.2, 0.3, 0.5]
        } else {
            vec![1.0]
        };
        sample(addr!("z"), Categorical::new(probs).unwrap())
    };
    match enumerate_posterior(shrinking, 10) {
        Err(EnumerationError::NotDeterministic { expected, .. }) => {
            assert_eq!(expected, addr!("z"));
        }
        other => panic!(
            "expected NotDeterministic, got {:?}",
            other.map(|e| e.len())
        ),
    }

    // The first run gives both values of the site positive probability;
    // later runs give the second value none, so the value the path records
    // for the second run is no longer possible. Dropping that branch would
    // return one assignment with evidence 0.5 for a model that has no fixed
    // meaning.
    let calls = AtomicUsize::new(0);
    let reweighting = || {
        let p = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            0.5
        } else {
            0.0
        };
        sample(addr!("a"), Bernoulli::new(p).unwrap())
    };
    match enumerate_posterior(reweighting, 10) {
        Err(error) => assert_eq!(
            error,
            EnumerationError::NotDeterministic {
                expected: addr!("a"),
                found: Some(addr!("a")),
            }
        ),
        Ok(posterior) => panic!(
            "expected NotDeterministic, got {} assignments",
            posterior.len()
        ),
    }

    // Later runs end after the first site, before the second one the path
    // records.
    let calls = AtomicUsize::new(0);
    let shortening = || {
        let first = calls.fetch_add(1, Ordering::SeqCst) == 0;
        sample(addr!("a"), Bernoulli::new(0.5).unwrap()).bind(move |a| {
            if first {
                sample(addr!("b"), Bernoulli::new(0.5).unwrap()).map(move |b| a && b)
            } else {
                pure(a)
            }
        })
    };
    let error = enumerate_posterior(shortening, 10).unwrap_err();
    assert_eq!(
        error,
        EnumerationError::NotDeterministic {
            expected: addr!("b"),
            found: None,
        }
    );
    assert!(error
        .to_string()
        .contains("expected sample site `b`, but the run ended"));
}

// --- listing a support -------------------------------------------------------------------

#[test]
fn finite_supports_are_listed_in_order_and_sum_to_one() {
    fn total_mass<T>(dist: &dyn Distribution<T>) -> f64 {
        let size = dist.support_size().expect("finite support");
        assert!(dist.support_value(size).is_none());
        (0..size)
            .map(|i| dist.log_prob(&dist.support_value(i).unwrap()).exp())
            .sum()
    }
    assert!(close(total_mass(&Bernoulli::new(0.3).unwrap()), 1.0));
    assert!(close(
        total_mass(&Categorical::new(vec![0.2, 0.0, 0.5, 0.3]).unwrap()),
        1.0
    ));
    assert!(close(total_mass(&Binomial::new(25, 0.37).unwrap()), 1.0));
    assert!(close(total_mass(&Binomial::new(0, 0.37).unwrap()), 1.0));
    assert!(close(
        total_mass(&DiscreteUniform::new(-3, 9).unwrap()),
        1.0
    ));
    assert!(close(
        total_mass(&DiscreteUniform::new(i64::MAX - 2, i64::MAX).unwrap()),
        1.0
    ));

    let categorical = Categorical::new(vec![0.2, 0.5, 0.3]).unwrap();
    assert_eq!(
        (0..4)
            .map(|i| categorical.support_value(i))
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2), None]
    );
    let range = DiscreteUniform::new(i64::MIN, i64::MIN + 1).unwrap();
    assert_eq!(range.support_size(), Some(2));
    assert_eq!(range.support_value(1), Some(i64::MIN + 1));
    assert_eq!(range.support_value(2), None);

    // The two supports larger than u64 saturate rather than wrap.
    assert_eq!(
        Binomial::new(u64::MAX, 0.5).unwrap().support_size(),
        Some(u64::MAX)
    );
    assert_eq!(
        Binomial::new(u64::MAX, 0.5)
            .unwrap()
            .support_value(u64::MAX),
        Some(u64::MAX)
    );
    let full = DiscreteUniform::new(i64::MIN, i64::MAX).unwrap();
    assert_eq!(full.support_size(), Some(u64::MAX));
    assert_eq!(full.support_value(u64::MAX), Some(i64::MAX));

    // Continuous and unbounded distributions list nothing.
    assert_eq!(Normal::new(0.0, 1.0).unwrap().support_size(), None);
    assert_eq!(Normal::new(0.0, 1.0).unwrap().support_value(0), None);
    assert_eq!(Poisson::new(1.0).unwrap().support_size(), None);
    assert_eq!(Beta::new(1.0, 1.0).unwrap().support_size(), None);
}

#[test]
fn wrappers_and_custom_distributions_are_enumerable() {
    // WithMeta forwards the support of what it wraps.
    let tagged = WithMeta::new(Categorical::new(vec![0.6, 0.4]).unwrap(), "choice");
    assert_eq!(tagged.support_size(), Some(2));
    assert_eq!(tagged.support_value(1), Some(1));
    let model = || {
        sample(
            addr!("z"),
            WithMeta::new(Categorical::new(vec![0.6, 0.4]).unwrap(), "choice"),
        )
    };
    assert!(close(
        enumerate_posterior(model, 10).unwrap().posterior()[&1],
        0.4
    ));

    // A distribution defined outside the crate opts in with two methods; one
    // that does not is refused.
    #[derive(Clone)]
    struct Parity {
        listed: bool,
    }
    impl Distribution<f64> for Parity {
        fn sample(&self, rng: &mut dyn rand::RngCore) -> f64 {
            if rng.next_u32() < u32::MAX / 4 {
                -1.0
            } else {
                1.0
            }
        }
        fn log_prob(&self, x: &f64) -> f64 {
            if *x == -1.0 {
                0.25f64.ln()
            } else if *x == 1.0 {
                0.75f64.ln()
            } else {
                f64::NEG_INFINITY
            }
        }
        fn clone_box(&self) -> Box<dyn Distribution<f64>> {
            Box::new(self.clone())
        }
        fn support_size(&self) -> Option<u64> {
            self.listed.then_some(2)
        }
        fn support_value(&self, index: u64) -> Option<f64> {
            match (self.listed, index) {
                (true, 0) => Some(-1.0),
                (true, 1) => Some(1.0),
                _ => None,
            }
        }
    }
    let listed = || sample(addr!("sign"), Parity { listed: true });
    let exact = enumerate_posterior(listed, 10).unwrap();
    assert!(close(exact.expectation(|&x| x), 0.5));
    assert!(close(exact.posterior_by(|&x| x > 0.0)[&true], 0.75));
    let unlisted = || sample(addr!("sign"), Parity { listed: false });
    assert!(matches!(
        enumerate_posterior(unlisted, 10),
        Err(EnumerationError::InfiniteSupport { .. })
    ));
}

#[test]
fn a_model_without_sample_sites_has_one_assignment() {
    let exact = enumerate_posterior(|| pure(42), 1).unwrap();
    assert_eq!(exact.len(), 1);
    assert_eq!(exact.log_evidence(), 0.0);
    assert_eq!(
        exact.clone().into_assignments().pop().unwrap().into_value(),
        42
    );
    let weighted = enumerate_posterior(|| factor(-2.0).map(|_| ()), 1).unwrap();
    assert!(close(weighted.log_evidence(), -2.0));
    assert!(close(weighted.assignments()[0].probability(), 1.0));
}

#[test]
fn deep_models_do_not_overflow_the_stack() {
    // 20,000 certain sites in a chain: one assignment, a deep continuation.
    fn chain(i: usize, n: usize) -> Model<usize> {
        if i == n {
            pure(n)
        } else {
            sample(addr!("s", i), Bernoulli::new(1.0).unwrap()).bind(move |_| chain(i + 1, n))
        }
    }
    let exact = enumerate_posterior(|| chain(0, 20_000), 10).unwrap();
    assert_eq!(exact.len(), 1);
    assert_eq!(exact.assignments()[0].trace().choices.len(), 20_000);
}
