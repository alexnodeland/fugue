//! The opt-in check for a repeated observation address:
//! `ObservedAddresses`, `CheckObservations` and
//! `run_with_unique_observations`.

use fugue::runtime::delegate::Delegate;
use fugue::runtime::handler::run;
use fugue::runtime::interpreters::{PriorHandler, ReplayHandler, ScoreGivenTrace};
use fugue::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

/// A model with every kind of site: five sample types, five observation
/// types, an anonymous factor and an addressed one, all at distinct addresses.
fn every_kind_of_site() -> Model<(f64, bool, u64, usize, i64)> {
    sample(addr!("x"), Normal::new(0.0, 1.0).unwrap()).bind(|x| {
        sample(addr!("b"), Bernoulli::new(0.4).unwrap()).bind(move |b| {
            sample(addr!("k"), Poisson::new(3.0).unwrap()).bind(move |k| {
                sample(addr!("c"), Categorical::new(vec![0.2, 0.5, 0.3]).unwrap()).bind(move |c| {
                    sample(addr!("i"), DiscreteUniform::new(-3, 3).unwrap()).bind(move |i| {
                        observe(addr!("obs", "f64"), Normal::new(x, 1.0).unwrap(), 0.3)
                            .bind(|_| {
                                observe(addr!("obs", "bool"), Bernoulli::new(0.7).unwrap(), true)
                            })
                            .bind(|_| {
                                observe(addr!("obs", "u64"), Poisson::new(2.0).unwrap(), 4u64)
                            })
                            .bind(|_| {
                                observe(
                                    addr!("obs", "usize"),
                                    Categorical::new(vec![0.5, 0.5]).unwrap(),
                                    1usize,
                                )
                            })
                            .bind(|_| {
                                observe(
                                    addr!("obs", "i64"),
                                    DiscreteUniform::new(0, 9).unwrap(),
                                    5i64,
                                )
                            })
                            .bind(|_| factor(-0.25))
                            .bind(|_| factor_at(addr!("penalty"), -0.5))
                            .map(move |_| (x, b, k, c, i))
                    })
                })
            })
        })
    })
}

fn assert_same_trace(a: &Trace, b: &Trace) {
    assert_eq!(a.log_prior.to_bits(), b.log_prior.to_bits());
    assert_eq!(a.log_likelihood.to_bits(), b.log_likelihood.to_bits());
    assert_eq!(a.log_factors.to_bits(), b.log_factors.to_bits());
    assert_eq!(a.choices.len(), b.choices.len());
    for (addr, choice) in &a.choices {
        let other = &b.choices[addr];
        assert_eq!(choice.value, other.value, "{addr}");
        assert_eq!(choice.logp.to_bits(), other.logp.to_bits(), "{addr}");
    }
}

// --- a clean model is untouched ---------------------------------------------------

#[test]
fn a_clean_run_is_bit_identical_to_the_unwrapped_run() {
    let mut rng = StdRng::seed_from_u64(11);
    let (plain_value, plain_trace) = run(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        every_kind_of_site(),
    );

    let mut rng = StdRng::seed_from_u64(11);
    let (value, trace) = run_with_unique_observations(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        every_kind_of_site(),
    )
    .expect("every observation address is distinct");
    assert_eq!(value.0.to_bits(), plain_value.0.to_bits());
    assert_eq!(
        (value.1, value.2, value.3, value.4),
        (plain_value.1, plain_value.2, plain_value.3, plain_value.4)
    );
    assert_same_trace(&trace, &plain_trace);

    // The same through the replaying and the scoring handlers.
    let (_, replayed) = run_with_unique_observations(
        ReplayHandler {
            rng: &mut StdRng::seed_from_u64(0),
            base: plain_trace.clone(),
            trace: Trace::default(),
        },
        every_kind_of_site(),
    )
    .unwrap();
    assert_same_trace(&replayed, &plain_trace);
    let (_, scored) = run_with_unique_observations(
        ScoreGivenTrace {
            base: plain_trace.clone(),
            trace: Trace::default(),
        },
        every_kind_of_site(),
    )
    .unwrap();
    assert_same_trace(&scored, &plain_trace);
}

#[test]
fn every_observation_type_is_counted_and_nothing_else() {
    let mut observed = ObservedAddresses::new();
    assert!(observed.is_empty() && observed.is_unique());
    let mut rng = StdRng::seed_from_u64(2);
    run(
        CheckObservations {
            inner: PriorHandler {
                rng: &mut rng,
                trace: Trace::default(),
            },
            observed: &mut observed,
        },
        every_kind_of_site(),
    );
    // Five observations; the five sample sites and two factors are not counted.
    assert_eq!(observed.len(), 5);
    for kind in ["f64", "bool", "u64", "usize", "i64"] {
        assert_eq!(observed.visits(&addr!("obs", kind)), 1, "{kind}");
    }
    assert_eq!(observed.visits(&addr!("x")), 0);
    assert_eq!(observed.visits(&addr!("penalty")), 0);
    assert!(observed.is_unique());
    assert_eq!(observed.first_repeated(), None);
    assert_eq!(observed.repeated().count(), 0);
    assert!(observed.check().is_ok());
}

// --- a repeated observation address is reported ----------------------------------------

#[test]
fn a_repeated_address_is_an_address_conflict_naming_the_site() {
    let model = || {
        sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap()).bind(|mu| {
            observe(addr!("y", 0), Normal::new(mu, 1.0).unwrap(), 0.1)
                .bind(move |_| observe(addr!("y", 1), Normal::new(mu, 1.0).unwrap(), 0.2))
                .bind(move |_| observe(addr!("y", 1), Normal::new(mu, 1.0).unwrap(), 0.3))
                .map(move |_| mu)
        })
    };
    let mut rng = StdRng::seed_from_u64(4);
    let error = run_with_unique_observations(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        model(),
    )
    .unwrap_err();
    assert_eq!(error.code(), ErrorCode::AddressConflict);
    match &error {
        FugueError::ModelError {
            address, reason, ..
        } => {
            assert_eq!(address.as_ref(), Some(&addr!("y", 1)));
            assert!(reason.contains("observed more than once"), "{reason}");
        }
        other => panic!("expected a ModelError, got {other:?}"),
    }
    assert!(error.to_string().contains(&addr!("y", 1).to_string()));

    // The plain run of the same model is unchanged: both visits are scored.
    let mut rng = StdRng::seed_from_u64(4);
    let (mu, trace) = run(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        model(),
    );
    let n = Normal::new(mu, 1.0).unwrap();
    let want = n.log_prob(&0.1) + n.log_prob(&0.2) + n.log_prob(&0.3);
    assert!((trace.log_likelihood - want).abs() < 1e-12);
}

#[test]
fn every_value_type_reports_a_repeat() {
    fn check<A: std::fmt::Debug>(model: Model<A>, repeated: Address) {
        let mut rng = StdRng::seed_from_u64(1);
        let error = run_with_unique_observations(
            PriorHandler {
                rng: &mut rng,
                trace: Trace::default(),
            },
            model,
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::AddressConflict);
        assert!(
            matches!(&error, FugueError::ModelError { address: Some(a), .. } if *a == repeated)
        );
    }
    let twice = |first: Model<()>, second: fn() -> Model<()>| first.bind(move |_| second());
    check(
        twice(
            observe(addr!("f"), Normal::new(0.0, 1.0).unwrap(), 0.0),
            || observe(addr!("f"), Normal::new(0.0, 1.0).unwrap(), 1.0),
        ),
        addr!("f"),
    );
    check(
        twice(
            observe(addr!("b"), Bernoulli::new(0.5).unwrap(), true),
            || observe(addr!("b"), Bernoulli::new(0.5).unwrap(), false),
        ),
        addr!("b"),
    );
    check(
        twice(
            observe(addr!("u"), Poisson::new(1.0).unwrap(), 1u64),
            || observe(addr!("u"), Poisson::new(1.0).unwrap(), 2u64),
        ),
        addr!("u"),
    );
    check(
        twice(
            observe(
                addr!("z"),
                Categorical::new(vec![0.5, 0.5]).unwrap(),
                0usize,
            ),
            || {
                observe(
                    addr!("z"),
                    Categorical::new(vec![0.5, 0.5]).unwrap(),
                    1usize,
                )
            },
        ),
        addr!("z"),
    );
    check(
        twice(
            observe(addr!("i"), DiscreteUniform::new(0, 3).unwrap(), 0i64),
            || observe(addr!("i"), DiscreteUniform::new(0, 3).unwrap(), 3i64),
        ),
        addr!("i"),
    );
    // The same address observed with two different value types is one address.
    check(
        twice(
            observe(addr!("mixed"), Normal::new(0.0, 1.0).unwrap(), 0.0),
            || observe(addr!("mixed"), Bernoulli::new(0.5).unwrap(), true),
        ),
        addr!("mixed"),
    );
}

#[test]
fn the_record_lists_every_repeat_and_the_first_in_program_order() {
    let model = observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.1)
        .bind(|_| observe(addr!("z"), Normal::new(0.0, 1.0).unwrap(), 0.2))
        .bind(|_| observe(addr!("z"), Normal::new(0.0, 1.0).unwrap(), 0.3))
        .bind(|_| observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.4))
        .bind(|_| observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.5))
        .bind(|_| observe(addr!("once"), Normal::new(0.0, 1.0).unwrap(), 0.6));
    let mut observed = ObservedAddresses::new();
    let mut rng = StdRng::seed_from_u64(1);
    let (_, trace) = run(
        CheckObservations {
            inner: PriorHandler {
                rng: &mut rng,
                trace: Trace::default(),
            },
            observed: &mut observed,
        },
        model,
    );
    assert_eq!(observed.len(), 3);
    assert!(!observed.is_unique());
    // `z` repeats first although `a` sorts first.
    assert_eq!(observed.first_repeated(), Some(&addr!("z")));
    let repeats: Vec<(Address, usize)> = observed.repeated().map(|(a, n)| (a.clone(), n)).collect();
    assert_eq!(repeats, vec![(addr!("a"), 3), (addr!("z"), 2)]);
    assert_eq!(observed.visits(&addr!("once")), 1);
    // The wrapper kept the trace of the run: all six observations were scored.
    let n = Normal::new(0.0, 1.0).unwrap();
    let want: f64 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        .iter()
        .map(|y| n.log_prob(y))
        .sum();
    assert!((trace.log_likelihood - want).abs() < 1e-12);

    let error = observed.check().unwrap_err();
    assert!(matches!(&error, FugueError::ModelError { address: Some(a), .. } if *a == addr!("z")));
    let text = format!("{error:?}");
    assert!(
        text.contains("visits") && text.contains("repeated_addresses"),
        "{text}"
    );

    // A record can be reused after `clear`.
    let copy = observed.clone();
    observed.clear();
    assert!(observed.is_empty() && observed.is_unique() && observed.check().is_ok());
    assert_ne!(observed, copy);
    assert_eq!(observed, ObservedAddresses::new());
}

// --- what is deliberately not reported ---------------------------------------------------

#[test]
fn repeated_factors_and_a_shared_sample_address_are_not_reported() {
    // Factors add by design, addressed or not; an observation that shares an
    // address with a sample site is not an observation repeated.
    let model = sample(addr!("theta"), Normal::new(0.0, 1.0).unwrap()).bind(|theta| {
        observe(addr!("theta"), Normal::new(theta, 1.0).unwrap(), 0.2)
            .bind(|_| factor_at(addr!("penalty"), -1.0))
            .bind(|_| factor_at(addr!("penalty"), -2.0))
            .bind(|_| factor(-4.0))
            .bind(|_| factor(-8.0))
    });
    let mut rng = StdRng::seed_from_u64(6);
    let (_, trace) = run_with_unique_observations(
        PriorHandler {
            rng: &mut rng,
            trace: Trace::default(),
        },
        model,
    )
    .expect("no observation address repeats");
    assert_eq!(trace.log_factors, -15.0);
}

#[test]
fn each_run_is_checked_on_its_own() {
    // The same observation address in two runs is not a repeat, and only the
    // branch that runs is counted.
    let model = |twice: bool| {
        sample(
            addr!("coin"),
            Bernoulli::new(if twice { 1.0 } else { 0.0 }).unwrap(),
        )
        .bind(|heads| {
            let first = observe(addr!("y"), Normal::new(0.0, 1.0).unwrap(), 0.5);
            if heads {
                first.bind(|_| observe(addr!("y"), Normal::new(0.0, 1.0).unwrap(), 1.5))
            } else {
                first
            }
        })
    };
    let accepted = |twice: bool| {
        let mut rng = StdRng::seed_from_u64(8);
        run_with_unique_observations(
            PriorHandler {
                rng: &mut rng,
                trace: Trace::default(),
            },
            model(twice),
        )
        .is_ok()
    };
    assert!(accepted(false));
    assert!(accepted(false));
    assert!(!accepted(true));
    assert!(accepted(false));
}

// --- composition with the other wrappers -----------------------------------------------------

#[test]
fn nests_with_site_records_and_delegate_in_either_order() {
    let model = || {
        observe(addr!("y", 0), Normal::new(0.0, 1.0).unwrap(), 0.5)
            .bind(|_| observe(addr!("y", 1), Normal::new(0.0, 1.0).unwrap(), 1.5))
            .bind(|_| factor_at(addr!("penalty"), -0.75))
            .bind(|_| factor(-0.25))
    };
    let n = Normal::new(0.0, 1.0).unwrap();

    // The check outside the recorder: the recorder still gets the factor's address.
    let mut observed = ObservedAddresses::new();
    let mut sites = SiteWeights::new();
    let mut rng = StdRng::seed_from_u64(9);
    run(
        CheckObservations {
            inner: RecordSites {
                inner: PriorHandler {
                    rng: &mut rng,
                    trace: Trace::default(),
                },
                sites: &mut sites,
            },
            observed: &mut observed,
        },
        model(),
    );
    assert!(observed.check().is_ok());
    assert_eq!(observed.len(), 2);
    assert_eq!(sites.factor(&addr!("penalty")), Some(-0.75));
    assert_eq!(sites.unaddressed_factors(), -0.25);
    assert_eq!(sites.observation(&addr!("y", 1)), Some(n.log_prob(&1.5)));

    // The recorder outside the check, through `run_recorded`, inside a `Delegate`.
    let mut observed = ObservedAddresses::new();
    let mut rng = StdRng::seed_from_u64(9);
    let (_, trace, sites) = run_recorded(
        Delegate::new(CheckObservations {
            inner: PriorHandler {
                rng: &mut rng,
                trace: Trace::default(),
            },
            observed: &mut observed,
        }),
        model(),
    );
    assert!(observed.is_unique());
    assert_eq!(observed.len(), 2);
    assert_eq!(sites.factor(&addr!("penalty")), Some(-0.75));
    assert_eq!(trace.log_factors, -1.0);
    assert!((trace.log_likelihood - (n.log_prob(&0.5) + n.log_prob(&1.5))).abs() < 1e-12);
}
