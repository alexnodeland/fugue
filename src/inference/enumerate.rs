//! Exact inference by enumeration.
//!
//! When every sample site of a model has a finite support, the posterior
//! can be computed exactly: run the model once for every assignment of
//! values to its sample sites, weigh each run by its joint probability, and
//! normalize. [`enumerate_posterior`] does that and returns an
//! [`Enumeration`]: every assignment with its exact log-weight, the log
//! evidence, and the normalized posterior over the model's results.
//!
//! It is the reference answer for small discrete models: a ground truth to
//! test a sampler against, and the right tool whenever the assignments are
//! few enough to list.
//!
//! ```rust
//! # use fugue::*;
//! // Two coins; we learn that at least one came up heads.
//! let model = || {
//!     sample(addr!("a"), Bernoulli::new(0.5).unwrap()).bind(|a| {
//!         sample(addr!("b"), Bernoulli::new(0.5).unwrap()).bind(move |b| {
//!             let at_least_one = if a || b { 0.0 } else { f64::NEG_INFINITY };
//!             factor(at_least_one).map(move |_| (a, b))
//!         })
//!     })
//! };
//! let exact = enumerate_posterior(model, 1_000).unwrap();
//!
//! // Three of the four assignments survive, each with posterior 1/3.
//! assert_eq!(exact.len(), 3);
//! assert!((exact.probability_that(|&(a, b)| a && b) - 1.0 / 3.0).abs() < 1e-12);
//! // The evidence is P(at least one heads) = 3/4.
//! assert!((exact.log_evidence() - 0.75f64.ln()).abs() < 1e-12);
//! ```
//!
//! # What can be enumerated
//!
//! A sample site is enumerable when its distribution lists a finite support
//! through [`Distribution::support_size`] and [`Distribution::support_value`]:
//! `Bernoulli`, `Categorical`, `Binomial`, `DiscreteUniform`, a `WithMeta`
//! around one of them, or a distribution of your own that implements the two
//! methods. A continuous site, or an unbounded count such as `Poisson`, is
//! refused with [`EnumerationError::InfiniteSupport`]; nothing is truncated
//! or approximated. Observations and factors are unrestricted: they only
//! weigh an assignment, so their distributions may be continuous.
//!
//! The model may branch: a site can exist on some paths and not on others,
//! and a distribution can depend on earlier draws. Values of probability
//! zero are skipped, and an assignment whose weight reaches zero is dropped
//! as soon as it does, so the rest of the model never runs on it.
//!
//! # Cost
//!
//! The model is run once per assignment, so the cost is the number of
//! assignments (the product of the support sizes along each path) times the
//! cost of one run. `max_assignments` bounds that number: when the model
//! needs more runs, or a single site lists more values, the result is
//! [`EnumerationError::TooManyAssignments`] rather than a long wait.

use std::collections::BTreeMap;

use crate::core::address::Address;
use crate::core::distribution::Distribution;
use crate::core::model::{AddressedFactor, Model};
use crate::core::numerical::log_sum_exp;
use crate::runtime::trace::{Choice, ChoiceValue, Trace};

/// Why a model could not be enumerated.
#[derive(Debug, Clone, PartialEq)]
pub enum EnumerationError {
    /// A sample site's distribution does not list a finite support: it is
    /// continuous, or an unbounded count, or does not implement
    /// [`Distribution::support_size`].
    InfiniteSupport {
        /// The site that cannot be enumerated.
        address: Address,
    },
    /// The model has more assignments than the caller allowed, or one site
    /// lists more values than that.
    TooManyAssignments {
        /// The `max_assignments` that was exceeded.
        limit: usize,
    },
    /// Every assignment has probability zero, so there is no posterior to
    /// normalize: the observations and factors rule out everything the
    /// prior allows.
    ZeroEvidence,
    /// An assignment has weight `+∞` (an infinite factor, or an infinite
    /// density at an observed value), so the weights cannot be normalized.
    InfiniteWeight,
    /// Two sample sites in one run used the same address. As in the other
    /// interpreters, a sample address names one choice per execution.
    DuplicateAddress {
        /// The address used twice.
        address: Address,
    },
    /// Running the model again with the same earlier choices did not reach
    /// the same site: the model closure is not a deterministic function of
    /// its sampled values (it reads a clock, a random number generator, or
    /// state that a previous run changed).
    NotDeterministic {
        /// The site the earlier run reached at this point.
        expected: Address,
        /// What this run reached instead, or `None` if it ended early.
        found: Option<Address>,
    },
}

impl std::fmt::Display for EnumerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnumerationError::InfiniteSupport { address } => write!(
                f,
                "cannot enumerate sample site `{address}`: its distribution does not list a finite support"
            ),
            EnumerationError::TooManyAssignments { limit } => write!(
                f,
                "the model has more than {limit} assignments to enumerate"
            ),
            EnumerationError::ZeroEvidence => write!(
                f,
                "every assignment has probability zero: the evidence is zero and there is no posterior"
            ),
            EnumerationError::InfiniteWeight => write!(
                f,
                "an assignment has infinite weight, so the posterior cannot be normalized"
            ),
            EnumerationError::DuplicateAddress { address } => write!(
                f,
                "sample address `{address}` is used twice in one execution"
            ),
            EnumerationError::NotDeterministic { expected, found } => match found {
                Some(found) => write!(
                    f,
                    "the model is not deterministic given its choices: expected sample site `{expected}`, reached `{found}`"
                ),
                None => write!(
                    f,
                    "the model is not deterministic given its choices: expected sample site `{expected}`, but the run ended"
                ),
            },
        }
    }
}

impl std::error::Error for EnumerationError {}

/// One assignment of values to a model's sample sites, with its weight.
#[derive(Debug, Clone)]
pub struct Assignment<A> {
    value: A,
    trace: Trace,
    probability: f64,
}

impl<A> Assignment<A> {
    /// The model's result under this assignment.
    pub fn value(&self) -> &A {
        &self.value
    }

    /// The model's result under this assignment, by value.
    pub fn into_value(self) -> A {
        self.value
    }

    /// The execution trace: the value chosen at each sample site, and the
    /// log-prior, log-likelihood and log-factor totals of this run.
    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    /// The unnormalized log-weight: the log joint probability of the choices,
    /// the observations and the factors, `trace().total_log_weight()`.
    pub fn log_weight(&self) -> f64 {
        self.trace.total_log_weight()
    }

    /// The posterior probability of this assignment: its weight divided by
    /// the evidence.
    pub fn probability(&self) -> f64 {
        self.probability
    }
}

/// The exact posterior of a model with finitely many assignments, from
/// [`enumerate_posterior`].
///
/// It holds every assignment of positive probability, in the order the
/// enumeration visits them: lexicographic in the sites' supports, the first
/// site varying slowest.
///
/// ```rust
/// # use fugue::*;
/// // A die, observed through a noisy reading of whether it is even.
/// let model = || {
///     sample(addr!("die"), DiscreteUniform::new(1, 6).unwrap()).bind(|die| {
///         let says_even = if die % 2 == 0 { 0.9 } else { 0.2 };
///         observe(addr!("reading"), Bernoulli::new(says_even).unwrap(), true).map(move |_| die)
///     })
/// };
/// let exact = enumerate_posterior(model, 100).unwrap();
///
/// // P(reading) = ½·0.9 + ½·0.2.
/// assert!((exact.log_evidence() - 0.55f64.ln()).abs() < 1e-12);
/// // P(die = 4 | reading) = (1/6·0.9) / 0.55.
/// let posterior = exact.posterior();
/// assert!((posterior[&4] - 0.15 / 0.55).abs() < 1e-12);
/// assert!((exact.probability_that(|die| die % 2 == 0) - 0.45 / 0.55).abs() < 1e-12);
/// assert!((exact.expectation(|&die| die as f64) - (12.0 * 0.9 + 9.0 * 0.2) / 3.3).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct Enumeration<A> {
    assignments: Vec<Assignment<A>>,
    log_evidence: f64,
}

impl<A> Enumeration<A> {
    /// Every assignment of positive probability, in enumeration order.
    pub fn assignments(&self) -> &[Assignment<A>] {
        &self.assignments
    }

    /// The assignments, by value.
    pub fn into_assignments(self) -> Vec<Assignment<A>> {
        self.assignments
    }

    /// The number of assignments of positive probability.
    pub fn len(&self) -> usize {
        self.assignments.len()
    }

    /// Always `false`: an enumeration with no assignment of positive
    /// probability is [`EnumerationError::ZeroEvidence`], not a value.
    pub fn is_empty(&self) -> bool {
        self.assignments.is_empty()
    }

    /// The log evidence (log marginal likelihood): the log of the sum of the
    /// assignments' weights, `ln Σ exp(log_weight)`. For a model with no
    /// observations or factors it is `0` (the prior sums to one).
    pub fn log_evidence(&self) -> f64 {
        self.log_evidence
    }

    /// The posterior probability that the model's result satisfies
    /// `predicate`.
    pub fn probability_that(&self, predicate: impl Fn(&A) -> bool) -> f64 {
        self.assignments
            .iter()
            .filter(|a| predicate(&a.value))
            .map(|a| a.probability)
            .sum()
    }

    /// The posterior expectation of `f` of the model's result.
    pub fn expectation(&self, f: impl Fn(&A) -> f64) -> f64 {
        self.assignments
            .iter()
            .map(|a| a.probability * f(&a.value))
            .sum()
    }

    /// The posterior distribution of `key` of the model's result: the
    /// probabilities of the assignments that share a key, added up. Use it
    /// when the result is not itself ordered (it holds an `f64`), or to
    /// marginalize onto part of it.
    ///
    /// ```rust
    /// # use fugue::*;
    /// let model = || {
    ///     sample(addr!("a"), DiscreteUniform::new(1, 6).unwrap())
    ///         .bind(|a| sample(addr!("b"), DiscreteUniform::new(1, 6).unwrap()).map(move |b| (a, b)))
    /// };
    /// let exact = enumerate_posterior(model, 100).unwrap();
    /// // The distribution of the sum of two dice.
    /// let sums = exact.posterior_by(|&(a, b)| a + b);
    /// assert!((sums[&7] - 6.0 / 36.0).abs() < 1e-12);
    /// assert!((sums[&2] - 1.0 / 36.0).abs() < 1e-12);
    /// ```
    pub fn posterior_by<K: Ord>(&self, key: impl Fn(&A) -> K) -> BTreeMap<K, f64> {
        let mut posterior = BTreeMap::new();
        for a in &self.assignments {
            *posterior.entry(key(&a.value)).or_insert(0.0) += a.probability;
        }
        posterior
    }

    /// The posterior distribution of the model's result: each distinct
    /// result with its probability. The probabilities sum to one.
    pub fn posterior(&self) -> BTreeMap<A, f64>
    where
        A: Ord + Clone,
    {
        self.posterior_by(A::clone)
    }
}

/// Compute a model's posterior exactly, by running it once for every
/// assignment of values to its sample sites.
///
/// `model` builds the model; it is called once per assignment and must
/// build the same model every time. `max_assignments` bounds the work: the
/// number of runs, and the number of values any one site may list.
///
/// Each run fixes the choices made so far and, at the first new sample
/// site, takes the next value of that site's support that has positive
/// probability; so the assignments come out in lexicographic order and the
/// model may branch freely. A run stops as soon as its weight is zero.
///
/// # Errors
///
/// - [`EnumerationError::InfiniteSupport`] if a sample site that is reached
///   has a continuous or unbounded distribution. It is reported before any
///   result is returned, with the site's address.
/// - [`EnumerationError::TooManyAssignments`] if more than `max_assignments`
///   runs are needed, or one site lists more than `max_assignments` values.
/// - [`EnumerationError::ZeroEvidence`] if no assignment has positive
///   probability.
/// - [`EnumerationError::InfiniteWeight`], [`EnumerationError::DuplicateAddress`]
///   and [`EnumerationError::NotDeterministic`] for a model that cannot be
///   normalized, reuses a sample address, or changes between runs.
///
/// # Example
///
/// ```rust
/// # use fugue::*;
/// // Which of three machines made a part, given that it is defective?
/// let defect_rate = [0.01, 0.02, 0.10];
/// let model = move || {
///     sample(addr!("machine"), Categorical::new(vec![0.5, 0.3, 0.2]).unwrap()).bind(move |m| {
///         observe(addr!("defective"), Bernoulli::new(defect_rate[m]).unwrap(), true)
///             .map(move |_| m)
///     })
/// };
/// let exact = enumerate_posterior(model, 1_000).unwrap();
///
/// // Bayes' rule by hand: 0.5·0.01, 0.3·0.02 and 0.2·0.10 over their sum.
/// let evidence = 0.005 + 0.006 + 0.020;
/// let posterior = exact.posterior();
/// assert!((posterior[&0] - 0.005 / evidence).abs() < 1e-12);
/// assert!((posterior[&2] - 0.020 / evidence).abs() < 1e-12);
/// assert!((exact.log_evidence() - evidence.ln()).abs() < 1e-12);
///
/// // A continuous site is refused, not approximated.
/// let continuous = || sample(addr!("x"), Normal::new(0.0, 1.0).unwrap());
/// assert!(matches!(
///     enumerate_posterior(continuous, 1_000),
///     Err(EnumerationError::InfiniteSupport { .. })
/// ));
/// ```
pub fn enumerate_posterior<A>(
    model: impl Fn() -> Model<A>,
    max_assignments: usize,
) -> Result<Enumeration<A>, EnumerationError> {
    // The choices of the run in progress: one level per sample site reached,
    // with the values of that site still to be tried.
    let mut path: Vec<Level> = Vec::new();
    let mut found: Vec<(A, Trace)> = Vec::new();
    let mut runs = 0usize;
    loop {
        if runs >= max_assignments {
            return Err(EnumerationError::TooManyAssignments {
                limit: max_assignments,
            });
        }
        runs += 1;
        let budget = max_assignments - runs;
        if let Some((value, trace)) = run_once(model(), &mut path, max_assignments, budget)? {
            found.push((value, trace));
        }
        // Advance to the next assignment: the deepest site with a value left.
        loop {
            match path.last_mut() {
                None => return normalize(found),
                Some(level) => match level.untried.pop() {
                    Some(next) => {
                        level.index = next;
                        break;
                    }
                    None => {
                        path.pop();
                    }
                },
            }
        }
    }
}

/// One sample site on the current path.
struct Level {
    /// The site's address, to check that a later run reaches the same site.
    address: Address,
    /// The index, in the site's support, of the value in use.
    index: u64,
    /// The indices of positive probability not yet tried, largest first, so
    /// that `pop` yields them in increasing order.
    untried: Vec<u64>,
}

/// The state of one run of the model.
struct Run<'a> {
    path: &'a mut Vec<Level>,
    /// How many sample sites this run has passed.
    depth: usize,
    trace: Trace,
    max_assignments: usize,
    /// Runs left after this one: an upper bound on the values a new site may
    /// still contribute.
    budget: usize,
}

impl Run<'_> {
    /// Choose the value of a sample site: the one the path records, or, at
    /// a site this path has not reached before, the first of positive
    /// probability. `Ok(None)` means no value has positive probability.
    fn choose<T>(
        &mut self,
        addr: &Address,
        dist: &dyn Distribution<T>,
        wrap: fn(&T) -> ChoiceValue,
    ) -> Result<Option<T>, EnumerationError> {
        if self.trace.choices.contains_key(addr) {
            return Err(EnumerationError::DuplicateAddress {
                address: addr.clone(),
            });
        }
        let (value, logp) = if let Some(level) = self.path.get(self.depth) {
            if level.address != *addr {
                return Err(EnumerationError::NotDeterministic {
                    expected: level.address.clone(),
                    found: Some(addr.clone()),
                });
            }
            let Some(value) = dist.support_value(level.index) else {
                return Err(EnumerationError::NotDeterministic {
                    expected: level.address.clone(),
                    found: Some(addr.clone()),
                });
            };
            let logp = dist.log_prob(&value);
            if logp.is_nan() || logp == f64::NEG_INFINITY {
                // The path records only values that had positive probability
                // when the site was first reached with these earlier choices,
                // so a zero here means the site's distribution has changed.
                return Err(EnumerationError::NotDeterministic {
                    expected: level.address.clone(),
                    found: Some(addr.clone()),
                });
            }
            (value, logp)
        } else {
            let Some(size) = dist.support_size() else {
                return Err(EnumerationError::InfiniteSupport {
                    address: addr.clone(),
                });
            };
            if size > self.max_assignments as u64 {
                return Err(EnumerationError::TooManyAssignments {
                    limit: self.max_assignments,
                });
            }
            // The values of positive probability, by index. NaN counts as zero.
            let mut live: Vec<(u64, T, f64)> = Vec::new();
            for index in 0..size {
                let Some(value) = dist.support_value(index) else {
                    return Err(EnumerationError::InfiniteSupport {
                        address: addr.clone(),
                    });
                };
                let logp = dist.log_prob(&value);
                if logp > f64::NEG_INFINITY {
                    live.push((index, value, logp));
                }
            }
            if live.is_empty() {
                return Ok(None);
            }
            // Each further value needs at least one more run.
            if live.len() - 1 > self.budget {
                return Err(EnumerationError::TooManyAssignments {
                    limit: self.max_assignments,
                });
            }
            let untried: Vec<u64> = live[1..].iter().rev().map(|(index, _, _)| *index).collect();
            let (index, value, logp) = live.swap_remove(0);
            self.path.push(Level {
                address: addr.clone(),
                index,
                untried,
            });
            (value, logp)
        };
        self.depth += 1;
        self.trace.log_prior += logp;
        self.trace.choices.insert(
            addr.clone(),
            Choice {
                addr: addr.clone(),
                value: wrap(&value),
                logp,
            },
        );
        Ok(Some(value))
    }

    /// Add an observation's or a factor's log-weight; `false` if the run's
    /// weight is now zero. `NaN` is an invalid term and counts as zero.
    fn weigh(total: &mut f64, logw: f64) -> bool {
        if logw > f64::NEG_INFINITY {
            *total += logw;
            true
        } else {
            false
        }
    }
}

/// Run the model along `path`, extending it at new sites. Returns the result
/// and trace, or `None` if the run's weight reached zero.
fn run_once<A>(
    model: Model<A>,
    path: &mut Vec<Level>,
    max_assignments: usize,
    budget: usize,
) -> Result<Option<(A, Trace)>, EnumerationError> {
    let mut run = Run {
        path,
        depth: 0,
        trace: Trace::default(),
        max_assignments,
        budget,
    };
    macro_rules! sample_site {
        ($addr:expr, $dist:expr, $k:expr, $variant:path) => {
            match run.choose(&$addr, &*$dist, |v| $variant(*v))? {
                Some(value) => $k(value),
                None => return Ok(None),
            }
        };
    }
    macro_rules! observe_site {
        ($dist:expr, $value:expr, $k:expr) => {{
            if !Run::weigh(&mut run.trace.log_likelihood, $dist.log_prob(&$value)) {
                return Ok(None);
            }
            $k(())
        }};
    }
    let mut m = model;
    let value = loop {
        m = match m {
            Model::Pure(a) => break a,
            Model::SampleF64 { addr, dist, k } => sample_site!(addr, dist, k, ChoiceValue::F64),
            Model::SampleBool { addr, dist, k } => sample_site!(addr, dist, k, ChoiceValue::Bool),
            Model::SampleU64 { addr, dist, k } => sample_site!(addr, dist, k, ChoiceValue::U64),
            Model::SampleUsize { addr, dist, k } => {
                sample_site!(addr, dist, k, ChoiceValue::Usize)
            }
            Model::SampleI64 { addr, dist, k } => sample_site!(addr, dist, k, ChoiceValue::I64),
            Model::ObserveF64 { dist, value, k, .. } => {
                // As in `run`: `factor_at` stores an addressed factor as an
                // f64 observation of an `AddressedFactor`; score it as a
                // factor.
                match AddressedFactor::weight_of(&*dist) {
                    Some(logw) => {
                        if !Run::weigh(&mut run.trace.log_factors, logw) {
                            return Ok(None);
                        }
                        k(())
                    }
                    None => observe_site!(dist, value, k),
                }
            }
            Model::ObserveBool { dist, value, k, .. } => observe_site!(dist, value, k),
            Model::ObserveU64 { dist, value, k, .. } => observe_site!(dist, value, k),
            Model::ObserveUsize { dist, value, k, .. } => observe_site!(dist, value, k),
            Model::ObserveI64 { dist, value, k, .. } => observe_site!(dist, value, k),
            Model::Factor { logw, k } => {
                if !Run::weigh(&mut run.trace.log_factors, logw) {
                    return Ok(None);
                }
                k(())
            }
        };
    };
    // A run that ends before the sites its path recorded did not replay it.
    if let Some(level) = run.path.get(run.depth) {
        return Err(EnumerationError::NotDeterministic {
            expected: level.address.clone(),
            found: None,
        });
    }
    Ok(Some((value, run.trace)))
}

/// Turn the weighted runs into an [`Enumeration`].
fn normalize<A>(found: Vec<(A, Trace)>) -> Result<Enumeration<A>, EnumerationError> {
    let log_weights: Vec<f64> = found
        .iter()
        .map(|(_, trace)| trace.total_log_weight())
        .collect();
    if log_weights.contains(&f64::INFINITY) {
        return Err(EnumerationError::InfiniteWeight);
    }
    let log_evidence = log_sum_exp(&log_weights);
    if log_evidence.is_nan() || log_evidence == f64::NEG_INFINITY {
        return Err(EnumerationError::ZeroEvidence);
    }
    let assignments = found
        .into_iter()
        .zip(log_weights)
        .map(|((value, trace), log_weight)| Assignment {
            value,
            trace,
            probability: (log_weight - log_evidence).exp(),
        })
        .collect();
    Ok(Enumeration {
        assignments,
        log_evidence,
    })
}
