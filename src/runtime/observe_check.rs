#![doc = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/docs/runtime/observe_check.md"))]

use crate::core::address::Address;
use crate::core::distribution::Distribution;
use crate::core::model::Model;
use crate::error::{ErrorCode, ErrorContext, FugueError, FugueResult};
use crate::runtime::handler::{run, Handler};
use crate::runtime::trace::Trace;
use std::collections::BTreeMap;

/// The observation addresses one model execution visited, and how often.
///
/// Filled by [`CheckObservations`] (or by a handler of your own through
/// [`record`](Self::record)). An address visited more than once is a
/// *repeated* observation address: [`first_repeated`](Self::first_repeated)
/// names the first one in program order, [`repeated`](Self::repeated) lists
/// them all, and [`check`](Self::check) turns the first into the error the
/// strict scorers return for a repeated sample address.
///
/// Example:
/// ```rust
/// # use fugue::*;
/// # use fugue::runtime::observe_check::ObservedAddresses;
/// let mut observed = ObservedAddresses::new();
/// observed.record(&addr!("y", 0));
/// observed.record(&addr!("y", 1));
/// assert!(observed.check().is_ok());
///
/// observed.record(&addr!("y", 1));
/// assert_eq!(observed.visits(&addr!("y", 1)), 2);
/// assert_eq!(observed.first_repeated(), Some(&addr!("y", 1)));
/// let error = observed.check().unwrap_err();
/// assert_eq!(error.code(), ErrorCode::AddressConflict);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObservedAddresses {
    visits: BTreeMap<Address, usize>,
    first_repeated: Option<Address>,
}

impl ObservedAddresses {
    /// An empty record.
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one observation at `addr`.
    pub fn record(&mut self, addr: &Address) {
        let visits = self.visits.entry(addr.clone()).or_insert(0);
        *visits += 1;
        if *visits == 2 && self.first_repeated.is_none() {
            self.first_repeated = Some(addr.clone());
        }
    }

    /// How many observations were made at `addr` (0 if none).
    pub fn visits(&self, addr: &Address) -> usize {
        self.visits.get(addr).copied().unwrap_or(0)
    }

    /// The number of distinct observation addresses.
    pub fn len(&self) -> usize {
        self.visits.len()
    }

    /// Whether no observation was recorded.
    pub fn is_empty(&self) -> bool {
        self.visits.is_empty()
    }

    /// Whether every observation address was visited exactly once.
    pub fn is_unique(&self) -> bool {
        self.first_repeated.is_none()
    }

    /// The first address, in program order, to be observed a second time.
    pub fn first_repeated(&self) -> Option<&Address> {
        self.first_repeated.as_ref()
    }

    /// Every address observed more than once, with its number of visits, in
    /// address order.
    pub fn repeated(&self) -> impl Iterator<Item = (&Address, usize)> + '_ {
        self.visits
            .iter()
            .filter(|(_, &visits)| visits > 1)
            .map(|(addr, &visits)| (addr, visits))
    }

    /// `Ok(())` if every observation address was visited once.
    ///
    /// # Errors
    ///
    /// `FugueError::ModelError` with [`ErrorCode::AddressConflict`], carrying
    /// the first repeated address and its number of visits: the same code
    /// [`score_given_trace_strict`](crate::runtime::interpreters::score_given_trace_strict)
    /// returns for a sample address visited twice.
    pub fn check(&self) -> FugueResult<()> {
        match &self.first_repeated {
            None => Ok(()),
            Some(addr) => Err(FugueError::ModelError {
                address: Some(addr.clone()),
                reason: "address observed more than once in one execution".to_string(),
                code: ErrorCode::AddressConflict,
                context: ErrorContext::new(),
            }
            .with_context("visits", format!("{}", self.visits(addr)))
            .with_context("repeated_addresses", format!("{}", self.repeated().count()))),
        }
    }

    /// Forget everything, keeping the allocation for another run.
    pub fn clear(&mut self) {
        self.visits.clear();
        self.first_repeated = None;
    }
}

/// A handler that notes every observation address while another handler
/// runs the model.
///
/// Every site is forwarded to `inner` unchanged, so the value and the trace
/// are exactly what `inner` alone would produce; `observed` is filled on the
/// side. Sample sites and factors are forwarded without being counted:
/// sample addresses are already checked by the interpreters, and an
/// addressed factor ([`factor_at`](crate::core::model::factor_at)) is a
/// weight, not an observation.
///
/// The record is borrowed, so it outlives the handler, which [`run`]
/// consumes. [`run_with_unique_observations`] wraps the borrow and the check
/// for the common case.
///
/// Example:
/// ```rust
/// # use fugue::*;
/// # use fugue::runtime::observe_check::{CheckObservations, ObservedAddresses};
/// # use rand::rngs::StdRng;
/// # use rand::SeedableRng;
/// // Two data points observed at one address by mistake.
/// let model = sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap()).bind(|mu| {
///     observe(addr!("y"), Normal::new(mu, 1.0).unwrap(), 0.4)
///         .bind(move |_| observe(addr!("y"), Normal::new(mu, 1.0).unwrap(), 1.1))
/// });
///
/// let mut observed = ObservedAddresses::new();
/// let mut rng = StdRng::seed_from_u64(3);
/// let (_, trace) = runtime::handler::run(
///     CheckObservations {
///         inner: PriorHandler { rng: &mut rng, trace: Trace::default() },
///         observed: &mut observed,
///     },
///     model,
/// );
///
/// // The run itself is unchanged (both observations are scored)...
/// assert!(trace.log_likelihood.is_finite());
/// // ...and the record says what happened.
/// assert_eq!(observed.first_repeated(), Some(&addr!("y")));
/// assert_eq!(observed.visits(&addr!("y")), 2);
/// ```
pub struct CheckObservations<'o, H> {
    /// The handler that executes the model.
    pub inner: H,
    /// Where the observation addresses are counted.
    pub observed: &'o mut ObservedAddresses,
}

macro_rules! impl_checking_methods {
    ($(($sample:ident, $observe:ident, $ty:ty)),* $(,)?) => {
        $(
            fn $sample(&mut self, addr: &Address, dist: &dyn Distribution<$ty>) -> $ty {
                self.inner.$sample(addr, dist)
            }

            fn $observe(&mut self, addr: &Address, dist: &dyn Distribution<$ty>, value: $ty) {
                self.observed.record(addr);
                self.inner.$observe(addr, dist, value)
            }
        )*
    };
}

impl<H: Handler> Handler for CheckObservations<'_, H> {
    impl_checking_methods! {
        (on_sample_f64,   on_observe_f64,   f64),
        (on_sample_bool,  on_observe_bool,  bool),
        (on_sample_u64,   on_observe_u64,   u64),
        (on_sample_usize, on_observe_usize, usize),
        (on_sample_i64,   on_observe_i64,   i64),
    }

    fn on_factor(&mut self, logw: f64) {
        self.inner.on_factor(logw)
    }

    fn on_factor_at(&mut self, addr: &Address, logw: f64) {
        self.inner.on_factor_at(addr, logw)
    }

    fn finish(self) -> Trace {
        self.inner.finish()
    }
}

/// Run `model` under `handler` and report a repeated observation address
/// as an error.
///
/// On success the value and the trace are exactly what
/// [`run`]`(handler, model)` returns. If the model
/// observes at one address more than once, the result is the error of
/// [`ObservedAddresses::check`] instead: [`ErrorCode::AddressConflict`] with
/// the first repeated address.
///
/// The model still runs to completion (a handler cannot stop a run), so the
/// error is reported after the fact and the trace of the faulty run is
/// dropped. To keep the trace and inspect the repeats, wrap the handler in
/// [`CheckObservations`] yourself.
///
/// # Errors
///
/// `FugueError::ModelError` with [`ErrorCode::AddressConflict`] if an
/// observation address is visited more than once.
///
/// Example:
/// ```rust
/// # use fugue::*;
/// # use fugue::runtime::observe_check::run_with_unique_observations;
/// # use rand::rngs::StdRng;
/// # use rand::SeedableRng;
/// let data = [0.4, 1.1, -0.3];
/// // Each data point at its own address: accepted, and scored as usual.
/// let indexed = sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap()).bind(move |mu| {
///     data.iter().enumerate().fold(pure(()), move |m, (i, &y)| {
///         m.bind(move |_| observe(addr!("y", i), Normal::new(mu, 1.0).unwrap(), y))
///     })
/// });
/// let mut rng = StdRng::seed_from_u64(3);
/// let handler = PriorHandler { rng: &mut rng, trace: Trace::default() };
/// let (_, trace) = run_with_unique_observations(handler, indexed).unwrap();
/// assert!(trace.log_likelihood.is_finite());
///
/// // The index forgotten: every data point lands on `y`, and that is reported.
/// let collapsed = sample(addr!("mu"), Normal::new(0.0, 1.0).unwrap()).bind(move |mu| {
///     data.iter().fold(pure(()), move |m, &y| {
///         m.bind(move |_| observe(addr!("y"), Normal::new(mu, 1.0).unwrap(), y))
///     })
/// });
/// let mut rng = StdRng::seed_from_u64(3);
/// let handler = PriorHandler { rng: &mut rng, trace: Trace::default() };
/// let error = run_with_unique_observations(handler, collapsed).unwrap_err();
/// assert_eq!(error.code(), ErrorCode::AddressConflict);
/// assert!(error.to_string().contains("y"));
/// ```
pub fn run_with_unique_observations<A>(
    handler: impl Handler,
    model: Model<A>,
) -> FugueResult<(A, Trace)> {
    let mut observed = ObservedAddresses::new();
    let result = run(
        CheckObservations {
            inner: handler,
            observed: &mut observed,
        },
        model,
    );
    observed.check()?;
    Ok(result)
}
