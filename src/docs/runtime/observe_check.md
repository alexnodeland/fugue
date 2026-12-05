# Repeated Observation Addresses

## Overview

A sample address names one choice per execution, and every interpreter
enforces that: sampling twice at one address panics in the plain handlers,
scores `-∞` with a warning in the safe ones, and is an
[`AddressConflict`](crate::error::ErrorCode::AddressConflict) error from the
strict scorers.

Observations are different. An observation leaves no choice behind, only its
log-probability in `Trace::log_likelihood`, so the built-in handlers have
nothing to collide and accept any number of observations at one address; the
weights simply add (see [per-site records](crate::runtime::record)). That is
the documented behaviour and some models rely on it. It also hides a common
mistake: a loop that forgets its index, `observe(addr!("y"), ...)` for every
data point, runs without complaint, and its per-site record, its conditioning
by address and anything else keyed on the address then see one site where
there should be many.

This module reports that case, as an opt-in, in the form the strict scorers
use for sample addresses: an error value.

- [`ObservedAddresses`] is the record: how often each observation address
  was visited, and which was the first to repeat.
- [`CheckObservations`] is a [`Handler`](crate::runtime::handler::Handler)
  that wraps any other handler, fills an `ObservedAddresses`, and forwards
  every site unchanged.
- [`run_with_unique_observations`] runs a model under a wrapped handler and
  returns `Err` with `ErrorCode::AddressConflict` if an observation address
  repeated.

Nothing is checked unless a model is run through `CheckObservations`: plain
runs and every inference routine behave exactly as before.

## Usage Examples

### A check in a test

Run the model once under the check, wherever it is built; one prior run
visits the same observations as any other run of the same structure.

```rust
# use fugue::*;
# use rand::rngs::StdRng;
# use rand::SeedableRng;
fn regression(xs: &'static [f64], ys: &'static [f64]) -> Model<f64> {
    sample(addr!("slope"), Normal::new(0.0, 1.0).unwrap()).bind(move |slope| {
        xs.iter().zip(ys).enumerate().fold(pure(()), move |m, (i, (&x, &y))| {
            m.bind(move |_| observe(addr!("y", i), Normal::new(slope * x, 0.5).unwrap(), y))
        })
        .map(move |_| slope)
    })
}

let mut rng = StdRng::seed_from_u64(1);
let handler = PriorHandler { rng: &mut rng, trace: Trace::default() };
let checked = run_with_unique_observations(handler, regression(&[1.0, 2.0], &[0.9, 2.1]));
assert!(checked.is_ok());
```

### Finding every repeat

Keep the record to see all the repeated addresses and how often each was
visited, with the trace of the run.

```rust
# use fugue::*;
# use rand::rngs::StdRng;
# use rand::SeedableRng;
let model = observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.1)
    .bind(|_| observe(addr!("b"), Normal::new(0.0, 1.0).unwrap(), 0.2))
    .bind(|_| observe(addr!("b"), Normal::new(0.0, 1.0).unwrap(), 0.3))
    .bind(|_| observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.4))
    .bind(|_| observe(addr!("a"), Normal::new(0.0, 1.0).unwrap(), 0.5));

let mut observed = ObservedAddresses::new();
let mut rng = StdRng::seed_from_u64(1);
let (_, trace) = runtime::handler::run(
    CheckObservations {
        inner: PriorHandler { rng: &mut rng, trace: Trace::default() },
        observed: &mut observed,
    },
    model,
);

let repeats: Vec<(String, usize)> =
    observed.repeated().map(|(addr, visits)| (addr.to_string(), visits)).collect();
assert_eq!(repeats, vec![("a".to_string(), 3), ("b".to_string(), 2)]);
// `b` was the first to be seen twice.
assert_eq!(observed.first_repeated(), Some(&addr!("b")));
assert!(trace.log_likelihood.is_finite());
```

## Design

- **Opt-in, and an error value.** The plain handlers keep adding repeated
  observations, because that is their documented behaviour and changing it
  would break models that use it. The check follows the precedent of the
  strict scorers: an `Err` carrying `ErrorCode::AddressConflict` and the
  address, never a panic.
- **Observations only.** Sample addresses are already checked by every
  interpreter. Factors are not counted: an anonymous factor has no address,
  and an addressed one ([`factor_at`](crate::core::model::factor_at)) is a
  weight that is meant to add when a site is visited again. An observation
  and a sample site sharing an address are not compared either.
- **Reported after the run.** A handler cannot stop
  [`run`](crate::runtime::handler::run), so the model runs to completion and
  the error is returned afterwards. The inner handler sees every site, in
  order, exactly as it would without the wrapper.
- **Composition.** `CheckObservations` forwards
  [`on_factor_at`](crate::runtime::handler::Handler::on_factor_at) with its
  address, so it nests with [`RecordSites`](crate::runtime::record::RecordSites)
  in either order and works inside
  [`Delegate`](crate::runtime::delegate::Delegate).
