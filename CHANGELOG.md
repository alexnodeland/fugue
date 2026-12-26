# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(pre-1.0: see the API-stability note in `README.md`'s Roadmap section).

For the initial 0.1.0 release notes, see `.github/CHANGELOG.md`.

## [Unreleased]

### Added

- **HMC on unconstrained coordinates: `hmc_chain_unconstrained`,
  `HmcSession::unconstrained` and `Unconstrained`.** A positive site moves by
  its logarithm and one between two bounds by its logit, with the logarithm of
  the slope added to the target, so the posterior is unchanged. `hmc_chain`
  steps over a bound and rejects the path, and on the way runs the model with
  the value outside: `Normal::new(mu, s).unwrap()` with a latent scale `s`
  panics there. On these coordinates that value is never tried. For a model
  the map is read from each site's `Distribution::support` as the program
  comes to it, so a bound may be another site. `Unconstrained` does the same
  for a `LogDensity`. `hmc_chain` is unchanged.

- **HMC over a density that the caller supplies with its gradient:
  `LogDensity`, `HmcDensitySession` and `hmc_density_chain`.** `hmc_chain`
  runs the model `2·d` times for each force, since a model is a closure that
  cannot be differentiated. A caller who has the density in another form (by
  hand, or compiled from a model whose data are already counts) can now give
  it, and one gradient takes the place of those runs. The kernel, its warmup
  and `HMCConfig` are those of `hmc_chain`, and it stays exact for the density
  given whatever the gradient is. `HmcDensitySession::set_n_leapfrog` lets the
  path vary in length, for densities on which a fixed one comes back to its
  start. `hmc_chain` and `HmcSession` are rebuilt on the same kernel and give
  the same chains to the last bit.

- **Convergence diagnostics on plain chains: `rank_normalized_r_hat`,
  `split_r_hat`, `ess_bulk`, `ess_tail`, `ess_mean`, `ess_quantile`,
  `mcse_mean` and `mcse_quantile`**, in a new `inference::convergence` module
  and exported at the crate root. The existing diagnostics read one address
  out of traces; these take the draws, one slice per chain, so they also serve
  a quantity computed from a trace. They are the definitions of Vehtari et al.
  (2021): the rank-normalized R-hat sees chains that differ only in spread and
  works without a finite variance, and the Monte Carlo standard errors say how
  far a mean or a quantile may be off because the draws are finite, which the
  crate had no way to ask. Checked against ArviZ on twelve sets of chains, and
  the standard errors against the actual errors of 400 simulated runs. What
  cannot be judged (too few draws, unequal lengths, a draw that is not finite,
  draws all the same) is NaN. Unlike `effective_sample_size_multichain`, an
  effective sample size here may exceed the number of draws, for chains whose
  neighbours are negatively correlated. Nothing existing changes behaviour.

- **An opt-in check for a repeated observation address:
  `run_with_unique_observations`, `CheckObservations` and
  `ObservedAddresses`**, in a new `runtime::observe_check` module and
  exported at the crate root. A sample address visited twice has always been
  rejected, but observations leave no choice behind, so the built-in handlers
  accept any number of them at one address and add their weights. That hides
  a common mistake: a loop that forgets its index, `observe(addr!("y"), ...)`
  for every data point, runs without complaint, and everything keyed on the
  address then sees one site where there should be many.
  `run_with_unique_observations(handler, model)` is `run` that returns
  `Err` with `ErrorCode::AddressConflict` and the first repeated address,
  the form the strict scorers already use for a repeated sample address.
  `CheckObservations { inner, observed }` wraps any handler, counts the
  observation addresses in an `ObservedAddresses` and forwards every site
  unchanged, for when the trace and the full list of repeats
  (`repeated()`, `visits(addr)`, `first_repeated()`, `check()`) are wanted.
  Nothing existing changes behaviour: plain runs and every inference routine
  still add repeated observations. Factors are not counted (an addressed
  factor is a weight that is meant to add), and the wrapper forwards
  `on_factor_at` with its address, so it nests with `RecordSites` and
  `Delegate` in either order.

- **Trace address renaming: `Trace::map_addresses` and `Trace::rename_prefix`.**
  `extract_prefix`, `truncate_prefix` and `graft_prefix` select, drop and
  replace choices but keep every address fixed, so a trace could not follow a
  program whose sites had moved. `map_addresses(f)` returns a copy with every
  choice moved to `f(addr)`; `rename_prefix(from, to)` moves the block under
  `from` (the `Address::has_prefix` boundary, as for the other prefix methods)
  under `to`. Both borrow the trace and return a new one, like
  `extract_prefix`. A map that sends two addresses to one, or a block that
  would land on an occupied address, is an `AddressConflict` error naming the
  target and both sources: a choice is never dropped or overwritten silently
  (truncate the target first to replace a block). Values, per-choice `logp`
  and the three log accumulators are copied unchanged, since a renaming
  changes no value: they are the weights of the renamed trace under the
  renamed model, which a test pins by re-scoring. Nothing existing changes.

- **Addressed factors and per-site weight records: `factor_at`, `RecordSites`,
  `SiteWeights`, `run_recorded`.** A trace keeps `log_likelihood` and
  `log_factors` as flat sums, and `factor` has no address, so nothing could
  say which observation or factor a log-weight came from. Two additions, both
  opt-in:

  - `factor_at(addr, logw)` is `factor(logw)` with a name. Under every handler
    that does not ask for the address it gives the same trace bit for bit
    (`log_factors` grows by `logw`), so all inference routines treat the two
    alike; seeded `adaptive_smc` and adaptive MH runs are identical. `Handler`,
    `AsyncHandler` and `Overrides` gain a default method `on_factor_at(addr,
    logw)` that calls `on_factor(logw)`: existing implementations compile and
    behave unchanged, and an `on_factor` implementation still sees every
    factor weight. `()` (so `Delegate::new`) and `FromSync` forward the
    address. `Model` gets no new variant, which would break exhaustive
    matches: the node is an `ObserveF64` carrying a
    `core::model::AddressedFactor`, which `run` and `run_async` route to
    `on_factor_at`. Code that walks a `Model` itself can test for it with
    `AddressedFactor::weight_of`; left unrecognised it adds the same weight,
    under `log_likelihood`.
  - `runtime::record` holds the record. `RecordSites { inner, sites }` wraps
    any handler, forwards every site unchanged (the inner trace, return values
    and RNG draws are bit-identical), and fills a `SiteWeights`: log-weight
    per observation address, per `factor_at` address, and one sum for
    anonymous factors, with sums by address prefix (`observations_under`,
    `factors_under`, `under`). `run_recorded(handler, model)` returns
    `(value, trace, sites)`. `Trace` is not touched: callers build it with
    struct literals, so a map could not be added to it compatibly.

  Pinned by `tests/site_records.rs`: equality of `factor_at` and `factor`
  traces under `PriorHandler`, `ReplayHandler`, `ScoreGivenTrace`,
  `SafeScoreGivenTrace`, the reconciling scorer and `run_async`; handlers that
  implement only the required methods; and `SiteWeights::log_likelihood` /
  `log_factors` against the trace's accumulators over 500 seeded executions
  (to rounding, since the record sums by address and the trace in program
  order; exact for a single site, and `-∞` on both sides together).

- **Conjugate marginals for real-valued and count data.** The conjugate
  helpers covered the Beta and Dirichlet families only. Added, in
  `core::conjugate` and at the crate root, each with its posterior update:
  `normal_normal_log_marginal` / `normal_normal_posterior` (Normal data, known
  `sigma`, `Normal(mu0, sigma0)` prior on the mean),
  `normal_inverse_gamma_log_marginal` / `normal_inverse_gamma_posterior`
  (mean and variance unknown, `(mu0, kappa0, alpha0, beta0)`), and
  `gamma_poisson_log_marginal` / `gamma_poisson_posterior` (Poisson counts,
  `Gamma(shape, rate)` rate). Parameters follow `Normal`, `InverseGamma` and
  `Gamma`; invalid ones are errors, a non-finite datum is a `-∞` density.
  The Normal marginals work in standardized units with a two-pass sum of
  squares: under a common offset the error is that of storing the data
  (about 10⁻¹⁶ times the offset, 2·10⁻⁹ relative at an offset of 10⁹, where
  `Σx² − n·x̄²` has lost every digit), and a common rescaling adds exactly the
  Jacobian. Validated against numerical integration (1-D for each family,
  plus a brute-force 2-D rule and a prior-predictive simulation for the
  Normal-Inverse-Gamma), the one-observation closed forms (Normal, Student-t,
  negative binomial), the explicit bivariate normal, the chain rule over
  every split of the data, and an `adaptive_smc` evidence estimate of the
  uncollapsed model.

- **SMC population extension: `smc_extend` and `SMCExtension`.**
  `adaptive_smc` tempers the likelihood of one fixed model, so there was no
  way to carry a posterior population on to a new batch of data or to a
  revised model. `smc_extend(rng, particles, model_fn, &config)` takes a
  weighted population and the model that defines the new target (for a new
  batch: the model on all the data so far), and returns the reweighted
  population with `log_evidence_increment`, the estimate of
  `ln(Z_new / Z_old)`: the log predictive of the added data, or the log Bayes
  factor of a restructured model. It is built from the existing pieces: each
  trace is re-scored with `score_given_trace_reconciled`, the population is
  resampled with `resample_particles` when the ESS falls below
  `ess_threshold · N`, and then moved with `rejuvenate_particles` at `β = 1`.
  The incremental weight is the ratio of the two unnormalized targets over
  the sites they share, with the old score read from the trace's accumulators
  and per-choice `logp`; new sites are drawn from their prior and dropped
  ones marginalized, both reported (`fresh_addresses`, `vanished_addresses`).
  A step that changes no density (a renamed population under the renamed
  model, a new site with nothing observed below it) returns an increment of
  exactly `0.0`. The result type is `#[non_exhaustive]`, so it can grow.

  Pinned by `tests/smc_extend.rs` on a conjugate Normal model: two-batch
  evidence equals single-pass evidence to 1e-10 for a pure reweight from the
  same particles, and within Monte Carlo error with resampling and
  rejuvenation, and both equal the closed form
  (`normal_normal_log_marginal`); increments over three epochs sum to the
  evidence; new observed blocks, dropped sites and changed priors are
  weighted to their closed forms.

- **A standard error for SMC log evidence: `adaptive_smc_replicated`,
  `log_evidence_estimate`, `LogEvidenceEstimate`.** `SMCResult::log_evidence`
  is a point estimate with nothing to judge it by. `SMCResult` is a plain
  struct that callers (and this crate's doc examples) build with a literal,
  so the error could not be added to it as a field; it comes as a separate,
  `#[non_exhaustive]` type instead. `log_evidence_estimate(&[ln Ẑ₁, …])`
  combines `R ≥ 2` independent estimates into the log of their mean, which
  is still unbiased for the evidence, and its delta-method standard error
  `sd(Ẑ) / (Z̄·√R)`, in log space. `adaptive_smc_replicated(rng, n, replicates,
  model_fn, &config)` makes the runs and also returns them pooled into one
  `SMCResult` of `replicates · n` particles, each run weighted by its
  evidence estimate, so no particle is wasted. This is a replicate estimate:
  a single-run one needs particle ancestry through each resampling, which
  `Particle` does not record. Pinned by `tests/smc_evidence_error.rs`: the
  arithmetic on hand cases and at evidences of `e^±10⁶`, and calibration on a
  conjugate model, with and without rejuvenation: over 60 independent
  estimates the mean reported error is 1.13 to 1.19 times the observed spread
  (asserted within 0.6 to 1.6), and the standardized errors against the
  closed form have mean square 0.84 (asserted within 0.5 to 2.5) with at
  least 95% inside three standard errors.

- **Cumulative distribution functions and quantiles: the `Cdf` trait**,
  exported at the crate root, with `cdf(&x)` for `P(X ≤ x)`, `survival(&x)`
  for `P(X > x)` and `quantile(p)` for the smallest `x` with `cdf(x) ≥ p`. It
  is implemented for `Normal`, `Gamma`, `Beta`, `StudentT`, `Poisson` and
  `Binomial`, and for a `WithMeta` around any of them, which covers credible
  intervals, tail probabilities, p-values and sampling by inversion without
  leaving the crate. `survival` is computed directly rather than as
  `1 − cdf`, so both tails keep their relative accuracy (`P(Z > 10)` for a
  standard normal is `7.6·10⁻²⁴`, where the subtraction gives `0`), and
  continuous quantiles are solved on a logarithmic scale in the tail that `p`
  is in, so `quantile(cdf(x))` returns `x` far into a lower tail. `quantile`
  returns `Err` (`InvalidProbability`) for a `p` outside `[0, 1]`; a value
  outside the support is not an error (`cdf` is `0` below it and `1` above).
  `Cdf` is a separate trait, not new methods on `Distribution`, so existing
  implementations of `Distribution` are unaffected and a distribution without
  an accurate CDF has none rather than a silent default.
- **Special functions in `core::numerical`**: `erf`, `erfc` (`libm`'s),
  `regularized_gamma_p` and `regularized_gamma_q` (the regularized incomplete
  gamma function and its complement), `regularized_beta` and
  `regularized_beta_complement` (the regularized incomplete beta function and
  its complement), `standard_normal_cdf` and `standard_normal_quantile`. Each
  complement is computed directly. Each function's documentation states its
  accuracy as measured against 50-digit reference values: relative error
  below `3·10⁻¹³` for the incomplete gamma function with shapes from `10⁻⁶`
  to `10⁶`, and for the incomplete beta function with shapes from `0.1` to
  `10⁴` (below `10⁻¹²` up to `10⁶`, below `5·10⁻¹²` down to `10⁻³`), far
  tails included. The reference tables are committed in
  `tests/refs/special_functions.rs` together with their generator,
  `tests/gen_special_function_refs.py`, which sums the functions in 50-digit
  arithmetic and checks those sums against mpmath's own implementations and
  against exact finite sums before writing anything; `tests/special_functions.rs`
  asserts the stated bounds.

- **Three distributions: `NegativeBinomial`, `BetaBinomial` and
  `HalfNormal`**, exported at the crate root, each with a validating `new`,
  `Validate`, `as_any` and a runnable example, and registered by name in the
  `program` feature's built-in registry. `NegativeBinomial::new(r, p)` is the
  number of failures before the `r`-th success (`r` real, `p` in `(0, 1]`,
  returning `u64`), and `NegativeBinomial::from_mean(mean, r)` builds the
  same distribution from its mean, with variance `mean·(1 + mean/r)`: the
  usual likelihood for counts that vary more than a Poisson allows.
  `BetaBinomial::new(n, alpha, beta)` is the number of successes in `n`
  trials whose probability is `Beta(alpha, beta)`: the Binomial with its
  probability integrated out, the same number as
  `beta_binomial_log_marginal`. `HalfNormal::new(sigma)` is `|Normal(0, σ)|`
  on `[0, ∞)`, a light-tailed prior for a scale, with `Support::Positive`.
  The count log-probabilities use the conjugate module's log-coefficient
  kernels, so a large shape does not cancel (`NegativeBinomial` stays within
  `O(1/r)` of `Poisson` at `r = 10¹⁴`), and the degenerate ends are exact
  (`p = 1` puts all mass on 0 without forming `0·ln 0`). The samplers are the
  mixtures the distributions are defined by (a Poisson with a Gamma rate, a
  Binomial with a Beta probability), with the underflowing draws of tiny
  shapes handled rather than unwrapped. Tested in
  `tests/overdispersed_and_half_normal.rs` against exact sums of the mass
  functions (total mass, mean, variance), closed forms built without the
  code under test, the Poisson and Binomial limits, quadrature of the
  half-normal density, and each sampler's moments and frequencies.

- **Exact inference by enumeration: `enumerate_posterior`**, in
  `inference::enumerate` and exported at the crate root with `Enumeration`,
  `Assignment` and `EnumerationError`. For a model whose sample sites all
  have finite support, `enumerate_posterior(model_fn, max_assignments)` runs
  the model once for every assignment of values to its sample sites and
  returns each assignment with its result, its trace and its exact
  log-weight, the log evidence, and the normalized posterior
  (`posterior()`, `posterior_by(key)`, `probability_that(predicate)`,
  `expectation(f)`). It is the reference answer for a small discrete model
  and a ground truth to test a sampler against. The model may branch, and a
  distribution may depend on earlier draws; observations and factors may be
  continuous, since they only weigh an assignment. Values of probability
  zero are skipped, and a run stops as soon as its weight is zero, so the
  rest of the model never sees them. Nothing panics and nothing is
  approximated: a continuous or unbounded sample site is
  `EnumerationError::InfiniteSupport` with the site's address, more than
  `max_assignments` runs (or one site listing more values than that) is
  `TooManyAssignments`, and zero evidence, an infinite weight, a reused
  sample address and a model that changes between runs each have their own
  variant. A `factor_at` weight is filed under the trace's `log_factors`, as
  `run` files it.
- **A distribution can list a finite support:
  `Distribution::support_size` and `Distribution::support_value`**, two
  methods with defaults (`None`), so existing implementations of
  `Distribution` compile unchanged. `support_size()` is the number of values
  in a finite support and `support_value(i)` the `i`-th of them, produced
  one at a time so that a large support is never held in memory. `Bernoulli`,
  `Categorical`, `Binomial` and `DiscreteUniform` implement them, `WithMeta`
  forwards them, and a distribution of your own becomes enumerable by
  implementing them. Continuous distributions and unbounded counts such as
  `Poisson` keep the default.

- **Conjugate marginals and posteriors from sufficient statistics, and the
  Gamma–Exponential family.** The Normal–Normal, Normal-Inverse-Gamma and
  Gamma–Poisson helpers took the observations, so code that keeps running
  statistics per group (a collapsed mixture, a stream) had to keep the data
  as well. Each now has a `*_from_stats` form, in `core::conjugate` and at
  the crate root:
  `normal_normal_log_marginal_from_stats` / `normal_normal_posterior_from_stats`
  and `normal_inverse_gamma_log_marginal_from_stats` /
  `normal_inverse_gamma_posterior_from_stats` take a `NormalStats` (count,
  mean, sum of squared deviations about the mean; built by `from_data`,
  `new`, or `from_sums` for raw `n, Σx, Σx²`, and pooled by `merge`);
  `gamma_poisson_log_marginal_from_stats` / `gamma_poisson_posterior_from_stats`
  take a `PoissonStats` (total count, total **exposure**, log base measure),
  which also covers counts observed over unequal exposures,
  `xᵢ ~ Poisson(λ·tᵢ)`. New with both forms:
  `gamma_exponential_log_marginal` / `gamma_exponential_posterior` and their
  `_from_stats` versions on `(n, Σx)`, for Exponential waiting times with a
  `Gamma(shape, rate)` rate. The Beta and Dirichlet helpers already took
  counts; the module docs now list every family's statistics in one table.
  Nothing existing changes: the slice functions keep their signatures and
  return the same values bit for bit, because both forms evaluate one kernel
  and the slice form still centres each observation on the prior mean before
  averaging. `NormalStats` stores the
  spread about the mean because `Σx² − n·x̄²` cancels; `from_sums` documents
  the cost. Tested: the two forms against each other on random data with the
  statistics accumulated independently (raw sums and a Welford update);
  closed forms (Normal, Student-t, the bivariate normal, negative binomial
  with exposure, Lomax, hand-computed two-point values); numerical
  integration for the exposure and Exponential cases; chain rule over every
  split; and offsets of 10⁹ and scale ratios of 10²⁰⁰.

## [0.2.4] - 2026-10-08

### Performance

- **Single-site MH skips the death loop on fixed-structure steps.**
  `propose_and_score` looked up every site of the current trace in the proposed
  one after each proposal, to find dimensions that had died. In a
  fixed-structure model (the common case) nothing ever dies, so that was one
  map lookup per site per step, about 5-10% of a step on a 226-site model. The
  proposal handler now counts the sites it did not take from the current trace
  with the same value type; when that count is zero and both traces have the
  same number of choices, the address sets are provably equal and the loop is
  skipped. Any birth, type change or size difference runs the loop as before.
  Draws, traces and RNG consumption are bit-identical, pinned by seeded chains
  on fixed-structure, structure-varying and type-changing models and by a swap
  (one death, one birth) that still reports a structure change.

## [0.2.3] - 2026-10-06

### Added

- **A delegating handler adapter, `Delegate` and `Overrides`
  ([#64](https://github.com/alexnodeland/fugue/issues/64))**, both exported at
  the crate root. `Delegate::with(inner, overrides)` is a `Handler` that sends
  each site to the hook of the same name on `overrides`, which takes the inner
  handler as an extra argument; every hook defaults to forwarding to it, so a
  handler that cares about one kind of site writes one hook instead of all
  ten. `Delegate::new(inner)` overrides nothing. Delegates nest, the `i64`
  hooks forward too (a delegate panics at an `i64` site only if its inner
  handler does), and `Handler` itself is unchanged. Pinned by tests that
  `Delegate::new` reproduces `PriorHandler`, `ReplayHandler` and
  `ScoreGivenTrace` bit for bit (values, choices, `logp` and all three
  accumulators) on a model with sample and observe sites of all five value
  types and a factor. The Custom Handlers how-to and
  `examples/custom_handlers.rs` now write the filtering decorator with it (54
  lines, against 76); the logging decorator, which acts on every site, stays a
  plain `Handler`, since it would save nothing.

- **Site metadata for handlers
  ([#63](https://github.com/alexnodeland/fugue/issues/63))**. A handler sees only `(addr, dist)` at
  a site, and can now recognise the distribution by type. `Distribution<T>`
  gains a default method `as_any(&self) -> Option<&dyn Any>` that returns
  `None`, so existing implementations and handlers are unaffected. Every
  built-in distribution returns `Some(self)`, and `dyn Distribution<T>` gains
  `downcast_ref::<D>()`: a handler at a `usize` site reads a `Categorical`'s
  `probs()` directly instead of probing `log_prob` over the support.
  `WithMeta<D, M>` (exported at the root) carries metadata `M`, such as a
  question, option names or a state slice, with a distribution `D`. It
  forwards `sample`, `log_prob` and `support`, so every existing handler and
  inference routine records the same trace as with the bare `D`, draw for
  draw, while a handler that knows the type reads `meta()` and `dist()`.
  Metadata known outside the model can stay in a `HashMap<Address, M>` held by
  the handler. `fugue-wasm`'s `DynDist` adapter forwards `as_any`.

  Pinned by `tests/f_site_metadata.rs`: a handler that answers a
  `WithMeta<Categorical, Question>` site by option name and falls back to the
  prior elsewhere; bit-identical `PriorHandler`, `ScoreGivenTrace` and
  adaptive-MH traces for wrapped and bare sites of every value type; a foreign
  distribution that keeps the default; and `clone_box` keeping the metadata.

- **Async interpretation: `AsyncHandler` and `run_async`
  ([#62](https://github.com/alexnodeland/fugue/issues/62))**. A handler that
  resolves sites over the network (a tool call, a remote model, an LLM) no
  longer has to block a thread per site. `AsyncHandler` mirrors `Handler`
  method for method, each an `async fn`; the i64 methods keep `Handler`'s
  panicking defaults and messages. `run_async(handler, model).await` is a
  second trampoline over the same `Model`: it dispatches each effect as `run`
  does, awaits it in program order, and keeps `run`'s constant stack (FG-19).
  `FromSync(h)` makes any `Handler` an `AsyncHandler`, and
  `run_async(FromSync(h), m)` yields exactly what `run(h, m)` does. No async
  runtime dependency and no feature gate. The trait's futures carry no `Send`
  bound, but auto traits leak for a concrete handler, so a run over a handler
  whose futures are `Send` can be spawned on a multi-threaded executor.
  `tokio` is added as a dev-dependency only. Pinned by bit-for-bit equivalence
  with `run` for `PriorHandler`, `ReplayHandler` and `ScoreGivenTrace` on a
  model with every effect type, a 100 000-site run on a 512 KiB thread, the
  i64 default messages, and a timer-awaiting handler spawned on tokio's
  multi-threaded runtime (`tests/f_async_handler.rs`).

- **Dirichlet/multinomial conjugate helpers and a Dirichlet draw from Gamma
  sites ([#66](https://github.com/alexnodeland/fugue/issues/66))**. New module
  `core::conjugate`, re-exported at the root: `ln_multivariate_beta`,
  `ln_multinomial_coefficient`, `dirichlet_log_pdf`, `multinomial_log_pmf`,
  `dirichlet_multinomial_log_marginal` (probability of a count vector) and
  `dirichlet_categorical_log_marginal` (of one sequence with those counts, the
  Pólya-urn product; the two differ by the multinomial coefficient),
  `beta_binomial_log_marginal` / `beta_bernoulli_log_marginal`,
  `dirichlet_posterior` / `beta_posterior`, and `dirichlet_predictive` /
  `dirichlet_log_predictive`. Everything is in log space, and no `lnΓ`
  difference is taken between two large values (a Stirling-series difference
  instead), so tiny concentrations and huge counts stay accurate:
  `beta_binomial_log_marginal(1, 1, k, 10¹²)` is `-ln(10¹² + 1)` to full
  precision, where the plain `lnΓ` formula is off by about 2e-3. Invalid
  parameters are `Err(InvalidParameters)`; values outside the support are
  `-inf`. Standalone `Dirichlet` (`Distribution<Vec<f64>>`, sampled from
  log-Gammas so tiny concentrations never give `NaN` or an all-zero vector) and
  `Multinomial` (`Distribution<Vec<u64>>`) come with `Validate` impls; they are
  not site types. `sample_dirichlet(name, α)` draws `Gamma(αᵢ, 1)` sites at
  `addr!(name, i)` and normalizes them: the trace holds the Gamma draws and
  their joint density, so inference over them is exact (documented, including
  underflow for concentrations below about 0.05).

  Vector-valued sites, the issue's fuller route, were not added: new `Model`
  variants and `Handler` methods would break every `Handler` implementor, and
  the helpers cover the Dirichlet–categorical world model without them.

  Pinned by known densities (`Dirichlet(1, 1, 1)` is `ln 2` on the simplex;
  `K = 2` equals `Beta::log_prob`), the Pólya urn, brute-force enumeration
  (count vectors and sequences sum to 1), Beta–binomial quadrature, 80-digit
  references at `α = 1e-8` and counts up to `1e12`, sampler moments and
  stability down to subnormal `α`, and MH over the Gamma sites recovering the
  conjugate posterior.

- **How-to: sample-or-observe sites (#67).** `docs/src/how-to/sample-or-observe-sites.md`
  and `examples/sample_or_observe.rs`: one tool-use program simulated with
  `PriorHandler`, executed against a stub world by a `Delegate` that takes each
  outcome from the world and scores it as likelihood, and audited with
  `ScoreGivenTrace`. It covers where such a score belongs (prior or likelihood),
  surprise per step, when to use `observe` instead, and the pitfalls.

- **`fugue::program`: a serializable program format, behind the new
  `program` feature ([#65](https://github.com/alexnodeland/fugue/issues/65))**.
  The playground's interpreter (`crates/fugue-wasm/src/dsl.rs`) moves into
  the published crate and generalizes: a `prob!`-subset language with a serde
  AST (`Program`, whose `fugue_program` version is checked before anything
  else is decoded), a text front end (`Program::parse`; `Display` prints the
  canonical text) and a JSON one (`from_json`/`to_json`), compiled against a
  `Registry` and `Data` into a `CompiledProgram` that builds real
  `Model<Value>`s at load time (`build_f64` keeps the playground's
  `Model<f64>`). The language gains comparison and boolean operators,
  `if`/`else`, `break`, reassignment with Rust's lexical scoping, array
  literals, and typed values: sites bind their natural types. A host
  registers its own distributions (any boxed `Distribution<T>`, including a
  wrapper carrying site metadata) and pure functions; names and arities are
  checked at compile time. `Categorical` takes an array of any length, and
  data binds scalars as well as arrays. Addresses stay byte-identical to
  `addr!`, and runtime soft errors still become `factor(-inf)` plus a
  warning, now for every runtime error (an out-of-bounds index used to
  yield `NaN`) and with failed sites keeping their declared type. The
  default build is unchanged and does not pull in serde.

  fugue-wasm enables the feature; `dsl.rs` is now a shim with its API
  unchanged. Pinned by the playground's presets and explorable models, read
  from their JavaScript, round-tripping through text and JSON into models
  whose traces and MH chains are bit-identical to the round-tripped
  program's and to hand-written Rust; by the ported `dsl.rs` tests; by a
  pinned JSON encoding; and by round-trip property tests over random
  programs.

- **Single-step MH with overrides and a no-rescore variant (X-5)**.
  `adaptive_single_site_mh_with_overrides(rng, model_fn, current, adaptation,
  &overrides)` is the one-transition counterpart of
  `adaptive_mcmc_chain_with_overrides`: a caller driving a chain incrementally
  can now apply a `SiteProposal::Reflect { .. }` (or any other override) per
  address, which previously only the batch driver honoured.
  `adaptive_single_site_mh_cached(rng, model_fn, current, adaptation,
  &overrides, adapt)` is the transition the chain drivers run internally,
  exposed: it takes an **already-scored** `current` (every trace the other MH
  entry points return is one), reads the current log-density from its
  accumulators, executes the model exactly **once** (the proposal), and returns
  `Some((result, scored_trace, log_weight))` on acceptance or `None` on
  rejection - half the cost of the re-scoring variants, and pinned bit-for-bit
  against `adaptive_mcmc_chain` from the same seed. `adapt` selects
  adapt-vs-frozen scales (FG-57). `adaptive_single_site_mh` is now a thin
  wrapper over the `_with_overrides` variant with its signature and its RNG
  consumption unchanged. `proposal_kind_for_support` is exported at the root.

  Contract on `current` for the cached variant, stated on the function: its
  accumulators and per-choice `logp` are trusted, so a hand-assembled trace
  (`insert_choice(.., 0.0)`) must go through a re-scoring entry point first.
  The re-scoring variants take care of this themselves - see FG-N6 below - and
  on rejection now return the **re-scored** current trace rather than a clone
  of the caller's input, so every trace they return is a valid cached-step
  input (FG-40).

### Changed

- **Maintainer binaries are no longer `[dev-dependencies]` (FG-N8)**.
  `cargo-llvm-cov`, `mdbook`, `mdbook-mermaid`, `mdbook-katex`,
  `mdbook-admonish`, `mdbook-linkcheck` and `mdbook-toc` are tools the
  maintainer runs, not libraries this crate links; declaring them compiled
  their entire dependency trees (`reqwest`, `tokio`, ...) into every
  `cargo test` and `cargo clippy --all-targets`. They are `cargo install`ed
  instead (`make install-dev-tools`; the coverage and docs workflows already
  did this). `clap` and `proptest`, declared but referenced by no target,
  went at the same time. `Cargo.lock` shrinks from 461 to 99 packages; the
  published library's `[dependencies]` are untouched. The MSRV CI job keeps
  its manifest-trimming step as a guard for the one remaining dev-dependency
  (`criterion`).
- **FG-N9 lows**:
  - *RJMCMC type-change bookkeeping*: a site that stays at the same address
    but changes value type (`if b { sample("v", Normal) } else { sample("v",
    Poisson) }`) is a death plus a birth. The single-site kernel counted only
    the birth (the fresh sample's prior went into `log q_fwd`) and left the
    old-typed site's prior out of `log q_rev`; `score_given_trace_reconciled`
    likewise listed it under `fresh_addresses` but not `vanished_addresses`.
    Both now report and correct both sides. Pinned by
    `fgn9_type_change_at_same_address_is_corrected_on_both_sides` (analytic
    `P(b=1)` with deliberately unequal prior entropies so the omission cannot
    cancel; fails pre-fix) and
    `fgn9_reconcile_report_lists_a_type_change_as_both_fresh_and_vanished`
    (fails pre-fix).
  - *`Particle` weight invariants*: `normalize_particles` now leaves
    `weight == exp(log_weight)` and `Σ weight = 1` for every particle - it
    used to normalize `weight` while leaving `log_weight` unnormalized, and in
    the all-`-inf` fallback set `weight = 1/n` with `log_weight` still `-inf` -
    so `smc_prior_particles`, `resample_particles` and `adaptive_smc` all
    agree on what the two fields mean. NaN log-weights count as `-inf`
    (FG-N2). Pinned by
    `normalize_particles_keeps_weight_and_log_weight_consistent`.
  - *`CrossoverKernel::mask` is `Box<dyn Fn(..) + Send>`* so a kernel can move
    to a worker thread with the rest of an SMC run. Closures that capture only
    `Send` state (every in-tree and fugue-evo mask) already satisfy it.
  - *`Address::has_prefix`*: a lone trailing `':'` is no longer treated as a
    segment separator - `"a:"` is not a prefix of `"a:b"`, and `"scope:"` is
    not a prefix of `"scope::x"` (`"scope::"` still is). Pinned by
    `fgn9_has_prefix_single_colon_is_not_a_separator`.
  - *Docs*: the remaining "production-ready" claims in `AGENTS.md` and six
    docs pages now say what the README says (well-tested, pre-1.0); the
    `DiscreteUniform` distribution is no longer described as "future" in the
    `Model::SampleI64` and `Handler::on_sample_i64` docs.
- **A strict or safe score of a structurally incompatible trace is now
  well-defined: it terminates and reports, instead of diverging or
  panicking**. `StrictScoreGivenTrace` / `score_given_trace_strict` and
  `SafeScoreGivenTrace` record the first missing or type-mismatched site and
  then keep executing the program (a handler cannot abort `run`). They used to
  hand the program `Default::default()` at that site - `false` for a `Bool`,
  `0.0` for an `f64` - which is not a value the site's prior could have
  produced. fugue-evo's grammar prior read a missing `#leaf` flag as
  "function node, recurse" at every depth and overflowed the stack (reproduced
  at depth ~2 700); a missing `sigma` arrived as `0.0` and
  `Normal::new(mu, 0.0).unwrap()` panicked inside the likelihood. The scorers
  (and the reconciling scorer's duplicate-address branch) now hand the program
  a **deterministic draw from the site's own prior**, seeded by the address:
  execution stays inside the program's support and terminates the way the
  prior does, different sites get independent draws, and the scorers remain
  pure functions of `(base, model)`. The score itself is unchanged in meaning -
  `Err(UnexpectedModelStructure)` naming the first offending site from the
  strict path, the `-inf` `log_prior` sentinel from the safe path (which also
  records the fallback draws so the invalid trace is a complete assignment) -
  and `try_decode_particle`, built on the safe scorer, now returns `Err` for
  such particles rather than recursing or panicking. Well-formed traces are
  untouched: the three scorers still agree with `ScoreGivenTrace` to the bit.
  Documented on `ScoreGivenTrace` (which still panics, by design), both
  non-panicking scorers, `score_given_trace_strict` and `try_decode_particle`.
  Pinned by the seven tests in `tests/f_strict_score_divergence.rs`.

### Fixed

- **A seeded inference run now makes the same draws on 32- and 64-bit
  targets; 64-bit output is unchanged.** Indices were drawn with
  `rng.gen_range(0..n)` over a `usize`, which `rand` 0.8 samples from a `u32`
  on 32-bit targets such as wasm32 and from a `u64` on 64-bit ones. The same
  seed therefore picked different indices, and consumed a different number of
  words, in the browser than natively, so a run could not be reproduced
  across them. Auracle, which runs fugue in wasm, found it. Affected: the site
  pick in single-site MH (every `adaptive_single_site_mh*` and
  `adaptive_mcmc_chain*` entry point), the site pick in tempered SMC's MH
  rejuvenation, `CrossoverKernel`'s pair pick, and ABC-SMC's fallback when
  every weight is zero. All now draw a `u64`, through one crate-internal
  helper. On 64-bit that is the draw a `usize` range always made, so every
  native seeded result is bit-identical to before; a unit test pins the
  helper against the old draw for 64 seeds and `n` up to `usize::MAX`,
  including the next word consumed. `crates/fugue-wasm/tests/cross_target.rs`
  pins a seeded MH run's site sequence, accept count and final generator word,
  and CI runs it both natively and under `wasm-pack test --node`. Before the
  fix the wasm run picked a different sequence.

- **`f64` proposal selection is now a function of the site's distribution,
  never of its current value (FG-N1)**. `Distribution<T>` gains a
  `support(&self) -> Support` method (default `Support::Real`; `Uniform` and
  `Beta` report `Bounded { lower, upper }`, `LogNormal`, `Exponential`,
  `Gamma`, `Weibull`, `ChiSquared` and `InverseGamma` report `Positive`), and
  the single-site kernels pick the proposal from it via
  `proposal_kind_for_support`: `Real` -> Gaussian walk, `Positive` -> log-space
  walk (with the FG-02 Jacobian), `Bounded` -> Gaussian walk reflected at both
  bounds. Explicit `SiteProposal` overrides still win.

  The previous selector chose the log-space walk iff `current > 0` **and** the
  prior density at a probe value of `-1.0` was `-inf`. For `Uniform(-0.5, 0.5)`
  the probe is `-inf` (the support does not contain `-1`), so a positive first
  draw put the site on a walk that can never propose a negative value, and the
  kind was cached per address, so the whole chain inherited the sign of its
  first state (`P(x > 0) = 1.0` against a truth of `0.5`, seed-dependent). In
  SMC rejuvenation the kind was re-chosen per call from the current state, so
  the move was not pi_beta-invariant: a Gaussian step from `x < 0` to `x' > 0`
  has a reverse density of zero that the code treated as symmetric, and mass
  leaked one way until the population sat entirely in the positive half. A
  kernel whose shape depends on the current value is not invariant for the
  target; the support is a property of the site and is safe to select on. The
  probe and the per-address kind cache are gone: nothing about the kind is
  cached across executions, so a distribution whose bounds depend on another
  site (`Uniform(0, sigma)`) gets the bounds of the execution being proposed.
  Foreign distributions that leave the default `Real` get the Gaussian walk,
  which is always correct (out-of-support proposals score `-inf` and reject),
  merely less efficient than a declared support.

  Pinned by `fgn1_bounded_prior_containing_negatives_visits_both_signs` (six
  seeds, `P(x > 0) ~ 0.5`), `fgn1_bounded_prior_matches_analytic_mean_under_factor`
  (`rho ∝ e^{2x}` on `[-1/2, 1/2]`: mean `0.1565`, not the confined `0.291`),
  `fgn1_proposal_kind_is_a_function_of_the_support`, and
  `fgn1_smc_rejuvenation_is_invariant_on_bounded_prior_with_negatives` (mean,
  sign mass, and analytic log-evidence through ten rejuvenation steps per
  tempering stage). Both chain tests fail on the pre-fix selector. The FG-02
  and FG-42 regressions are unchanged and still pass.
- **`NaN` log-weights are sanitised to `-inf` and MH escapes a non-finite
  state (FG-N2)**. A `NaN` log-density is now read as "probability zero" at
  every accumulation point - `factor()` at construction, the `on_factor` and
  `on_observe_*` methods of every shipped handler - and `log_sum_exp` /
  `weighted_log_sum_exp` treat `NaN` terms as `-inf` (new helper
  `core::numerical::nan_to_neg_inf`). The shared Metropolis decision
  (`mh_accept`, used by the single-site kernels, `block_regeneration_mh` and
  SMC rejuvenation) accepts any proposal with a finite density when the
  *current* state's density is not finite, and stays otherwise.

  Previously one `factor(NaN)` made the trace weight `NaN`; in SMC the
  population normalizer became `NaN`, the ESS non-finite, and the tempering
  ladder silently jumped to `beta = 1` with uniform prior weights and a `NaN`
  evidence, returned without error; in MH `NaN >= 0.0` and `u < exp(NaN)` are
  both false, so a chain initialised on a `NaN` state rejected every proposal
  forever. Every consumer had been guarding this itself. There is no other
  reading of an invalid weight under which the trace weight, the SMC
  normalizer and the acceptance ratio all stay well-defined.

  Pinned by `fgn2_factor_nan_accumulates_as_neg_inf`,
  `fgn2_mh_chain_escapes_a_nan_start_and_targets_the_half_normal` (six seeds,
  driven from the exact prior state through `adaptive_single_site_mh`),
  `fgn2_mh_full_chain_driver_survives_nan_factor`,
  `fgn2_smc_does_not_collapse_to_the_prior_on_nan_factor` (with and without
  rejuvenation: log-evidence `ln 1/2`, zero weight on the `NaN` region,
  half-normal mean `0.798` rather than the prior mean `0`), and
  `test_log_sum_exp_treats_nan_as_neg_inf`.
- **Reverse-move densities come from the re-scored current trace, not the
  caller's stored `logp` (FG-N6)**. `block_regeneration_mh` now reads the
  block and vanished-site `logp` terms (and builds its block-deleted base)
  from the `ScoreGivenTrace` re-score it already performs; the SMC
  rejuvenation kernel scores first and proposes from the re-scored trace; and
  `adaptive_single_site_mh` proposes from the re-scored trace (see X-5 below).
  Every re-scoring entry point already paid for `cur_scored` and then ignored
  it. A trace assembled with `insert_choice(.., 0.0)` - every fugue-evo
  `to_trace` / `trace_of` - stores `logp = 0` at each site, so the
  reverse-birth term of a block move or a branch-closing proposal was summed
  as zero and `log alpha` inflated by exactly the missing prior density on the
  very transition meant to correct for the dimension change. `ScoreGivenTrace`
  consumes no randomness, so for handler-produced traces nothing changes: the
  draws are bit-identical.

  Pinned by three exact-equivalence tests
  (`fgn6_{single_site_mh,block_regeneration,smc_rejuvenation}_from_zero_logp_*`):
  from the same seed a step started on the zero-`logp` trace must make the
  same decision and land on the same fully scored state as one started on the
  scored trace, over hundreds of seeds that include branch-closing moves. The
  block and rejuvenation tests fail on the pre-fix code.
- **`adaptive_smc_with_kernel` no longer ignores the kernel when
  `rejuvenation_steps == 0`, and particles enter every sweep with uniform
  weights (FG-N3, FG-N7)**. `PopulationKernel` gains `is_identity(&self) ->
  bool` (default `false`; `NoKernel` returns `true`), and the FG-43 shortcut -
  a single prior-importance reweight with no tempering ladder - is taken only
  when there is nothing that moves particles: no rejuvenation *and* an
  identity kernel. A `CrossoverKernel` with `rejuvenation_steps == 0` (the
  configuration fugue-evo's grammar SMC ships by default) used to be
  silently skipped because `kernel.sweep` lives inside the ladder the shortcut
  bypasses. Resampled clones now carry `weight = 1/n`, `log_weight = -ln n`
  instead of the beta-stale importance weights of the particles they were
  copied from, matching what the `PopulationKernel` contract (W) already told
  kernel authors to expect. Pinned by
  `fgn3_non_identity_kernel_is_applied_with_zero_rejuvenation_steps` (a
  recording kernel that asserts the weight contract on entry and is swept only
  at intermediate `beta`) and
  `fgn3_crossover_kernel_without_rejuvenation_is_applied_and_invariant`
  (analytic posterior means and log-evidence through the crossover sweeps).
- **`sequence_vec` / `traverse_vec` / `plate!` no longer recurse at
  construction over runs of `Pure` (FG-N5)**. `bind` on a `Pure` calls its
  continuation immediately and that continuation tail-called the next
  element's, so `k` consecutive `pure`s were `k` nested frames and
  `plate!(i in 0..100_000 => pure(i))` overflowed before `run` was reached
  (the FG-19 fix covered effectful elements only). Consecutive `Pure` values
  are now batched into one closure that extends the accumulator and calls the
  following continuation once; construction and interpretation are O(1) in
  stack depth for any mix of `pure` and effects, and input order is preserved
  across batch boundaries. Pinned by
  `fgn5_plate_over_pure_is_stack_safe_at_construction` (100 000 `pure`s on a
  512 KiB stack; overflows pre-fix) and
  `fgn5_sequence_vec_mixed_pure_and_effects_preserves_order_on_small_stack`.
- **Left-nested `bind` chains are documented as O(N) stack / O(N²) time, with
  the stack-safe shapes spelled out (FG-N4)**. `let mut m = ..; for .. { m =
  m.bind(..) }` wraps the first node's continuation once per iteration; the
  FG-19 trampoline removes recursion *across* nodes, not inside one node's
  continuation tower, and this is inherent to the CPS encoding (a
  Codensity-style `Model` would remove it and is out of scope for a patch
  release). Measured envelope in a debug build: ~5 000 observes on a 2 MiB
  thread stack (10 000 overflows), ~20 000 on 8 MiB (40 000 overflows), with
  20 000 nodes taking 20 s. `ModelExt::bind` now says so and names the
  alternatives - `traverse_vec` / `plate!` for independent sites, a
  build-from-the-back fold whose continuations *return* the rest of the chain
  for sequentially dependent ones - and the `monad` and `smc` explorables,
  which taught the left-nested loop, carry a warning with the right-nested
  version. Pinned by `fgn4_left_nested_bind_chain_of_a_few_thousand_observes_runs`
  (3 000 observes on 2 MiB: the documented envelope stays true) and
  `fgn4_traverse_vec_and_right_nested_fold_are_stack_safe_for_100k_observes`
  (both recommended shapes at 100 000 observes on 512 KiB).

## [0.2.2] - 2026-08-05

### Added

- **Retention thinning on the adaptive MCMC chain drivers**:
  `adaptive_mcmc_chain_thinned` and
  `adaptive_mcmc_chain_with_overrides_thinned` take a `thin: usize` and push
  only every `thin`-th draw. `adaptive_mcmc_chain` and
  `adaptive_mcmc_chain_with_overrides` are now `thin = 1` wrappers with their
  signatures and behaviour unchanged.

  Purely a **memory** change with no statistical content. The existing drivers
  materialize every iteration — an `(A, Trace)` per step, pushed into the `Vec`
  returned by value — so a caller that wanted a thinned subsequence (the common
  case for autocorrelated single-site draws) had to hold the entire chain live
  before discarding most of it. For a structure-varying model with ~140 sites
  over a 10 000-step chain that is ~10 000 `Trace` clones of ~140 `BTreeMap`
  entries resident at once to keep 500, which on a 32-bit wasm heap is a
  plausible OOM rather than mere waste — and the caller's only lever was to
  shorten the chain, paying in statistics for a memory problem.

  **The retained draws are bit-identical to thinning the full chain.** `thin`
  gates the `push` and nothing else: every transition still runs, so the RNG is
  consumed in the same order and quantity and the kept draws are the *same*
  draws, not merely draws from the same distribution. Retained indices are
  `0, thin, 2·thin, …`, matching `Iterator::step_by`; `thin = 0` normalizes to
  `1`. Pinned by an equality test against `step_by` at three strides over a
  multi-site model, asserting both values and trace weights, plus the two edge
  cases.

## [0.2.1] - 2026-07-28

EA-as-PPL upstream primitives (F1-F6 of the cross-repo plan, tracking issue
[#44](https://github.com/alexnodeland/fugue/issues/44)): the additive machinery
that lets an evolutionary-computation layer run genuinely PPL-native inference
- population-coupled SMC moves, block regeneration, and trace surgery.

### Added

- **Population-coupled SMC kernels (F4)**: object-safe `PopulationKernel<A>`
  trait with the pi_beta-product invariance contract (W/T/S/E) documented on
  the trait; `NoKernel` identity kernel; generic mask-driven `CrossoverKernel`
  (pairwise block-swap Metropolis move on the product target - a symmetric
  involution, Hastings ratio 1); and `adaptive_smc_with_kernel`, which invokes
  the kernel after each intermediate resample + rejuvenation and never at the
  terminal beta = 1 step (FG-43). `adaptive_smc` is now defined as
  `adaptive_smc_with_kernel(.., &mut NoKernel)` with its signature unchanged.
  Pinned by product-invariance, weight-preservation (bit-identical across a
  sweep), log-evidence non-corruption vs analytic marginal likelihood (FG-58),
  and joint-support truncation tests.
- **Block-regeneration MH (F2)**: `block_regeneration_mh` - delete the choices
  at an address set S, replay the model via `score_given_trace_reconciled`
  (fresh prior draws at S), and accept with the prior-cancelling ratio
  including fresh/vanished RJMCMC bookkeeping. For fixed structure the ratio
  collapses to `beta * delta-loglik`. Note: unlike the single-site kernels
  there is deliberately **no dimension-selection term** - the block is fixed by
  the caller, not selected uniformly from a state-dependent site set. Pinned by
  conjugate Beta-Bernoulli validation, product-Normal analytic posterior,
  trans-dimensional switch-gated-branch analytic posterior, and fresh-rescore
  equality (FG-48) tests.
- **Trace subtree surgery (F3)**: boundary-aware `Address::has_prefix`
  (recognizes `#`, `::`, `/` segment separators; does not treat `"gene"` as a
  prefix of `"generation"`) and `Trace::{extract_prefix, truncate_prefix,
  graft_prefix}`. All three deliberately leave the flat, non-address-keyed log
  accumulators zeroed/stale - the only correct recomputation is a model
  re-score, which the F2/F4 kernels perform. Pinned by boundary, round-trip,
  graft-then-rescore-equality, and accumulator-zeroing tests.
- **Decode-replay helpers (F5)**: `decode_particle` / `decode_particles`
  recover the model return value (e.g. a decoded genome) from a particle trace
  by replaying under `ScoreGivenTrace`; fallible `try_decode_particle` (backed
  by `SafeScoreGivenTrace`) for traces of uncertain provenance. `Particle`
  deliberately does not cache the return value (would force `A: Clone` through
  resampling and break the FG-59 move-not-clone construction).
- **Crate-root re-export widening (F6)**: `SMCResult` (previously returned by
  `adaptive_smc` yet unreachable by name from the root), `smc_prior_particles`,
  `normalize_particles`, `resample_particles`, `rejuvenate_particles`,
  `systematic_resample`, `stratified_resample`, `multinomial_resample`,
  `score_given_trace_reconciled`, `ReconcileReport`, plus all new F2/F4/F5
  items. Pinned by a root-import integration test.

### Fixed

- **SMC rejuvenation now moves non-F64 sites (F1)**: `tempered_single_site_mh`
  previously collected only `ChoiceValue::F64` sites and returned
  `current.clone()` otherwise, so a population of pure Bool/U64/Usize traces
  (bit-string or permutation genomes) was silently frozen during rejuvenation.
  It now picks the target uniformly over all sites and dispatches by value type
  through the same typed proposal machinery as `adaptive_single_site_mh`
  (flip for Bool, reflected discrete walk for U64, prior-resample for Usize,
  integer walk for I64, Gaussian/log-space walk for F64), with the tempered
  trans-dimensional acceptance
  `delta-log-prior + beta * delta-loglik + (log q_rev - log q_fwd) + dim_term`.
  Pinned by a Bool-population movement regression and an independent-Bernoulli
  analytic-posterior test.

### Added (carried from the pre-0.2.1 unreleased queue)

- **Incremental HMC session API**: `HmcSession` exposes the HMC kernel one
  transition at a time (`step`, `step_recorded` with full leapfrog
  trajectories and per-point Hamiltonians, `set_step_size`/`set_n_leapfrog`
  live retuning). `hmc_chain` is now a thin wrapper over it; same-seed
  equivalence is pinned by test. New public types: `HmcSession`,
  `HmcStepInfo`, `LeapfrogPoint`.
- **`crates/fugue-wasm`** (unpublished workspace member): wasm-bindgen
  bindings that run the real crate in the browser — a `prob!`-subset DSL
  interpreted into actual `Model` combinators, incremental multi-chain MH
  (`WasmMh`), incremental HMC (`WasmHmc`), a bootstrap particle filter over
  fugue's SMC primitives (`WasmParticleFilter`), one-shot adaptive tempered
  SMC with log-evidence (`wasm_smc_run`), and log-joint grid evaluation for
  posterior heatmaps (`log_joint_grid`). Powers the docs' Playground page
  and the WASM-backed explorable widgets (mirrored-JS math remains only as
  a fallback).

## [0.2.0] - 2026-07-13

The entries below summarize a full-crate audit remediation (170 findings,
tracked as `FG-01` .. `FG-64` in the project's audit record) organized by
area. Each bullet range names the finding IDs addressed in that area; a later
pass appends the individual per-finding change lines under each heading.

### Correctness — MCMC / Metropolis-Hastings (FG-01, FG-02, FG-10 – FG-12, FG-35 – FG-42, FG-57)

Proposal-distribution corrections, normalized and multi-chain effective
sample size, split-R-hat, autocorrelation/Geweke diagnostics, and removal of
redundant recomputation in the adaptive MH sampler.

### Correctness — Sequential Monte Carlo (FG-03, FG-13, FG-43, FG-58, FG-59)

Prior-cancelled (not prior-squared) importance weights, weight-preserving
rejuvenation, no terminal resample, an unbiased log-evidence estimate, and a
move-not-clone particle construction path.

### Correctness — Approximate Bayesian Computation (FG-09, FG-34)

Importance-weighted ABC-SMC (replacing a biased prior-replacement heuristic)
with bounded, typed-error attempt budgets instead of unbounded loops or
panics on an empty population.

### Correctness — Variational Inference (FG-04, FG-16, FG-17, FG-18, FG-44, FG-46, FG-60)

Support-matched guide families (Normal/LogNormal/Beta) instead of a
one-size-fits-all Normal, both location *and* scale optimized via
common-random-numbers finite-difference gradients, an ELBO-plateau
convergence test, a corrected (non-double-counted) prior-baseline ELBO, and
exact (not moment-matched) Beta sampling.

### New — Hamiltonian Monte Carlo (FG-31) and expanded distribution coverage

A new gradient-based (finite-difference force, exact Metropolis correction)
HMC kernel, plus seven new distributions (StudentT, Cauchy, Laplace, Weibull,
ChiSquared, InverseGamma, DiscreteUniform) bringing the total to 17.

### Runtime / handler correctness (FG-47 and related)

Duplicate-address and structure-mismatch detection in the replay/scoring
interpreters now returns a typed `FugueError` (`AddressConflict`,
`UnexpectedModelStructure`) instead of panicking.

### Performance (FG-05, FG-22, FG-24, FG-62 – FG-64)

`Arc<str>` addressing, removal of a dead memory-pooling subsystem, and
realistic end-to-end benchmarks in place of micro-benchmarks that didn't
reflect actual usage.

### Documentation, examples, and API surface hygiene (FG-23, FG-25, FG-33, FG-50, FG-51)

- **FG-23**: Replaced the "production-ready" tagline (README, mdBook home
  page, and a stale duplicate landing page) with accurate positioning:
  type-safe, monadic, pre-1.0, actively developed. Added an explicit
  pre-1.0 SemVer policy note.
- **FG-25**: Added `examples/smc_inference.rs`, `examples/abc_inference.rs`,
  and `examples/vi_inference.rs` — the first examples anywhere in the crate
  (README, `examples/`, or mdBook) to exercise `adaptive_smc`,
  `abc_smc_weighted`, and `optimize_meanfield_vi_with_config`, each checked
  against a closed-form posterior. Wired into a new mdBook "Advanced
  Inference" tutorial section. Added `hmc_chain` to the README's example
  index.
- **FG-33**: Removed 11 of 22 `ErrorCode` variants (and the `FugueError`
  variants/constructors/macro that existed only to hold them) that no code
  path in the crate ever constructed: `NumericalOverflow`,
  `NumericalUnderflow`, `NumericalInstability`, `InvalidLogDensity`,
  `ModelExecutionFailed`, `InferenceConvergenceFailed`,
  `InsufficientSamples`, `InvalidInferenceConfig`, `TraceCorrupted`,
  `TraceReplayFailed`, `UnsupportedType`. The 11 surviving codes are each
  verified live (grepped construction sites) in `src/error.rs`'s module
  docs. ABC and VI's own failure modes (`ABCError`, `GuideError`) keep their
  dedicated, more precise error types rather than being folded into this
  general enum.
- **FG-50**: README/mdBook now state the exact distribution count (17,
  enumerated) instead of the ambiguous "10+".
- **FG-51**: The README's unverified "1.70+" claim was wrong: real
  `rustc 1.70.0` fails to build the crate (an `E0659` ambiguous-name error on
  `pub mod core` vs. the `core` extern-prelude crate, and
  `usize::is_multiple_of`, stable only since 1.87.0). Pinned the verified
  floor, `rust-version = "1.87"`, in `Cargo.toml`, corrected the README/mdBook
  badges accordingly, and added a dedicated MSRV job to
  `.github/workflows/ci.yml` that actually builds against `rustc 1.87.0`.

[Unreleased]: https://github.com/alexnodeland/fugue/compare/v0.1.0...HEAD
