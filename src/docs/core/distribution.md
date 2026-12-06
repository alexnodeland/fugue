# Distributions

Fugue's distribution system solves a fundamental problem in probabilistic programming: **type safety without sacrificing statistical expressiveness**. This document explains the architectural decisions behind Fugue's type-safe distributions, when to use each distribution, and how they compose with the Model system.

## The Type Safety Problem

Traditional probabilistic programming libraries force all distributions to return `f64`, leading to:

- **Runtime errors**: `array[sample.round() as usize]` can panic
- **Awkward comparisons**: `if bernoulli_sample == 1.0` instead of natural boolean logic
- **Casting overhead**: Converting counts back to integers for arithmetic
- **Semantic confusion**: Is this `f64` a probability, count, or continuous value?

## Fugue's Solution: Natural Return Types

Each distribution returns its **mathematically appropriate type**, enabling:

| Problem            | Traditional PPL        | Fugue Solution | Benefit                                 |
| ------------------ | ---------------------- | -------------- | --------------------------------------- |
| Boolean outcomes   | `f64` (0.0/1.0)        | **`bool`**     | Natural `if` statements, no comparisons |
| Count data         | `f64` (needs casting)  | **`u64`**      | Direct arithmetic, no precision loss    |
| Category selection | `f64` (risky indexing) | **`usize`**    | Safe array indexing, no bounds checking |
| Continuous values  | `f64` ✓                | **`f64`** ✓    | Unchanged, as expected                  |

## Distribution Selection Guide

### When to use each distribution

| Use Case                      | Distribution         | Return Type | Key Benefit                    |
| ----------------------------- | -------------------- | ----------- | ------------------------------ |
| **Binary decisions**          | `Bernoulli`          | `bool`      | Natural branching logic        |
| **Count processes**           | `Poisson`            | `u64`       | Direct arithmetic on counts    |
| **Success counting**          | `Binomial`           | `u64`       | Natural trial counting         |
| **Overdispersed counts**      | `NegativeBinomial`   | `u64`       | Variance above the Poisson's   |
| **Overdispersed successes**   | `BetaBinomial`       | `u64`       | Trials sharing an unknown rate |
| **Category selection**        | `Categorical`        | `usize`     | Safe array/vec indexing        |
| **Continuous parameters**     | `Normal`             | `f64`       | Standard continuous modeling   |
| **Positive scales**           | `LogNormal`, `Gamma` | `f64`       | Natural for variance, rates    |
| **Scale priors**              | `HalfNormal`         | `f64`       | Non-negative, light-tailed     |
| **Probabilities/proportions** | `Beta`               | `f64`       | Conjugate priors for Bernoulli |
| **Waiting times**             | `Exponential`        | `f64`       | Memoryless processes           |
| **Bounded intervals**         | `Uniform`            | `f64`       | Uninformative priors           |

### Decision flowchart

```text
Is your random variable...
├─ Binary (yes/no, success/failure)? → Bernoulli → bool
├─ A count (0, 1, 2, ...)?
│  ├─ Fixed trials? → Binomial → u64
│  └─ Rate-based events? → Poisson → u64
├─ A category choice? → Categorical → usize
└─ Continuous?
   ├─ Unbounded? → Normal → f64
   ├─ Positive only?
   │  ├─ Multiplicative/skewed? → LogNormal → f64
   │  └─ Rate/scale parameter? → Gamma/Exponential → f64
   ├─ On [0,1]? → Beta → f64
   └─ Bounded interval? → Uniform → f64
```

## Architectural Patterns

### Pattern: Type-Safe Branching

```rust
use fugue::*;

// ✅ Natural boolean logic - no comparisons needed
let strategy = sample(addr!("risky"), Bernoulli::new(0.3).unwrap())
    .bind(|take_risk| {
        if take_risk {  // Direct boolean usage!
            sample(addr!("high_reward"), Normal::new(10.0, 3.0).unwrap())
        } else {
            sample(addr!("safe_reward"), Normal::new(5.0, 1.0).unwrap())
        }
    });
```

### Pattern: Safe Indexing

```rust
# use fugue::*;
# 
// ✅ No casting, no bounds checking needed
let options = vec!["aggressive", "moderate", "conservative"];
let choice = sample(addr!("strategy"), Categorical::uniform(3).unwrap())
    .map(move |idx| options[idx].to_string());  // Direct, safe indexing!
```

### Pattern: Count Arithmetic

```rust
use fugue::*;

// ✅ Direct arithmetic on natural count types
let events = sample(addr!("events"), Poisson::new(4.0).unwrap())
    .bind(|count| {
        let bonus = if count > 5 { count * 2 } else { count };  // Direct u64 arithmetic!
        pure(bonus)
    });
```

### Pattern: Hierarchical Modeling

```rust
use fugue::*;

// Type-safe hierarchical model with natural conjugacy
let model = sample(addr!("success_rate"), Beta::new(2.0, 5.0).unwrap())  // Prior
    .bind(|p| {
        sample(addr!("trials"), Binomial::new(20, p).unwrap())  // Likelihood → u64
            .bind(|successes| {
                let rate = successes as f64 / 20.0;  // Natural conversion when needed
                pure(rate)
            })
    });
```

## Design Principles

### 1. **Type Safety First**

Every distribution returns the type that makes semantic sense for its domain, eliminating a whole class of runtime errors.

### 2. **Zero-Cost Abstractions**

No boxing, no dynamic dispatch for common operations. The type system does the work at compile time.

### 3. **Composability**

Distributions work seamlessly with Fugue's `Model` system and with each other in hierarchical structures.

### 4. **Statistical Correctness**

All implementations use numerically stable algorithms with proper parameter validation.

### 5. **Rust Idioms**

Distributions feel natural in Rust code - no fighting the type system or borrowing rules.

## Integration with Model System

### Dual Usage Pattern

Distributions work both **inside** and **outside** the Model system:

```rust
use fugue::*;
use rand::thread_rng;

// Inside Model system (for probabilistic programs)
let model: Model<bool> = sample(addr!("coin"), Bernoulli::new(0.5).unwrap());

// Outside Model system (for direct statistical computation)
let coin = Bernoulli::new(0.5).unwrap();
let flip: bool = coin.sample(&mut thread_rng());
let prob: f64 = coin.log_prob(&true);
```

### Handler Compatibility

All distributions work with every Fugue handler (prior, replay, MCMC, etc.) without modification - the type safety is preserved throughout the inference pipeline.

### Site Metadata for Handlers

A handler sees only `(addr, dist)` at a site. There are two ways to give it more:

- **Carry it with the distribution.** Every built-in distribution exposes itself through `Distribution::as_any`, so a handler can recognise it with `dist.downcast_ref::<Categorical>()` and read its `probs()` directly, rather than probing `log_prob` over the support. `WithMeta<D, M>` attaches metadata `M` to a distribution `D`, such as a question, the names of the options or a slice of state. It samples and scores exactly as `D` does, so only a handler that looks for it can tell the difference. Use this for metadata that belongs to the site, including metadata that depends on earlier draws.
- **Keep it in the handler.** Metadata that is known outside the model can live in a `HashMap<Address, M>` that the handler holds and looks up by `addr`. The model doesn't change.

```rust
# use fugue::*;
#[derive(Clone)]
struct Question {
    options: Vec<&'static str>,
}

let site = WithMeta::new(
    Categorical::new(vec![0.7, 0.2, 0.1]).unwrap(),
    Question { options: vec!["search", "edit", "test"] },
);

// What a handler's `on_sample_usize` receives, and how it reads the site. A
// handler that gets `None` falls back to its usual behaviour.
let dist: &dyn Distribution<usize> = &site;
if let Some(q) = dist.downcast_ref::<WithMeta<Categorical, Question>>() {
    assert_eq!(q.meta().options[0], "search");
    assert_eq!(q.dist().probs()[0], 0.7);
}
```

## Cumulative Probabilities and Quantiles

`log_prob` answers "how dense is the distribution here"; the [`Cdf`] trait answers "how much of it lies below here", and its inverse. It is implemented for `Normal`, `Gamma`, `Beta`, `StudentT`, `Poisson` and `Binomial`:

| Method | Meaning |
| --- | --- |
| `cdf(&x)` | `P(X ≤ x)` |
| `survival(&x)` | `P(X > x)`, computed directly so that a small upper tail keeps its digits |
| `quantile(p)` | the smallest `x` with `cdf(x) ≥ p`; an error for `p` outside `[0, 1]` |

That is what a credible interval, a tail probability, a p-value or an inverse-CDF draw is made of:

```rust
# use fugue::*;
// A Beta(3, 9) posterior for a success rate, e.g. a Beta(1, 1) prior after
// 2 successes in 10 trials: its central 95% interval, and the probability
// that the rate is above one half.
let posterior = Beta::new(3.0, 9.0).unwrap();
let (lo, hi) = (posterior.quantile(0.025).unwrap(), posterior.quantile(0.975).unwrap());
assert!(lo < 0.25 && 0.25 < hi);
assert!((posterior.cdf(&hi) - posterior.cdf(&lo) - 0.95).abs() < 1e-12);
let above_half = posterior.survival(&0.5);
assert!(above_half > 0.03 && above_half < 0.04);

// The two-sided 5% critical value of a t-test with 12 degrees of freedom.
let t = StudentT::new(12.0, 0.0, 1.0).unwrap();
assert!((t.quantile(0.975).unwrap() - 2.178_812_829_667_229).abs() < 1e-12);

// Counts: the chance of at most 3 events when 7.5 are expected, and the
// smallest stock level that covers demand 99% of the time.
let demand = Poisson::new(7.5).unwrap();
assert!(demand.cdf(&3) < 0.06);
assert_eq!(demand.quantile(0.99).unwrap(), 15);

// A uniform draw pushed through the quantile function is a draw from the
// distribution, so a quantile is also a way to sample by inversion.
let u = 0.3;
let draw = Gamma::new(2.0, 0.5).unwrap().quantile(u).unwrap();
assert!((Gamma::new(2.0, 0.5).unwrap().cdf(&draw) - u).abs() < 1e-13);
```

Both tails are accurate: where `cdf` is within rounding of 1, read the tail from `survival` rather than from `1.0 - cdf`. The building blocks (`erf`, `erfc`, the regularized incomplete gamma and beta functions, the normal quantile) are public in [`core::numerical`](crate::core::numerical), each with its measured accuracy.

## Evolution Strategy

- **Stable API**: The `Distribution<T>` trait and core distributions are considered stable
- **Extensibility**: New distributions follow the same type-safe pattern
- **Backwards Compatibility**: Adding distributions doesn't break existing code
- **Performance**: Optimizations happen at the implementation level, not the interface

## Common Anti-Patterns

❌ **Don't cast unnecessarily**

```rust
# use fugue::*;
# 
// Bad - unnecessary casting
let count = sample(addr!("count"), Poisson::new(3.0).unwrap())
    .map(|c| c as f64);
```

❌ **Don't use f64 distributions for discrete data**

```rust
# use fugue::*;
# 
// Bad - using Normal for binary choice
let choice = sample(addr!("choice"), Normal::new(0.5, 0.1).unwrap())
    .map(|x| x > 0.5);  // Error-prone!
```

✅ **Do use natural types**

```rust
# use fugue::*;
# 
// Good - let the type system help you
let choice = sample(addr!("choice"), Bernoulli::new(0.5).unwrap());
let count = sample(addr!("count"), Poisson::new(3.0).unwrap());
```

## See Also

- **Implementation**: Individual distribution docs for parameter details and mathematical properties
- **Model Integration**: How distributions compose with `sample()` and `observe()` in the Model system
- **Inference**: How type-safe distributions work with MCMC, VI, and other inference algorithms
- **Examples**: Real-world usage patterns in `examples/` directory
