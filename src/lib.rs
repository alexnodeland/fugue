// Copyright (c) 2025 Alex Nodeland
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or http://www.apache.org/licenses/LICENSE-2.0>
// or the MIT license <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your option.
// This file may not be copied, modified, or distributed except according to those terms.

#![doc = include_str!("../README.md")]
// Allow large error types for rich error context
#![allow(clippy::result_large_err)]

pub mod core;
pub mod error;
pub mod inference;
pub mod macros;
#[cfg(feature = "program")]
pub mod program;
pub(crate) mod rng;
pub mod runtime;

pub use core::address::Address;
// `addr!` macro is exported at the crate root via #[macro_export]
pub use core::conjugate::{
    beta_bernoulli_log_marginal, beta_binomial_log_marginal, beta_posterior,
    dirichlet_categorical_log_marginal, dirichlet_log_pdf, dirichlet_log_predictive,
    dirichlet_multinomial_log_marginal, dirichlet_posterior, dirichlet_predictive,
    gamma_exponential_log_marginal, gamma_exponential_log_marginal_from_stats,
    gamma_exponential_posterior, gamma_exponential_posterior_from_stats,
    gamma_poisson_log_marginal, gamma_poisson_log_marginal_from_stats, gamma_poisson_posterior,
    gamma_poisson_posterior_from_stats, ln_multinomial_coefficient, ln_multivariate_beta,
    multinomial_log_pmf, normal_inverse_gamma_log_marginal,
    normal_inverse_gamma_log_marginal_from_stats, normal_inverse_gamma_posterior,
    normal_inverse_gamma_posterior_from_stats, normal_normal_log_marginal,
    normal_normal_log_marginal_from_stats, normal_normal_posterior,
    normal_normal_posterior_from_stats, sample_dirichlet, Dirichlet, Multinomial, NormalStats,
    PoissonStats,
};
pub use core::distribution::{
    Bernoulli, Beta, BetaBinomial, Binomial, Categorical, Cauchy, Cdf, ChiSquared, DiscreteUniform,
    Distribution, Exponential, Gamma, HalfNormal, InverseGamma, Laplace, LogNormal,
    NegativeBinomial, Normal, Poisson, StudentT, Support, Uniform, Weibull, WithMeta,
};
pub use core::model::{
    factor, factor_at, guard, observe, pure, sample, sample_bool, sample_f64, sample_i64,
    sample_u64, sample_usize, sequence_vec, traverse_vec, zip, Model, ModelExt, SampleType,
};
pub use runtime::async_handler::{run_async, AsyncHandler, FromSync};
pub use runtime::delegate::{Delegate, Overrides};
pub use runtime::handler::Handler;
pub use runtime::interpreters::{
    score_given_trace_reconciled, PriorHandler, ReconcileReport, ReplayHandler, SafeReplayHandler,
    SafeScoreGivenTrace, ScoreGivenTrace,
};
pub use runtime::observe_check::{
    run_with_unique_observations, CheckObservations, ObservedAddresses,
};
pub use runtime::record::{run_recorded, RecordSites, SiteWeights};
pub use runtime::trace::{Choice, ChoiceValue, Trace};

// Re-export key inference methods
pub use core::numerical::{log1p_exp, log_sum_exp, normalize_log_probs, safe_ln};
pub use error::{ErrorCategory, ErrorCode, ErrorContext, FugueError, FugueResult, Validate};
pub use inference::abc::{
    abc_rejection, abc_scalar_summary, abc_smc, DistanceFunction, EuclideanDistance,
};
pub use inference::convergence::{
    ess_bulk, ess_mean, ess_quantile, ess_tail, mcse_mean, mcse_quantile, rank_normalized_r_hat,
    split_r_hat,
};
pub use inference::diagnostics::{
    classic_r_hat_f64, extract_bool_values, extract_f64_values, extract_i64_values,
    extract_u64_values, extract_usize_values, print_diagnostics, r_hat_f64,
    summarize_f64_parameter, Diagnostics, ParameterSummary,
};
pub use inference::enumerate::{enumerate_posterior, Assignment, Enumeration, EnumerationError};
pub use inference::hmc::{
    hmc_chain, hmc_chain_unconstrained, hmc_density_chain, HMCConfig, HmcDensitySession,
    HmcSession, HmcStepInfo, LeapfrogPoint, LogDensity, Unconstrained,
};
pub use inference::mcmc_utils::{
    effective_sample_size_mcmc, effective_sample_size_multichain, geweke_diagnostic,
    DiminishingAdaptation,
};
pub use inference::mh::{
    adaptive_mcmc_chain, adaptive_mcmc_chain_thinned, adaptive_mcmc_chain_with_overrides,
    adaptive_mcmc_chain_with_overrides_thinned, adaptive_single_site_mh,
    adaptive_single_site_mh_cached, adaptive_single_site_mh_with_overrides, block_regeneration_mh,
    proposal_kind_for_support, SiteProposal,
};
pub use inference::smc::{
    adaptive_smc, adaptive_smc_replicated, adaptive_smc_with_kernel, decode_particle,
    decode_particles, effective_sample_size, log_evidence_estimate, multinomial_resample,
    normalize_particles, rejuvenate_particles, resample_particles, smc_extend, smc_prior_particles,
    stratified_resample, systematic_resample, try_decode_particle, CrossoverKernel,
    LogEvidenceEstimate, NoKernel, Particle, PopulationKernel, ResamplingMethod, SMCConfig,
    SMCExtension, SMCResult,
};
pub use inference::validation::{
    ks_test_distribution, test_conjugate_beta_bernoulli_model, test_conjugate_normal_model,
    ConjugateBetaBernoulliConfig, ConjugateNormalConfig, ValidationResult,
};
pub use inference::vi::{elbo_with_guide, optimize_meanfield_vi, MeanFieldGuide, VariationalParam};
