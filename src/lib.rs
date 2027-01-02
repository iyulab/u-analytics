//! # u-analytics
//!
//! Statistical process control (SPC), process capability analysis, Weibull
//! reliability, and change-point detection.
//!
//! This crate provides industrial quality analysis tools that are
//! domain-agnostic — they operate on raw `f64` data without knowledge
//! of manufacturing, scheduling, or any specific consumer domain.
//!
//! ## Modules
//!
//! - [`spc`] — Control charts (X̄-R, X̄-S, I-MR, P, NP, C, U) with run rules
//! - [`capability`] — Process capability indices (Cp, Cpk, Pp, Ppk, Cpm)
//! - [`weibull`] — Weibull parameter estimation (MLE, MRR) and reliability analysis
//! - [`survival`] — Kaplan-Meier survival curve of right-censored times: median, restricted mean and their intervals — and the cumulative incidence of competing causes
//! - [`detection`] — Change-point detection (CUSUM, EWMA, PELT)
//! - [`smoothing`] — Time series smoothing (SES, Holt, Holt-Winters)
//! - [`seasonality`] — Periodogram and dominant-period estimation (AutoPeriod)
//! - [`decomposition`] — Seasonal-trend decomposition by Loess (STL)
//! - [`correlation`] — Correlation analysis (Pearson, Spearman, Kendall, matrices)
//! - [`regression`] — Regression analysis (simple, multiple OLS, VIF, prediction intervals)
//! - [`accuracy`] — Error measures of predictions (MAE, RMSE, CV(RMSE), NMBE)
//! - [`distribution`] — Distribution analysis (ECDF, histogram bins, QQ-plot, KS test)
//! - [`testing`] — Hypothesis testing (t-tests, ANOVA, chi-squared, normality)
//! - [`two_by_two`] — How much two proportions differ: relative risk, odds ratio, risk difference and their intervals
//! - [`counter`] — Increments of a cumulative counter; readings at which it stood still and caught up
//! - [`error`] — Refusals shared by more than one module ([`error::TimeSeriesError`])
//! - [`msa`] — Measurement System Analysis (Gage R&R, ANOVA method; Type 1 gage study, `Cg` and `Cgk`)
//!
//! ## Design Philosophy
//!
//! - **Domain-agnostic**: No manufacturing or process-specific types
//! - **Numerical stability**: Leverages `u-numflow` for stable statistics
//! - **Research-backed**: All algorithms reference academic literature

/// This crate's version, as published (`CARGO_PKG_VERSION`) — for a consumer
/// that reports what it was built against without reading a lock file.
///
/// ```
/// assert!(!u_analytics::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod accuracy;
pub mod capability;
pub mod correlation;
pub mod counter;
pub mod decomposition;
pub mod detection;
pub mod distribution;
pub mod equivalence;
pub mod error;
pub mod msa;
mod pairwise_slopes;
pub mod point_process;
pub mod regression;
pub mod seasonality;
pub mod smoothing;
pub mod spc;
pub mod survival;
pub mod testing;
pub mod tolerance;
pub mod two_by_two;
pub mod weibull;

/// The JSON wire contract shared by the `ffi` and `wasm` transports.
#[cfg(any(feature = "ffi", feature = "wasm"))]
mod wire;

#[cfg(any(feature = "ffi", feature = "wasm"))]
mod objects_only;

#[cfg(all(test, any(feature = "wasm", feature = "ffi")))]
mod finite_out;

#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(all(test, feature = "wasm"))]
mod engine_card;

#[cfg(feature = "ffi")]
pub mod ffi;

// The README's Rust examples are the first code most users copy, so they are
// compiled and run with the doc-tests. Without this they were checked by
// nothing, and one stopped compiling when a constructor began returning
// `Result` without any test noticing.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
