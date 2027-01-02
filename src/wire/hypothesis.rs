//! Hypothesis tests (WebAssembly; the C transport does not carry them yet).
//!
//! Each core checks what it can name -- sizes, shapes, the domain of a count or
//! an expected frequency -- and refuses with the argument and the row. What is
//! left when the test still returns `None` is data with no variation, refused
//! as `invalid_input` naming the argument.

use super::*;

/// A test statistic, its degrees of freedom and two-sided p-value.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct TestResultDto {
    pub(crate) statistic: f64,
    pub(crate) df: f64,
    pub(crate) p_value: f64,
}

impl From<crate::testing::TestResult> for TestResultDto {
    fn from(r: crate::testing::TestResult) -> Self {
        TestResultDto {
            statistic: r.statistic,
            df: r.df,
            p_value: r.p_value,
        }
    }
}

/// One-way ANOVA table.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AnovaDto {
    pub(crate) f_statistic: f64,
    pub(crate) df_between: usize,
    pub(crate) df_within: usize,
    pub(crate) p_value: f64,
    pub(crate) ss_between: f64,
    pub(crate) ss_within: f64,
}

/// Shapiro-Wilk W and its p-value.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct ShapiroWilkDto {
    pub(crate) w: f64,
    pub(crate) p_value: f64,
}

/// Mann-Kendall trend test with Sen's slope.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct MannKendallDto {
    pub(crate) s_statistic: i64,
    pub(crate) variance: f64,
    pub(crate) z_statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) kendall_tau: f64,
    pub(crate) sen_slope: f64,
}

pub(super) fn no_variation(test: &str, param: &'static str) -> WireError {
    WireError::degenerate_data(format!(
        "{test}: {param} has no variation (every value is the same), so the statistic is undefined"
    ))
    .about(param)
}

fn both_constant(test: &str) -> WireError {
    WireError::degenerate_data(format!(
        "{test}: a and b together have no variation, so the statistic is undefined"
    ))
}

fn same_length(x: &[f64], y: &[f64], xn: &'static str, yn: &'static str) -> Result<(), WireError> {
    if x.len() == y.len() {
        Ok(())
    } else {
        Err(WireError::new(
            code::DIMENSION_MISMATCH,
            None,
            format!(
                "{yn} has {} values but {xn} has {}; the test pairs them",
                y.len(),
                x.len()
            ),
        )
        .about(yn))
    }
}

/// At least two groups, each with at least `min` values.
fn groups_of(groups: &[Vec<f64>], min: usize) -> Result<(), WireError> {
    if groups.len() < 2 {
        return Err(WireError::too_few(
            "groups",
            2,
            groups.len(),
            format!("groups: at least 2 groups are needed, got {}", groups.len()),
        ));
    }
    if let Some(i) = groups.iter().position(|g| g.len() < min) {
        return Err(WireError::new(
            code::INSUFFICIENT_DATA,
            Some(i),
            format!(
                "groups[{i}]: at least {min} values are needed, got {}",
                groups[i].len()
            ),
        )
        .about("groups"));
    }
    Ok(())
}

fn as_slices(groups: &[Vec<f64>]) -> Vec<&[f64]> {
    groups.iter().map(Vec::as_slice).collect()
}

pub(crate) fn one_sample_t_dto(data: &[f64], mu0: f64) -> Result<TestResultDto, WireError> {
    let data = at_least(data.to_vec(), 2, "data")?;
    if !mu0.is_finite() {
        return Err(WireError::new(
            code::VALUE_NOT_FINITE,
            None,
            format!("mu0: expected a finite number, got {mu0}"),
        )
        .about("mu0"));
    }
    crate::testing::one_sample_t_test(&data, mu0)
        .map(Into::into)
        .ok_or_else(|| no_variation("one_sample_t_test", "data"))
}

pub(crate) fn two_sample_t_dto(a: &[f64], b: &[f64]) -> Result<TestResultDto, WireError> {
    let a = at_least(a.to_vec(), 2, "a")?;
    let b = at_least(b.to_vec(), 2, "b")?;
    crate::testing::two_sample_t_test(&a, &b)
        .map(Into::into)
        .ok_or_else(|| both_constant("two_sample_t_test"))
}

pub(crate) fn paired_t_dto(x: &[f64], y: &[f64]) -> Result<TestResultDto, WireError> {
    same_length(x, y, "x", "y")?;
    let x = at_least(x.to_vec(), 2, "x")?;
    crate::testing::paired_t_test(&x, y)
        .map(Into::into)
        .ok_or_else(|| {
            WireError::degenerate_data(
                "paired_t_test: every difference y - x is the same, so the statistic is undefined",
            )
            .about("y")
        })
}

pub(crate) fn mann_whitney_dto(a: &[f64], b: &[f64]) -> Result<TestResultDto, WireError> {
    let a = at_least(a.to_vec(), 2, "a")?;
    let b = at_least(b.to_vec(), 2, "b")?;
    crate::testing::mann_whitney_u_test(&a, &b)
        .map(Into::into)
        .ok_or_else(|| both_constant("mann_whitney_u_test"))
}

pub(crate) fn wilcoxon_dto(x: &[f64], y: &[f64]) -> Result<TestResultDto, WireError> {
    same_length(x, y, "x", "y")?;
    let x = at_least(x.to_vec(), 2, "x")?;
    crate::testing::wilcoxon_signed_rank_test(&x, y)
        .map(Into::into)
        .ok_or_else(|| {
            WireError::insufficient_data(
                "wilcoxon_signed_rank_test: fewer than 2 pairs differ (pairs with x = y are dropped)",
            )
            .about("y")
        })
}

/// The outcome of a two one-sided tests (TOST) equivalence test.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct EquivalenceDto {
    /// The observed difference: the mean minus `target` (one sample), the mean of
    /// `x - y` (paired) or `mean(a) - mean(b)` (two samples).
    pub(crate) estimate: f64,
    /// Standard error of the estimate.
    pub(crate) std_error: f64,
    /// Degrees of freedom of the t distribution (fractional for Welch).
    pub(crate) df: f64,
    /// `(estimate - low) / std_error`: the statistic of the test that the difference exceeds `low`.
    pub(crate) t_lower: f64,
    /// `(estimate - high) / std_error`: the statistic of the test that the difference is below `high`.
    pub(crate) t_upper: f64,
    /// P-value against a difference of at most `low`.
    pub(crate) p_lower: f64,
    /// P-value against a difference of at least `high`.
    pub(crate) p_upper: f64,
    /// The p-value of the procedure: the larger of `p_lower` and `p_upper`.
    pub(crate) p_value: f64,
    /// Lower end of the `1 - 2 * alpha` confidence interval of the difference.
    pub(crate) ci_lower: f64,
    /// Upper end of the `1 - 2 * alpha` confidence interval of the difference.
    pub(crate) ci_upper: f64,
    /// Whether equivalence is declared at level `alpha` (`p_value < alpha`).
    pub(crate) equivalent: bool,
}

/// The level a TOST is run at when none is given.
pub(crate) const DEFAULT_TOST_ALPHA: f64 = 0.05;

pub(super) fn finite_scalar(param: &'static str, value: f64) -> Result<(), WireError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(WireError::new(
            code::VALUE_NOT_FINITE,
            None,
            format!("{param}: expected a finite number, got {value}"),
        )
        .about(param))
    }
}

/// The margins and the level of a TOST, checked together and in the order
/// of the arguments: each finite, `low < high` (`invalid_option` on
/// `high` -- the relation between two settings, not a range of one) and
/// `alpha` in `(0, 0.5)`, past which the `1 - 2 * alpha` interval is empty.
/// Returns the level, `0.05` when none was given.
fn tost_level(low: f64, high: f64, alpha: Option<f64>) -> Result<f64, WireError> {
    finite_scalar("low", low)?;
    finite_scalar("high", high)?;
    if low >= high {
        return Err(WireError::new(
            code::INVALID_OPTION,
            None,
            format!(
                "high: the upper margin must exceed the lower one, got low = {low}, high = {high}"
            ),
        )
        .about("high"));
    }
    let alpha = alpha.unwrap_or(DEFAULT_TOST_ALPHA);
    finite_scalar("alpha", alpha)?;
    let (above, below) = (Bound::Open(0.0), Bound::Open(0.5));
    if !within(alpha, above, below) {
        return Err(WireError::out_of_range(
            "alpha",
            above,
            below,
            alpha,
            format!(
                "alpha: must be {} (the 1 - 2 * alpha interval is empty from 0.5), got {alpha}",
                describe(above, below)
            ),
        ));
    }
    Ok(alpha)
}

/// The result as the wire carries it. A `None` is data with no variation
/// (`undefined`); a statistic past what a double holds -- a standard error
/// near the smallest double -- has no JSON form either, and is refused as
/// the same lack of information rather than sent as `null`.
fn tost_dto(
    result: Option<crate::equivalence::EquivalenceResult>,
    test: &str,
    undefined: impl FnOnce() -> WireError,
) -> Result<EquivalenceDto, WireError> {
    let r = result.ok_or_else(undefined)?;
    let numbers = [
        r.estimate,
        r.std_error,
        r.df,
        r.t_lower,
        r.t_upper,
        r.p_lower,
        r.p_upper,
        r.p_value,
        r.ci_lower,
        r.ci_upper,
    ];
    if numbers.iter().any(|v| !v.is_finite()) {
        return Err(WireError::degenerate_data(format!(
            "{test}: the standard error is too small for the statistic to be a finite number"
        )));
    }
    Ok(EquivalenceDto {
        estimate: r.estimate,
        std_error: r.std_error,
        df: r.df,
        t_lower: r.t_lower,
        t_upper: r.t_upper,
        p_lower: r.p_lower,
        p_upper: r.p_upper,
        p_value: r.p_value,
        ci_lower: r.ci_lower,
        ci_upper: r.ci_upper,
        equivalent: r.equivalent,
    })
}

/// TOST of one mean: is `mean(data) - target` inside `(low, high)`?
pub(crate) fn tost_one_sample_dto(
    data: &[f64],
    target: f64,
    low: f64,
    high: f64,
    alpha: Option<f64>,
) -> Result<EquivalenceDto, WireError> {
    let data = at_least(data.to_vec(), 2, "data")?;
    finite_scalar("target", target)?;
    let alpha = tost_level(low, high, alpha)?;
    tost_dto(
        crate::equivalence::tost_one_sample(&data, target, low, high, alpha),
        "tost_one_sample",
        || no_variation("tost_one_sample", "data"),
    )
}

/// TOST of paired data: is the mean of `x - y` inside `(low, high)`?
pub(crate) fn tost_paired_dto(
    x: &[f64],
    y: &[f64],
    low: f64,
    high: f64,
    alpha: Option<f64>,
) -> Result<EquivalenceDto, WireError> {
    same_length(x, y, "x", "y")?;
    let x = at_least(x.to_vec(), 2, "x")?;
    let alpha = tost_level(low, high, alpha)?;
    tost_dto(
        crate::equivalence::tost_paired(&x, y, low, high, alpha),
        "tost_paired",
        || {
            WireError::degenerate_data(
                "tost_paired: every difference x - y is the same, so the statistic is undefined",
            )
            .about("y")
        },
    )
}

/// TOST of two independent samples: is `mean(a) - mean(b)` inside
/// `(low, high)`? Welch's variance unless `equal_variance` is `true`.
pub(crate) fn tost_two_sample_dto(
    a: &[f64],
    b: &[f64],
    low: f64,
    high: f64,
    alpha: Option<f64>,
    equal_variance: Option<bool>,
) -> Result<EquivalenceDto, WireError> {
    let a = at_least(a.to_vec(), 2, "a")?;
    let b = at_least(b.to_vec(), 2, "b")?;
    let alpha = tost_level(low, high, alpha)?;
    tost_dto(
        crate::equivalence::tost_two_sample(
            &a,
            &b,
            low,
            high,
            alpha,
            equal_variance.unwrap_or(false),
        ),
        "tost_two_sample",
        || both_constant("tost_two_sample"),
    )
}

pub(crate) fn jarque_bera_dto(data: &[f64]) -> Result<TestResultDto, WireError> {
    let data = at_least(data.to_vec(), 8, "data")?;
    crate::testing::jarque_bera_test(&data)
        .map(Into::into)
        .ok_or_else(|| no_variation("jarque_bera_test", "data"))
}

pub(crate) fn shapiro_wilk_dto(data: &[f64]) -> Result<ShapiroWilkDto, WireError> {
    let data = at_least(data.to_vec(), 3, "data")?;
    if data.len() > 5000 {
        return Err(WireError::out_of_range(
            "data",
            Bound::Closed(3.0),
            Bound::Closed(5000.0),
            data.len() as f64,
            format!(
                "data: Shapiro-Wilk covers 3 to 5000 values (Royston 1995), got {}",
                data.len()
            ),
        ));
    }
    crate::testing::shapiro_wilk_test(&data)
        .map(|r| ShapiroWilkDto {
            w: r.w,
            p_value: r.p_value,
        })
        .ok_or_else(|| no_variation("shapiro_wilk_test", "data"))
}

/// Anderson-Darling normality: A², the sample-size-corrected A²* and its p-value.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AndersonDarlingDto {
    pub(crate) statistic: f64,
    pub(crate) statistic_modified: f64,
    pub(crate) p_value: f64,
}

pub(crate) fn anderson_darling_dto(data: &[f64]) -> Result<AndersonDarlingDto, WireError> {
    let data = at_least(data.to_vec(), 8, "data")?;
    crate::testing::anderson_darling_test(&data)
        .map(|r| AndersonDarlingDto {
            statistic: r.statistic,
            statistic_modified: r.statistic_star,
            p_value: r.p_value,
        })
        .ok_or_else(|| no_variation("anderson_darling_test", "data"))
}

/// Augmented Dickey-Fuller unit-root test input.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct AdfInputDto {
    pub(crate) data: Vec<f64>,
    /// Deterministic terms in the test regression.
    #[serde(default = "default_adf_model")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "\"none\" | \"constant\" | \"constant_trend\"")
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::adf_model")
    )]
    pub(crate) model: String,
    /// The largest number of lagged differences the AIC search considers;
    /// absent or `null`: Schwert's rule. Not with `lags`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) max_lags: Option<Whole>,
    /// Exactly this many lagged differences, no search. Not with `max_lags`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) lags: Option<Whole>,
}

fn default_adf_model() -> String {
    "constant".to_owned()
}

/// One significance level of the ADF test.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AdfLevelDto {
    pub(crate) level: f64,
    pub(crate) critical_value: f64,
    /// `statistic <= critical_value`: the unit root is rejected at this level.
    pub(crate) rejected: bool,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AdfDto {
    pub(crate) statistic: f64,
    pub(crate) n_lags: usize,
    pub(crate) n_obs: usize,
    /// 1 %, 5 % and 10 %, in that order (MacKinnon 2010 response surfaces).
    pub(crate) levels: Vec<AdfLevelDto>,
}

/// `adf_test`'s `model` names.
pub(crate) const ADF_MODELS: [(&str, crate::testing::AdfModel); 3] = [
    ("none", crate::testing::AdfModel::None),
    ("constant", crate::testing::AdfModel::Constant),
    ("constant_trend", crate::testing::AdfModel::ConstantTrend),
];

pub(crate) fn adf_dto(input: AdfInputDto) -> Result<AdfDto, WireError> {
    use crate::testing::{adf_test, AdfLags};
    let model = super::named("model", &input.model, &ADF_MODELS)?;
    let data = input.data;
    let run = |lags| adf_test(&data, model, lags);
    let domain = || crate::testing::adf_lags_domain(&data, model);
    let max_lags = super::series_count("max_lags", input.max_lags, domain)?;
    let lags = super::series_count("lags", input.lags, domain)?;
    let lags = match (max_lags, lags) {
        (Some(_), Some(_)) => {
            return Err(WireError::new(
                code::INVALID_OPTION,
                None,
                "lags fixes the number of lagged differences and max_lags bounds the \
                 AIC search for it -- give one",
            )
            .about("lags"))
        }
        (_, Some(p)) => AdfLags::Fixed(p),
        (max, None) => AdfLags::Aic { max },
    };
    let r = run(lags)?;
    Ok(AdfDto {
        statistic: r.statistic,
        n_lags: r.n_lags,
        n_obs: r.n_obs,
        levels: [0.01, 0.05, 0.10]
            .iter()
            .zip(r.critical_values.iter().zip(r.rejected.iter()))
            .map(|(&level, (&critical_value, &rejected))| AdfLevelDto {
                level,
                critical_value,
                rejected,
            })
            .collect(),
    })
}

/// KPSS stationarity test input.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct KpssInputDto {
    pub(crate) data: Vec<f64>,
    /// What the null says the series is stationary around.
    #[serde(default = "default_kpss_model")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"level\" | \"trend\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::kpss_model")
    )]
    pub(crate) model: String,
    /// How the long-run variance's truncation lag is chosen. Not with `lags`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"hobijn\" | \"schwert\" | null"))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::kpss_lag_rule_or_null")
    )]
    pub(crate) lag_rule: Option<String>,
    /// Exactly this truncation lag, 0 to n − 1. Not with `lag_rule`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) lags: Option<Whole>,
}

fn default_kpss_model() -> String {
    "level".to_owned()
}

/// One significance level of the KPSS test.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct KpssLevelDto {
    pub(crate) level: f64,
    pub(crate) critical_value: f64,
    /// `statistic > critical_value`: stationarity is rejected at this level.
    pub(crate) rejected: bool,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct KpssDto {
    pub(crate) statistic: f64,
    pub(crate) n_lags: usize,
    /// Interpolated in the table of critical values, clamped to [0.01, 0.10].
    pub(crate) p_value: f64,
    /// `"interpolated"`, or `"at_most"` / `"at_least"` when the statistic
    /// is beyond the table and `p_value` is its bound.
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "\"interpolated\" | \"at_most\" | \"at_least\"")
    )]
    #[cfg_attr(all(test, feature = "wasm"), schemars(extend("enum" = ["interpolated", "at_most", "at_least"])))]
    pub(crate) p_value_bound: &'static str,
    /// 1 %, 2.5 %, 5 % and 10 %, in that order (Kwiatkowski et al. 1992, Table 1).
    pub(crate) levels: Vec<KpssLevelDto>,
}

/// `kpss_test`'s `model` names.
pub(crate) const KPSS_MODELS: [(&str, crate::testing::KpssModel); 2] = [
    ("level", crate::testing::KpssModel::Level),
    ("trend", crate::testing::KpssModel::Trend),
];

/// `kpss_test`'s `lag_rule` names.
pub(crate) const KPSS_LAG_RULES: [(&str, crate::testing::KpssLags); 2] = [
    ("hobijn", crate::testing::KpssLags::Hobijn),
    ("schwert", crate::testing::KpssLags::Schwert),
];

pub(crate) fn kpss_dto(input: KpssInputDto) -> Result<KpssDto, WireError> {
    use crate::testing::KpssPValue as P;
    let model = super::named("model", &input.model, &KPSS_MODELS)?;
    let rule = input
        .lag_rule
        .as_deref()
        .map(|name| super::named("lag_rule", name, &KPSS_LAG_RULES))
        .transpose()?;
    let data = input.data;
    let run = |lags| crate::testing::kpss_test(&data, model, lags);
    let fixed = super::series_count("lags", input.lags, || {
        crate::testing::kpss_lags_domain(&data)
    })?;
    let lags = match (rule, fixed) {
        (Some(_), Some(_)) => {
            return Err(WireError::new(
                code::INVALID_OPTION,
                None,
                "lags fixes the truncation lag and lag_rule chooses it -- give one",
            )
            .about("lags"))
        }
        (_, Some(l)) => crate::testing::KpssLags::Fixed(l),
        (Some(rule), None) => rule,
        (None, None) => crate::testing::KpssLags::Hobijn,
    };
    let r = run(lags)?;
    Ok(KpssDto {
        statistic: r.statistic,
        n_lags: r.n_lags,
        p_value: r.p_value,
        p_value_bound: match r.p_value_bound {
            P::Interpolated => "interpolated",
            P::AtMost => "at_most",
            P::AtLeast => "at_least",
        },
        levels: (0..4)
            .rev()
            .map(|k| KpssLevelDto {
                level: crate::testing::KPSS_LEVELS[k],
                critical_value: r.critical_values[k],
                rejected: r.rejected[k],
            })
            .collect(),
    })
}

pub(crate) fn mann_kendall_dto(data: &[f64]) -> Result<MannKendallDto, WireError> {
    let data = at_least(data.to_vec(), 4, "data")?;
    crate::testing::mann_kendall_test(&data)
        .map(|r| MannKendallDto {
            s_statistic: r.s_statistic,
            variance: r.variance,
            z_statistic: r.z_statistic,
            p_value: r.p_value,
            kendall_tau: r.kendall_tau,
            sen_slope: r.sen_slope,
        })
        .ok_or_else(|| no_variation("mann_kendall_test", "data"))
}

pub(crate) fn one_way_anova_dto(groups: &[Vec<f64>]) -> Result<AnovaDto, WireError> {
    groups_of(groups, 2)?;
    crate::testing::one_way_anova(&as_slices(groups))
        .map(|r| AnovaDto {
            f_statistic: r.f_statistic,
            df_between: r.df_between,
            df_within: r.df_within,
            p_value: r.p_value,
            ss_between: r.ss_between,
            ss_within: r.ss_within,
        })
        .ok_or_else(|| no_variation("one_way_anova", "groups"))
}

/// Kruskal-Wallis, Levene or Bartlett: `test` names which.
pub(crate) fn groups_test_dto(test: &str, groups: &[Vec<f64>]) -> Result<TestResultDto, WireError> {
    groups_of(groups, 2)?;
    let slices = as_slices(groups);
    let result = match test {
        "kruskal_wallis_test" => crate::testing::kruskal_wallis_test(&slices),
        "levene_test" => crate::testing::levene_test(&slices),
        _ => crate::testing::bartlett_test(&slices),
    };
    result
        .map(Into::into)
        .ok_or_else(|| no_variation(test, "groups"))
}

pub(crate) fn chi_squared_gof_dto(
    observed: &[f64],
    expected: &[f64],
) -> Result<TestResultDto, WireError> {
    same_length(observed, expected, "observed", "expected")?;
    let observed = at_least(observed.to_vec(), 2, "observed")?;
    each_within(&observed, "observed", Bound::Closed(0.0), Bound::Unbounded)?;
    each_within(expected, "expected", Bound::Open(0.0), Bound::Unbounded)?;
    crate::testing::chi_squared_goodness_of_fit(&observed, expected)
        .map(Into::into)
        .ok_or_else(|| {
            WireError::degenerate_data(
                "chi_squared_goodness_of_fit: no statistic -- the observed counts sum to 0",
            )
            .about("observed")
        })
}

/// Rows of a contingency table, all the same length.
fn rectangular(table: &[Vec<f64>], min_rows: usize, min_cols: usize) -> Result<usize, WireError> {
    if table.len() < min_rows {
        return Err(WireError::too_few(
            "table",
            min_rows,
            table.len(),
            format!(
                "table: at least {min_rows} rows are needed, got {}",
                table.len()
            ),
        ));
    }
    let cols = table[0].len();
    if cols < min_cols {
        return Err(WireError::too_few(
            "table",
            min_cols,
            cols,
            format!("table: at least {min_cols} columns are needed, got {cols}"),
        ));
    }
    if let Some(i) = table.iter().position(|r| r.len() != cols) {
        return Err(WireError::new(
            code::DIMENSION_MISMATCH,
            Some(i),
            format!(
                "table[{i}] has {} cells but table[0] has {cols}; every row needs the same number",
                table[i].len()
            ),
        )
        .about("table"));
    }
    Ok(cols)
}

pub(crate) fn chi_squared_independence_dto(table: &[Vec<f64>]) -> Result<TestResultDto, WireError> {
    let cols = rectangular(table, 2, 2)?;
    let flat: Vec<f64> = table.iter().flatten().copied().collect();
    each_within(&flat, "table", Bound::Closed(0.0), Bound::Unbounded)?;
    crate::testing::chi_squared_independence(&flat, table.len(), cols)
        .map(Into::into)
        .ok_or_else(|| {
            WireError::degenerate_data(
                "chi_squared_independence: a row or a column sums to 0, so its expected counts are 0",
            )
            .about("table")
        })
}

/// Bonferroni or Benjamini-Hochberg adjusted p-values, in input order.
pub(crate) fn p_adjust_dto(test: &str, p_values: &[f64]) -> Result<Vec<f64>, WireError> {
    let p = at_least(p_values.to_vec(), 1, "p_values")?;
    each_within(&p, "p_values", Bound::Closed(0.0), Bound::Closed(1.0))?;
    let adjusted = if test == "bonferroni_correction" {
        crate::testing::bonferroni_correction(&p)
    } else {
        crate::testing::benjamini_hochberg(&p)
    };
    Ok(adjusted.expect("probabilities in [0, 1] are adjusted"))
}

/// The cells `[a, b, c, d]` of `[[a, b], [c, d]]`, whole counts.
fn two_by_two_cells(table: &serde_json::Value) -> Result<[u64; 4], WireError> {
    let two = |got: usize, index: Option<usize>, at: String, what: &str| {
        if got == 2 {
            return Ok(());
        }
        Err(WireError::new(
            code::DIMENSION_MISMATCH,
            index,
            format!("{at}: a 2 x 2 table has 2 {what}, got {got}"),
        )
        .about("table"))
    };
    let rows = as_array(table, "table", "a 2 x 2 array of counts")?;
    two(rows.len(), None, "table".to_owned(), "rows")?;
    let mut cells = [0; 4];
    for (i, row) in rows.iter().enumerate() {
        let row = count_rows(row, &format!("table[{i}]"))?;
        two(row.len(), Some(i), format!("table[{i}]"), "columns")?;
        cells[2 * i..2 * i + 2].copy_from_slice(&row);
    }
    Ok(cells)
}

pub(crate) fn fisher_exact_dto(table: &serde_json::Value) -> Result<TestResultDto, WireError> {
    let [a, b, c, d] = two_by_two_cells(table)?;
    crate::testing::fisher_exact_test(a, b, c, d)
        .map(Into::into)
        .ok_or_else(|| {
            WireError::degenerate_data(
                "fisher_exact_test: a row or a column of the table sums to 0",
            )
            .about("table")
        })
}

/// A ratio and its interval. `estimate` is `null` when it divides by 0,
/// `upper` when the data put no upper bound on the ratio.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct RatioEstimateDto {
    pub(crate) estimate: Option<f64>,
    /// 0 when the data put no lower bound on the ratio.
    pub(crate) lower: f64,
    pub(crate) upper: Option<f64>,
}

impl From<crate::two_by_two::RatioEstimate> for RatioEstimateDto {
    fn from(r: crate::two_by_two::RatioEstimate) -> Self {
        RatioEstimateDto {
            estimate: r.estimate,
            lower: r.lower,
            upper: r.upper,
        }
    }
}

/// A difference of two proportions and its interval.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
pub(crate) struct DifferenceEstimateDto {
    pub(crate) estimate: f64,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

/// How much the proportion of the first column differs between the rows.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
pub(crate) struct TwoByTwoEffectsDto {
    /// The first row's proportion, `a / (a + b)`.
    pub(crate) risk1: f64,
    /// The second row's proportion, `c / (c + d)`.
    pub(crate) risk2: f64,
    /// `risk1 / risk2`.
    pub(crate) relative_risk: RatioEstimateDto,
    /// `(a d) / (b c)`.
    pub(crate) odds_ratio: RatioEstimateDto,
    /// `risk1 - risk2`.
    pub(crate) risk_difference: DifferenceEstimateDto,
}

pub(crate) fn two_by_two_effects_dto(
    table: &serde_json::Value,
    confidence: Option<f64>,
) -> Result<TwoByTwoEffectsDto, WireError> {
    let [a, b, c, d] = two_by_two_cells(table)?;
    for (i, row) in [(a, b), (c, d)].into_iter().enumerate() {
        if row == (0, 0) {
            let mut e = WireError::degenerate_data(format!(
                "table[{i}]: the row is empty, so it has no proportion"
            ))
            .about("table");
            e.index = Some(i);
            return Err(e);
        }
    }
    let confidence = confidence.unwrap_or(0.95);
    finite_scalar("confidence", confidence)?;
    chart_parameter("confidence", confidence, Bound::Open(0.0), Bound::Open(1.0))?;
    let e = crate::two_by_two::two_by_two_effects(a, b, c, d, confidence)
        .expect("the rows and the confidence were checked above");
    Ok(TwoByTwoEffectsDto {
        risk1: e.risk1,
        risk2: e.risk2,
        relative_risk: e.relative_risk.into(),
        odds_ratio: e.odds_ratio.into(),
        risk_difference: DifferenceEstimateDto {
            estimate: e.risk_difference.estimate,
            lower: e.risk_difference.lower,
            upper: e.risk_difference.upper,
        },
    })
}
