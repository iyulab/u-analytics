//! Process capability, and how well a distribution fits.

use super::*;

/// Input for `process_capability`.
///
/// Every field except `data` is optional, but at least one of `usl`/`lsl` must
/// be present -- a capability index without a specification limit is undefined.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct CapabilityInputDto {
    pub(crate) data: Vec<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) usl: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) lsl: Option<f64>,
    /// Short-term (within-subgroup) sigma, normally estimated from a control
    /// chart as R-bar/d2 or S-bar/c4. It cannot be recovered from `data`: the
    /// subgroup structure is not in a flat measurement vector.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) sigma_within: Option<f64>,
    /// Process target for Cpm. Without it `cpm` is `null`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) target: Option<f64>,
    /// Degrees of freedom of `sigma_within` -- they depend on how it was
    /// estimated, so the short-term intervals are given only with them.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) sigma_within_df: Option<f64>,
    /// Confidence level of `intervals`, in (0, 1). Omitted: 0.95.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) confidence: Option<f64>,
}

/// A two-sided confidence interval.
#[derive(Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
pub(crate) struct IntervalDto {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

/// Confidence intervals of the capability indices; `null` where the index is,
/// and for `cp` / `cpk` unless `sigma_within_df` was given.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CapabilityIntervalsDto {
    pub(crate) confidence: f64,
    pub(crate) cp: Option<IntervalDto>,
    pub(crate) cpk: Option<IntervalDto>,
    pub(crate) pp: Option<IntervalDto>,
    pub(crate) ppk: Option<IntervalDto>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CapabilityDto {
    pub(crate) mean: f64,
    /// `"within"` when `sigma_within` was supplied, `"overall"` otherwise.
    /// Without it the short-term indices are not computed at all rather than
    /// being filled with the long-term sigma -- a number under the wrong name
    /// is harder to notice than a null.
    pub(crate) sigma_source: &'static str,
    pub(crate) std_dev_within: Option<f64>,
    pub(crate) std_dev_overall: f64,
    pub(crate) cp: Option<f64>,
    pub(crate) cpk: Option<f64>,
    pub(crate) cpu: Option<f64>,
    pub(crate) cpl: Option<f64>,
    pub(crate) pp: Option<f64>,
    pub(crate) ppk: Option<f64>,
    pub(crate) ppu: Option<f64>,
    pub(crate) ppl: Option<f64>,
    pub(crate) cpm: Option<f64>,
    pub(crate) intervals: CapabilityIntervalsDto,
}

/// Pure core of [`process_capability`]: the specification, sigma-source and
/// null-handling contract, with no `JsValue` in sight.
///
/// The binding above is a two-line adapter over this. The split is what makes
/// the contract testable at all on a host without a WebAssembly runner --
/// `JsValue` cannot be constructed off `wasm32`, so a monolithic binding is
/// only reachable from a browser or Node. Everything this function decides
/// (which index family is computed, which fields come back `null`, which
/// specification shapes are legal) is the part a consumer actually observes.
pub(crate) fn capability_dto(input: CapabilityInputDto) -> Result<CapabilityDto, WireError> {
    use crate::capability::ProcessCapability;

    check_specification(input.usl, input.lsl)?;
    let mut spec = ProcessCapability::new(input.usl, input.lsl)
        .map_err(|e| WireError::invalid_input(format!("invalid specification limits: {e}")))?;
    if let Some(target) = input.target {
        if !target.is_finite() {
            return Err(WireError::new(
                code::VALUE_NOT_FINITE,
                None,
                format!("target must be finite, got {target}"),
            )
            .about("target"));
        }
        spec = spec.with_target(target);
    }
    let data = at_least(input.data, 2, "data")?;
    let confidence = input.confidence.unwrap_or(0.95);
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(WireError::out_of_range(
            "confidence",
            Bound::Open(0.0),
            Bound::Open(1.0),
            confidence,
            format!("confidence must be strictly between 0 and 1, got {confidence}"),
        ));
    }
    if let Some(df) = input.sigma_within_df {
        if !(df.is_finite() && df > 0.0) {
            return Err(WireError::out_of_range(
                "sigma_within_df",
                Bound::Open(0.0),
                Bound::Unbounded,
                df,
                format!("sigma_within_df must be a positive, finite number, got {df}"),
            ));
        }
        if input.sigma_within.is_none() {
            return Err(WireError::new(
                code::INVALID_OPTION,
                None,
                "sigma_within_df is the degrees of freedom of sigma_within; give sigma_within with it",
            )
            .about("sigma_within_df"));
        }
    }

    // The crate decides what a missing within sigma means: `compute_overall`
    // reports the long-term indices only, so the short-term quartet and
    // `std_dev_within` arrive as `None` and are passed through as such.
    let indices = match input.sigma_within {
        Some(sigma_within) => {
            if !sigma_within.is_finite() || sigma_within <= 0.0 {
                return Err(WireError::out_of_range(
                    "sigma_within",
                    Bound::Open(0.0),
                    Bound::Unbounded,
                    sigma_within,
                    format!(
                        "sigma_within must be a positive, finite number (R-bar/d2 or \
                         S-bar/c4 from the control chart), got {sigma_within}"
                    ),
                ));
            }
            spec.compute(&data, sigma_within)
        }
        None => spec.compute_overall(&data),
    }
    .ok_or_else(|| {
        WireError::degenerate_data("data: every value is the same, so no spread to measure against")
            .about("data")
    })?;

    let ci = indices
        .intervals(confidence, input.sigma_within_df)
        .expect("confidence and sigma_within_df were checked above");
    let interval = |i: Option<crate::capability::ConfidenceInterval>| {
        i.map(|i| IntervalDto {
            lower: i.lower,
            upper: i.upper,
        })
    };
    let dto = CapabilityDto {
        mean: indices.mean,
        sigma_source: if indices.std_dev_within.is_some() {
            "within"
        } else {
            "overall"
        },
        std_dev_within: indices.std_dev_within,
        std_dev_overall: indices.std_dev_overall,
        cp: indices.cp,
        cpk: indices.cpk,
        cpu: indices.cpu,
        cpl: indices.cpl,
        pp: indices.pp,
        ppk: indices.ppk,
        ppu: indices.ppu,
        ppl: indices.ppl,
        // Not a short-term index: Cpm is the spread about the target, the
        // same whichever sigma the caller could supply.
        cpm: indices.cpm,
        intervals: CapabilityIntervalsDto {
            confidence: ci.confidence,
            cp: interval(ci.cp),
            cpk: interval(ci.cpk),
            pp: interval(ci.pp),
            ppk: interval(ci.ppk),
        },
    };
    Ok(dto)
}

/// Input for `percentile_capability`.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct PercentileCapabilityInputDto {
    pub(crate) data: Vec<f64>,
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) lsl: Option<f64>,
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) usl: Option<f64>,
    /// The family to fit, by the names `fit_best` reports; absent = the one it
    /// ranks first.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(
        feature = "wasm",
        tsify(
            type = "\"Normal\" | \"LogNormal\" | \"Weibull\" | \"Gamma\" | \"Exponential\" | \"Beta\" | null"
        )
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::capability_model_or_null")
    )]
    pub(crate) distribution: Option<String>,
    /// Bootstrap replicates behind `goodness_of_fit.p_value`; absent = 199,
    /// 0 = skip the p-value (`null`). See `goodness_of_fit`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) fit_replicates: Option<Whole>,
    /// Seed of the bootstrap draws; absent = 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) seed: Option<Whole>,
}

/// Input for `goodness_of_fit`.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct GoodnessOfFitInputDto {
    pub(crate) data: Vec<f64>,
    /// The family to fit and test, by the names `fit_best` reports.
    #[cfg_attr(
        feature = "wasm",
        tsify(
            type = "\"Normal\" | \"LogNormal\" | \"Weibull\" | \"Gamma\" | \"Exponential\" | \"Beta\""
        )
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(extend("enum" = ["Normal", "LogNormal", "Weibull", "Gamma", "Exponential", "Beta"]))
    )]
    pub(crate) distribution: String,
    /// Bootstrap replicates, 1 to 9999; absent = 199.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) replicates: Option<Whole>,
    /// Seed of the bootstrap draws; absent = 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) seed: Option<Whole>,
}

/// Most bootstrap replicates a goodness-of-fit request may ask for.
pub(super) const MAX_GOF_REPLICATES: f64 = 9999.0;

/// Fewest values `goodness_of_fit` tests (as `anderson_darling_test`).
pub(super) const MIN_GOF_DATA: usize = 8;

/// `replicates` within `[min, MAX_GOF_REPLICATES]`, absent = the default.
pub(super) fn gof_replicates(
    value: Option<Whole>,
    parameter: &'static str,
    min: f64,
) -> Result<usize, WireError> {
    match value {
        None => Ok(crate::distribution::DEFAULT_GOF_REPLICATES),
        Some(Whole(b)) if (min..=MAX_GOF_REPLICATES).contains(&b) => Ok(Whole(b).count()),
        Some(Whole(b)) => Err(WireError::out_of_range(
            parameter,
            Bound::Closed(min),
            Bound::Closed(MAX_GOF_REPLICATES),
            b,
            format!("{parameter}: {min} to {MAX_GOF_REPLICATES} replicates, got {b}"),
        )),
    }
}

/// A bootstrap seed: a whole number from 0 to 2^53 (exact in a JSON number).
pub(super) fn gof_seed(value: Option<Whole>) -> Result<u64, WireError> {
    match value {
        None => Ok(0),
        Some(Whole(s)) if (0.0..=MAX_EXACT_COUNT).contains(&s) => Ok(s as u64),
        Some(Whole(s)) => Err(WireError::out_of_range(
            "seed",
            Bound::Closed(0.0),
            Bound::Closed(MAX_EXACT_COUNT),
            s,
            format!("seed: 0 to {MAX_EXACT_COUNT}, got {s}"),
        )),
    }
}

/// How well the fitted family describes the data.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct GoodnessOfFitDto {
    /// Anderson–Darling A² against the fitted distribution.
    pub(crate) statistic: f64,
    /// Parametric-bootstrap p-value; `null` when `replicates` is 0.
    pub(crate) p_value: Option<f64>,
    pub(crate) replicates: usize,
}

/// `goodness_of_fit`'s result: the family fitted, its parameters, and the test.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct GoodnessOfFitResultDto {
    #[cfg_attr(
        feature = "wasm",
        tsify(
            type = "\"Normal\" | \"LogNormal\" | \"Weibull\" | \"Gamma\" | \"Exponential\" | \"Beta\""
        )
    )]
    #[cfg_attr(all(test, feature = "wasm"), schemars(extend("enum" = ["Normal", "LogNormal", "Weibull", "Gamma", "Exponential", "Beta"])))]
    pub(crate) distribution: &'static str,
    #[cfg_attr(feature = "wasm", tsify(type = "Record<string, number>"))]
    pub(crate) parameters: std::collections::BTreeMap<String, f64>,
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) replicates: usize,
}

/// The test of `fit` against `data`, with `replicates` (0 = statistic only).
pub(super) fn goodness_dto(
    data: &[f64],
    fit: &crate::distribution::FitResult,
    replicates: usize,
    seed: u64,
) -> GoodnessOfFitDto {
    let statistic = crate::distribution::anderson_darling_fit(data, fit)
        .expect("the fit is one of fit_best's families and the data finite");
    let p_value = (replicates > 0).then(|| {
        crate::distribution::goodness_of_fit(data, fit, replicates, seed)
            .expect("the fit is one of fit_best's families and the data finite")
            .p_value
    });
    GoodnessOfFitDto {
        statistic,
        p_value,
        replicates,
    }
}

/// The refusal for a family `data` does not admit: the first value outside
/// its support when that is the reason, `invalid_option` otherwise.
pub(super) fn family_refusal(
    model: crate::capability::CapabilityModel,
    data: &[f64],
    message: String,
) -> WireError {
    use crate::capability::CapabilityModel as M;
    match model {
        // The families on (0, inf) refuse data that reaches 0 or below; name
        // the first such value.
        M::LogNormal | M::Weibull | M::Gamma | M::Exponential if data.iter().any(|&v| v <= 0.0) => {
            let index = data.iter().position(|&v| v <= 0.0);
            let got = index.map_or(Detail::Null, |i| Detail::Num(data[i]));
            WireError::new(code::NON_POSITIVE_DATA, index, message)
                .about("data")
                .with("got", got)
        }
        _ => WireError::new(code::INVALID_OPTION, None, message).about("distribution"),
    }
}

pub(crate) fn goodness_of_fit_dto(
    input: GoodnessOfFitInputDto,
) -> Result<GoodnessOfFitResultDto, WireError> {
    let model = capability_model(&input.distribution).ok_or_else(|| {
        WireError::unknown_option("distribution", &input.distribution, CAPABILITY_MODELS)
    })?;
    let replicates = gof_replicates(input.replicates, "replicates", 1.0)?;
    let seed = gof_seed(input.seed)?;
    let data = at_least(input.data, MIN_GOF_DATA, "data")?;
    if first_constant(std::slice::from_ref(&data)).is_some() {
        return Err(WireError::degenerate_data(
            "data: every value is the same, so no distribution can be fitted",
        )
        .about("data"));
    }
    let fit = model.fit(&data).ok_or_else(|| {
        family_refusal(
            model,
            &data,
            format!("the {model:?} distribution cannot be fitted to this data"),
        )
    })?;
    let gof = goodness_dto(&data, &fit, replicates, seed);
    Ok(GoodnessOfFitResultDto {
        distribution: capability_model_name(model),
        parameters: fit.parameters.into_iter().collect(),
        statistic: gof.statistic,
        p_value: gof.p_value.expect("replicates >= 1"),
        replicates,
    })
}

/// The families `percentile_capability` fits, by the names `fit_best` uses.
pub(crate) const CAPABILITY_MODELS: &[&str] = &[
    "Normal",
    "LogNormal",
    "Weibull",
    "Gamma",
    "Exponential",
    "Beta",
];

pub(super) fn capability_model(name: &str) -> Option<crate::capability::CapabilityModel> {
    use crate::capability::CapabilityModel as M;
    Some(match name {
        "Normal" => M::Normal,
        "LogNormal" => M::LogNormal,
        "Weibull" => M::Weibull,
        "Gamma" => M::Gamma,
        "Exponential" => M::Exponential,
        "Beta" => M::Beta,
        _ => return None,
    })
}

pub(super) fn capability_model_name(model: crate::capability::CapabilityModel) -> &'static str {
    use crate::capability::CapabilityModel as M;
    match model {
        M::Normal => "Normal",
        M::LogNormal => "LogNormal",
        M::Weibull => "Weibull",
        M::Gamma => "Gamma",
        M::Exponential => "Exponential",
        M::Beta => "Beta",
        // `percentile_capability` reports the family it fitted, never `Auto`.
        _ => "Auto",
    }
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct PercentileCapabilityDto {
    pub(crate) cp_star: Option<f64>,
    pub(crate) cpk_star: Option<f64>,
    pub(crate) cpu_star: Option<f64>,
    pub(crate) cpl_star: Option<f64>,
    pub(crate) median: f64,
    pub(crate) percentile_lower: f64,
    pub(crate) percentile_upper: f64,
    /// The family the quantiles come from (`fit_best`'s names).
    #[cfg_attr(
        feature = "wasm",
        tsify(
            type = "\"Normal\" | \"LogNormal\" | \"Weibull\" | \"Gamma\" | \"Exponential\" | \"Beta\""
        )
    )]
    #[cfg_attr(all(test, feature = "wasm"), schemars(extend("enum" = ["Normal", "LogNormal", "Weibull", "Gamma", "Exponential", "Beta"])))]
    pub(crate) distribution: &'static str,
    /// Its fitted parameters by name, as `fit_best` reports them.
    #[cfg_attr(feature = "wasm", tsify(type = "Record<string, number>"))]
    pub(crate) parameters: std::collections::BTreeMap<String, f64>,
    /// Whether that family describes the data — the indices mean nothing when
    /// it does not.
    pub(crate) goodness_of_fit: GoodnessOfFitDto,
}

/// The specification limits a capability index is measured against, refused
/// by name: neither given (`no_specification`), or `usl` not above `lsl`
/// (`parameter_out_of_range` on `usl`, with `lsl` as its `exclusive_min`).
pub(crate) fn check_specification(usl: Option<f64>, lsl: Option<f64>) -> Result<(), WireError> {
    match (usl, lsl) {
        (None, None) => Err(WireError::new(
            code::NO_SPECIFICATION,
            None,
            "at least one specification limit (usl or lsl) is required",
        )
        .with("expected", Detail::List(vec!["usl", "lsl"]))),
        (Some(u), Some(l)) if u <= l => Err(WireError::out_of_range(
            "usl",
            Bound::Open(l),
            Bound::Unbounded,
            u,
            format!("usl must be greater than lsl ({l}), got {u}"),
        )),
        _ => Ok(()),
    }
}

pub(crate) fn percentile_capability_dto(
    input: PercentileCapabilityInputDto,
) -> Result<PercentileCapabilityDto, WireError> {
    use crate::capability::{CapabilityModel as M, PercentileCapabilityError as E};
    check_specification(input.usl, input.lsl)?;
    let model = match input.distribution.as_deref() {
        None => M::Auto,
        Some(name) => capability_model(name)
            .ok_or_else(|| WireError::unknown_option("distribution", name, CAPABILITY_MODELS))?,
    };
    let replicates = gof_replicates(input.fit_replicates, "fit_replicates", 0.0)?;
    let seed = gof_seed(input.seed)?;
    let data = at_least(input.data, crate::capability::MIN_PERCENTILE_DATA, "data")?;
    let result = crate::capability::percentile_capability(&data, input.lsl, input.usl, model)
        .map_err(|e| {
            let message = e.to_string();
            match e {
                E::NonFiniteData { index } => {
                    WireError::new(code::VALUE_NOT_FINITE, Some(index), message).about("data")
                }
                E::ModelNotFitted(model) => family_refusal(model, &data, message),
                _ => WireError::invalid_input(message).about("data"),
            }
        })?;
    let goodness_of_fit = goodness_dto(&data, &result.fit, replicates, seed);
    Ok(PercentileCapabilityDto {
        cp_star: result.cp_star,
        cpk_star: result.cpk_star,
        cpu_star: result.cpu_star,
        cpl_star: result.cpl_star,
        median: result.median,
        percentile_lower: result.percentile_lower,
        percentile_upper: result.percentile_upper,
        distribution: capability_model_name(result.model),
        parameters: result.fit.parameters.into_iter().collect(),
        goodness_of_fit,
    })
}
