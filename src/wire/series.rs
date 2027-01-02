//! Autocorrelation, seasonality, spectral residual and STL.

use super::*;

/// Input for `acf` and `pacf`.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct AutocorrelationInputDto {
    pub(crate) data: Vec<f64>,
    /// Largest lag; absent = `min(⌊10·log₁₀ n⌋, n − 1)` for `acf`, and below
    /// `n / 2` as well for `pacf` (statsmodels' defaults and limit).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) max_lag: Option<Whole>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AcfDto {
    /// Lags 0 to `max_lag`; `acf[0]` is 1.
    pub(crate) acf: Vec<f64>,
    /// 95 % white-noise threshold, z / √n.
    pub(crate) confidence_threshold: f64,
    /// 95 % limits for lags 1 to `max_lag` by Bartlett's formula.
    pub(crate) bartlett_limits: Vec<f64>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct PacfDto {
    /// Lags 1 to `max_lag`.
    pub(crate) pacf: Vec<f64>,
    /// 95 % threshold, z / √n.
    pub(crate) confidence_threshold: f64,
}

pub(crate) fn acf_dto(input: AutocorrelationInputDto) -> Result<AcfDto, WireError> {
    let data = input.data;
    let lag = series_count("max_lag", input.max_lag, || {
        crate::correlation::acf_max_lag_domain(&data)
    })?;
    let r = crate::correlation::acf(&data, lag)?;
    Ok(AcfDto {
        acf: r.acf,
        confidence_threshold: r.confidence_threshold,
        bartlett_limits: r.bartlett_limits,
    })
}

pub(crate) fn pacf_dto(input: AutocorrelationInputDto) -> Result<PacfDto, WireError> {
    let data = input.data;
    let lag = series_count("max_lag", input.max_lag, || {
        crate::correlation::pacf_max_lag_domain(&data)
    })?;
    let r = crate::correlation::pacf(&data, lag)?;
    Ok(PacfDto {
        pacf: r.pacf,
        confidence_threshold: r.confidence_threshold,
    })
}

/// A count option of a time-series statistic, judged against the domain the
/// statistic states for the data (`domain` -- the data's own refusal, if it
/// has one, or the option's values).
///
/// The value is read as sent -- negative, or past what a count holds -- so it
/// is judged here rather than by the statistic. Judging it before the
/// statistic runs keeps the data's refusals ahead of the option's, and the
/// option's ahead of a combination of options the transport refuses (`lags`
/// with `max_lags`).
pub(crate) fn series_count(
    option: &'static str,
    value: Option<Whole>,
    domain: impl FnOnce() -> Result<std::ops::RangeInclusive<usize>, crate::error::TimeSeriesError>,
) -> Result<Option<usize>, WireError> {
    let Some(Whole(v)) = value else {
        return Ok(None);
    };
    let domain = domain()?;
    if (*domain.start() as f64..=*domain.end() as f64).contains(&v) {
        Ok(Some(Whole(v).count()))
    } else {
        Err(crate::error::TimeSeriesError::out_of(option, v, &domain).into())
    }
}

impl From<crate::error::TimeSeriesError> for WireError {
    fn from(error: crate::error::TimeSeriesError) -> Self {
        use crate::error::TimeSeriesError as E;
        let message = format!("data: {error}");
        match error {
            E::ValueNotFinite { index } => {
                WireError::new(code::VALUE_NOT_FINITE, Some(index), message).about("data")
            }
            E::TooFewObservations { needed, got } => {
                WireError::too_few("data", needed, got, message)
            }
            E::OptionOutOfRange {
                option,
                got,
                min,
                max,
            } => WireError::out_of_range(
                option,
                Bound::Closed(min),
                Bound::Closed(max),
                got,
                format!("{error}"),
            ),
            E::NoVariation | E::DegenerateRegression => {
                WireError::degenerate_data(message).about("data")
            }
        }
    }
}

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct SeasonalityInputDto {
    pub(crate) data: Vec<f64>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct PeriodCandidateDto {
    pub(crate) period: usize,
    pub(crate) acf: f64,
    pub(crate) bin: usize,
    pub(crate) power: f64,
    pub(crate) power_share: f64,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SeasonalityDto {
    /// `null` when no periodicity passed both stages.
    pub(crate) period: Option<usize>,
    pub(crate) candidates: Vec<PeriodCandidateDto>,
    pub(crate) n: usize,
    pub(crate) acf_threshold: f64,
    /// `null` when nothing is left of the series after linear detrending (a
    /// straight line): no periodogram bin has power, so there is no threshold
    /// to pass -- the engine's infinite threshold, which JSON cannot carry.
    pub(crate) power_threshold: Option<f64>,
}

pub(crate) fn seasonality_dto(input: SeasonalityInputDto) -> Result<SeasonalityDto, WireError> {
    if let Some(i) = input.data.iter().position(|x| !x.is_finite()) {
        return Err(WireError::new(
            code::VALUE_NOT_FINITE,
            Some(i),
            format!("data[{i}] is not a finite number"),
        )
        .about("data"));
    }
    let n = input.data.len();
    let r = crate::seasonality::estimate_period(&input.data).ok_or_else(|| {
        let min = crate::seasonality::MIN_OBSERVATIONS;
        WireError::too_few(
            "data",
            min,
            n,
            format!("data must have at least {min} observations, got {n}"),
        )
    })?;
    Ok(SeasonalityDto {
        period: r.period,
        candidates: r
            .candidates
            .into_iter()
            .map(|c| PeriodCandidateDto {
                period: c.period,
                acf: c.acf,
                bin: c.bin,
                power: c.power,
                power_share: c.power_share,
            })
            .collect(),
        n: r.n,
        acf_threshold: r.acf_threshold,
        power_threshold: r.power_threshold.is_finite().then_some(r.power_threshold),
    })
}

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct SpectralResidualInputDto {
    pub(crate) data: Vec<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) averaging_window: Option<Whole>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) judgement_window: Option<Whole>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) threshold: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) min_zscore: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) sensitivity: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) batch_size: Option<Whole>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SrPointDto {
    pub(crate) index: usize,
    pub(crate) value: f64,
    pub(crate) saliency: f64,
    pub(crate) score: f64,
    pub(crate) expected: f64,
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) is_anomaly: bool,
    /// Within kappa = 5 places of an end of its batch, where the transform's
    /// own boundary handling moves the saliency most.
    pub(crate) near_edge: bool,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SpectralResidualDto {
    pub(crate) points: Vec<SrPointDto>,
    pub(crate) anomalies: Vec<usize>,
}

impl From<crate::detection::SpectralResidualError> for WireError {
    fn from(error: crate::detection::SpectralResidualError) -> Self {
        use crate::detection::SpectralResidualError as E;
        let message = error.to_string();
        match error {
            E::OptionOutOfRange {
                option,
                min,
                exclusive_min,
                max,
                exclusive_max,
                got,
                ..
            } => WireError::out_of_range(
                option,
                Bound::from_pair(min, exclusive_min),
                Bound::from_pair(max, exclusive_max),
                got,
                message,
            ),
            E::TooFewObservations { needed, got } => {
                WireError::too_few("data", needed, got, message)
            }
            E::ValueNotFinite { index } => {
                WireError::new(code::VALUE_NOT_FINITE, Some(index), message)
            }
        }
    }
}

pub(crate) fn spectral_residual_dto(
    input: SpectralResidualInputDto,
) -> Result<SpectralResidualDto, WireError> {
    use crate::detection::SrCountOption as Count;
    // A count the builder cannot hold (a negative one) is checked against the
    // floor the builder's own check applies, so it is refused the same way.
    let count = |option: Count, value: Whole| -> Result<usize, WireError> {
        option.check(value.0)?;
        Ok(value.count())
    };
    let mut sr = crate::detection::SpectralResidual::new();
    if let Some(q) = input.averaging_window {
        sr = sr.with_averaging_window(count(Count::AveragingWindow, q)?);
    }
    if let Some(z) = input.judgement_window {
        sr = sr.with_judgement_window(count(Count::JudgementWindow, z)?);
    }
    if let Some(t) = input.threshold {
        sr = sr.with_threshold(t);
    }
    if let Some(z) = input.min_zscore {
        sr = sr.with_min_zscore(z);
    }
    if let Some(s) = input.sensitivity {
        sr = sr.with_sensitivity(s);
    }
    if let Some(b) = input.batch_size {
        sr = sr.with_batch_size(Some(count(Count::BatchSize, b)?));
    }
    // The crate owns these rules, so it is the crate that says which one was
    // broken -- the transports only carry the answer.
    let points = sr.analyze(&input.data)?;
    let anomalies = points
        .iter()
        .filter(|p| p.is_anomaly)
        .map(|p| p.index)
        .collect();
    Ok(SpectralResidualDto {
        points: points
            .into_iter()
            .map(|p| SrPointDto {
                index: p.index,
                value: p.value,
                saliency: p.saliency,
                score: p.score,
                expected: p.expected,
                lower: p.lower,
                upper: p.upper,
                is_anomaly: p.is_anomaly,
                near_edge: p.near_edge,
            })
            .collect(),
        anomalies,
    })
}

/// Input for `stl`. Every option but `period` is optional; absent or `null`
/// takes statsmodels' default.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct StlInputDto {
    pub(crate) data: Vec<f64>,
    /// Length of the seasonal cycle, at least 2; at least two full cycles of
    /// data.
    #[cfg_attr(feature = "wasm", tsify(type = "number"))]
    pub(crate) period: Whole,
    /// Span of the seasonal smoother: odd, at least 3 (default 7).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) seasonal: Option<Whole>,
    /// Span of the trend smoother: odd, above the period (default the smallest
    /// odd integer at least `1.5 · period / (1 − 1.5 / seasonal)`).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) trend: Option<Whole>,
    /// Span of the low-pass smoother: odd, above the period (default the
    /// smallest odd integer above it).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) low_pass: Option<Whole>,
    /// Degree of the seasonal Loess, 0 or 1 (default 1).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) seasonal_degree: Option<Whole>,
    /// Degree of the trend Loess, 0 or 1 (default 1).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) trend_degree: Option<Whole>,
    /// Degree of the low-pass Loess, 0 or 1 (default 1).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) low_pass_degree: Option<Whole>,
    /// Down-weight outliers with the outer loop (default false).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) robust: bool,
    /// Passes of the inner loop, at least 1 (default 5, or 2 when robust).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) inner_iterations: Option<Whole>,
    /// Passes of the outer loop, at least 0 (default 0, or 15 when robust).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) outer_iterations: Option<Whole>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct StlDto {
    pub(crate) trend: Vec<f64>,
    pub(crate) seasonal: Vec<f64>,
    /// `data − trend − seasonal`.
    pub(crate) residual: Vec<f64>,
    /// Robustness weight of each point in the last pass, in `[0, 1]` (all 1
    /// without the outer loop); near 0 marks an outlier.
    pub(crate) weights: Vec<f64>,
    /// `max(0, 1 − Var(R)/Var(T + R))`.
    pub(crate) trend_strength: f64,
    /// `max(0, 1 − Var(R)/Var(S + R))`.
    pub(crate) seasonal_strength: f64,
    pub(crate) period: usize,
    pub(crate) seasonal_span: usize,
    pub(crate) trend_span: usize,
    pub(crate) low_pass_span: usize,
}

impl From<crate::decomposition::StlError> for WireError {
    fn from(error: crate::decomposition::StlError) -> Self {
        use crate::decomposition::StlError as E;
        let message = error.to_string();
        match error {
            E::OptionOutOfRange {
                option,
                got,
                min,
                exclusive_min,
                max,
                ..
            } => WireError::out_of_range(
                option,
                Bound::from_pair(min, exclusive_min),
                Bound::from_pair(max, None),
                got,
                message,
            ),
            // Oddness is not an interval: the refusal names the option only.
            E::EvenSpan { option, .. } => {
                WireError::new(code::INVALID_OPTION, None, message).about(option)
            }
            E::TooFewObservations { needed, got } => {
                WireError::too_few("data", needed, got, message)
            }
            E::ValueNotFinite { index } => {
                WireError::new(code::VALUE_NOT_FINITE, Some(index), message).about("data")
            }
        }
    }
}

pub(crate) fn stl_dto(input: StlInputDto) -> Result<StlDto, WireError> {
    use crate::decomposition::{Stl, StlError};
    type Set = fn(Stl, usize) -> Stl;
    // The builder holds counts, so a negative one cannot reach its checks. It
    // is refused with the domain those checks state: `probe` is the builder
    // with a value it refuses on the same side (`0`, or `2` for a degree), and
    // its refusal is reported with the value the caller sent. A refusal of an
    // option checked earlier comes first, as it would from the builder.
    let below_zero = |probe: Stl, option: &'static str, got: f64| -> WireError {
        match probe.decompose(&[]) {
            Err(StlError::OptionOutOfRange {
                option: o,
                requirement,
                min,
                exclusive_min,
                max,
                ..
            }) if o == option => StlError::OptionOutOfRange {
                option,
                requirement,
                got,
                min,
                exclusive_min,
                max,
            }
            .into(),
            Err(other @ (StlError::OptionOutOfRange { .. } | StlError::EvenSpan { .. })) => {
                other.into()
            }
            _ => StlError::OptionOutOfRange {
                option,
                requirement: "at least 0",
                got,
                min: Some(0.0),
                exclusive_min: None,
                max: None,
            }
            .into(),
        }
    };
    let Whole(period) = input.period;
    if period < 0.0 {
        return Err(below_zero(Stl::new(0), "period", period));
    }
    // In the order the builder checks them; the value it refuses below its
    // domain (`None`: every count is in it).
    let options: [(&'static str, Option<Whole>, Set, Option<usize>); 8] = [
        ("seasonal", input.seasonal, Stl::seasonal, Some(0)),
        ("trend", input.trend, Stl::trend, Some(0)),
        ("low_pass", input.low_pass, Stl::low_pass, Some(0)),
        (
            "seasonal_degree",
            input.seasonal_degree,
            Stl::seasonal_degree,
            Some(2),
        ),
        (
            "trend_degree",
            input.trend_degree,
            Stl::trend_degree,
            Some(2),
        ),
        (
            "low_pass_degree",
            input.low_pass_degree,
            Stl::low_pass_degree,
            Some(2),
        ),
        (
            "inner_iterations",
            input.inner_iterations,
            Stl::inner_iterations,
            Some(0),
        ),
        (
            "outer_iterations",
            input.outer_iterations,
            Stl::outer_iterations,
            None,
        ),
    ];
    // Every count the caller sent first, so a negative one is judged against
    // the builder as configured (a trend span's floor is the period).
    let mut stl = Stl::new(Whole(period).count()).robust(input.robust);
    for (_, value, set, _) in &options {
        if let Some(v) = value.filter(|Whole(v)| *v >= 0.0) {
            stl = set(stl, v.count());
        }
    }
    for (option, value, set, refused) in options {
        if let Some(Whole(v)) = value.filter(|Whole(v)| *v < 0.0) {
            let probe = match refused {
                Some(r) => set(stl.clone(), r),
                None => stl.clone(),
            };
            return Err(below_zero(probe, option, v));
        }
    }
    let r = stl.decompose(&input.data)?;
    Ok(StlDto {
        trend: r.trend,
        seasonal: r.seasonal,
        residual: r.residual,
        weights: r.weights,
        trend_strength: r.trend_strength,
        seasonal_strength: r.seasonal_strength,
        period: r.period,
        seasonal_span: r.seasonal_span,
        trend_span: r.trend_span,
        low_pass_span: r.low_pass_span,
    })
}
