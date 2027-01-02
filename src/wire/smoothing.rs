//! Exponential smoothing and forecasts.

use super::*;

/// The smoothers `exponential_smoothing` runs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum SmoothingMethod {
    Simple,
    Holt,
    HoltWinters,
    Ets,
}

/// `exponential_smoothing`'s `method` names.
pub(crate) const SMOOTHING_METHODS: [(&str, SmoothingMethod); 4] = [
    ("simple", SmoothingMethod::Simple),
    ("holt", SmoothingMethod::Holt),
    ("holt_winters", SmoothingMethod::HoltWinters),
    ("ets", SmoothingMethod::Ets),
];

/// `exponential_smoothing`'s `trend` names.
pub(crate) const TRENDS: [(&str, crate::smoothing::Trend); 3] = [
    ("none", crate::smoothing::Trend::None),
    ("additive", crate::smoothing::Trend::Additive),
    ("damped", crate::smoothing::Trend::Damped),
];

/// `exponential_smoothing`'s `seasonality` names.
pub(crate) const SEASONALITIES: [(&str, crate::smoothing::Seasonality); 2] = [
    ("additive", crate::smoothing::Seasonality::Additive),
    (
        "multiplicative",
        crate::smoothing::Seasonality::Multiplicative,
    ),
];

/// What a `crossing` follows, its `of`.
pub(crate) const PASSAGES: [(&str, crate::smoothing::PassageOf); 2] = [
    ("value", crate::smoothing::PassageOf::Value),
    ("total", crate::smoothing::PassageOf::Total),
];

/// Most steps a forecast reaches.
pub(crate) const MAX_HORIZON: f64 = 100_000.0;

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct SmoothingInputDto {
    pub(crate) data: Vec<f64>,
    /// `"simple"` (level), `"holt"` (level and trend), `"holt_winters"`
    /// (level, trend and season) or `"ets"` (the form that suits the data, its
    /// initial states estimated along with its constants).
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "\"simple\" | \"holt\" | \"holt_winters\" | \"ets\"")
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::smoothing_method")
    )]
    pub(crate) method: String,
    /// Level smoothing constant, in (0, 1). Omitted: estimated (least
    /// squares of the one-step errors), as is any constant below left out.
    /// `ets` always estimates its own.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) alpha: Option<f64>,
    /// Trend smoothing constant, in (0, 1): `holt` and `holt_winters` only.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) beta: Option<f64>,
    /// Seasonal smoothing constant, in (0, 1): `holt_winters` only.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) gamma: Option<f64>,
    /// Seasonal period, at least 2: `holt_winters` needs it; with `ets` a
    /// season of this period is weighed against none.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) period: Option<Whole>,
    /// `"additive"` (default) or `"multiplicative"`: `holt_winters` only.
    #[serde(default)]
    #[cfg_attr(
        feature = "wasm",
        tsify(optional, type = "\"additive\" | \"multiplicative\" | null")
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::seasonality_or_null")
    )]
    pub(crate) seasonality: Option<String>,
    /// The trend, `ets` only: `"none"`, `"additive"` (goes on) or `"damped"`
    /// (levels off). Omitted: chosen.
    #[serde(default)]
    #[cfg_attr(
        feature = "wasm",
        tsify(optional, type = "\"none\" | \"additive\" | \"damped\" | null")
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::smoothing_trend_or_null")
    )]
    pub(crate) trend: Option<String>,
    /// Steps to forecast past the last observation, 0 to 100 000. Omitted: 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) horizon: Option<Whole>,
    /// Two-sided level of the prediction intervals, in (0, 1). Omitted: 0.95.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) level: Option<f64>,
    /// When the series, or its total from now on, reaches a level (the
    /// result's `first_passage`); needs a `horizon` of at least 1 and additive errors (not multiplicative
    /// seasonality). Omitted: not computed.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) crossing: Option<CrossingInputDto>,
}

/// The level the series or its total is followed to, and how.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct CrossingInputDto {
    /// `value`: when the series itself is at `threshold` (a flow falling to its
    /// limit). `total`: when the sum of the steps from now on amounts to it (a
    /// stock consumed).
    #[cfg_attr(feature = "wasm", tsify(type = "\"value\" | \"total\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::passage_of")
    )]
    pub(crate) of: String,
    /// The level: reached from the side the last observation is on, for a
    /// `total` from 0 (so not 0).
    pub(crate) threshold: f64,
    /// Quantiles of the time it is reached, each in (0, 1]. Omitted:
    /// `[0.1, 0.5, 0.9]`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number[] | null"))]
    pub(crate) quantiles: Option<Vec<f64>>,
    /// Futures simulated, 1 to 1 000 000 and at most 10^9 / `horizon`.
    /// Omitted: 10 000 (or that most, when fewer).
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) paths: Option<Whole>,
    /// Seed of the simulated innovations, 0 to 2^53. Omitted: 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) seed: Option<Whole>,
}

/// The smoothed components, one value per observation.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SmoothingComponentsDto {
    pub(crate) level: Vec<f64>,
    /// The slope; `null` for `simple` and an `ets` form without a trend.
    pub(crate) trend: Option<Vec<f64>>,
    /// `null` unless `holt_winters` (the first cycle's are the initial ones) or
    /// an `ets` form with a season.
    pub(crate) seasonal: Option<Vec<f64>>,
}

/// A forecast `step` periods after the last observation.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct ForecastDto {
    pub(crate) step: usize,
    pub(crate) mean: f64,
    /// `null` for multiplicative seasonality, which has no closed form.
    pub(crate) prediction: Option<IntervalDto>,
    /// The total over steps 1..=`step`.
    pub(crate) cumulative: CumulativeForecastDto,
}

/// The forecast of a total over the first steps: its point value and its
/// interval at the same level -- from the covariances of the step errors, not
/// the sum of the steps' intervals.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CumulativeForecastDto {
    pub(crate) mean: f64,
    /// `null` when the step's `prediction` is.
    pub(crate) prediction: Option<IntervalDto>,
}

/// One quantile of the time a forecast total reaches its level.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct PassageQuantileDto {
    pub(crate) q: f64,
    /// Steps after the last observation, interpolated within the step it is
    /// reached in; `null` when fewer than a share `q` of the futures reach the
    /// level within the horizon.
    pub(crate) time: Option<f64>,
}

/// When the series or its total first reaches the requested level, over simulated
/// futures of the fitted model.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct FirstPassageDto {
    /// What was followed, as asked.
    #[cfg_attr(feature = "wasm", tsify(type = "\"value\" | \"total\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::passage_of")
    )]
    pub(crate) of: &'static str,
    pub(crate) threshold: f64,
    /// Share of the futures that reach it within the horizon.
    pub(crate) probability: f64,
    pub(crate) paths: usize,
    pub(crate) quantiles: Vec<PassageQuantileDto>,
}

/// The form `ets` chose.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SmoothingFormDto {
    #[cfg_attr(feature = "wasm", tsify(type = "\"none\" | \"additive\" | \"damped\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::smoothing_trend")
    )]
    pub(crate) trend: &'static str,
    /// Whether it has a season of the period given.
    pub(crate) seasonal: bool,
    /// Small-sample Akaike criterion: the smallest of the forms weighed.
    pub(crate) aicc: f64,
}

/// Exponential smoothing of a series and its forecasts.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SmoothingDto {
    /// The constants used, given or estimated; `null` where the method has
    /// none.
    pub(crate) alpha: f64,
    pub(crate) beta: Option<f64>,
    pub(crate) gamma: Option<f64>,
    /// What a step keeps of the slope, for a damped trend; `null` otherwise.
    pub(crate) phi: Option<f64>,
    /// The names of the constants that were estimated, in the order alpha,
    /// beta, gamma, phi.
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "(\"alpha\" | \"beta\" | \"gamma\" | \"phi\")[]")
    )]
    pub(crate) estimated: Vec<&'static str>,
    /// `null` unless the method is `ets`.
    pub(crate) form: Option<SmoothingFormDto>,
    pub(crate) components: SmoothingComponentsDto,
    /// One-step-ahead in-sample forecasts.
    pub(crate) fitted: Vec<f64>,
    /// `data[t] − fitted[t]`; `null` where `fitted` is the initialisation (the
    /// first value for `simple`, two for `holt`, the first cycle for
    /// `holt_winters`, none for `ets`).
    #[cfg_attr(feature = "wasm", tsify(type = "(number | null)[]"))]
    pub(crate) residuals: Vec<Option<f64>>,
    /// Root mean squared one-step error over the non-null residuals; for `ets`
    /// their sum of squares is divided by their number less the parameters
    /// estimated.
    pub(crate) sigma: f64,
    /// Level of the prediction intervals.
    pub(crate) level: f64,
    pub(crate) forecasts: Vec<ForecastDto>,
    /// `null` unless `crossing` was asked for.
    pub(crate) first_passage: Option<FirstPassageDto>,
}

/// A smoothing constant: given, in (0, 1).
pub(super) fn smoothing_constant(parameter: &'static str, value: f64) -> Result<f64, WireError> {
    if value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err(WireError::out_of_range(
            parameter,
            Bound::Open(0.0),
            Bound::Open(1.0),
            value,
            format!("{parameter} must be strictly between 0 and 1, got {value}"),
        ))
    }
}

/// Most futures a `crossing` may simulate.
pub(super) const MAX_PASSAGE_PATHS: f64 = 1_000_000.0;

/// Most simulated steps (futures × horizon) a `crossing` may ask for: about a
/// second of work.
pub(super) const MAX_PASSAGE_STEPS: f64 = 1e9;

/// A `crossing` request, checked.
pub(super) struct Crossing {
    of: crate::smoothing::PassageOf,
    threshold: f64,
    quantiles: Vec<f64>,
    paths: usize,
    seed: u64,
}

pub(super) fn crossing_of(input: &CrossingInputDto, horizon: usize) -> Result<Crossing, WireError> {
    let of = named("crossing.of", &input.of, &PASSAGES)?;
    if of == crate::smoothing::PassageOf::Total && input.threshold == 0.0 {
        return Err(WireError::new(
            code::INVALID_OPTION,
            None,
            "crossing.threshold must not be 0 for a total, which starts there".to_string(),
        )
        .about("crossing.threshold"));
    }
    if horizon == 0 {
        return Err(WireError::out_of_range(
            "horizon",
            Bound::Closed(1.0),
            Bound::Closed(MAX_HORIZON),
            0.0,
            "crossing needs a horizon of at least 1".to_string(),
        ));
    }
    let quantiles = input
        .quantiles
        .clone()
        .unwrap_or_else(|| vec![0.1, 0.5, 0.9]);
    if let Some((i, &q)) = quantiles
        .iter()
        .enumerate()
        .find(|(_, &q)| !(q > 0.0 && q <= 1.0))
    {
        let mut e = WireError::out_of_range(
            "crossing.quantiles",
            Bound::Open(0.0),
            Bound::Closed(1.0),
            q,
            format!("crossing.quantiles[{i}] must be in (0, 1], got {q}"),
        );
        e.index = Some(i);
        return Err(e);
    }
    // At most MAX_PASSAGE_PATHS futures, and at most MAX_PASSAGE_STEPS steps
    // simulated in all.
    let most = MAX_PASSAGE_PATHS
        .min((MAX_PASSAGE_STEPS / horizon as f64).floor())
        .max(1.0);
    let paths = match input.paths {
        None if most >= 10_000.0 => 10_000,
        None => most as usize,
        Some(Whole(n)) if (1.0..=most).contains(&n) => Whole(n).count(),
        Some(Whole(n)) => {
            return Err(WireError::out_of_range(
                "crossing.paths",
                Bound::Closed(1.0),
                Bound::Closed(most),
                n,
                format!(
                    "crossing.paths: 1 to {most} for a horizon of {horizon} (at most {MAX_PASSAGE_STEPS} simulated steps), got {n}"
                ),
            ))
        }
    };
    let seed = match input.seed {
        None => 0,
        Some(Whole(v)) if (0.0..=MAX_EXACT_COUNT).contains(&v) => v as u64,
        Some(Whole(v)) => {
            return Err(WireError::out_of_range(
                "crossing.seed",
                Bound::Closed(0.0),
                Bound::Closed(MAX_EXACT_COUNT),
                v,
                format!("crossing.seed: 0 to {MAX_EXACT_COUNT}, got {v}"),
            ))
        }
    };
    Ok(Crossing {
        of,
        threshold: input.threshold,
        quantiles,
        paths,
        seed,
    })
}

pub(super) fn first_passage_dto(fp: crate::smoothing::FirstPassage) -> FirstPassageDto {
    FirstPassageDto {
        of: PASSAGES
            .iter()
            .find(|(_, of)| *of == fp.of)
            .map(|(name, _)| *name)
            .expect("PASSAGES lists every variant"),
        threshold: fp.threshold,
        probability: fp.probability,
        paths: fp.paths,
        quantiles: fp
            .quantiles
            .into_iter()
            .map(|(q, time)| PassageQuantileDto { q, time })
            .collect(),
    }
}

pub(crate) fn exponential_smoothing_dto(
    input: SmoothingInputDto,
) -> Result<SmoothingDto, WireError> {
    use crate::smoothing::{EtsModel, HoltLinear, HoltWinters, SimpleExponentialSmoothing};
    use SmoothingMethod::{Ets, Holt, HoltWinters as Hw, Simple};

    let method = named("method", &input.method, &SMOOTHING_METHODS)?;
    let trend = match &input.trend {
        Some(name) => Some(named("trend", name, &TRENDS)?),
        None => None,
    };
    let level = interval_level(input.level)?;
    let given = |parameter: &'static str, value: Option<f64>| {
        value.map(|v| smoothing_constant(parameter, v)).transpose()
    };
    let alpha = given("alpha", input.alpha)?;
    let beta = given("beta", input.beta)?;
    let gamma = given("gamma", input.gamma)?;
    let estimated = |names: &[(&'static str, Option<f64>)]| -> Vec<&'static str> {
        names
            .iter()
            .filter(|(_, v)| v.is_none())
            .map(|(n, _)| *n)
            .collect()
    };
    let horizon = match input.horizon {
        None => 0,
        Some(Whole(h)) if (0.0..=MAX_HORIZON).contains(&h) => h as usize,
        Some(Whole(h)) => {
            return Err(WireError::out_of_range(
                "horizon",
                Bound::Closed(0.0),
                Bound::Closed(MAX_HORIZON),
                h,
                format!("horizon must be from 0 to {MAX_HORIZON}, got {h}"),
            ))
        }
    };
    // Each method reads its own settings: one it does not read must not be
    // given, and Holt-Winters needs its period (its constants are estimated
    // when left out).
    let unread = |parameter: &'static str, given: bool, read: bool| -> Result<(), WireError> {
        if given && !read {
            Err(WireError::new(
                code::INVALID_OPTION,
                None,
                format!("{parameter} is not read by method {:?}", input.method),
            )
            .about(parameter))
        } else {
            Ok(())
        }
    };
    unread("alpha", alpha.is_some(), method != Ets)?;
    unread("beta", beta.is_some(), matches!(method, Holt | Hw))?;
    unread("gamma", gamma.is_some(), method == Hw)?;
    unread("trend", input.trend.is_some(), method == Ets)?;
    unread("period", input.period.is_some(), matches!(method, Hw | Ets))?;
    unread("seasonality", input.seasonality.is_some(), method == Hw)?;
    if method == Hw && input.period.is_none() {
        return Err(WireError::new(
            code::INVALID_OPTION,
            None,
            "method \"holt_winters\" needs period".to_string(),
        )
        .about("period"));
    }
    let period = match input.period {
        Some(Whole(period)) if period < 2.0 => {
            return Err(WireError::out_of_range(
                "period",
                Bound::Closed(2.0),
                Bound::Unbounded,
                period,
                format!("period must be at least 2, got {period}"),
            ))
        }
        period => period.map(|Whole(p)| p as usize),
    };
    let crossing = input
        .crossing
        .as_ref()
        .map(|c| crossing_of(c, horizon))
        .transpose()?;
    let data = input.data;

    let interval = |f: crate::smoothing::SmoothingForecast| ForecastDto {
        step: f.step,
        mean: f.mean,
        prediction: f
            .lower
            .zip(f.upper)
            .map(|(lower, upper)| IntervalDto { lower, upper }),
        cumulative: CumulativeForecastDto {
            mean: f.cumulative_mean,
            prediction: f
                .cumulative_lower
                .zip(f.cumulative_upper)
                .map(|(lower, upper)| IntervalDto { lower, upper }),
        },
    };
    let passage = |fp: Option<crate::smoothing::FirstPassage>| fp.map(first_passage_dto);
    let sigma = |residuals: &[Option<f64>]| {
        let e: Vec<f64> = residuals.iter().flatten().copied().collect();
        (e.iter().map(|v| v * v).sum::<f64>() / e.len() as f64).sqrt()
    };
    match method {
        Simple => {
            let data = at_least(data, 2, "data")?;
            let smoother = match alpha {
                Some(a) => SimpleExponentialSmoothing::new(a),
                None => SimpleExponentialSmoothing::fit(&data),
            }
            .expect("alpha checked above; at least two finite values");
            let r = smoother.smooth(&data).expect("data is not empty");
            let residuals = r.residuals(&data);
            let first_passage = passage(crossing.as_ref().map(|c| {
                r.first_passage(
                    &data,
                    horizon,
                    c.of,
                    c.threshold,
                    &c.quantiles,
                    c.paths,
                    c.seed,
                )
                .expect("crossing checked above; additive errors")
            }));
            Ok(SmoothingDto {
                alpha: r.alpha,
                beta: None,
                gamma: None,
                phi: None,
                form: None,
                estimated: estimated(&[("alpha", alpha)]),
                forecasts: r
                    .forecasts(&data, horizon, level)
                    .expect("level checked above")
                    .into_iter()
                    .map(interval)
                    .collect(),
                sigma: sigma(&residuals),
                residuals,
                fitted: r.fitted,
                components: SmoothingComponentsDto {
                    level: r.smoothed,
                    trend: None,
                    seasonal: None,
                },
                level,
                first_passage,
            })
        }
        Holt => {
            let data = at_least(data, 3, "data")?;
            let r = HoltLinear::fit(&data, alpha, beta)
                .expect("constants checked above; at least three finite values")
                .smooth(&data)
                .expect("at least two values");
            let residuals = r.residuals(&data);
            let first_passage = passage(crossing.as_ref().map(|c| {
                r.first_passage(
                    &data,
                    horizon,
                    c.of,
                    c.threshold,
                    &c.quantiles,
                    c.paths,
                    c.seed,
                )
                .expect("crossing checked above; additive errors")
            }));
            Ok(SmoothingDto {
                alpha: r.alpha,
                beta: Some(r.beta),
                gamma: None,
                phi: None,
                form: None,
                estimated: estimated(&[("alpha", alpha), ("beta", beta)]),
                forecasts: r
                    .forecasts(&data, horizon, level)
                    .expect("level checked above")
                    .into_iter()
                    .map(interval)
                    .collect(),
                sigma: sigma(&residuals),
                residuals,
                fitted: r.fitted,
                components: SmoothingComponentsDto {
                    level: r.level,
                    trend: Some(r.trend),
                    seasonal: None,
                },
                level,
                first_passage,
            })
        }
        Hw => {
            let seasonality = match &input.seasonality {
                Some(name) => named("seasonality", name, &SEASONALITIES)?,
                None => crate::smoothing::Seasonality::Additive,
            };
            let m = period.expect("checked present");
            let data = at_least(data, m.saturating_mul(2), "data")?;
            if seasonality == crate::smoothing::Seasonality::Multiplicative {
                each_within(&data, "data", Bound::Open(0.0), Bound::Unbounded)?;
                if crossing.is_some() {
                    return Err(WireError::new(
                        code::INVALID_OPTION,
                        None,
                        "crossing needs additive errors; multiplicative seasonality has none to simulate"
                            .to_string(),
                    )
                    .about("crossing"));
                }
            }
            let r = HoltWinters::fit(&data, alpha, beta, gamma, m, seasonality)
                .expect(
                    "constants and period checked above; two cycles, positive when multiplicative",
                )
                .smooth(&data)
                .expect("two cycles of data, positive when multiplicative");
            let residuals = r.residuals(&data);
            let first_passage = passage(crossing.as_ref().map(|c| {
                r.first_passage(
                    &data,
                    horizon,
                    c.of,
                    c.threshold,
                    &c.quantiles,
                    c.paths,
                    c.seed,
                )
                .expect("crossing checked above; additive errors")
            }));
            Ok(SmoothingDto {
                alpha: r.alpha,
                beta: Some(r.beta),
                gamma: Some(r.gamma),
                phi: None,
                form: None,
                estimated: estimated(&[("alpha", alpha), ("beta", beta), ("gamma", gamma)]),
                forecasts: r
                    .forecasts(&data, horizon, level)
                    .expect("level checked above")
                    .into_iter()
                    .map(interval)
                    .collect(),
                sigma: sigma(&residuals),
                residuals,
                fitted: r.fitted,
                components: SmoothingComponentsDto {
                    level: r.level,
                    trend: Some(r.trend),
                    seasonal: Some(r.seasonal),
                },
                level,
                first_passage,
            })
        }
        Ets => {
            let mut models = EtsModel::candidates(period);
            models.retain(|m| trend.is_none_or(|t| m.trend == t));
            let least = models.iter().map(EtsModel::min_observations).min();
            let data = at_least(data, least.expect("at least one form"), "data")?;
            let r = EtsModel::select(&data, &models)
                .expect("finite values, enough of them for one of the forms");
            let last = *data.last().expect("not empty");
            let first_passage = passage(crossing.as_ref().map(|c| {
                r.first_passage(
                    last,
                    horizon,
                    c.of,
                    c.threshold,
                    &c.quantiles,
                    c.paths,
                    c.seed,
                )
                .expect("crossing checked above")
            }));
            let has = [
                ("alpha", true),
                ("beta", r.beta.is_some()),
                ("gamma", r.gamma.is_some()),
                ("phi", r.phi.is_some()),
            ];
            Ok(SmoothingDto {
                alpha: r.alpha,
                beta: r.beta,
                gamma: r.gamma,
                phi: r.phi,
                estimated: has.iter().filter(|(_, h)| *h).map(|(n, _)| *n).collect(),
                form: Some(SmoothingFormDto {
                    trend: TRENDS
                        .iter()
                        .find(|(_, t)| *t == r.model.trend)
                        .map(|(name, _)| *name)
                        .expect("TRENDS lists every variant"),
                    seasonal: r.model.period.is_some(),
                    aicc: r.aicc,
                }),
                forecasts: r
                    .forecasts(horizon, level)
                    .expect("level checked above")
                    .into_iter()
                    .map(interval)
                    .collect(),
                sigma: r.sigma,
                residuals: r.residuals(&data).into_iter().map(Some).collect(),
                fitted: r.fitted,
                components: SmoothingComponentsDto {
                    level: r.level,
                    trend: r.trend,
                    seasonal: r.seasonal,
                },
                level,
                first_passage,
            })
        }
    }
}
