//! Shifts: change points, CUSUM and EWMA.

use super::*;

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct PeltInputDto {
    pub(crate) data: Vec<f64>,
    #[serde(default = "default_cost")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"l2\" | \"normal\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::pelt_cost")
    )]
    pub(crate) cost: String,
    #[serde(default = "default_penalty")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"bic\" | number"))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::penalty")
    )]
    pub(crate) penalty: PeltPenaltyDto,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number"))]
    pub(crate) min_segment_len: Option<Whole>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum PeltPenaltyDto {
    Named(String),
    Value(f64),
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct PeltResultDto {
    pub(crate) changepoints: Vec<usize>,
    pub(crate) n_segments: usize,
}

pub(crate) fn default_cost() -> String {
    "l2".to_owned()
}

pub(crate) fn default_penalty() -> PeltPenaltyDto {
    PeltPenaltyDto::Named("bic".to_owned())
}

/// A PELT detector from the wire options, naming the option a refusal is about.
/// The PELT `cost` names.
pub(crate) const PELT_COSTS: [(&str, crate::detection::CostFunction); 2] = [
    ("l2", crate::detection::CostFunction::L2),
    ("normal", crate::detection::CostFunction::Normal),
];

pub(crate) fn pelt_from(
    cost: &str,
    penalty: &PeltPenaltyDto,
    min_segment_len: Option<Whole>,
) -> Result<crate::detection::Pelt, WireError> {
    use crate::detection::Penalty;
    let cost = named("cost", cost, &PELT_COSTS)?;
    let penalty = match *penalty {
        PeltPenaltyDto::Named(ref s) if s == "bic" => Penalty::Bic,
        PeltPenaltyDto::Named(ref s) => {
            return Err(WireError::unknown_option("penalty", s, &["bic"]))
        }
        PeltPenaltyDto::Value(v) if !(v.is_finite() && v > 0.0) => {
            return Err(WireError::out_of_range(
                "penalty",
                Bound::Open(0.0),
                Bound::Unbounded,
                v,
                format!("penalty must be \"bic\" or a finite number > 0, got {v}"),
            ))
        }
        PeltPenaltyDto::Value(v) => Penalty::Custom(v),
    };
    // One check for every value below the floor, `-1` and `1` alike.
    let min_segment_len = min_segment_len.unwrap_or(Whole(cost.default_min_segment_len() as f64));
    let Whole(len) = min_segment_len;
    if len < 2.0 {
        return Err(WireError::out_of_range(
            "min_segment_len",
            Bound::Closed(2.0),
            Bound::Unbounded,
            len,
            format!("min_segment_len must be at least 2, got {len}"),
        ));
    }
    let min_segment_len = min_segment_len.count();
    Ok(
        crate::detection::Pelt::with_min_segment_len(cost, penalty, min_segment_len)
            .expect("cost, penalty and min_segment_len were checked above"),
    )
}

pub(crate) fn pelt_dto(input: PeltInputDto) -> Result<PeltResultDto, WireError> {
    if input.data.is_empty() {
        return Err(WireError::empty_input("data"));
    }
    let pelt = pelt_from(&input.cost, &input.penalty, input.min_segment_len)?;
    let result = pelt.detect(&input.data);
    Ok(PeltResultDto {
        n_segments: result.changepoints.len() + 1,
        changepoints: result.changepoints,
    })
}

/// PELT over several aligned signals: one set of changepoints for all.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct MultiPeltInputDto {
    pub(crate) signals: Vec<Vec<f64>>,
    #[serde(default = "default_cost")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"l2\" | \"normal\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::pelt_cost")
    )]
    pub(crate) cost: String,
    #[serde(default = "default_penalty")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"bic\" | number"))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::penalty")
    )]
    pub(crate) penalty: PeltPenaltyDto,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number"))]
    pub(crate) min_segment_len: Option<Whole>,
}

pub(crate) fn multi_pelt_dto(input: MultiPeltInputDto) -> Result<PeltResultDto, WireError> {
    let Some(first) = input.signals.first() else {
        return Err(WireError::empty_input("signals"));
    };
    let expected = first.len();
    if let Some(i) = input.signals.iter().position(|s| s.len() != expected) {
        let got = input.signals[i].len();
        return Err(WireError::new(
            code::DIMENSION_MISMATCH,
            Some(i),
            format!("signals[{i}] has {got} values; signals[0] has {expected}"),
        )
        .about("signals")
        .with("expected", Detail::Num(expected as f64))
        .with("got", Detail::Num(got as f64)));
    }
    if expected == 0 {
        return Err(WireError::empty_input("signals"));
    }
    let pelt = pelt_from(&input.cost, &input.penalty, input.min_segment_len)?;
    let refs: Vec<&[f64]> = input.signals.iter().map(Vec::as_slice).collect();
    let result = pelt
        .detect_multi(&refs)
        .expect("signals were checked non-empty and of one length above");
    Ok(PeltResultDto {
        n_segments: result.changepoints.len() + 1,
        changepoints: result.changepoints,
    })
}

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct CusumInputDto {
    pub(crate) data: Vec<f64>,
    pub(crate) target: f64,
    pub(crate) sigma: f64,
    #[serde(default = "default_cusum_k")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) k: f64,
    #[serde(default = "default_cusum_h")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) h: f64,
    /// Which shifts signal: `"both"` (default), `"upper"` (above the target
    /// only) or `"lower"`.
    #[serde(default = "default_side")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"both\" | \"upper\" | \"lower\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::side")
    )]
    pub(crate) side: String,
    /// What the chart does after a signal: `"continue"` (default -- the
    /// statistic carries on, and every point past the limit signals) or
    /// `"restart"` (it starts over, so each signal is one alarm).
    #[serde(default = "default_after_signal")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"continue\" | \"restart\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::after_signal")
    )]
    pub(crate) after_signal: String,
}

/// The sides of `cusum` and `ewma`: the one watched (`side`) and the one a
/// signal was on (`signal_side`).
pub(crate) const SIDES: [(&str, crate::detection::Side); 3] = [
    ("both", crate::detection::Side::Both),
    ("upper", crate::detection::Side::Upper),
    ("lower", crate::detection::Side::Lower),
];

/// What `cusum` and `ewma` do after a signal, as `after_signal` names it.
pub(crate) const AFTER_SIGNAL: [(&str, crate::detection::AfterSignal); 2] = [
    ("continue", crate::detection::AfterSignal::Continue),
    ("restart", crate::detection::AfterSignal::Restart),
];

pub(super) fn default_side() -> String {
    SIDES[0].0.to_owned()
}

pub(super) fn default_after_signal() -> String {
    AFTER_SIGNAL[0].0.to_owned()
}

/// The name [`SIDES`] gives the side of a signal.
pub(super) fn side_name(side: crate::detection::Side) -> &'static str {
    SIDES
        .iter()
        .find(|(_, s)| *s == side)
        .map(|(name, _)| *name)
        .expect("SIDES names every side")
}

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct PoissonCusumInputDto {
    /// The events seen at each point, whole numbers.
    #[cfg_attr(feature = "wasm", tsify(type = "number[]"))]
    #[cfg_attr(all(test, feature = "wasm"), schemars(with = "Vec<u64>"))]
    pub(crate) counts: serde_json::Value,
    /// The events expected at each point, >= 0.
    pub(crate) expected: Vec<f64>,
    /// The rise to look for, as a multiple of the expected count (> 1); on the
    /// lower side, the fall to the expected count divided by it.
    pub(crate) ratio: f64,
    #[serde(default = "default_cusum_h")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) h: f64,
    /// Which shifts signal: `"both"` (default), `"upper"` (more events than
    /// expected) or `"lower"`.
    #[serde(default = "default_side")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"both\" | \"upper\" | \"lower\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::side")
    )]
    pub(crate) side: String,
    /// What the chart does after a signal: `"continue"` (default -- the
    /// statistic carries on, and every point past the limit signals) or
    /// `"restart"` (it starts over, so each signal is one alarm).
    #[serde(default = "default_after_signal")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"continue\" | \"restart\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::after_signal")
    )]
    pub(crate) after_signal: String,
}

pub(super) fn default_cusum_k() -> f64 {
    0.5
}

pub(super) fn default_cusum_h() -> f64 {
    5.0
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CusumPointDto {
    pub(crate) index: usize,
    pub(crate) s_upper: f64,
    pub(crate) s_lower: f64,
    pub(crate) signal: bool,
    /// The watched side a signal was on, `null` without one. `"both"`: both sums
    /// are past `h`, after a large excursion each way.
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "\"both\" | \"upper\" | \"lower\" | null")
    )]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::side_or_null")
    )]
    pub(crate) signal_side: Option<&'static str>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CusumDto {
    /// Decision interval actually used, echoed so a caller can draw the
    /// boundary without restating its own input. Unlike EWMA's widening
    /// limits this one is constant, so it belongs to the chart, not the point.
    pub(crate) h: f64,
    pub(crate) points: Vec<CusumPointDto>,
    pub(crate) signal_indices: Vec<usize>,
    pub(crate) in_control: bool,
}

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct EwmaInputDto {
    pub(crate) data: Vec<f64>,
    pub(crate) target: f64,
    pub(crate) sigma: f64,
    #[serde(default = "default_ewma_lambda")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) lambda: f64,
    #[serde(default = "default_ewma_l_factor")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) l_factor: f64,
    /// Which shifts signal: `"both"` (default), `"upper"` (above the target
    /// only) or `"lower"`.
    #[serde(default = "default_side")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"both\" | \"upper\" | \"lower\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::side")
    )]
    pub(crate) side: String,
    /// What the chart does after a signal: `"continue"` (default -- the
    /// statistic carries on, and every point past the limit signals) or
    /// `"restart"` (it starts over, so each signal is one alarm).
    #[serde(default = "default_after_signal")]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "\"continue\" | \"restart\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::after_signal")
    )]
    pub(crate) after_signal: String,
}

pub(super) fn default_ewma_lambda() -> f64 {
    0.2
}

pub(super) fn default_ewma_l_factor() -> f64 {
    3.0
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct EwmaPointDto {
    pub(crate) index: usize,
    pub(crate) ewma: f64,
    pub(crate) ucl: f64,
    pub(crate) lcl: f64,
    pub(crate) signal: bool,
    /// The watched side a signal was on, `null` without one.
    #[cfg_attr(feature = "wasm", tsify(type = "\"upper\" | \"lower\" | null"))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::one_side_or_null")
    )]
    pub(crate) signal_side: Option<&'static str>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct EwmaDto {
    pub(crate) points: Vec<EwmaPointDto>,
    pub(crate) signal_indices: Vec<usize>,
    pub(crate) in_control: bool,
}

/// `value` must be a finite number in `low`..`high`; the refusal names it,
/// with the closed ends as `min` / `max` and the open ends as
/// `exclusive_min` / `exclusive_max`.
pub(super) fn chart_parameter(
    name: &'static str,
    value: f64,
    low: Bound,
    high: Bound,
) -> Result<(), WireError> {
    if value.is_finite() && within(value, low, high) {
        return Ok(());
    }
    Err(WireError::out_of_range(
        name,
        low,
        high,
        value,
        format!("{name} must be {}, got {value}", describe(low, high)),
    ))
}

pub(crate) fn cusum_dto(input: CusumInputDto) -> Result<CusumDto, WireError> {
    if input.data.is_empty() {
        return Err(WireError::empty_input("data"));
    }
    let side = named("side", &input.side, &SIDES)?;
    let after_signal = named("after_signal", &input.after_signal, &AFTER_SIGNAL)?;
    let CusumInputDto {
        target,
        sigma,
        k,
        h,
        ..
    } = input;
    chart_parameter("target", target, Bound::Unbounded, Bound::Unbounded)?;
    chart_parameter("sigma", sigma, Bound::Open(0.0), Bound::Unbounded)?;
    chart_parameter("k", k, Bound::Closed(0.0), Bound::Unbounded)?;
    chart_parameter("h", h, Bound::Open(0.0), Bound::Unbounded)?;
    let chart = crate::detection::Cusum::with_params(target, sigma, k, h)
        .expect("every parameter was checked against the chart's own conditions above")
        .with_side(side)
        .with_after_signal(after_signal);

    Ok(cusum_answer(h, chart.analyze(&input.data)))
}

pub(super) fn cusum_answer(h: f64, results: Vec<crate::detection::CusumResult>) -> CusumDto {
    let signal_indices: Vec<usize> = results
        .iter()
        .filter(|r| r.signal)
        .map(|r| r.index)
        .collect();
    CusumDto {
        h,
        in_control: signal_indices.is_empty(),
        signal_indices,
        points: results
            .into_iter()
            .map(|r| CusumPointDto {
                index: r.index,
                s_upper: r.s_upper,
                s_lower: r.s_lower,
                signal: r.signal,
                signal_side: r.signal_side.map(side_name),
            })
            .collect(),
    }
}

pub(crate) fn poisson_cusum_dto(input: PoissonCusumInputDto) -> Result<CusumDto, WireError> {
    let counts = count_rows(&input.counts, "counts")?;
    if counts.is_empty() {
        return Err(WireError::empty_input("counts"));
    }
    let expected = input.expected;
    if expected.len() != counts.len() {
        return Err(WireError::new(
            code::DIMENSION_MISMATCH,
            None,
            format!(
                "expected has {} values but counts has {}; the chart pairs them",
                expected.len(),
                counts.len()
            ),
        )
        .about("expected")
        .with("expected", Detail::Num(counts.len() as f64))
        .with("got", Detail::Num(expected.len() as f64)));
    }
    each_within(&expected, "expected", Bound::Closed(0.0), Bound::Unbounded)?;
    let impossible = |(&count, &mean): (&u64, &f64)| count > 0 && mean == 0.0;
    if let Some(i) = counts.iter().zip(&expected).position(impossible) {
        let mut e = WireError::out_of_range(
            "expected",
            Bound::Open(0.0),
            Bound::Unbounded,
            0.0,
            format!(
                "expected[{i}]: must be above 0 where counts[{i}] is {}, got 0",
                counts[i]
            ),
        );
        e.index = Some(i);
        return Err(e);
    }
    let side = named("side", &input.side, &SIDES)?;
    let after_signal = named("after_signal", &input.after_signal, &AFTER_SIGNAL)?;
    let (ratio, h) = (input.ratio, input.h);
    chart_parameter("ratio", ratio, Bound::Open(1.0), Bound::Unbounded)?;
    chart_parameter("h", h, Bound::Open(0.0), Bound::Unbounded)?;
    let results = crate::detection::PoissonCusum::with_params(ratio, h)
        .expect("ratio and h were checked above")
        .with_side(side)
        .with_after_signal(after_signal)
        .analyze(&counts, &expected)
        .expect("counts and expected were checked above");
    Ok(cusum_answer(h, results))
}

pub(crate) fn ewma_dto(input: EwmaInputDto) -> Result<EwmaDto, WireError> {
    if input.data.is_empty() {
        return Err(WireError::empty_input("data"));
    }
    let side = named("side", &input.side, &SIDES)?;
    let after_signal = named("after_signal", &input.after_signal, &AFTER_SIGNAL)?;
    let EwmaInputDto {
        target,
        sigma,
        lambda,
        l_factor,
        ..
    } = input;
    chart_parameter("target", target, Bound::Unbounded, Bound::Unbounded)?;
    chart_parameter("sigma", sigma, Bound::Open(0.0), Bound::Unbounded)?;
    chart_parameter("lambda", lambda, Bound::Open(0.0), Bound::Closed(1.0))?;
    chart_parameter("l_factor", l_factor, Bound::Open(0.0), Bound::Unbounded)?;
    let chart = crate::detection::Ewma::with_params(target, sigma, lambda, l_factor)
        .expect("every parameter was checked against the chart's own conditions above")
        .with_side(side)
        .with_after_signal(after_signal);

    let results = chart.analyze(&input.data);
    let signal_indices: Vec<usize> = results
        .iter()
        .filter(|r| r.signal)
        .map(|r| r.index)
        .collect();
    Ok(EwmaDto {
        in_control: signal_indices.is_empty(),
        signal_indices,
        points: results
            .into_iter()
            .map(|r| EwmaPointDto {
                index: r.index,
                ewma: r.ewma,
                ucl: r.ucl,
                lcl: r.lcl,
                signal: r.signal,
                signal_side: r.signal_side.map(side_name),
            })
            .collect(),
    })
}
