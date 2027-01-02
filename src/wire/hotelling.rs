//! Hotelling T² charts for individual observations (`crate::spc::hotelling`).
//!
//! Phase I (`data` → statistics, exact limit, estimates) and Phase II
//! (`observations` against a `reference` — the `estimates` Phase I returned, or
//! any mean, covariance and number of observations behind them).

use super::*;
use crate::spc::hotelling::{
    contributions, phase_i, phase_ii, subgroup_contributions, subgroup_phase_i, subgroup_phase_ii,
    HotellingChart, HotellingContributions, HotellingError, HotellingEstimates, SubgroupEstimates,
    SubgroupHotellingChart,
};

/// What a Phase II chart monitors against: the mean and covariance of the
/// in-control process and the number of observations they were estimated
/// from (which sets the limit). It is the `estimates` of a Phase I result.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct HotellingReferenceDto {
    /// The mean of each variable.
    pub(crate) mean: Vec<f64>,
    /// The sample covariance matrix (denominator `m - 1`), `p` rows of `p`.
    pub(crate) covariance: Vec<Vec<f64>>,
    /// The number of observations the mean and covariance come from, a
    /// whole number.
    #[serde(serialize_with = "whole_number")]
    pub(crate) m: f64,
}

/// A whole count written as an integer (`9`, not `9.0`), as every other
/// count in a result is; the field is read as a double so a fraction is
/// refused with its value rather than by the parser.
fn whole_number<S: serde::Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if value.fract() == 0.0 && (0.0..=MAX_EXACT_COUNT).contains(value) {
        serializer.serialize_u64(*value as u64)
    } else {
        serializer.serialize_f64(*value)
    }
}

/// A Hotelling T² chart: one statistic per observation against one upper
/// limit (the lower limit is 0).
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct HotellingChartDto {
    /// `T²` of each observation, in the order given.
    pub(crate) t2: Vec<f64>,
    /// The upper control limit: an exact Beta quantile in Phase I, an exact
    /// F quantile in Phase II.
    pub(crate) ucl: f64,
    /// Positions (from 0) whose `T²` exceeds the limit.
    pub(crate) out_of_control: Vec<usize>,
    /// Whether every observation is within the limit.
    pub(crate) in_control: bool,
    /// The mean, covariance and count the statistics are measured against.
    pub(crate) estimates: HotellingReferenceDto,
}

/// The false-alarm probability of a 3-sigma chart, two-sided normal: what
/// `alpha` is when none is given.
pub(crate) const DEFAULT_ALPHA: f64 = 0.0027;

fn chart_dto(chart: HotellingChart) -> HotellingChartDto {
    let in_control = chart.is_in_control();
    HotellingChartDto {
        t2: chart.t2,
        ucl: chart.ucl,
        out_of_control: chart.out_of_control,
        in_control,
        estimates: HotellingReferenceDto {
            mean: chart.estimates.mean,
            covariance: chart.estimates.covariance,
            m: chart.estimates.m as f64,
        },
    }
}

/// The refusal for a core error. `rows` is the table of observations the
/// call took (`data` or `observations`); the estimates of Phase II are
/// named by their place in `reference`.
fn refusal(error: HotellingError, rows: &'static str, count: &'static str) -> WireError {
    let named = |parameter: &'static str| match parameter {
        "mean" => "reference.mean",
        "covariance" => "reference.covariance",
        other if other == "data" || other == "observations" || other == "observation" => rows,
        other => other,
    };
    match error {
        HotellingError::InvalidAlpha { got } => WireError::out_of_range(
            "alpha",
            Bound::Open(0.0),
            Bound::Open(1.0),
            got,
            format!("alpha: must be between 0 and 1 (exclusive), got {got}"),
        ),
        HotellingError::TooFew { min, got } => WireError::too_few(
            count,
            min,
            got,
            format!("{count}: at least {min} observations are needed, got {got}"),
        ),
        HotellingError::DimensionMismatch {
            parameter,
            expected,
            got,
            index,
        } => {
            let parameter = named(parameter);
            let mut e = WireError::new(
                code::DIMENSION_MISMATCH,
                index,
                format!("{parameter}: expected {expected} values, got {got}"),
            )
            .about(parameter)
            .with("expected", Detail::Num(expected as f64))
            .with("got", Detail::Num(got as f64));
            e.index = index;
            e
        }
        HotellingError::NonFinite { parameter, index } => {
            let parameter = named(parameter);
            WireError::new(
                code::VALUE_NOT_FINITE,
                index,
                format!("{parameter}: expected finite numbers"),
            )
            .about(parameter)
        }
        HotellingError::Degenerate => WireError::degenerate_data(
            "the covariance matrix is singular: a variable is constant, or one is a \
             linear combination of the others, so the data hold no information in that \
             direction",
        )
        .about(rows),
    }
}

/// A count read as a double so that a fraction is refused with its value: a whole
/// number of at least 0 (`malformed_input` for a fraction or a non-finite value,
/// `parameter_out_of_range` below 0 or beyond the doubles that hold a whole number).
fn whole_field(parameter: &'static str, value: f64) -> Result<usize, WireError> {
    if !(value.is_finite() && value.fract() == 0.0) {
        return Err(WireError::new(
            code::MALFORMED_INPUT,
            None,
            format!("{parameter}: must be a whole number, got {value}"),
        )
        .about(parameter));
    }
    if !(0.0..=MAX_EXACT_COUNT).contains(&value) {
        return Err(WireError::out_of_range(
            parameter,
            Bound::Closed(0.0),
            Bound::Closed(MAX_EXACT_COUNT),
            value,
            format!("{parameter}: must be a whole number of at least 0, got {value}"),
        ));
    }
    Ok(value as usize)
}

/// The Phase I chart of `data` (rows of `p` variables): `T²` against the
/// exact Beta limit at significance `alpha` in `(0, 1)`. Needs `p + 2` rows
/// (`insufficient_data`); rows of different lengths are `dimension_mismatch`,
/// a covariance that cannot be inverted is `degenerate_data`.
pub(crate) fn phase_i_dto(
    data: &[Vec<f64>],
    alpha: Option<f64>,
) -> Result<HotellingChartDto, WireError> {
    phase_i(data, alpha.unwrap_or(DEFAULT_ALPHA))
        .map(chart_dto)
        .map_err(|e| refusal(e, "data", "data"))
}

/// The Phase II chart of `observations` against `reference`: `T²` against
/// the exact F limit at significance `alpha`. `reference.m` must be a whole
/// number (`malformed_input`) and at least `p + 1` (`insufficient_data`).
pub(crate) fn phase_ii_dto(
    observations: &[Vec<f64>],
    reference: HotellingReferenceDto,
    alpha: Option<f64>,
) -> Result<HotellingChartDto, WireError> {
    let HotellingReferenceDto {
        mean,
        covariance,
        m,
    } = reference;
    let m = whole_field("reference.m", m)?;
    let estimates = HotellingEstimates {
        mean,
        covariance,
        m,
    };
    phase_ii(observations, &estimates, alpha.unwrap_or(DEFAULT_ALPHA))
        .map(chart_dto)
        .map_err(|e| refusal(e, "observations", "reference.m"))
}

/// What a subgroup Phase II chart monitors against: the grand mean, the covariance pooled
/// within the subgroups, and the number `m` of subgroups and their size `n`. It is the
/// `estimates` of a subgroup Phase I result.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct HotellingSubgroupReferenceDto {
    /// The mean of each variable.
    pub(crate) mean: Vec<f64>,
    /// The average of the within-subgroup sample covariance matrices, `p` rows of `p`.
    pub(crate) covariance: Vec<Vec<f64>>,
    /// The number of subgroups the estimates come from, a whole number.
    #[serde(serialize_with = "whole_number")]
    pub(crate) m: f64,
    /// The number of observations in each subgroup, a whole number of at least 2.
    #[serde(serialize_with = "whole_number")]
    pub(crate) n: f64,
}

/// A Hotelling T² chart of subgroups: one statistic per subgroup mean against one upper
/// limit (the lower limit is 0).
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct HotellingSubgroupChartDto {
    /// `T² = n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)` of each subgroup, in the order given.
    pub(crate) t2: Vec<f64>,
    /// The upper control limit: an F quantile scaled by the subgroup counts.
    pub(crate) ucl: f64,
    /// Positions (from 0) of the subgroups whose `T²` exceeds the limit.
    pub(crate) out_of_control: Vec<usize>,
    /// Whether every subgroup is within the limit.
    pub(crate) in_control: bool,
    /// The grand mean, pooled covariance and counts the statistics are measured against.
    pub(crate) estimates: HotellingSubgroupReferenceDto,
}

fn subgroup_chart_dto(chart: SubgroupHotellingChart) -> HotellingSubgroupChartDto {
    let in_control = chart.is_in_control();
    HotellingSubgroupChartDto {
        t2: chart.t2,
        ucl: chart.ucl,
        out_of_control: chart.out_of_control,
        in_control,
        estimates: HotellingSubgroupReferenceDto {
            mean: chart.estimates.mean,
            covariance: chart.estimates.covariance,
            m: chart.estimates.m as f64,
            n: chart.estimates.n as f64,
        },
    }
}

/// The Phase I chart of `subgroups` (each `n` rows of `p` variables, all the same `n >= 2`):
/// `T²` of each subgroup mean against the grand mean and the covariance pooled within the
/// subgroups, with the F limit of Alt (1985). Subgroups of another size or width are
/// `dimension_mismatch` (the subgroup as `index`); fewer than `m + p` observations in all, or
/// fewer than 2 per subgroup, is `insufficient_data`.
pub(crate) fn subgroup_phase_i_dto(
    subgroups: &[Vec<Vec<f64>>],
    alpha: Option<f64>,
) -> Result<HotellingSubgroupChartDto, WireError> {
    subgroup_phase_i(subgroups, alpha.unwrap_or(DEFAULT_ALPHA))
        .map(subgroup_chart_dto)
        .map_err(|e| refusal(e, "subgroups", "subgroups"))
}

/// The Phase II chart of new `subgroups` against `reference`: `T²` of each subgroup mean
/// with the F limit for new subgroups. `reference.m` and `reference.n` must be whole numbers
/// (`malformed_input`).
pub(crate) fn subgroup_phase_ii_dto(
    subgroups: &[Vec<Vec<f64>>],
    reference: HotellingSubgroupReferenceDto,
    alpha: Option<f64>,
) -> Result<HotellingSubgroupChartDto, WireError> {
    let HotellingSubgroupReferenceDto {
        mean,
        covariance,
        m,
        n,
    } = reference;
    let estimates = SubgroupEstimates {
        mean,
        covariance,
        m: whole_field("reference.m", m)?,
        n: whole_field("reference.n", n)?,
    };
    subgroup_phase_ii(subgroups, &estimates, alpha.unwrap_or(DEFAULT_ALPHA))
        .map(subgroup_chart_dto)
        .map_err(|e| refusal(e, "subgroups", "reference"))
}

/// What each variable contributes to the `T²` of one observation (or one subgroup mean): a
/// ranking to read after a signal, not a test — the entries do not add up to `t2` and have
/// no limit. One entry per variable, in the order of the observation.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct HotellingContributionsDto {
    /// The `T²` of the observation (`n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)` for a subgroup mean).
    pub(crate) t2: f64,
    /// `T²` minus the `T²` of the other variables: the squared deviation of the variable from
    /// what the others predict (`z²`). Not shares of `t2`: the entries do not add up to it.
    pub(crate) drop_one: Vec<f64>,
    /// That deviation in standard deviations of the variable given the others, signed:
    /// positive when the variable is above what the others predict.
    pub(crate) z: Vec<f64>,
    /// The variable on its own: its squared standardised distance from its mean, whatever the
    /// others did.
    pub(crate) unconditional: Vec<f64>,
}

fn contributions_dto_of(c: HotellingContributions) -> HotellingContributionsDto {
    HotellingContributionsDto {
        t2: c.t2,
        drop_one: c.drop_one,
        z: c.z,
        unconditional: c.unconditional,
    }
}

/// The contributions of one `observation` (one number per variable) to its `T²` against
/// `reference`. `reference.m` must be a whole number (`malformed_input`); an observation of
/// another length than the reference's mean is `dimension_mismatch`, a covariance that
/// cannot be inverted `degenerate_data`.
pub(crate) fn contributions_dto(
    observation: &[f64],
    reference: HotellingReferenceDto,
) -> Result<HotellingContributionsDto, WireError> {
    let HotellingReferenceDto {
        mean,
        covariance,
        m,
    } = reference;
    let estimates = HotellingEstimates {
        mean,
        covariance,
        m: whole_field("reference.m", m)?,
    };
    contributions(observation, &estimates)
        .map(contributions_dto_of)
        .map_err(|e| refusal(e, "observation", "reference"))
}

/// The contributions of the mean of one subgroup of `reference.n` observations to its `T²`
/// against `reference`: the entries of `n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)`. `reference.m` and
/// `reference.n` must be whole numbers (`malformed_input`), `n` at least 2
/// (`insufficient_data`).
pub(crate) fn subgroup_contributions_dto(
    subgroup_mean: &[f64],
    reference: HotellingSubgroupReferenceDto,
) -> Result<HotellingContributionsDto, WireError> {
    let HotellingSubgroupReferenceDto {
        mean,
        covariance,
        m,
        n,
    } = reference;
    let estimates = SubgroupEstimates {
        mean,
        covariance,
        m: whole_field("reference.m", m)?,
        n: whole_field("reference.n", n)?,
    };
    subgroup_contributions(subgroup_mean, &estimates)
        .map(contributions_dto_of)
        .map_err(|e| refusal(e, "subgroup_mean", "reference.n"))
}
