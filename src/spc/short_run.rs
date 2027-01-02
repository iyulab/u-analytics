//! Short-run control charts: one chart for a process that runs in groups.
//!
//! A process that makes several kinds of item in short runs -- a part number,
//! a recipe, a grade -- has a target and a spread of its own for each kind.
//! Plotting the raw values on one chart mixes the populations: the limits
//! widen to cover the distance between the targets, and a shift inside one
//! kind hides among the others. The remedy is to put every observation on a
//! scale common to all groups first, and chart *that*:
//!
//! | Chart | Plotted value | Assumes |
//! |-------|---------------|---------|
//! | [`deviation_chart`] (variable aim, "DNOM") | `x − target` | one spread for all groups |
//! | [`standardized_chart`] (Z-MR) | `(x − target) / spread` | a spread per group |
//! | [`standardized_p_chart`] | `(p − p̄) / sqrt(p̄(1 − p̄)/n)` | a centre per group |
//! | [`standardized_u_chart`] | `(u − ū) / sqrt(ū/a)` | a centre per group |
//!
//! The variables charts are individuals-and-moving-range charts built on
//! [`IndividualMRChart`] with the centre line fixed at the aim (0 on the
//! transformed scale), so the limits are the ones every I-MR chart has --
//! there is no second set of limit formulas to keep in step. The attributes
//! charts reuse the points of the P and U charts, each against the centre of
//! *its own* group.
//!
//! # Groups
//!
//! A group is an index `g` into the `targets` (and `spreads`, `centers`)
//! slice, so the slice length is the number of groups; every observation names
//! the group it belongs to. A group no observation names is allowed and
//! ignored.
//!
//! # Estimating a spread
//!
//! A spread the caller does not know is estimated per group from the moving
//! ranges of *that group's own* successive observations (in the order given,
//! however the groups interleave), `MR-bar / d2`. A moving range that spans
//! two groups is never used: it measures the distance between targets, not
//! the spread. A group needs at least [`MIN_GROUP_OBSERVATIONS`] observations
//! for this -- two moving ranges, below which an average of ranges is not a
//! spread estimate. Estimating from the data being charted makes the limits
//! approximate (the estimate is itself uncertain); fix the spread from an
//! earlier study with `GroupStandard::Known` when one exists.
//!
//! # Overdispersion in the attributes charts
//!
//! The binomial (or Poisson) standard error shrinks as the sample grows, so
//! with large samples the ordinary wander of a process from one sample to the
//! next is beyond the limits of [`standardized_p_chart`] and
//! [`standardized_u_chart`]. [`DispersionFactor`] is Laney's remedy for a chart
//! with a centre per group: one factor φ scales every standard error. It is one
//! number for all groups -- the centres differ, the excess variation is taken
//! to be the process's -- and its estimate, `MR-bar / d2` of the standardized
//! values, uses only the ranges between successive samples *of the same
//! group*, for the reason given above. Fix it from an earlier study with
//! [`DispersionFactor::Known`] to judge later samples.
//!
//! # References
//!
//! - Laney, D.B. (2002). "Improved control charts for attributes", *Quality
//!   Engineering* 14(4), 531-537.
//! - Bothe, D.R. (1989). "A powerful new control chart for job shop
//!   manufacturers", *Quality Progress* 22(12).
//! - Wheeler, D.J. (1991). *Short Run SPC*. SPC Press.

use std::fmt;

use super::attributes::{
    attribute_point, check_proportion, check_proportion_standard, check_rate_standard, check_units,
    AttributeChartPoint,
};
use super::chart::{ChartPoint, ControlChart, ControlChartError, ControlLimits};
use super::rules::RuleSet;
use super::variables::{IndividualMRChart, D2};

/// Fewest observations a group needs for its spread to be estimated: two
/// moving ranges.
pub const MIN_GROUP_OBSERVATIONS: usize = 3;

/// Fewest samples a group needs for its centre line to be estimated: with one
/// sample a group's own centre equals the sample and every standardized value
/// is 0.
pub const MIN_GROUP_SAMPLES: usize = 2;

/// A per-group quantity that is either known in advance or estimated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GroupStandard<'a> {
    /// Known per group, indexed by group: a spread from an earlier study, or a
    /// proportion or rate the group is run to.
    Known(&'a [f64]),
    /// Known for the groups with an entry and estimated, each from its own
    /// observations, for those with `None`: a run of parts with a studied value
    /// and parts made for the first time.
    Partly(&'a [Option<f64>]),
    /// Estimated from the observations of each group.
    Estimated,
}

impl GroupStandard<'_> {
    /// The number of groups it names, or `None` when it names none.
    fn len(&self) -> Option<usize> {
        match self {
            Self::Known(known) => Some(known.len()),
            Self::Partly(known) => Some(known.len()),
            Self::Estimated => None,
        }
    }

    /// The known value of each of `n_groups` groups, `None` where it is to be
    /// estimated.
    fn per_group(
        &self,
        n_groups: usize,
        parameter: &'static str,
    ) -> Result<Vec<Option<f64>>, ShortRunError> {
        match self.len() {
            Some(got) if got != n_groups => Err(ShortRunError::LengthMismatch {
                parameter,
                expected: n_groups,
                got,
            }),
            _ => Ok(match self {
                Self::Known(known) => known.iter().copied().map(Some).collect(),
                Self::Partly(known) => known.to_vec(),
                Self::Estimated => vec![None; n_groups],
            }),
        }
    }
}

/// Which groups are named by an observation, and which of those have no known
/// value and so an estimated one.
fn used_and_estimated(groups: &[usize], known: &[Option<f64>]) -> (Vec<bool>, Vec<bool>) {
    let mut used = vec![false; known.len()];
    for &g in groups {
        used[g] = true;
    }
    let estimated = used
        .iter()
        .zip(known)
        .map(|(&used, known)| used && known.is_none())
        .collect();
    (used, estimated)
}

/// The factor φ an attributes short-run chart scales its standard errors by,
/// shared by all groups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DispersionFactor {
    /// Known: 1 for the plain binomial or Poisson standard error (the
    /// default), or the φ of an earlier study (finite, ≥ 0).
    Known(f64),
    /// Estimated as `MR-bar / d2` of the standardized values, over the moving
    /// ranges between successive samples of the same group. Needs at least two
    /// such ranges.
    Estimated,
}

impl Default for DispersionFactor {
    /// No correction: φ = 1.
    fn default() -> Self {
        Self::Known(1.0)
    }
}

/// Fewest within-group moving ranges φ is estimated from.
const MIN_DISPERSION_RANGES: usize = 2;

/// Why a short-run chart could not be built.
#[derive(Debug, Clone, PartialEq)]
pub enum ShortRunError {
    /// Two slices that must be the same length are not.
    LengthMismatch {
        /// Name of the slice that is the wrong length.
        parameter: &'static str,
        /// The length it has to be.
        expected: usize,
        /// The length it is.
        got: usize,
    },
    /// An observation or a target that is NaN or infinite.
    NonFinite {
        /// Name of the slice.
        parameter: &'static str,
        /// Position within it.
        index: usize,
    },
    /// An observation names a group beyond the targets.
    GroupOutOfRange {
        /// Position of the observation.
        index: usize,
        /// The group it names.
        group: usize,
        /// Number of groups there are.
        groups: usize,
    },
    /// A known spread, proportion, rate or sigma outside its domain.
    InvalidStandard {
        /// The group it belongs to; `None` for the one `sigma` of a deviation
        /// chart and the one `phi` of an attributes chart.
        group: Option<usize>,
        /// The domain error, naming the parameter and what it has to satisfy.
        error: ControlChartError,
    },
    /// An observation or sample the chart refuses (zero sample size, more
    /// defectives than items, units not positive).
    Sample {
        /// Position of the sample.
        index: usize,
        /// Why.
        error: ControlChartError,
    },
    /// Fewer observations than the chart needs, overall or in one group.
    TooFew {
        /// The group, or `None` for the input as a whole.
        group: Option<usize>,
        /// How many are needed.
        min: usize,
        /// How many there are.
        got: usize,
    },
    /// A spread, centre or dispersion factor the data cannot give: the
    /// successive values are all equal.
    Degenerate {
        /// The group; `None` for the dispersion factor all groups share.
        group: Option<usize>,
    },
}

impl fmt::Display for ShortRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                parameter,
                expected,
                got,
            } => write!(f, "{parameter} has {got} entries, expected {expected}"),
            Self::NonFinite { parameter, index } => {
                write!(f, "{parameter}[{index}] is not a finite number")
            }
            Self::GroupOutOfRange {
                index,
                group,
                groups,
            } => write!(
                f,
                "observation {index} names group {group}, but there are {groups} groups"
            ),
            Self::InvalidStandard {
                group: Some(group),
                error,
            } => write!(f, "group {group}: {error}"),
            Self::InvalidStandard { group: None, error } => write!(f, "{error}"),
            Self::Sample { index, error } => write!(f, "sample {index}: {error}"),
            Self::TooFew {
                group: Some(group),
                min,
                got,
            } => write!(
                f,
                "group {group} has {got} observations, at least {min} are needed"
            ),
            Self::TooFew {
                group: None,
                min,
                got,
            } => write!(f, "{got} observations, at least {min} are needed"),
            Self::Degenerate { group: Some(group) } => write!(
                f,
                "group {group}: successive values are all equal, so no spread can be estimated"
            ),
            Self::Degenerate { group: None } => write!(
                f,
                "successive values are all equal within every group, so no dispersion factor can \
                 be estimated"
            ),
        }
    }
}

impl std::error::Error for ShortRunError {}

/// The scale a variables short-run chart plots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortRunScale {
    /// `x − target`, in the units of the measurement.
    Deviation,
    /// `(x − target) / spread`, a pure number: the limits are ±3.
    Standardized,
}

/// A variables short-run chart: an individuals-and-moving-range chart of the
/// transformed values.
#[derive(Debug, Clone)]
pub struct ShortRunChart {
    /// What the points are.
    pub scale: ShortRunScale,
    /// The group of each observation, in the order given.
    pub groups: Vec<usize>,
    /// Limits of the individuals chart: centre 0, the aim on the plotted scale.
    pub limits: ControlLimits,
    /// Limits of the moving-range chart.
    pub mr_limits: ControlLimits,
    /// The plotted values with the run tests' violations.
    pub points: Vec<ChartPoint>,
    /// Moving ranges of the plotted values in the order given (the first
    /// point has none), so they start at index 1. Successive points of
    /// different groups are included: on the plotted scale the groups share
    /// one centre and one spread.
    pub mr_points: Vec<ChartPoint>,
    /// The sigma of the plotted values the limits use: 1 for a standardized
    /// chart, the given or moving-range estimate for a deviation chart.
    pub sigma_hat: f64,
    /// Spread used for each group (`None` for a group no observation names).
    /// Empty for a deviation chart, whose spread is shared.
    pub group_spreads: Vec<Option<f64>>,
    /// Whether the spread of each group was estimated from the observations
    /// charted (`false` for a known one and for a group no observation names).
    /// Empty for a deviation chart.
    pub group_estimated: Vec<bool>,
}

impl ShortRunChart {
    /// Whether no point of the individuals chart or the moving-range chart
    /// carries a violation.
    pub fn is_in_control(&self) -> bool {
        self.points
            .iter()
            .chain(&self.mr_points)
            .all(|p| p.violations.is_empty())
    }
}

/// An attributes short-run chart: every point against the centre of its own
/// group, the standardized value `z` on the common scale where the limits are
/// ±3.
#[derive(Debug, Clone)]
pub struct ShortRunAttributeChart {
    /// The group of each sample, in the order given.
    pub groups: Vec<usize>,
    /// Centre line used for each group (`None` for a group no sample names).
    pub group_centers: Vec<Option<f64>>,
    /// Whether the centre of each group was estimated from the samples charted
    /// (`false` for a known one and for a group no sample names).
    pub group_estimated: Vec<bool>,
    /// The dispersion factor every standard error is scaled by: 1 without a
    /// correction, else the known or estimated [`DispersionFactor`].
    pub phi: f64,
    /// Points on the original scale (each with its group's centre and limits)
    /// and their standardized value [`AttributeChartPoint::z`].
    pub points: Vec<AttributeChartPoint>,
}

impl ShortRunAttributeChart {
    /// Whether no point is beyond its limits.
    pub fn is_in_control(&self) -> bool {
        self.points.iter().all(|p| !p.out_of_control)
    }
}

/// Checks the pieces every variables chart shares: lengths, finiteness and
/// group indices. Returns the number of groups.
fn check_input(values: &[f64], groups: &[usize], targets: &[f64]) -> Result<usize, ShortRunError> {
    if groups.len() != values.len() {
        return Err(ShortRunError::LengthMismatch {
            parameter: "groups",
            expected: values.len(),
            got: groups.len(),
        });
    }
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return Err(ShortRunError::NonFinite {
            parameter: "values",
            index,
        });
    }
    if let Some(index) = targets.iter().position(|v| !v.is_finite()) {
        return Err(ShortRunError::NonFinite {
            parameter: "targets",
            index,
        });
    }
    check_groups(groups, targets.len())?;
    Ok(targets.len())
}

fn check_groups(groups: &[usize], n_groups: usize) -> Result<(), ShortRunError> {
    match groups.iter().position(|&g| g >= n_groups) {
        Some(index) => Err(ShortRunError::GroupOutOfRange {
            index,
            group: groups[index],
            groups: n_groups,
        }),
        None => Ok(()),
    }
}

/// Spread of each group: the known one, or from the moving ranges of the
/// group's own successive values where `estimated`.
fn resolve_spreads(
    values: &[f64],
    groups: &[usize],
    known: &[Option<f64>],
    used: &[bool],
    estimated: &[bool],
) -> Result<Vec<Option<f64>>, ShortRunError> {
    let n_groups = known.len();
    let mut last: Vec<Option<f64>> = vec![None; n_groups];
    let mut range_sum = vec![0.0_f64; n_groups];
    let mut count = vec![0_usize; n_groups];
    for (&x, &g) in values.iter().zip(groups) {
        if let Some(prev) = last[g] {
            range_sum[g] += (x - prev).abs();
        }
        last[g] = Some(x);
        count[g] += 1;
    }
    (0..n_groups)
        .map(|g| match count[g] {
            _ if !estimated[g] => Ok(known[g].filter(|_| used[g])),
            n if n < MIN_GROUP_OBSERVATIONS => Err(ShortRunError::TooFew {
                group: Some(g),
                min: MIN_GROUP_OBSERVATIONS,
                got: n,
            }),
            n => {
                let spread = range_sum[g] / (n - 1) as f64 / D2[0];
                if spread > 0.0 {
                    Ok(Some(spread))
                } else {
                    Err(ShortRunError::Degenerate { group: Some(g) })
                }
            }
        })
        .collect()
}

/// Builds the I-MR chart of already transformed values, centred at 0.
fn imr_of(
    transformed: &[f64],
    rules: RuleSet,
    sigma: Option<f64>,
    scale: ShortRunScale,
    groups: &[usize],
    (group_spreads, group_estimated): (Vec<Option<f64>>, Vec<bool>),
) -> Result<ShortRunChart, ShortRunError> {
    if transformed.len() < 2 {
        return Err(ShortRunError::TooFew {
            group: None,
            min: 2,
            got: transformed.len(),
        });
    }
    let mut chart = IndividualMRChart::new()
        .with_rules(rules)
        .with_center(0.0)
        .expect("0 is a finite centre");
    if let Some(sigma) = sigma {
        chart = chart
            .with_sigma(sigma)
            .map_err(|error| ShortRunError::InvalidStandard { group: None, error })?;
    }
    chart
        .add_samples(transformed)
        .expect("transformed values are finite");
    Ok(ShortRunChart {
        scale,
        groups: groups.to_vec(),
        limits: chart
            .control_limits()
            .expect("two observations give limits"),
        mr_limits: chart.mr_limits().expect("two observations give limits"),
        points: chart.points().to_vec(),
        mr_points: chart.mr_points().to_vec(),
        sigma_hat: chart.sigma_hat().expect("two observations give limits"),
        group_spreads,
        group_estimated,
    })
}

/// Variable-aim ("deviation from nominal") chart: `x − target` of each
/// observation on one I-MR chart centred at 0.
///
/// Every group is assumed to vary alike -- the chart pools the moving ranges
/// of the deviations, so a group with a markedly different spread belongs on
/// a [`standardized_chart`] instead. `sigma` fixes the sigma of the
/// deviations (for example from an earlier study); otherwise it is estimated
/// from their moving ranges.
///
/// # Errors
///
/// [`ShortRunError`] for slices of unequal length, a value or target that is
/// not finite, a group index beyond `targets`, fewer than two observations, or
/// a `sigma` that is not finite and positive.
///
/// # Examples
///
/// ```
/// use u_analytics::spc::{deviation_chart, RuleSet};
///
/// // Two part numbers, aimed at 10 and 20.
/// let values = [10.2, 20.1, 9.9, 19.8, 10.1, 20.2];
/// let groups = [0, 1, 0, 1, 0, 1];
/// let chart = deviation_chart(&values, &groups, &[10.0, 20.0], RuleSet::default(), None)
///     .expect("six observations");
/// assert_eq!(chart.limits.cl, 0.0);
/// assert!(chart.is_in_control());
/// ```
pub fn deviation_chart(
    values: &[f64],
    groups: &[usize],
    targets: &[f64],
    rules: RuleSet,
    sigma: Option<f64>,
) -> Result<ShortRunChart, ShortRunError> {
    check_input(values, groups, targets)?;
    let deviations: Vec<f64> = values
        .iter()
        .zip(groups)
        .map(|(&x, &g)| x - targets[g])
        .collect();
    imr_of(
        &deviations,
        rules,
        sigma,
        ShortRunScale::Deviation,
        groups,
        (Vec::new(), Vec::new()),
    )
}

/// Standardized (Z-MR) chart: `(x − target) / spread` of each observation on
/// one I-MR chart centred at 0 with sigma 1, so the individuals limits are
/// ±3.
///
/// `spreads` is [`GroupStandard::Known`] (a spread per group),
/// [`GroupStandard::Partly`] (for some groups) or
/// [`GroupStandard::Estimated`] as `MR-bar / d2` over the moving ranges of
/// *that group's own* successive values in the order given (a range across two
/// groups measures the distance between targets and is never used; a group
/// needs at least [`MIN_GROUP_OBSERVATIONS`] of them). Estimating from the data
/// being charted makes the limits approximate. The chart's sigma is 1 by
/// construction.
///
/// # Errors
///
/// [`ShortRunError`] for the conditions of [`deviation_chart`], a known spread
/// that is not finite and positive, a group with fewer than
/// [`MIN_GROUP_OBSERVATIONS`] observations whose spread is estimated, or such a
/// group whose successive values are all equal.
///
/// # Examples
///
/// ```
/// use u_analytics::spc::{standardized_chart, GroupStandard, RuleSet};
///
/// // Part 0 is aimed at 10 and varies by about 0.2; part 1 is aimed at 20
/// // and varies by about 0.1.
/// let values = [10.2, 20.1, 10.0, 19.9, 10.1, 20.1];
/// let groups = [0, 1, 0, 1, 0, 1];
/// let chart = standardized_chart(
///     &values,
///     &groups,
///     &[10.0, 20.0],
///     GroupStandard::Known(&[0.2, 0.1]),
///     RuleSet::default(),
/// )
/// .expect("six observations");
/// assert_eq!(chart.limits.ucl, 3.0);
/// assert!((chart.points[0].value - 1.0).abs() < 1e-12);
/// ```
pub fn standardized_chart(
    values: &[f64],
    groups: &[usize],
    targets: &[f64],
    spreads: GroupStandard<'_>,
    rules: RuleSet,
) -> Result<ShortRunChart, ShortRunError> {
    let n_groups = check_input(values, groups, targets)?;
    let known = spreads.per_group(n_groups, "spreads")?;
    for (group, spread) in known.iter().enumerate() {
        if let Some(s) = *spread {
            if !(s.is_finite() && s > 0.0) {
                return Err(ShortRunError::InvalidStandard {
                    group: Some(group),
                    error: ControlChartError::rate_standard("spreads", s),
                });
            }
        }
    }
    let (used, estimated) = used_and_estimated(groups, &known);
    let group_spreads = resolve_spreads(values, groups, &known, &used, &estimated)?;
    let z: Vec<f64> = values
        .iter()
        .zip(groups)
        .map(|(&x, &g)| {
            let spread = group_spreads[g].expect("a named group has a spread");
            (x - targets[g]) / spread
        })
        .collect();
    imr_of(
        &z,
        rules,
        Some(1.0),
        ShortRunScale::Standardized,
        groups,
        (group_spreads, estimated),
    )
}

/// Resolves the per-group centres of an attributes chart, with which of them
/// were estimated. `totals` is each group's `(events, exposure)`.
#[allow(clippy::type_complexity)]
fn resolve_centers(
    centers: GroupStandard<'_>,
    groups: &[usize],
    n_groups: usize,
    totals: &[(f64, f64)],
    counts: &[usize],
    check: fn(f64, &'static str) -> Result<f64, ControlChartError>,
    parameter: &'static str,
) -> Result<(Vec<Option<f64>>, Vec<bool>), ShortRunError> {
    let known = centers.per_group(n_groups, "centers")?;
    for (group, center) in known.iter().enumerate() {
        if let Some(c) = *center {
            check(c, parameter).map_err(|error| ShortRunError::InvalidStandard {
                group: Some(group),
                error,
            })?;
        }
    }
    let (used, estimated) = used_and_estimated(groups, &known);
    let centers = (0..n_groups)
        .map(|g| {
            if !estimated[g] {
                return Ok(known[g].filter(|_| used[g]));
            }
            if counts[g] < MIN_GROUP_SAMPLES {
                return Err(ShortRunError::TooFew {
                    group: Some(g),
                    min: MIN_GROUP_SAMPLES,
                    got: counts[g],
                });
            }
            let (events, exposure) = totals[g];
            let center = events / exposure;
            // A group with no events at all (or, for a proportion, all
            // events) has centre 0 (or 1) and so no standard error.
            if center > 0.0 {
                Ok(Some(center))
            } else {
                Err(ShortRunError::Degenerate { group: Some(g) })
            }
        })
        .collect::<Result<_, _>>()?;
    Ok((centers, estimated))
}

/// φ of an attributes chart. `rows` are `(value, centre, standard error)`.
fn resolve_dispersion(
    dispersion: DispersionFactor,
    rows: &[(f64, f64, f64)],
    groups: &[usize],
    n_groups: usize,
) -> Result<f64, ShortRunError> {
    match dispersion {
        DispersionFactor::Known(phi) if phi.is_finite() && phi >= 0.0 => Ok(phi),
        DispersionFactor::Known(phi) => Err(ShortRunError::InvalidStandard {
            group: None,
            error: ControlChartError::dispersion_standard("phi", phi),
        }),
        DispersionFactor::Estimated => {
            let mut last: Vec<Option<f64>> = vec![None; n_groups];
            let (mut sum, mut ranges) = (0.0_f64, 0_usize);
            for (&(value, center, sigma), &g) in rows.iter().zip(groups) {
                let z = (value - center) / sigma;
                if let Some(previous) = last[g].replace(z) {
                    sum += (z - previous).abs();
                    ranges += 1;
                }
            }
            if ranges < MIN_DISPERSION_RANGES {
                // Every group's first sample has no range, so the samples
                // needed are the ranges needed plus one per group in use.
                return Err(ShortRunError::TooFew {
                    group: None,
                    min: rows.len() - ranges + MIN_DISPERSION_RANGES,
                    got: rows.len(),
                });
            }
            let phi = sum / ranges as f64 / D2[0];
            if phi > 0.0 {
                Ok(phi)
            } else {
                Err(ShortRunError::Degenerate { group: None })
            }
        }
    }
}

/// The chart of `(value, centre, standard error)` rows.
fn attribute_chart(
    rows: &[(f64, f64, f64)],
    groups: &[usize],
    (group_centers, group_estimated): (Vec<Option<f64>>, Vec<bool>),
    dispersion: DispersionFactor,
) -> Result<ShortRunAttributeChart, ShortRunError> {
    let phi = resolve_dispersion(dispersion, rows, groups, group_centers.len())?;
    let points = rows
        .iter()
        .enumerate()
        .map(|(index, &(value, center, sigma))| attribute_point(index, value, center, phi * sigma))
        .collect();
    Ok(ShortRunAttributeChart {
        groups: groups.to_vec(),
        group_centers,
        group_estimated,
        phi,
        points,
    })
}

/// Standardized P chart: each sample's proportion against the proportion
/// defective of its own group, `z = (p − p̄ᵍ) / sqrt(p̄ᵍ (1 − p̄ᵍ) / n)`.
///
/// `defectives[i]` of `sample_sizes[i]` belong to group `groups[i]`. Centres
/// are [`GroupStandard::Known`] (each strictly between 0 and 1),
/// [`GroupStandard::Partly`] or [`GroupStandard::Estimated`] as the group's total defectives over its total
/// inspected (at least [`MIN_GROUP_SAMPLES`] samples). `dispersion` is the
/// factor φ every standard error is scaled by ([`DispersionFactor::default`]:
/// 1, no correction). Limits on the original scale are `p̄ᵍ ± 3 φ σ` (lower
/// clamped at 0), on the `z` scale ±3.
///
/// # Errors
///
/// [`ShortRunError`] for slices of unequal length, a group index beyond the
/// centres, a sample the P chart refuses, a known centre outside (0, 1), a
/// group with too few samples to estimate its centre, an estimated centre of 0
/// or 1, a known φ that is negative or not finite, or a φ to be estimated from
/// fewer than two within-group ranges or from values that never move.
///
/// # Examples
///
/// ```
/// use u_analytics::spc::{standardized_p_chart, DispersionFactor, GroupStandard};
///
/// let chart = standardized_p_chart(
///     &[10, 25, 9],
///     &[100, 50, 100],
///     &[0, 1, 0],
///     GroupStandard::Known(&[0.1, 0.5]),
///     DispersionFactor::default(),
/// )
/// .expect("three samples");
/// // 10 of 100 is exactly group 0's proportion.
/// assert_eq!(chart.points[0].z, Some(0.0));
/// assert!(chart.is_in_control());
/// ```
pub fn standardized_p_chart(
    defectives: &[u64],
    sample_sizes: &[u64],
    groups: &[usize],
    centers: GroupStandard<'_>,
    dispersion: DispersionFactor,
) -> Result<ShortRunAttributeChart, ShortRunError> {
    let n_groups = centers
        .len()
        .unwrap_or_else(|| groups.iter().map(|&g| g + 1).max().unwrap_or(0));
    for (parameter, len) in [
        ("sample_sizes", sample_sizes.len()),
        ("groups", groups.len()),
    ] {
        if len != defectives.len() {
            return Err(ShortRunError::LengthMismatch {
                parameter,
                expected: defectives.len(),
                got: len,
            });
        }
    }
    check_groups(groups, n_groups)?;
    let mut totals = vec![(0.0_f64, 0.0_f64); n_groups];
    let mut counts = vec![0_usize; n_groups];
    for (index, ((&d, &n), &g)) in defectives.iter().zip(sample_sizes).zip(groups).enumerate() {
        check_proportion(d, n).map_err(|error| ShortRunError::Sample { index, error })?;
        totals[g].0 += d as f64;
        totals[g].1 += n as f64;
        counts[g] += 1;
    }
    let (group_centers, estimated) = resolve_centers(
        centers,
        groups,
        n_groups,
        &totals,
        &counts,
        check_proportion_standard,
        "p_bar",
    )?;
    // An estimated centre of 1 has no standard error either.
    if let Some(group) = group_centers
        .iter()
        .position(|c| matches!(c, Some(c) if *c >= 1.0))
    {
        return Err(ShortRunError::Degenerate { group: Some(group) });
    }
    let rows: Vec<(f64, f64, f64)> = defectives
        .iter()
        .zip(sample_sizes)
        .zip(groups)
        .map(|((&d, &n), &g)| {
            let center = group_centers[g].expect("a named group has a centre");
            let sigma = (center * (1.0 - center) / n as f64).sqrt();
            (d as f64 / n as f64, center, sigma)
        })
        .collect();
    attribute_chart(&rows, groups, (group_centers, estimated), dispersion)
}

/// Standardized U chart: each sample's defect rate against the rate of its own
/// group, `z = (u − ūᵍ) / sqrt(ūᵍ / a)` for `a` units inspected.
///
/// `defects[i]` over `units[i]` belong to group `groups[i]`. Centres are
/// [`GroupStandard::Known`] (each positive), [`GroupStandard::Partly`] or [`GroupStandard::Estimated`] as
/// the group's total defects over its total units (at least
/// [`MIN_GROUP_SAMPLES`] samples). Limits on the original scale are
/// `ūᵍ ± 3 φ σ` (lower clamped at 0), on the `z` scale ±3, with `dispersion`
/// the factor φ as for [`standardized_p_chart`].
///
/// # Errors
///
/// [`ShortRunError`] for slices of unequal length, a group index beyond the
/// centres, units that are not positive and finite, a known centre that is not
/// positive and finite, a group with too few samples to estimate its centre,
/// an estimated centre of 0, or a φ as for [`standardized_p_chart`].
///
/// # Examples
///
/// ```
/// use u_analytics::spc::{standardized_u_chart, DispersionFactor, GroupStandard};
///
/// let chart = standardized_u_chart(
///     &[4, 30],
///     &[2.0, 3.0],
///     &[0, 1],
///     GroupStandard::Known(&[2.0, 10.0]),
///     DispersionFactor::default(),
/// )
/// .expect("two samples");
/// assert_eq!(chart.points[0].z, Some(0.0));
/// assert_eq!(chart.points[1].z, Some(0.0));
/// ```
pub fn standardized_u_chart(
    defects: &[u64],
    units: &[f64],
    groups: &[usize],
    centers: GroupStandard<'_>,
    dispersion: DispersionFactor,
) -> Result<ShortRunAttributeChart, ShortRunError> {
    let n_groups = centers
        .len()
        .unwrap_or_else(|| groups.iter().map(|&g| g + 1).max().unwrap_or(0));
    for (parameter, len) in [("units", units.len()), ("groups", groups.len())] {
        if len != defects.len() {
            return Err(ShortRunError::LengthMismatch {
                parameter,
                expected: defects.len(),
                got: len,
            });
        }
    }
    check_groups(groups, n_groups)?;
    let mut totals = vec![(0.0_f64, 0.0_f64); n_groups];
    let mut counts = vec![0_usize; n_groups];
    for (index, ((&d, &a), &g)) in defects.iter().zip(units).zip(groups).enumerate() {
        check_units(a).map_err(|error| ShortRunError::Sample { index, error })?;
        totals[g].0 += d as f64;
        totals[g].1 += a;
        counts[g] += 1;
    }
    let (group_centers, estimated) = resolve_centers(
        centers,
        groups,
        n_groups,
        &totals,
        &counts,
        check_rate_standard,
        "u_bar",
    )?;
    let rows: Vec<(f64, f64, f64)> = defects
        .iter()
        .zip(units)
        .zip(groups)
        .map(|((&d, &a), &g)| {
            let center = group_centers[g].expect("a named group has a centre");
            let sigma = (center / a).sqrt();
            (d as f64 / a, center, sigma)
        })
        .collect();
    attribute_chart(&rows, groups, (group_centers, estimated), dispersion)
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: f64 = 1e-12;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < E, "{a} != {b}");
    }

    #[test]
    fn deviation_is_x_minus_target_on_one_centred_chart() {
        // Deviations: 0.2, 0.1, -0.1, -0.2, 0.1, 0.2.
        let values = [10.2, 20.1, 9.9, 19.8, 10.1, 20.2];
        let groups = [0, 1, 0, 1, 0, 1];
        let c = deviation_chart(&values, &groups, &[10.0, 20.0], RuleSet::default(), None)
            .expect("chart");
        let devs = [0.2, 0.1, -0.1, -0.2, 0.1, 0.2];
        for (p, d) in c.points.iter().zip(devs) {
            close(p.value, d);
        }
        assert_eq!(c.scale, ShortRunScale::Deviation);
        assert_eq!(c.limits.cl, 0.0);
        // Moving ranges 0.1, 0.2, 0.1, 0.3, 0.1 -> mean 0.16.
        close(c.mr_limits.cl, 0.16);
        close(c.sigma_hat, 0.16 / D2[0]);
        // The same limits an I-MR chart of the deviations has about 0.
        close(c.limits.ucl, -c.limits.lcl);
        assert!(c.group_spreads.is_empty());
        assert!(c.is_in_control());
    }

    #[test]
    fn deviation_chart_keeps_a_shift_the_raw_chart_hides() {
        // Group 1 sits 0.5 above its aim for the last five of ten runs.
        let mut values = Vec::new();
        let mut groups = Vec::new();
        for i in 0..10 {
            let g = i % 2;
            let aim = if g == 0 { 10.0 } else { 20.0 };
            let wobble = if (i / 2) % 2 == 0 { 0.05 } else { -0.05 };
            let shift = if g == 1 && i >= 5 { 0.5 } else { 0.0 };
            values.push(aim + wobble + shift);
            groups.push(g);
        }
        let c = deviation_chart(
            &values,
            &groups,
            &[10.0, 20.0],
            RuleSet::default(),
            Some(0.1),
        )
        .expect("chart");
        // 0.5 / 0.1 = 5 sigma > 3 sigma.
        assert!(c.points.iter().any(|p| !p.violations.is_empty()));
    }

    #[test]
    fn standardized_known_spreads_are_hand_computed() {
        let values = [10.2, 20.1, 10.0, 19.9, 10.1, 20.1];
        let groups = [0, 1, 0, 1, 0, 1];
        let c = standardized_chart(
            &values,
            &groups,
            &[10.0, 20.0],
            GroupStandard::Known(&[0.2, 0.1]),
            RuleSet::default(),
        )
        .expect("chart");
        let z = [1.0, 1.0, 0.0, -1.0, 0.5, 1.0];
        for (p, z) in c.points.iter().zip(z) {
            close(p.value, z);
        }
        assert_eq!(c.scale, ShortRunScale::Standardized);
        close(c.limits.ucl, 3.0);
        close(c.limits.cl, 0.0);
        close(c.limits.lcl, -3.0);
        close(c.sigma_hat, 1.0);
        close(c.mr_limits.cl, D2[0]);
        assert_eq!(c.group_spreads, vec![Some(0.2), Some(0.1)]);
        assert_eq!(c.groups, groups);
    }

    #[test]
    fn standardized_estimated_spreads_use_each_groups_own_ranges() {
        // Group 0: 10.0, 10.2, 10.1 -> ranges 0.2, 0.1 (mean 0.15).
        // Group 1: 20.0, 20.4, 20.2 -> ranges 0.4, 0.2 (mean 0.30).
        // The runs interleave, so ranges across groups (about 10) are not used.
        let values = [10.0, 20.0, 10.2, 20.4, 10.1, 20.2];
        let groups = [0, 1, 0, 1, 0, 1];
        let c = standardized_chart(
            &values,
            &groups,
            &[10.0, 20.0],
            GroupStandard::Estimated,
            RuleSet::default(),
        )
        .expect("chart");
        let s0 = 0.15 / D2[0];
        let s1 = 0.30 / D2[0];
        let spreads = c.group_spreads.clone();
        close(spreads[0].expect("group 0"), s0);
        close(spreads[1].expect("group 1"), s1);
        close(c.points[2].value, 0.2 / s0);
        close(c.points[3].value, 0.4 / s1);
    }

    #[test]
    fn estimating_needs_three_observations_per_group() {
        let e = standardized_chart(
            &[10.0, 20.0, 10.2, 20.4, 10.1],
            &[0, 1, 0, 1, 0],
            &[10.0, 20.0],
            GroupStandard::Estimated,
            RuleSet::default(),
        )
        .expect_err("group 1 has two");
        assert_eq!(
            e,
            ShortRunError::TooFew {
                group: Some(1),
                min: MIN_GROUP_OBSERVATIONS,
                got: 2
            }
        );
    }

    #[test]
    fn constant_group_has_no_spread_to_estimate() {
        let e = standardized_chart(
            &[10.0, 10.0, 10.0, 20.0, 20.5, 20.2],
            &[0, 0, 0, 1, 1, 1],
            &[10.0, 20.0],
            GroupStandard::Estimated,
            RuleSet::default(),
        )
        .expect_err("group 0 never moves");
        assert_eq!(e, ShortRunError::Degenerate { group: Some(0) });
    }

    #[test]
    fn unused_groups_are_ignored() {
        let c = standardized_chart(
            &[10.2, 10.0, 10.1],
            &[0, 0, 0],
            &[10.0, 20.0, 30.0],
            GroupStandard::Estimated,
            RuleSet::default(),
        )
        .expect("only group 0 is named");
        assert_eq!(c.group_spreads[1], None);
        assert_eq!(c.group_spreads[2], None);
    }

    #[test]
    fn refusals_name_what_is_wrong() {
        let r = RuleSet::default();
        let t = [0.0, 1.0];
        assert_eq!(
            deviation_chart(&[1.0, 2.0], &[0], &t, r, None).expect_err("lengths"),
            ShortRunError::LengthMismatch {
                parameter: "groups",
                expected: 2,
                got: 1
            }
        );
        assert_eq!(
            deviation_chart(&[1.0, f64::NAN], &[0, 1], &t, r, None).expect_err("nan"),
            ShortRunError::NonFinite {
                parameter: "values",
                index: 1
            }
        );
        assert_eq!(
            deviation_chart(&[1.0, 2.0], &[0, 2], &t, r, None).expect_err("group"),
            ShortRunError::GroupOutOfRange {
                index: 1,
                group: 2,
                groups: 2
            }
        );
        assert_eq!(
            deviation_chart(&[1.0], &[0], &t, r, None).expect_err("one value"),
            ShortRunError::TooFew {
                group: None,
                min: 2,
                got: 1
            }
        );
        assert!(matches!(
            standardized_chart(
                &[1.0, 2.0],
                &[0, 1],
                &t,
                GroupStandard::Known(&[1.0, 0.0]),
                r
            ),
            Err(ShortRunError::InvalidStandard { group: Some(1), .. })
        ));
        assert_eq!(
            standardized_chart(&[1.0, 2.0], &[0, 1], &t, GroupStandard::Known(&[1.0]), r)
                .expect_err("spreads length"),
            ShortRunError::LengthMismatch {
                parameter: "spreads",
                expected: 2,
                got: 1
            }
        );
    }

    #[test]
    fn standardized_p_known_and_estimated() {
        // Group 0 runs at 10 %: 10/100 -> z 0; 19/100 -> sigma 0.03 -> z 3.
        // Group 1 runs at 50 %: 25/50 -> z 0.
        let c = standardized_p_chart(
            &[10, 25, 19, 20],
            &[100, 50, 100, 100],
            &[0, 1, 0, 0],
            GroupStandard::Known(&[0.1, 0.5]),
            DispersionFactor::default(),
        )
        .expect("chart");
        close(c.points[0].z.expect("z"), 0.0);
        close(c.points[1].z.expect("z"), 0.0);
        close(c.points[2].z.expect("z"), 3.0);
        close(c.points[3].z.expect("z"), 10.0 / 3.0);
        assert!(c.points[3].out_of_control);
        assert!(!c.is_in_control());
        close(c.points[3].ucl, 0.1 + 3.0 * 0.03);

        // Estimated: group 0 has 5/100 and 15/100 -> centre 20/200 = 0.1.
        let e = standardized_p_chart(
            &[5, 15, 3, 4],
            &[100, 100, 10, 10],
            &[0, 0, 1, 1],
            GroupStandard::Estimated,
            DispersionFactor::default(),
        )
        .expect("chart");
        close(e.group_centers[0].expect("c0"), 0.1);
        close(e.group_centers[1].expect("c1"), 0.35);
        close(e.points[0].z.expect("z"), (0.05 - 0.1) / 0.03);
        close(e.points[1].z.expect("z"), (0.15 - 0.1) / 0.03);
    }

    #[test]
    fn standardized_p_refusals() {
        assert_eq!(
            standardized_p_chart(
                &[1],
                &[10],
                &[0],
                GroupStandard::Estimated,
                DispersionFactor::default()
            )
            .expect_err("one sample"),
            ShortRunError::TooFew {
                group: Some(0),
                min: MIN_GROUP_SAMPLES,
                got: 1
            }
        );
        assert_eq!(
            standardized_p_chart(
                &[0, 0],
                &[10, 10],
                &[0, 0],
                GroupStandard::Estimated,
                DispersionFactor::default()
            )
            .expect_err("no defectives"),
            ShortRunError::Degenerate { group: Some(0) }
        );
        assert_eq!(
            standardized_p_chart(
                &[10, 10],
                &[10, 10],
                &[0, 0],
                GroupStandard::Estimated,
                DispersionFactor::default()
            )
            .expect_err("all defective"),
            ShortRunError::Degenerate { group: Some(0) }
        );
        assert!(matches!(
            standardized_p_chart(
                &[11],
                &[10],
                &[0],
                GroupStandard::Known(&[0.1]),
                DispersionFactor::default()
            ),
            Err(ShortRunError::Sample { index: 0, .. })
        ));
        assert!(matches!(
            standardized_p_chart(
                &[1],
                &[10],
                &[0],
                GroupStandard::Known(&[1.0]),
                DispersionFactor::default()
            ),
            Err(ShortRunError::InvalidStandard { group: Some(0), .. })
        ));
        assert_eq!(
            standardized_p_chart(
                &[1],
                &[10],
                &[1],
                GroupStandard::Known(&[0.1]),
                DispersionFactor::default()
            )
            .expect_err("group"),
            ShortRunError::GroupOutOfRange {
                index: 0,
                group: 1,
                groups: 1
            }
        );
    }

    #[test]
    fn standardized_u_known_and_estimated() {
        // Group 0 centre 2.0, 2 units -> sigma 1.0; 8 defects = 4.0 -> z 2.
        let c = standardized_u_chart(
            &[8, 30],
            &[2.0, 3.0],
            &[0, 1],
            GroupStandard::Known(&[2.0, 10.0]),
            DispersionFactor::default(),
        )
        .expect("chart");
        close(c.points[0].z.expect("z"), 2.0);
        close(c.points[1].z.expect("z"), 0.0);

        // Estimated: group 0 has 4/2 units and 8/2 units -> 12/4 = 3.0.
        let e = standardized_u_chart(
            &[4, 8],
            &[2.0, 2.0],
            &[0, 0],
            GroupStandard::Estimated,
            DispersionFactor::default(),
        )
        .expect("chart");
        close(e.group_centers[0].expect("c0"), 3.0);
        close(
            e.points[0].z.expect("z"),
            (2.0 - 3.0) / (3.0_f64 / 2.0).sqrt(),
        );
    }

    #[test]
    fn standardized_u_refusals() {
        assert!(matches!(
            standardized_u_chart(
                &[1],
                &[0.0],
                &[0],
                GroupStandard::Known(&[1.0]),
                DispersionFactor::default()
            ),
            Err(ShortRunError::Sample { index: 0, .. })
        ));
        assert!(matches!(
            standardized_u_chart(
                &[1],
                &[1.0],
                &[0],
                GroupStandard::Known(&[0.0]),
                DispersionFactor::default()
            ),
            Err(ShortRunError::InvalidStandard { group: Some(0), .. })
        ));
        assert_eq!(
            standardized_u_chart(
                &[0, 0],
                &[1.0, 1.0],
                &[0, 0],
                GroupStandard::Estimated,
                DispersionFactor::default()
            )
            .expect_err("no defects"),
            ShortRunError::Degenerate { group: Some(0) }
        );
    }

    #[test]
    fn a_single_group_matches_the_ordinary_charts() {
        // One group's standardized P points are the P chart's own z.
        let d = [3_u64, 5, 2, 4, 6];
        let n = [100_u64, 120, 80, 100, 110];
        let ours = standardized_p_chart(
            &d,
            &n,
            &[0; 5],
            GroupStandard::Estimated,
            DispersionFactor::default(),
        )
        .expect("chart");
        let mut theirs = super::super::attributes::PChart::new();
        for (&d, &n) in d.iter().zip(&n) {
            theirs.add_sample(d, n).expect("sample");
        }
        for (a, b) in ours.points.iter().zip(theirs.points()) {
            assert_eq!(a.z, b.z);
            assert_eq!(a.ucl, b.ucl);
            assert_eq!(a.lcl, b.lcl);
        }
    }

    #[test]
    fn a_single_group_matches_the_ordinary_individuals_chart() {
        // With one group, a deviation chart is an I-MR chart centred on the aim.
        let values = [5.1, 4.9, 5.3, 4.8, 5.0, 5.2];
        let c = deviation_chart(&values, &[0; 6], &[5.0], RuleSet::default(), None).expect("chart");
        let mut imr = IndividualMRChart::new().with_center(0.0).expect("centre");
        for v in values {
            imr.add_sample(&[v - 5.0]).expect("sample");
        }
        assert_eq!(Some(c.limits), imr.control_limits());
        assert_eq!(Some(c.mr_limits), imr.mr_limits());
    }

    #[test]
    fn with_center_fixes_the_centre_line_and_nothing_else() {
        let obs = [10.5, 10.7, 10.4, 10.6, 10.8];
        let mut free = IndividualMRChart::new();
        let mut fixed = IndividualMRChart::new().with_center(10.0).expect("centre");
        for x in obs {
            free.add_sample(&[x]).expect("x");
            fixed.add_sample(&[x]).expect("x");
        }
        let (f, g) = (
            free.control_limits().expect("limits"),
            fixed.control_limits().expect("limits"),
        );
        assert_eq!(g.cl, 10.0);
        close(g.ucl - g.cl, f.ucl - f.cl);
        assert_eq!(free.mr_limits(), fixed.mr_limits());
        assert_eq!(
            IndividualMRChart::new().with_center(f64::NAN).err(),
            Some(ControlChartError::NonFiniteValue)
        );
    }

    // Independent oracle vectors: ten synthetic points of two interleaved groups,
    // derived by hand from the textbook definitions by the person who asked for
    // these charts (no library, no tabulated value reproduced). Six decimals as
    // given there.
    const ORACLE_VALUES: [f64; 10] = [10.2, 50.5, 9.8, 49.6, 10.1, 50.2, 10.3, 49.9, 9.9, 50.4];
    const ORACLE_GROUPS: [usize; 10] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    const ORACLE_TARGETS: [f64; 2] = [10.0, 50.0];

    fn close6(a: f64, b: f64) {
        assert!((a - b).abs() < 5e-7, "{a} != {b}");
    }

    /// The oracle takes `3 / 1.128` and `MR-bar / 1.128` (d2 to four digits);
    /// the crate's individuals chart uses the textbook `E2 = 2.660` (decision
    /// D940-01) and its sigma uses the exact `d2 = 2 / sqrt(pi)`. The two
    /// agree to within the rounding of those constants, 3.4e-4 relative at the
    /// worst: what a constant choice may move, and nothing a convention error
    /// (a within-group moving range moves MR-bar by a factor of several) could
    /// hide behind.
    fn near_oracle(ours: f64, oracle: f64) {
        assert!(
            (ours - oracle).abs() <= 4e-4 * oracle.abs(),
            "{ours} is not within the constant rounding of the oracle {oracle}"
        );
    }

    #[test]
    fn oracle_deviation_chart_takes_moving_ranges_across_group_boundaries() {
        let c = deviation_chart(
            &ORACLE_VALUES,
            &ORACLE_GROUPS,
            &ORACLE_TARGETS,
            RuleSet::default(),
            None,
        )
        .expect("chart");
        let devs = [0.2, 0.5, -0.2, -0.4, 0.1, 0.2, 0.3, -0.1, -0.1, 0.4];
        for (p, d) in c.points.iter().zip(devs) {
            close6(p.value, d);
        }
        // Moving ranges over consecutive points of the whole sequence, the group
        // boundary included: 0.3 0.7 0.2 0.5 0.1 0.1 0.4 0.0 0.5, mean 2.8 / 9.
        assert_eq!(c.mr_points.len(), 9);
        let mrs = [0.3, 0.7, 0.2, 0.5, 0.1, 0.1, 0.4, 0.0, 0.5];
        for (p, m) in c.mr_points.iter().zip(mrs) {
            close6(p.value, m);
        }
        close6(c.mr_limits.cl, 0.311111);
        close6(c.limits.cl, 0.0);
        // Oracle: 3 * MR-bar / 1.128 = 0.827423. Crate: E2 * MR-bar, E2 = 2.660.
        near_oracle(c.limits.ucl, 0.827423);
        near_oracle(c.limits.lcl, -0.827423);
        close(c.limits.ucl, 2.660 * c.mr_limits.cl);
        close6(c.mr_limits.ucl, 1.0164);
        close6(c.mr_limits.lcl, 0.0);
        assert!(c.is_in_control());
    }

    #[test]
    fn oracle_standardized_chart_with_known_spreads() {
        let c = standardized_chart(
            &ORACLE_VALUES,
            &ORACLE_GROUPS,
            &ORACLE_TARGETS,
            GroupStandard::Known(&[0.2, 0.5]),
            RuleSet::default(),
        )
        .expect("chart");
        let z = [1.0, 1.0, -1.0, -0.8, 0.5, 0.4, 1.5, -0.2, -0.5, 0.8];
        for (p, z) in c.points.iter().zip(z) {
            close6(p.value, z);
        }
        let mrs = [0.0, 2.0, 0.2, 1.3, 0.1, 1.1, 1.7, 0.3, 1.3];
        for (p, m) in c.mr_points.iter().zip(mrs) {
            close6(p.value, m);
        }
        // Centred at 0 with limits ±3 and sigma 1 whatever the moving ranges
        // say; the moving-range chart is the one that follows them.
        close6(c.limits.cl, 0.0);
        close6(c.limits.ucl, 3.0);
        close6(c.limits.lcl, -3.0);
        close6(c.sigma_hat, 1.0);
        close6(c.mr_limits.cl, D2[0]);
        close6(c.mr_limits.ucl, 3.267 * D2[0]);
        assert!(c.is_in_control());

        // The number that tells the estimated-spread path from the known-spread
        // path: a sigma taken from these moving ranges alone is MR-bar / d2.
        let from_ranges = deviation_chart(&z, &[0; 10], &[0.0], RuleSet::default(), None)
            .expect("chart of the standardized values");
        close6(from_ranges.mr_limits.cl, 0.888889);
        near_oracle(from_ranges.sigma_hat, 0.788022);
        close6(from_ranges.sigma_hat, 0.888889 / D2[0]);
        // And the MR chart the oracle states is that mean range, 3.267 times.
        close6(from_ranges.mr_limits.ucl, 2.904);
    }

    #[test]
    fn oracle_standardized_p_chart_with_known_centres() {
        let c = standardized_p_chart(
            &[8, 22, 9, 12],
            &[100, 200, 150, 100],
            &[0, 1, 0, 1],
            GroupStandard::Known(&[0.05, 0.10]),
            DispersionFactor::default(),
        )
        .expect("chart");
        let z = [1.376494, 0.471405, 0.561951, 0.666667];
        for (p, z) in c.points.iter().zip(z) {
            close6(p.z.expect("every sample has a z"), z);
        }
        assert!(c.is_in_control());
    }

    /// 200 samples of 2500 from four groups at 0.3, 0.4, 0.6 and 0.7, each
    /// sample's own proportion a normal draw of sd 0.03 about its group's.
    /// Nothing shifts.
    fn wandering_groups() -> (Vec<u64>, Vec<u64>, Vec<usize>) {
        let mut state = 1_u64;
        let mut uniform = || {
            state = state * 48_271 % 2_147_483_647;
            state as f64 / 2_147_483_647.0
        };
        let (mut d, mut g) = (Vec::new(), Vec::new());
        for i in 0..200 {
            let normal =
                (-2.0 * uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * uniform()).cos();
            let p = [0.3, 0.4, 0.6, 0.7][i % 4] + 0.03 * normal;
            d.push((2500.0 * p).round() as u64);
            g.push(i % 4);
        }
        (d, vec![2500; 200], g)
    }

    fn beyond(c: &ShortRunAttributeChart) -> usize {
        c.points.iter().filter(|p| p.out_of_control).count()
    }

    #[test]
    fn estimated_dispersion_covers_the_wander_between_samples() {
        let (d, n, g) = wandering_groups();
        let plain = standardized_p_chart(
            &d,
            &n,
            &g,
            GroupStandard::Estimated,
            DispersionFactor::default(),
        )
        .expect("chart");
        assert_eq!(plain.phi, 1.0);
        assert_eq!(beyond(&plain), 68);
        let c = standardized_p_chart(
            &d,
            &n,
            &g,
            GroupStandard::Estimated,
            DispersionFactor::Estimated,
        )
        .expect("chart");
        // sqrt(1 + 0.03^2 n / (p (1 - p))) is about 3.2-3.4 for these groups.
        assert!((2.7..3.9).contains(&c.phi), "phi {}", c.phi);
        assert_eq!(beyond(&c), 1);
        for (a, b) in c.points.iter().zip(&plain.points) {
            close(a.z.expect("z"), b.z.expect("z") / c.phi);
            close(a.ucl - a.cl, (b.ucl - b.cl) * c.phi);
        }

        // Phase II: the same centres and phi give the same chart.
        let centers: Vec<f64> = c.group_centers.iter().map(|c| c.expect("used")).collect();
        let later = standardized_p_chart(
            &d[..3],
            &n[..3],
            &g[..3],
            GroupStandard::Known(&centers),
            DispersionFactor::Known(c.phi),
        )
        .expect("phase II");
        assert_eq!(later.phi, c.phi);
        assert_eq!(later.points[2].z, c.points[2].z);
        // A sample 0.15 above its group is seen through the corrected limits.
        let shifted = standardized_p_chart(
            &[1125],
            &[2500],
            &[0],
            GroupStandard::Known(&centers),
            DispersionFactor::Known(c.phi),
        )
        .expect("phase II");
        assert_eq!(beyond(&shifted), 1);
    }

    #[test]
    fn dispersion_ranges_stay_within_a_group() {
        // Known centres; z of group 0: 0, 2, 0; of group 1: 5, 6. Within-group
        // ranges 2, 2, 1; the ranges across groups (5, 3, ...) are not used.
        let c = standardized_u_chart(
            &[100, 150, 120, 160, 100],
            &[1.0; 5],
            &[0, 1, 0, 1, 0],
            GroupStandard::Known(&[100.0, 100.0]),
            DispersionFactor::Estimated,
        )
        .expect("chart");
        close(c.phi, (2.0 + 2.0 + 1.0) / 3.0 / D2[0]);
    }

    #[test]
    fn one_group_with_estimated_dispersion_is_the_laney_chart() {
        let samples = [(3_u64, 100_u64), (15, 120), (2, 80), (24, 100), (6, 110)];
        let (d, n): (Vec<u64>, Vec<u64>) = samples.iter().copied().unzip();
        let ours = standardized_p_chart(
            &d,
            &n,
            &[0; 5],
            GroupStandard::Estimated,
            DispersionFactor::Estimated,
        )
        .expect("chart");
        let laney = super::super::attributes::laney_p_chart(&samples, None).expect("chart");
        // The Laney chart rounds d2 to 1.128.
        close(ours.phi * D2[0], laney.phi * 1.128);
    }

    #[test]
    fn dispersion_refusals() {
        let known = GroupStandard::Known(&[0.1, 0.2]);
        for phi in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                standardized_p_chart(&[1], &[10], &[0], known, DispersionFactor::Known(phi)),
                Err(ShortRunError::InvalidStandard { group: None, .. })
            ));
        }
        // Two groups of two and one: one range, two are needed.
        assert_eq!(
            standardized_p_chart(
                &[1, 2, 2],
                &[10, 10, 10],
                &[0, 1, 0],
                known,
                DispersionFactor::Estimated
            )
            .expect_err("one range"),
            ShortRunError::TooFew {
                group: None,
                min: 4,
                got: 3
            }
        );
        assert_eq!(
            standardized_p_chart(
                &[1, 2, 1, 2],
                &[10; 4],
                &[0, 1, 0, 1],
                known,
                DispersionFactor::Estimated
            )
            .expect_err("nothing moves"),
            ShortRunError::Degenerate { group: None }
        );
    }

    /// A group with a known value keeps it and the others get the value they
    /// get when every group is estimated.
    #[test]
    fn a_standard_known_for_some_groups_estimates_the_others() {
        let values = [10.0, 20.0, 10.2, 20.4, 10.1, 20.2];
        let groups = [0, 1, 0, 1, 0, 1];
        let targets = [10.0, 20.0, 30.0];
        let run = |s| standardized_chart(&values, &groups, &targets, s, RuleSet::default());
        let all = run(GroupStandard::Estimated).expect("estimated");
        let some = run(GroupStandard::Partly(&[Some(0.3), None, None])).expect("partly");
        assert_eq!(some.group_spreads, [Some(0.3), all.group_spreads[1], None]);
        assert_eq!(some.group_estimated, [false, true, false]);
        assert_eq!(all.group_estimated, [true, true, false]);
        let known = run(GroupStandard::Known(&[0.3, 0.2, 0.1])).expect("known");
        assert_eq!(known.group_spreads, [Some(0.3), Some(0.2), None]);
        assert_eq!(known.group_estimated, [false; 3]);

        let phi = DispersionFactor::default();
        let p = |c| standardized_p_chart(&[3, 30, 5, 20], &[50; 4], &[0, 1, 0, 1], c, phi);
        let chart = p(GroupStandard::Partly(&[None, Some(0.5)])).expect("partly");
        assert_eq!(chart.group_centers, [Some(0.08), Some(0.5)]);
        assert_eq!(chart.group_estimated, [true, false]);
        let units = [1.0, 2.0, 1.0];
        let u = |c| standardized_u_chart(&[4, 9, 6], &units, &[0, 1, 0], c, phi);
        let chart = u(GroupStandard::Partly(&[None, Some(4.0)])).expect("partly");
        assert_eq!(chart.group_centers, [Some(5.0), Some(4.0)]);
    }

    /// What is too little to estimate from is refused for the groups that are
    /// estimated, and only for them; a known value is checked as before.
    #[test]
    fn only_the_estimated_groups_need_data() {
        let phi = DispersionFactor::default();
        let p = |c| standardized_p_chart(&[3, 30, 5], &[50; 3], &[0, 1, 0], c, phi);
        assert!(p(GroupStandard::Partly(&[None, Some(0.5)])).is_ok());
        assert_eq!(
            p(GroupStandard::Partly(&[Some(0.1), None])).expect_err("one sample"),
            ShortRunError::TooFew {
                group: Some(1),
                min: MIN_GROUP_SAMPLES,
                got: 1
            }
        );
        assert!(matches!(
            p(GroupStandard::Partly(&[None, Some(1.0)])),
            Err(ShortRunError::InvalidStandard { group: Some(1), .. })
        ));
        assert!(matches!(
            p(GroupStandard::Partly(&[None, Some(0.5), None])),
            Ok(ShortRunAttributeChart { .. })
        ));
        let z = |s| {
            standardized_chart(
                &[1.0, 5.0, 5.0, 5.0],
                &[0, 1, 1, 1],
                &[1.0, 5.0],
                s,
                RuleSet::default(),
            )
        };
        assert!(z(GroupStandard::Partly(&[Some(1.0), Some(1.0)])).is_ok());
        assert_eq!(
            z(GroupStandard::Partly(&[Some(1.0), None])).expect_err("all equal"),
            ShortRunError::Degenerate { group: Some(1) }
        );
        assert_eq!(
            z(GroupStandard::Partly(&[None])).expect_err("one entry"),
            ShortRunError::LengthMismatch {
                parameter: "spreads",
                expected: 2,
                got: 1
            }
        );
    }
}
