//! The survival curve of times to an event, without assuming a distribution.
//!
//! The data is one time per unit: how long until it failed, or -- for a unit
//! still running, or removed unfailed -- how long it has been watched so far
//! (a *suspension*, right-censored). It need not be a machine: the time to
//! answer a request or to close a ticket is the same data, and the ones still
//! open are the suspensions. Leaving them out makes the times look shorter
//! than they are.
//!
//! [`kaplan_meier`] takes the same times as
//! [`weibull_mle_censored`](crate::weibull::weibull_mle_censored) and assumes
//! nothing about their shape, so it is both the curve to judge a Weibull fit
//! against and the answer when the fit is poor. What it cannot do is say
//! anything past the longest time watched.
//!
//! # Units that can leave in several ways
//!
//! A suspension is a unit that could still have the event after its watch
//! ended. A unit that another event took first -- a pump replaced for its motor
//! when the question is its seal, a death before a relapse -- cannot. Counted
//! as a suspension, it is treated as if it could, and `1 − S(t)` is then more
//! than the share that has the event by `t`. [`cumulative_incidence`] takes the
//! cause each unit left by and gives that share for every cause.
//!
//! # Method
//!
//! With `dⱼ` failures at the distinct failure time `tⱼ` and `nⱼ` units still
//! watched just before it:
//!
//! - **Curve** (Kaplan & Meier 1958) -- `S(t) = Π_{tⱼ ≤ t} (1 − dⱼ/nⱼ)`, a step
//!   function that drops at the failure times.
//! - **Ties** -- a failure and a suspension at the same time: the failure is
//!   counted first, so the suspended unit was still at risk. This is the usual
//!   convention.
//! - **Standard error** (Greenwood 1926) -- `S(t)·√(Σ dⱼ / (nⱼ(nⱼ − dⱼ)))`.
//! - **Interval of the curve** -- normal on `ln(−ln S)`, which keeps the limits
//!   inside (0, 1) (Kalbfleisch & Prentice 2002, §1.4). Pointwise: it covers
//!   the curve at one time, not everywhere at once.
//! - **Quantile** -- the first time the curve is at or below `1 − p`; its limits
//!   are the times the limits of the curve get there (Brookmeyer & Crowley
//!   1982). There is none when the curve stays above.
//! - **Restricted mean** -- the area under the curve up to `τ`: the mean of
//!   `min(T, τ)`. Its variance is `Σ_{tⱼ ≤ τ} Aⱼ² dⱼ / (nⱼ(nⱼ − dⱼ))`, `Aⱼ` the area
//!   from `tⱼ` to `τ` (Klein & Moeschberger 2003, §4.5). The mean itself cannot
//!   be estimated while units are still running.
//! - **Cumulative incidence** (Aalen & Johansen 1978) -- of cause `k`,
//!   `F_k(t) = Σ_{tⱼ ≤ t} S(tⱼ−)·d_kj/nⱼ`, with `S` the curve of any event. Its
//!   variance is the delta method's (Dinse & Larson 1986, eq. 6), which is
//!   Greenwood's when there is one cause; its interval is normal on
//!   `ln(−ln F_k)`. Pointwise, as for the curve.
//!
//! # References
//!
//! - Kaplan & Meier (1958), "Nonparametric estimation from incomplete
//!   observations", *JASA* 53(282), 457–481.
//! - Greenwood (1926), *The Natural Duration of Cancer*, HMSO.
//! - Brookmeyer & Crowley (1982), "A confidence interval for the median
//!   survival time", *Biometrics* 38(1), 29–41.
//! - Kalbfleisch & Prentice (2002), *The Statistical Analysis of Failure Time
//!   Data*, 2nd ed.
//! - Klein & Moeschberger (2003), *Survival Analysis*, 2nd ed.
//! - Aalen & Johansen (1978), "An empirical transition matrix for
//!   non-homogeneous Markov chains based on censored observations",
//!   *Scand. J. Statist.* 5(3), 141–150.
//! - Dinse & Larson (1986), "A note on semi-Markov models for partially
//!   censored data", *Biometrika* 73(2), 379–386.

use u_numflow::special::inverse_normal_cdf;

mod competing;
pub use competing::{cumulative_incidence, CauseIncidence, CumulativeIncidence, IncidencePoint};

/// How far a survival may sit above a level and still count as having reached
/// it: the rounding of a product of ratios, not a statistical allowance.
const LEVEL_ROUNDING: f64 = 1e-12;

/// Why times, or an option, were refused.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum SurvivalError {
    /// No unit was given.
    NoObservations,
    /// A failure time that is negative or not finite.
    FailureTime {
        /// Position of the first such time.
        index: usize,
        /// The time given.
        got: f64,
    },
    /// A suspension time that is negative or not finite.
    SuspensionTime {
        /// Position of the first such time.
        index: usize,
        /// The time given.
        got: f64,
    },
    /// The confidence level is not strictly between 0 and 1.
    Confidence {
        /// The level given.
        got: f64,
    },
    /// The end of a restricted mean is not a finite number above 0, or lies
    /// past the longest time watched while some units had not failed by then:
    /// the curve is unknown there.
    Until {
        /// The end given.
        got: f64,
        /// The largest end the data allows; `None` when every unit failed by
        /// the longest time, after which the curve is 0.
        max: Option<f64>,
    },
    /// A time of [`cumulative_incidence`] that is negative or not finite.
    Time {
        /// Position of the first such time.
        index: usize,
        /// The time given.
        got: f64,
    },
    /// The times and the causes of [`cumulative_incidence`] differ in number.
    Causes {
        /// How many times were given.
        times: usize,
        /// How many causes were given.
        causes: usize,
    },
}

impl core::fmt::Display for SurvivalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SurvivalError::NoObservations => {
                write!(f, "at least one failure or suspension time is needed")
            }
            SurvivalError::Time { index, got } => write!(
                f,
                "the time at index {index} must be a finite number >= 0 (got {got})"
            ),
            SurvivalError::Causes { times, causes } => write!(
                f,
                "one cause (or none) per time is needed: {times} times, {causes} causes"
            ),
            SurvivalError::FailureTime { index, got } => write!(
                f,
                "the failure time at index {index} must be a finite number >= 0 (got {got})"
            ),
            SurvivalError::SuspensionTime { index, got } => write!(
                f,
                "the suspension time at index {index} must be a finite number >= 0 (got {got})"
            ),
            SurvivalError::Confidence { got } => {
                write!(f, "confidence must be strictly between 0 and 1 (got {got})")
            }
            SurvivalError::Until { got, max: None } => {
                write!(f, "until must be a finite number > 0 (got {got})")
            }
            SurvivalError::Until {
                got,
                max: Some(max),
            } => write!(
                f,
                "until must be > 0 and at most {max}, the longest time watched: some units had \
                 not failed by then (got {got})"
            ),
        }
    }
}

impl std::error::Error for SurvivalError {}

/// A step of the curve: one distinct failure time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurvivalPoint {
    /// The failure time; the curve has the values below from here to the next.
    pub time: f64,
    /// Units still watched just before it, those that fail or are suspended
    /// at this very time included.
    pub at_risk: usize,
    /// Units that failed at it.
    pub failures: usize,
    /// The estimated share of units that last longer than `time`.
    pub survival: f64,
    /// Greenwood's standard error of `survival`; `None` where the curve has
    /// reached 0.
    pub std_error: Option<f64>,
    /// Pointwise limits of `survival`, `(lower, upper)`; `None` where the
    /// curve has reached 0.
    pub interval: Option<(f64, f64)>,
}

/// The mean time up to an end: the area under the curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestrictedMean {
    /// The end `τ` of the area.
    pub until: f64,
    /// The mean of `min(T, τ)`.
    pub mean: f64,
    /// Its standard error; `None` when no unit failed by `τ`, which leaves
    /// nothing to estimate the spread from.
    pub std_error: Option<f64>,
    /// Limits of `mean`, normal and kept inside `[0, τ]`; `None` as
    /// `std_error`.
    pub interval: Option<(f64, f64)>,
}

/// The Kaplan-Meier estimate of a survival curve; see [`kaplan_meier`].
#[derive(Debug, Clone, PartialEq)]
pub struct KaplanMeier {
    points: Vec<SurvivalPoint>,
    failures: usize,
    suspensions: usize,
    longest: f64,
    confidence: f64,
    z: f64,
}

/// Estimates the survival curve from failure times and the times of units that
/// had not failed yet, both `>= 0`; the intervals are two-sided at
/// `confidence`.
///
/// Either list may be empty, not both: with no failure the curve stays at 1.
///
/// # Complexity
/// O(n log n) for n times.
///
/// # Examples
///
/// ```
/// use u_analytics::survival::kaplan_meier;
///
/// // Hours to failure, and the hours of three units still running.
/// let curve = kaplan_meier(&[55.0, 187.0, 216.0, 240.0], &[200.0, 300.0, 300.0], 0.95).unwrap();
/// assert!((curve.survival_at(190.0).unwrap() - 5.0 / 7.0).abs() < 1e-12);
/// // Half of the units have failed by 240 h.
/// assert_eq!(curve.quantile(0.5), Some(240.0));
/// // Out of 300 h, the mean unit ran about 223.
/// assert!((curve.restricted_mean(300.0).unwrap().mean - 223.143).abs() < 1e-3);
/// ```
pub fn kaplan_meier(
    failure_times: &[f64],
    suspension_times: &[f64],
    confidence: f64,
) -> Result<KaplanMeier, SurvivalError> {
    let bad = |times: &[f64]| {
        times
            .iter()
            .position(|t| !(t.is_finite() && *t >= 0.0))
            .map(|index| (index, times[index]))
    };
    if let Some((index, got)) = bad(failure_times) {
        return Err(SurvivalError::FailureTime { index, got });
    }
    if let Some((index, got)) = bad(suspension_times) {
        return Err(SurvivalError::SuspensionTime { index, got });
    }
    let total = failure_times.len() + suspension_times.len();
    if total == 0 {
        return Err(SurvivalError::NoObservations);
    }
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(SurvivalError::Confidence { got: confidence });
    }
    let z = inverse_normal_cdf(1.0 - (1.0 - confidence) / 2.0);

    let sorted = |times: &[f64]| {
        let mut v = times.to_vec();
        v.sort_by(f64::total_cmp);
        v
    };
    let (failed, suspended) = (sorted(failure_times), sorted(suspension_times));
    let longest = failed
        .last()
        .into_iter()
        .chain(suspended.last())
        .fold(0.0, |a: f64, &b| a.max(b));

    let mut points = Vec::new();
    let (mut i, mut gone) = (0, 0);
    // Between suspensions the curve is `base · remaining / at_base`: one
    // division instead of a running product, exact as long as nothing is
    // suspended.
    let (mut survival, mut base, mut at_base) = (1.0, 1.0, total);
    let mut greenwood = 0.0;
    while i < failed.len() {
        let time = failed[i];
        let failures = failed[i..].iter().take_while(|&&t| t == time).count();
        // Only suspensions strictly before: one at `time` is still at risk.
        let before = suspended[gone..].iter().take_while(|&&t| t < time).count();
        if before > 0 {
            gone += before;
            (base, at_base) = (survival, total - i - gone);
        }
        let at_risk = total - i - gone;
        let left = at_risk - failures;
        survival = base * (left as f64 / at_base as f64);
        let (std_error, interval) = if left == 0 {
            (None, None)
        } else {
            greenwood += failures as f64 / (at_risk as f64 * left as f64);
            let spread = f64::sqrt(greenwood);
            let log = f64::ln(survival);
            let factor = (z * spread / -log).exp();
            (
                Some(survival * spread),
                Some(((log * factor).exp(), (log / factor).exp())),
            )
        };
        points.push(SurvivalPoint {
            time,
            at_risk,
            failures,
            survival,
            std_error,
            interval,
        });
        i += failures;
    }
    Ok(KaplanMeier {
        points,
        failures: failed.len(),
        suspensions: suspended.len(),
        longest,
        confidence,
        z,
    })
}

impl KaplanMeier {
    /// The steps of the curve, one per distinct failure time, in time order.
    /// Before the first the curve is 1; empty when nothing failed.
    pub fn points(&self) -> &[SurvivalPoint] {
        &self.points
    }

    /// How many units failed.
    pub fn failures(&self) -> usize {
        self.failures
    }

    /// How many units were suspended.
    pub fn suspensions(&self) -> usize {
        self.suspensions
    }

    /// The longest time watched, failure or suspension. The curve is known up
    /// to here, and beyond only when it has reached 0.
    pub fn longest_time(&self) -> f64 {
        self.longest
    }

    /// The level of the intervals.
    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    fn reaches_zero(&self) -> bool {
        self.points.last().is_some_and(|p| p.survival == 0.0)
    }

    /// The estimated share of units that last longer than `time`; `None` where
    /// it is unknown -- past [`Self::longest_time`] when some units had not
    /// failed by then -- and for a NaN.
    pub fn survival_at(&self, time: f64) -> Option<f64> {
        if time.is_nan() || (time > self.longest && !self.reaches_zero()) {
            return None;
        }
        let steps = self.points.partition_point(|p| p.time <= time);
        Some(
            steps
                .checked_sub(1)
                .map_or(1.0, |k| self.points[k].survival),
        )
    }

    /// The time by which `fraction_failed` of the units have failed (0.5: the
    /// median; 0.1: B10): the first time the curve is at or below
    /// `1 − fraction_failed`.
    ///
    /// `None` when the curve stays above that -- too few have failed to say --
    /// and for a fraction outside (0, 1). Some packages report the middle of
    /// the step when the curve is exactly at the level over it; this is the
    /// step's start.
    pub fn quantile(&self, fraction_failed: f64) -> Option<f64> {
        self.first_at_or_below(fraction_failed, |p| Some(p.survival))
    }

    /// Limits of [`Self::quantile`]: the times the lower and the upper limit of
    /// the curve get to `1 − fraction_failed`. Each is `None` when its limit
    /// does not get there; an upper one that is `None` means the data puts no
    /// bound on how long it may take.
    pub fn quantile_interval(&self, fraction_failed: f64) -> (Option<f64>, Option<f64>) {
        (
            self.first_at_or_below(fraction_failed, |p| p.interval.map(|i| i.0)),
            self.first_at_or_below(fraction_failed, |p| p.interval.map(|i| i.1)),
        )
    }

    fn first_at_or_below(
        &self,
        fraction_failed: f64,
        value: impl Fn(&SurvivalPoint) -> Option<f64>,
    ) -> Option<f64> {
        if !(fraction_failed > 0.0 && fraction_failed < 1.0) {
            return None;
        }
        let level = 1.0 - fraction_failed + LEVEL_ROUNDING;
        self.points
            .iter()
            .find(|p| value(p).is_some_and(|v| v <= level))
            .map(|p| p.time)
    }

    /// The mean time up to `until`: of `min(T, until)`, the area under the
    /// curve. To compare groups, give them all the same `until`.
    ///
    /// # Errors
    /// [`SurvivalError::Until`] when `until` is not a finite number above 0, or
    /// lies past [`Self::longest_time`] while some units had not failed by
    /// then.
    pub fn restricted_mean(&self, until: f64) -> Result<RestrictedMean, SurvivalError> {
        let max = (!self.reaches_zero()).then_some(self.longest);
        if !(until.is_finite() && until > 0.0) || max.is_some_and(|m| until > m) {
            return Err(SurvivalError::Until { got: until, max });
        }
        Ok(self.area(until))
    }

    /// [`Self::restricted_mean`] up to [`Self::longest_time`], which is always
    /// known: the whole area under the curve the data shows.
    pub fn restricted_mean_to_longest(&self) -> RestrictedMean {
        self.area(self.longest)
    }

    fn area(&self, until: f64) -> RestrictedMean {
        let steps = &self.points[..self.points.partition_point(|p| p.time <= until)];
        // From the end back, so that each step finds the area after it.
        let (mut after, mut end, mut variance) = (0.0, until, 0.0);
        for p in steps.iter().rev() {
            after += p.survival * (end - p.time);
            end = p.time;
            let left = p.at_risk - p.failures;
            if left > 0 && until > 0.0 {
                // Relative to `until`, so that squaring cannot overflow.
                let share: f64 = after / until;
                variance += share * share * p.failures as f64 / (p.at_risk as f64 * left as f64);
            }
        }
        let mean = (after + end).min(until);
        let std_error = (!steps.is_empty()).then(|| until * variance.sqrt());
        RestrictedMean {
            until,
            mean,
            std_error,
            interval: std_error
                .map(|e| ((mean - self.z * e).max(0.0), (mean + self.z * e).min(until))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// `(time, at_risk, failures, survival, std_error, lower, upper)`.
    type Row = (f64, usize, usize, f64, f64, f64, f64);

    // Reference: SciPy 1.17.1 `stats.ecdf(CensoredData)` with
    // `confidence_interval(0.95, method="log-log")` for the curve and its
    // limits, statsmodels 0.15.0 `SurvfuncRight` for the counts, the standard
    // errors and the median's limits; the restricted means from their
    // definition in exact fractions.

    // The 6-MP group of Freireich et al. (1963): weeks in remission.
    const SIX_MP_FAILED: [f64; 9] = [6.0, 6.0, 6.0, 7.0, 10.0, 13.0, 16.0, 22.0, 23.0];
    const SIX_MP_SUSPENDED: [f64; 12] = [
        6.0, 9.0, 10.0, 11.0, 17.0, 19.0, 20.0, 25.0, 32.0, 32.0, 34.0, 35.0,
    ];
    const SIX_MP: [Row; 7] = [
        (
            6.0,
            21,
            3,
            0.8571428571428571,
            0.07636035483212125,
            0.6197179552659838,
            0.951551747646997,
        ),
        (
            7.0,
            17,
            1,
            0.8067226890756302,
            0.0869352851800572,
            0.5631465646222333,
            0.9228090192028804,
        ),
        (
            10.0,
            15,
            1,
            0.7529411764705881,
            0.09634965299432052,
            0.5031995107999564,
            0.8893618351692655,
        ),
        (
            13.0,
            12,
            1,
            0.6901960784313724,
            0.10681470777500983,
            0.43161022248618397,
            0.8490659633494507,
        ),
        (
            16.0,
            11,
            1,
            0.6274509803921567,
            0.11405386525675254,
            0.36751085598750194,
            0.8049121894718412,
        ),
        (
            22.0,
            7,
            1,
            0.53781512605042,
            0.12823375169303403,
            0.267778936767135,
            0.7467907176353944,
        ),
        (
            23.0,
            6,
            1,
            0.4481792717086834,
            0.13459145675576048,
            0.18805200595923235,
            0.6801426284952414,
        ),
    ];

    const MIXED_FAILED: [f64; 30] = [
        149.8, 42.1, 76.2, 65.6, 22.5, 64.4, 142.8, 20.8, 9.1, 19.0, 78.6, 36.9, 103.5, 130.0,
        36.7, 69.2, 93.4, 48.8, 0.4, 21.7, 40.9, 4.4, 145.2, 32.6, 3.6, 75.6, 31.8, 30.4, 30.5,
        132.7,
    ];
    const MIXED_SUSPENDED: [f64; 20] = [
        149.8, 74.0, 53.1, 20.0, 6.7, 61.1, 19.8, 1.1, 0.3, 48.4, 64.9, 85.9, 12.9, 21.6, 59.9,
        71.5, 60.4, 56.7, 66.7, 72.4,
    ];
    const MIXED: [Row; 30] = [
        (
            0.4,
            49,
            1,
            0.9795918367346939,
            0.020198843236954835,
            0.8638269028716251,
            0.9970998097040042,
        ),
        (
            3.6,
            47,
            1,
            0.9587494572297003,
            0.028565340481458826,
            0.8449378165418227,
            0.9895232861345429,
        ),
        (
            4.4,
            46,
            1,
            0.9379070777247068,
            0.03472532458338886,
            0.819678852285501,
            0.9795456270916734,
        ),
        (
            9.1,
            44,
            1,
            0.9165910077764181,
            0.03994631246709171,
            0.7927608802374172,
            0.9678650791790141,
        ),
        (
            19.0,
            42,
            1,
            0.89476741235317,
            0.04455957762436564,
            0.7652988761667969,
            0.9548311304668434,
        ),
        (
            20.8,
            39,
            1,
            0.8718246581902682,
            0.04896847257466595,
            0.7363439325420784,
            0.9403768851691844,
        ),
        (
            21.7,
            37,
            1,
            0.8482618295905313,
            0.053011766218754114,
            0.7072243021388485,
            0.9247984437137172,
        ),
        (
            22.5,
            36,
            1,
            0.8246990009907943,
            0.05653384281236718,
            0.6790902811777234,
            0.9084749046507593,
        ),
        (
            30.4,
            35,
            1,
            0.8011361723910573,
            0.05962713629548724,
            0.651747089854947,
            0.8915112088751509,
        ),
        (
            30.5,
            34,
            1,
            0.7775733437913203,
            0.062355491792089636,
            0.6250689564993708,
            0.8739845514802776,
        ),
        (
            31.8,
            33,
            1,
            0.7540105151915834,
            0.0647650469360725,
            0.5989690029525048,
            0.8559534695040422,
        ),
        (
            32.6,
            32,
            1,
            0.7304476865918463,
            0.06689026257083734,
            0.5733843286037708,
            0.8374633654213592,
        ),
        (
            36.7,
            31,
            1,
            0.7068848579921094,
            0.06875750957622757,
            0.5482678626691468,
            0.8185500420956234,
        ),
        (
            36.9,
            30,
            1,
            0.6833220293923724,
            0.07038732125617554,
            0.5235835687986906,
            0.7992420581468519,
        ),
        (
            40.9,
            29,
            1,
            0.6597592007926355,
            0.07179586922853338,
            0.49930345514991836,
            0.7795623480604248,
        ),
        (
            42.1,
            28,
            1,
            0.6361963721928985,
            0.07299596329323182,
            0.47540562509531004,
            0.7595293644806529,
        ),
        (
            48.8,
            26,
            1,
            0.6117272809547101,
            0.07417629864372531,
            0.4506380987949812,
            0.7385777706777394,
        ),
        (
            64.4,
            20,
            1,
            0.5811409169069746,
            0.07651415322026113,
            0.417631326136461,
            0.7136333970126726,
        ),
        (
            65.6,
            18,
            1,
            0.5488553104121426,
            0.07878099819410894,
            0.38333228833830396,
            0.687049476377684,
        ),
        (
            69.2,
            16,
            1,
            0.5145518535113838,
            0.08098188441534118,
            0.34748977749748033,
            0.6585669804391483,
        ),
        (
            75.6,
            12,
            1,
            0.4716725323854351,
            0.08482931857755914,
            0.3008222662314264,
            0.6249362556822705,
        ),
        (
            76.2,
            11,
            1,
            0.42879321125948644,
            0.08728462555529747,
            0.25758269236156317,
            0.5894137216412423,
        ),
        (
            78.6,
            10,
            1,
            0.38591389013353783,
            0.08846379659186054,
            0.217344654113283,
            0.5521261280439117,
        ),
        (
            93.4,
            8,
            1,
            0.3376746538668456,
            0.08959803127529052,
            0.173287991059745,
            0.5104523593136768,
        ),
        (
            103.5,
            7,
            1,
            0.28943541760015334,
            0.08884015271164862,
            0.133433885228649,
            0.46618093105923386,
        ),
        (
            130.0,
            6,
            1,
            0.24119618133346113,
            0.08614023382664694,
            0.09763706940910355,
            0.419232188296682,
        ),
        (
            132.7,
            5,
            1,
            0.19295694506676891,
            0.08130503464146009,
            0.06601159816470556,
            0.3693647600968251,
        ),
        (
            142.8,
            4,
            1,
            0.14471770880007667,
            0.07391670350365939,
            0.03898880216687392,
            0.3161276347300702,
        ),
        (
            145.2,
            3,
            1,
            0.09647847253338444,
            0.06308447574566989,
            0.01750660843087022,
            0.25877341082233374,
        ),
        (
            149.8,
            2,
            1,
            0.04823923626669222,
            0.04645884983319519,
            0.0035158646200864493,
            0.19661640126849123,
        ),
    ];

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    fn matches(curve: &KaplanMeier, rows: &[Row]) {
        assert_eq!(curve.points().len(), rows.len());
        for (p, &(time, at_risk, failures, s, se, lo, hi)) in curve.points().iter().zip(rows) {
            assert_eq!((p.time, p.at_risk, p.failures), (time, at_risk, failures));
            let (l, u) = p.interval.unwrap();
            assert!(
                close(p.survival, s) && close(p.std_error.unwrap(), se),
                "{p:?}"
            );
            assert!(close(l, lo) && close(u, hi), "{p:?}");
        }
    }

    fn mean_is(r: RestrictedMean, mean: f64, se: f64) {
        assert!(
            close(r.mean, mean) && close(r.std_error.unwrap(), se),
            "{r:?}"
        );
    }

    #[test]
    fn matches_reference_software() {
        let c = kaplan_meier(&SIX_MP_FAILED, &SIX_MP_SUSPENDED, 0.95).unwrap();
        matches(&c, &SIX_MP);
        assert_eq!(c.quantile(0.5), Some(23.0));
        assert_eq!(c.quantile_interval(0.5), (Some(13.0), None));
        mean_is(
            c.restricted_mean(30.0).unwrap(),
            21.046498599439776,
            2.2438019515594565,
        );
        mean_is(
            c.restricted_mean_to_longest(),
            23.287394957983192,
            2.8274676233714393,
        );

        // A failure and a suspension share the longest time, 149.8.
        let c = kaplan_meier(&MIXED_FAILED, &MIXED_SUSPENDED, 0.95).unwrap();
        matches(&c, &MIXED);
        assert_eq!(c.quantile(0.5), Some(75.6));
        assert_eq!(c.quantile_interval(0.5), (Some(40.9), Some(103.5)));
        mean_is(
            c.restricted_mean(60.0).unwrap(),
            46.842303053585994,
            2.7710904417491493,
        );
        mean_is(
            c.restricted_mean_to_longest(),
            76.99568685046971,
            8.094756753090122,
        );
    }

    #[test]
    fn without_suspensions_it_is_the_share_still_running() {
        let c = kaplan_meier(&[3.0, 1.0, 2.0, 2.0, 5.0], &[], 0.9).unwrap();
        let s: Vec<f64> = c.points().iter().map(|p| p.survival).collect();
        assert_eq!(s, [0.8, 0.4, 0.2, 0.0]);
        let last = c.points().last().unwrap();
        assert_eq!((last.std_error, last.interval), (None, None));
        // The mean is the sample mean, and Greenwood's variance the plug-in one.
        let r = c.restricted_mean_to_longest();
        assert!(close(r.mean, 2.6));
        assert!(close(r.std_error.unwrap(), (1.84f64 / 5.0).sqrt()));
        // Every unit failed: the curve is 0 for good, and so known past the end.
        assert_eq!(c.survival_at(100.0), Some(0.0));
        assert!(close(c.restricted_mean(100.0).unwrap().mean, 2.6));
        assert_eq!(c.survival_at(0.0), Some(1.0));
        assert_eq!(c.survival_at(2.0), Some(0.4));
        assert_eq!(c.survival_at(1.999), Some(0.8));
    }

    #[test]
    fn a_curve_exactly_at_one_half_has_its_median_there() {
        // 1 - 0.5 is reached at 2 although later failures follow.
        let c = kaplan_meier(&[1.0, 2.0, 3.0, 4.0], &[], 0.95).unwrap();
        assert_eq!(c.quantile(0.5), Some(2.0));
        // The same level through rounding: 0.9, 0.8, ... 0.3 of ten.
        let ten: Vec<f64> = (1..=10).map(f64::from).collect();
        let c = kaplan_meier(&ten, &[], 0.95).unwrap();
        for k in 1..10 {
            assert_eq!(c.quantile(k as f64 / 10.0), Some(k as f64), "{k}");
        }
        for p in [0.0, 1.0, -0.5, f64::NAN] {
            assert_eq!(c.quantile(p), None);
        }
    }

    #[test]
    fn nothing_failed_leaves_the_curve_at_one() {
        let c = kaplan_meier(&[], &[10.0, 20.0], 0.95).unwrap();
        assert!(c.points().is_empty());
        assert_eq!(
            (c.quantile(0.5), c.quantile_interval(0.5)),
            (None, (None, None))
        );
        assert_eq!(
            (c.survival_at(20.0), c.survival_at(21.0)),
            (Some(1.0), None)
        );
        let r = c.restricted_mean_to_longest();
        assert_eq!((r.mean, r.std_error, r.interval), (20.0, None, None));
    }

    #[test]
    fn times_of_zero_are_times() {
        let c = kaplan_meier(&[0.0, 4.0], &[0.0, 4.0], 0.95).unwrap();
        assert_eq!(c.survival_at(0.0), Some(0.75));
        assert_eq!(c.points()[1].at_risk, 2);
        assert!(close(c.restricted_mean(4.0).unwrap().mean, 3.0));
        // Everything at 0: a curve with no length has a mean of 0.
        let c = kaplan_meier(&[0.0, 0.0], &[], 0.95).unwrap();
        assert_eq!(c.restricted_mean_to_longest().mean, 0.0);
        assert_eq!(c.restricted_mean_to_longest().std_error, Some(0.0));
    }

    #[test]
    fn refusals_name_the_place() {
        use SurvivalError as E;
        let err = |f: &[f64], s: &[f64], c| kaplan_meier(f, s, c).unwrap_err();
        assert_eq!(err(&[], &[], 0.95), E::NoObservations);
        assert_eq!(
            err(&[1.0, -1.0], &[], 0.95),
            E::FailureTime {
                index: 1,
                got: -1.0
            }
        );
        assert!(matches!(
            err(&[1.0], &[2.0, f64::NAN], 0.95),
            E::SuspensionTime { index: 1, .. }
        ));
        for c in [0.0, 1.0, f64::NAN] {
            assert!(matches!(err(&[1.0], &[], c), E::Confidence { .. }));
        }
        let c = kaplan_meier(&[1.0], &[2.0], 0.95).unwrap();
        assert_eq!(
            c.restricted_mean(2.5),
            Err(E::Until {
                got: 2.5,
                max: Some(2.0)
            })
        );
        assert_eq!(
            c.restricted_mean(0.0),
            Err(E::Until {
                got: 0.0,
                max: Some(2.0)
            })
        );
        let c = kaplan_meier(&[1.0], &[], 0.95).unwrap();
        assert!(matches!(
            c.restricted_mean(f64::INFINITY),
            Err(E::Until { max: None, .. })
        ));
    }

    fn times() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
        // Whole numbers, so that ties within and across the lists are common.
        let some = |n| prop::collection::vec((0u32..40).prop_map(f64::from), n);
        (some(1..40), some(0..40))
    }

    proptest! {
        #[test]
        fn follows_the_definition((failed, suspended) in times()) {
            let c = kaplan_meier(&failed, &suspended, 0.95).unwrap();
            let mut s = 1.0;
            for p in c.points() {
                let at_risk = failed.iter().chain(&suspended).filter(|&&t| t >= p.time).count();
                let d = failed.iter().filter(|&&t| t == p.time).count();
                prop_assert_eq!((p.at_risk, p.failures), (at_risk, d));
                s *= 1.0 - d as f64 / at_risk as f64;
                prop_assert!((p.survival - s).abs() < 1e-12);
                if let Some((l, u)) = p.interval {
                    prop_assert!(0.0 <= l && l <= p.survival && p.survival <= u && u <= 1.0);
                }
            }
            // The area, by sampling the middle of every unit step.
            let r = c.restricted_mean_to_longest();
            let area: f64 = (0..c.longest_time() as u32)
                .map(|k| c.survival_at(f64::from(k) + 0.5).unwrap())
                .sum();
            prop_assert!((r.mean - area).abs() < 1e-9);
            let (l, u) = r.interval.unwrap();
            prop_assert!(0.0 <= l && l <= r.mean && r.mean <= u && u <= r.until);
        }

        #[test]
        fn the_unit_of_time_only_rescales((failed, suspended) in times(), e in -1000i32..1000) {
            let k = 2f64.powi(e);
            let by = |v: &[f64]| v.iter().rev().map(|t| t * k).collect::<Vec<_>>();
            let a = kaplan_meier(&failed, &suspended, 0.95).unwrap();
            let b = kaplan_meier(&by(&failed), &by(&suspended), 0.95).unwrap();
            for (p, q) in a.points().iter().zip(b.points()) {
                prop_assert_eq!(SurvivalPoint { time: p.time * k, ..*p }, *q);
            }
            prop_assert_eq!(a.quantile(0.5).map(|t| t * k), b.quantile(0.5));
            let (r, q) = (a.restricted_mean_to_longest(), b.restricted_mean_to_longest());
            prop_assert_eq!((r.mean * k, r.std_error.map(|s| s * k)), (q.mean, q.std_error));
        }
    }
}
