//! The Kaplan-Meier survival curve, and the cumulative incidence of causes that
//! exclude one another.

use super::*;
use crate::survival::SurvivalError;

/// `{ failure_times, suspension_times?, confidence?, until? }` — the C ABI
/// request.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct KaplanMeierRequestDto {
    pub(crate) failure_times: Vec<f64>,
    #[serde(default)]
    pub(crate) suspension_times: Vec<f64>,
    #[serde(default)]
    pub(crate) confidence: Option<f64>,
    #[serde(default)]
    pub(crate) until: Option<f64>,
}

/// One step of the curve: a distinct failure time.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct SurvivalPointDto {
    pub(crate) time: f64,
    /// Units still watched just before `time`.
    pub(crate) at_risk: usize,
    /// Units that failed at `time`.
    pub(crate) failures: usize,
    /// Estimated share of units that last longer than `time`.
    pub(crate) survival: f64,
    /// Greenwood's; `null` where the curve has reached 0.
    pub(crate) std_error: Option<f64>,
    /// Pointwise; `null` where the curve has reached 0.
    pub(crate) interval: Option<IntervalDto>,
}

/// Limits of the median, each `null` when its limit of the curve does not
/// get down to one half.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct MedianIntervalDto {
    pub(crate) lower: Option<f64>,
    pub(crate) upper: Option<f64>,
}

/// The mean of the times cut at `until`: the area under the curve.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct RestrictedMeanDto {
    pub(crate) until: f64,
    pub(crate) mean: f64,
    /// `null` when nothing failed by `until`, as is `interval`.
    pub(crate) std_error: Option<f64>,
    pub(crate) interval: Option<IntervalDto>,
}

/// The Kaplan-Meier estimate.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct KaplanMeierDto {
    pub(crate) failures: usize,
    pub(crate) suspensions: usize,
    /// The level of every interval.
    pub(crate) confidence: f64,
    /// The curve: 1 before the first point, constant between points.
    pub(crate) points: Vec<SurvivalPointDto>,
    /// `null` when the curve does not get down to one half.
    pub(crate) median: Option<f64>,
    pub(crate) median_interval: MedianIntervalDto,
    pub(crate) restricted_mean: RestrictedMeanDto,
}

/// `{ times, causes, confidence? }` — the C ABI request.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct CumulativeIncidenceRequestDto {
    pub(crate) times: Vec<f64>,
    pub(crate) causes: Vec<Option<String>>,
    #[serde(default)]
    pub(crate) confidence: Option<f64>,
}

/// One step of a cause's incidence: a distinct time of its events.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct IncidencePointDto {
    pub(crate) time: f64,
    /// Units still watched just before `time`.
    pub(crate) at_risk: usize,
    /// Units this cause took at `time`.
    pub(crate) events: usize,
    /// Estimated share of all units that this cause has taken by `time`.
    pub(crate) incidence: f64,
    /// `null` once the cause has taken every unit, as is `interval`.
    pub(crate) std_error: Option<f64>,
    /// Pointwise.
    pub(crate) interval: Option<IntervalDto>,
}

/// The cumulative incidence of one cause.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CauseIncidenceDto {
    pub(crate) cause: String,
    /// How many units it took.
    pub(crate) events: usize,
    /// 0 before the first point, constant between points.
    pub(crate) points: Vec<IncidencePointDto>,
}

/// The cumulative incidence of every cause.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CumulativeIncidenceDto {
    /// Units no cause had taken when their watch ended.
    pub(crate) suspensions: usize,
    /// The level of every interval.
    pub(crate) confidence: f64,
    /// The longest time watched: the curves are known up to here.
    pub(crate) longest_time: f64,
    /// Sorted by name.
    pub(crate) causes: Vec<CauseIncidenceDto>,
}

fn interval((lower, upper): (f64, f64)) -> IntervalDto {
    IntervalDto { lower, upper }
}

fn refuse(e: SurvivalError) -> WireError {
    let time = |param: &'static str, index: usize, got: f64| {
        let message = format!("{param}[{index}]: must be a finite number >= 0, got {got}");
        if got.is_finite() {
            let mut e =
                WireError::out_of_range(param, Bound::Closed(0.0), Bound::Unbounded, got, message);
            e.index = Some(index);
            e
        } else {
            WireError::new(code::VALUE_NOT_FINITE, Some(index), message).about(param)
        }
    };
    match e {
        SurvivalError::NoObservations => WireError::too_few(
            "failure_times",
            1,
            0,
            "failure_times: at least one failure or suspension time is needed",
        ),
        SurvivalError::FailureTime { index, got } => time("failure_times", index, got),
        SurvivalError::Time { index, got } => time("times", index, got),
        SurvivalError::Causes { times, causes } => {
            WireError::new(code::DIMENSION_MISMATCH, None, e.to_string())
                .about("causes")
                .with("expected", Detail::Num(times as f64))
                .with("got", Detail::Num(causes as f64))
        }
        SurvivalError::SuspensionTime { index, got } => time("suspension_times", index, got),
        SurvivalError::Confidence { got } => WireError::out_of_range(
            "confidence",
            Bound::Open(0.0),
            Bound::Open(1.0),
            got,
            e.to_string(),
        ),
        SurvivalError::Until { got, max } => WireError::out_of_range(
            "until",
            Bound::Open(0.0),
            max.map_or(Bound::Unbounded, Bound::Closed),
            got,
            e.to_string(),
        ),
    }
}

pub(crate) fn kaplan_meier_dto(
    failure_times: &[f64],
    suspension_times: &[f64],
    confidence: Option<f64>,
    until: Option<f64>,
) -> Result<KaplanMeierDto, WireError> {
    let curve =
        crate::survival::kaplan_meier(failure_times, suspension_times, confidence.unwrap_or(0.95))
            .map_err(refuse)?;
    let mean = match until {
        Some(until) => curve.restricted_mean(until).map_err(refuse)?,
        None => curve.restricted_mean_to_longest(),
    };
    let (lower, upper) = curve.quantile_interval(0.5);
    Ok(KaplanMeierDto {
        failures: curve.failures(),
        suspensions: curve.suspensions(),
        confidence: curve.confidence(),
        points: curve
            .points()
            .iter()
            .map(|p| SurvivalPointDto {
                time: p.time,
                at_risk: p.at_risk,
                failures: p.failures,
                survival: p.survival,
                std_error: p.std_error,
                interval: p.interval.map(interval),
            })
            .collect(),
        median: curve.quantile(0.5),
        median_interval: MedianIntervalDto { lower, upper },
        restricted_mean: RestrictedMeanDto {
            until: mean.until,
            mean: mean.mean,
            std_error: mean.std_error,
            interval: mean.interval.map(interval),
        },
    })
}

pub(crate) fn cumulative_incidence_dto(
    times: &[f64],
    causes: &[Option<String>],
    confidence: Option<f64>,
) -> Result<CumulativeIncidenceDto, WireError> {
    let r = crate::survival::cumulative_incidence(times, causes, confidence.unwrap_or(0.95))
        .map_err(|e| match e {
            SurvivalError::NoObservations => WireError::empty_input("times"),
            e => refuse(e),
        })?;
    Ok(CumulativeIncidenceDto {
        suspensions: r.suspensions(),
        confidence: r.confidence(),
        longest_time: r.longest_time(),
        causes: r
            .causes()
            .iter()
            .map(|c| CauseIncidenceDto {
                cause: c.cause.clone(),
                events: c.events,
                points: c
                    .points
                    .iter()
                    .map(|p| IncidencePointDto {
                        time: p.time,
                        at_risk: p.at_risk,
                        events: p.events,
                        incidence: p.incidence,
                        std_error: p.std_error,
                        interval: p.interval.map(interval),
                    })
                    .collect(),
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_incidence_says_where_and_what_is_allowed() {
        let of = |t: &[f64], c: &[Option<&str>], level| {
            let c: Vec<_> = c.iter().map(|c| c.map(String::from)).collect();
            let e = cumulative_incidence_dto(t, &c, level).unwrap_err();
            (e.code, e.parameter.unwrap(), e.index)
        };
        assert_eq!(of(&[], &[], None), ("empty_input", "times".into(), None));
        assert_eq!(
            of(&[1.0, 2.0], &[None], None),
            ("dimension_mismatch", "causes".into(), None)
        );
        assert_eq!(
            of(&[1.0, -2.0], &[None, Some("a")], None),
            ("parameter_out_of_range", "times".into(), Some(1))
        );
        assert_eq!(
            of(&[1.0], &[None], Some(0.0)),
            ("parameter_out_of_range", "confidence".into(), None)
        );
    }

    #[test]
    fn refusals_say_where_and_what_is_allowed() {
        let site = |e: &WireError| (e.code, e.parameter.clone().unwrap(), e.index);
        let e = kaplan_meier_dto(&[], &[], None, None).unwrap_err();
        assert_eq!(
            site(&e),
            ("insufficient_data", "failure_times".into(), None)
        );
        let e = kaplan_meier_dto(&[1.0, -2.0], &[], None, None).unwrap_err();
        assert_eq!(
            site(&e),
            ("parameter_out_of_range", "failure_times".into(), Some(1))
        );
        assert!(e.details.contains(&("min", Detail::Num(0.0))), "{e:?}");
        let e = kaplan_meier_dto(&[1.0], &[f64::NAN], None, None).unwrap_err();
        assert_eq!(
            site(&e),
            ("value_not_finite", "suspension_times".into(), Some(0))
        );
        let e = kaplan_meier_dto(&[1.0], &[], Some(1.0), None).unwrap_err();
        assert_eq!(
            site(&e),
            ("parameter_out_of_range", "confidence".into(), None)
        );
        // Past the longest time the curve is unknown while a unit runs on.
        let e = kaplan_meier_dto(&[1.0], &[3.0], None, Some(4.0)).unwrap_err();
        assert_eq!(site(&e), ("parameter_out_of_range", "until".into(), None));
        assert!(e.details.contains(&("max", Detail::Num(3.0))), "{e:?}");
        assert!(
            e.details.contains(&("exclusive_min", Detail::Num(0.0))),
            "{e:?}"
        );
    }

    #[test]
    fn a_group_with_nothing_failed_is_answered() {
        let r = kaplan_meier_dto(&[], &[5.0, 9.0], None, None).unwrap();
        assert!(r.points.is_empty() && r.median.is_none());
        assert_eq!(
            (r.restricted_mean.until, r.restricted_mean.mean),
            (9.0, 9.0)
        );
        assert!(r.restricted_mean.interval.is_none());
    }
}
