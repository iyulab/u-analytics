//! Increments of a cumulative counter (`crate::counter`).

use super::*;
use crate::counter::{
    counter_increments, counter_stalls, counter_totals, CounterError, CounterIncrement,
    CounterOptions, Discontinuity, IncrementKind, StallOptions,
};

/// A reset or replacement the caller declares: when, the register's value
/// right after it, and (when read) the old register's last value.
#[derive(Deserialize, Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct DiscontinuityDto {
    pub(crate) time: f64,
    pub(crate) start: f64,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) last: Option<f64>,
}

/// The settings of a counter's increments; every one may be left out.
#[derive(Deserialize, Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterOptionsDto {
    /// The value at which the register returns to 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) modulus: Option<f64>,
    /// The most the counter can advance per unit of time.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) max_rate: Option<f64>,
    /// Resets and replacements, in time order.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) discontinuities: Vec<DiscontinuityDto>,
}

impl From<&CounterOptionsDto> for CounterOptions {
    fn from(o: &CounterOptionsDto) -> Self {
        CounterOptions {
            modulus: o.modulus,
            max_rate: o.max_rate,
            discontinuities: o
                .discontinuities
                .iter()
                .map(|d| Discontinuity {
                    time: d.time,
                    start: d.start,
                    last: d.last,
                })
                .collect(),
        }
    }
}

/// The settings of a search for stalls: those of the increments, and what a
/// pair without an increase is compared with.
#[derive(Deserialize, Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterStallOptionsDto {
    /// The value at which the register returns to 0.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) modulus: Option<f64>,
    /// The most the counter can advance per unit of time.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) max_rate: Option<f64>,
    /// Resets and replacements, in time order.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) discontinuities: Vec<DiscontinuityDto>,
    /// Comparable pairs taken on each side, a whole number >= 2. Omitted: 7.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) window: Option<Whole>,
    /// The number of pairs after which the counter's habits repeat, a whole
    /// number >= 2 (7 for daily readings with a weekly rhythm). Omitted: a
    /// pair is compared with its neighbours.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) cycle: Option<Whole>,
}

/// How much the counter advanced between two neighbouring readings.
#[derive(Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CounterIncrementDto {
    pub(crate) start: f64,
    pub(crate) end: f64,
    /// `null` when `kind` is `"unexplained"`.
    pub(crate) increase: Option<f64>,
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "\"normal\" | \"declared\" | \"wrap\" | \"unexplained\"")
    )]
    #[cfg_attr(all(test, feature = "wasm"), schemars(extend("enum" = ["normal", "declared", "wrap", "unexplained"])))]
    pub(crate) kind: &'static str,
}

impl From<CounterIncrement> for CounterIncrementDto {
    fn from(i: CounterIncrement) -> Self {
        CounterIncrementDto {
            start: i.start,
            end: i.end,
            increase: i.increase,
            kind: match i.kind {
                IncrementKind::Normal => "normal",
                IncrementKind::Declared => "declared",
                IncrementKind::Wrap => "wrap",
                IncrementKind::Unexplained => "unexplained",
            },
        }
    }
}

/// The increments that end in one interval `[start, end)`.
#[derive(Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
pub(crate) struct CounterTotalDto {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) increase: f64,
    pub(crate) pairs: usize,
    pub(crate) unexplained: usize,
}

/// A stretch in which a counter that usually advances did not, and the step
/// after it.
#[derive(Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct CounterStallDto {
    /// The position of the first pair without an increase: the pair of
    /// readings `first` and `first + 1`.
    pub(crate) first: usize,
    /// How many pairs in a row had none.
    pub(crate) pairs: usize,
    pub(crate) start: f64,
    pub(crate) end: f64,
    /// What the counter usually advances in that time.
    pub(crate) missing: f64,
    /// How much more than usual it advanced in the next pair; `null`
    /// without a next pair, or when that pair's increase is unknown.
    pub(crate) excess: Option<f64>,
    /// How much an advance over that time usually varies.
    pub(crate) spread: f64,
    /// The smaller of `missing` and `excess` in units of `spread`; `null`
    /// without an `excess` or with a `spread` of 0.
    pub(crate) score: Option<f64>,
}

fn refusal(e: CounterError) -> WireError {
    let message = e.to_string();
    match e {
        CounterError::LengthMismatch { times, values } => {
            WireError::new(code::DIMENSION_MISMATCH, None, message)
                .about("values")
                .with("expected", Detail::Num(times as f64))
                .with("got", Detail::Num(values as f64))
        }
        CounterError::TooFewReadings { got } => {
            // Readings, or interval edges: both need two.
            WireError::too_few("times", 2, got, message)
        }
        CounterError::NotFinite { parameter, index } => {
            WireError::new(code::VALUE_NOT_FINITE, index, message).about(parameter)
        }
        CounterError::Unordered { parameter, index } => {
            WireError::new(code::EVENTS_UNORDERED, Some(index), message).about(parameter)
        }
        CounterError::NotPositive { parameter, got } => {
            WireError::out_of_range(parameter, Bound::Open(0.0), Bound::Unbounded, got, message)
        }
        CounterError::OutsideModulus {
            parameter,
            index,
            got,
            modulus,
        } => {
            let mut e = WireError::out_of_range(
                parameter,
                Bound::Closed(0.0),
                Bound::Open(modulus),
                got,
                message,
            );
            e.index = Some(index);
            e
        }
        CounterError::OutsideReadings {
            index,
            got,
            first,
            last,
        } => {
            let mut e = WireError::out_of_range(
                "discontinuities.time",
                Bound::Open(first),
                Bound::Closed(last),
                got,
                message,
            );
            e.index = Some(index);
            e
        }
        CounterError::TooSmall {
            parameter,
            min,
            got,
        } => WireError::out_of_range(
            parameter,
            Bound::Closed(min as f64),
            Bound::Unbounded,
            got as f64,
            message,
        ),
        CounterError::TwoInOnePair { index } => {
            WireError::new(code::INVALID_OPTION, Some(index), message).about("discontinuities")
        }
    }
}

/// The C ABI's request for the increments: the readings and, flat beside
/// them, the settings.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterRequestDto {
    pub(crate) times: Vec<f64>,
    pub(crate) values: Vec<f64>,
    #[serde(default)]
    pub(crate) modulus: Option<f64>,
    #[serde(default)]
    pub(crate) max_rate: Option<f64>,
    #[serde(default)]
    pub(crate) discontinuities: Vec<DiscontinuityDto>,
}

/// The C ABI's request for the stalls: the increments' request and what a
/// pair is compared with.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterStallsRequestDto {
    pub(crate) times: Vec<f64>,
    pub(crate) values: Vec<f64>,
    #[serde(default)]
    pub(crate) modulus: Option<f64>,
    #[serde(default)]
    pub(crate) max_rate: Option<f64>,
    #[serde(default)]
    pub(crate) discontinuities: Vec<DiscontinuityDto>,
    #[serde(default)]
    pub(crate) window: Option<Whole>,
    #[serde(default)]
    pub(crate) cycle: Option<Whole>,
}

/// The C ABI's request for the totals: the increments' request and the
/// interval `edges`.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterTotalsRequestDto {
    pub(crate) times: Vec<f64>,
    pub(crate) values: Vec<f64>,
    pub(crate) edges: Vec<f64>,
    #[serde(default)]
    pub(crate) modulus: Option<f64>,
    #[serde(default)]
    pub(crate) max_rate: Option<f64>,
    #[serde(default)]
    pub(crate) discontinuities: Vec<DiscontinuityDto>,
}

#[cfg(feature = "ffi")]
pub(crate) fn options_of(
    modulus: Option<f64>,
    max_rate: Option<f64>,
    discontinuities: &[DiscontinuityDto],
) -> CounterOptionsDto {
    CounterOptionsDto {
        modulus,
        max_rate,
        discontinuities: discontinuities.to_vec(),
    }
}

pub(crate) fn increments_dto(
    times: &[f64],
    values: &[f64],
    options: &CounterOptionsDto,
) -> Result<Vec<CounterIncrementDto>, WireError> {
    counter_increments(times, values, &options.into())
        .map(|v| v.into_iter().map(Into::into).collect())
        .map_err(refusal)
}

pub(crate) fn stalls_dto(
    times: &[f64],
    values: &[f64],
    options: CounterStallOptionsDto,
) -> Result<Vec<CounterStallDto>, WireError> {
    let counter = CounterOptionsDto {
        modulus: options.modulus,
        max_rate: options.max_rate,
        discontinuities: options.discontinuities,
    };
    let increments = counter_increments(times, values, &(&counter).into()).map_err(refusal)?;
    // As sent, so that -1 is refused like 1: out of range.
    let whole = |parameter, value: Option<Whole>| -> Result<Option<usize>, WireError> {
        match value {
            Some(Whole(v)) => {
                chart_parameter(parameter, v, Bound::Closed(2.0), Bound::Unbounded)?;
                Ok(Some(Whole(v).count()))
            }
            None => Ok(None),
        }
    };
    let options = StallOptions {
        window: whole("window", options.window)?.unwrap_or(StallOptions::default().window),
        cycle: whole("cycle", options.cycle)?,
    };
    Ok(counter_stalls(&increments, &options)
        .map_err(refusal)?
        .into_iter()
        .map(|s| CounterStallDto {
            first: s.first,
            pairs: s.pairs,
            start: s.start,
            end: s.end,
            missing: s.missing,
            excess: s.excess,
            spread: s.spread,
            score: s.score,
        })
        .collect())
}

pub(crate) fn totals_dto(
    times: &[f64],
    values: &[f64],
    edges: &[f64],
    options: &CounterOptionsDto,
) -> Result<Vec<CounterTotalDto>, WireError> {
    let increments = counter_increments(times, values, &options.into()).map_err(refusal)?;
    let totals = counter_totals(&increments, edges).map_err(|e| match e {
        CounterError::TooFewReadings { got } => WireError::too_few(
            "edges",
            2,
            got,
            format!("at least 2 edges are needed for one interval, got {got}"),
        ),
        other => refusal(other),
    })?;
    Ok(totals
        .into_iter()
        .map(|t| CounterTotalDto {
            start: t.start,
            end: t.end,
            increase: t.increase,
            pairs: t.pairs,
            unexplained: t.unexplained,
        })
        .collect())
}
