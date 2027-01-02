//! Refusals: the reasons, their fields, and the readers that find where a request went wrong.

use super::*;

/// The value `table` gives `name`, or `unknown_option` at `parameter` listing
/// the table's names -- the parser and its refusal read one list.
pub(crate) fn named<T: Copy>(
    parameter: &'static str,
    name: &str,
    table: &[(&'static str, T)],
) -> Result<T, WireError> {
    table
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            let expected: Vec<&'static str> = table.iter().map(|(n, _)| *n).collect();
            WireError::unknown_option(parameter, name, &expected)
        })
}

/// Refuses an `options` object that is not an object, or holds a field the
/// function does not take.
#[cfg(feature = "wasm")]
pub(crate) fn check_option_keys(
    options: &serde_json::Value,
    allowed: &[&'static str],
) -> Result<(), WireError> {
    let malformed = |at: &str, message: String| {
        Err(WireError::new(code::MALFORMED_INPUT, None, message).about(at.to_string()))
    };
    if options.is_null() {
        return Ok(());
    }
    let Some(map) = options.as_object() else {
        return malformed("options", "options: expected an object".to_string());
    };
    match map.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(key) => {
            let names: Vec<String> = allowed.iter().map(|n| format!("`{n}`")).collect();
            malformed(
                key,
                format!(
                    "options: {key}: unknown field `{key}`, expected {}",
                    names.join(" or ")
                ),
            )
        }
        None => Ok(()),
    }
}

/// A refused input, in the one shape every transport reports.
///
/// A consumer with a data grid has to tell its user *which* row to fix and
/// *why*, in its own words. Free text carries neither in a form a program can
/// use -- and a count that failed to deserialize carried no row at all -- so
/// every consumer ended up re-validating the rules the crate already enforces.
/// `code` is stable across releases; `message` is for people and may change.
#[derive(Serialize, Debug, Clone, PartialEq)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WireError {
    /// Stable, machine-readable reason: the name of [`Self::reason`].
    pub(crate) code: &'static str,
    /// The reason as the table names it -- the refusal's declared fields.
    #[serde(skip)]
    #[cfg_attr(feature = "wasm", tsify(skip))]
    pub(crate) reason: Code,
    /// Position of the offending element in its input array, when there is one.
    pub(crate) index: Option<usize>,
    /// Name of the offending *option*, when the refusal is about one.
    ///
    /// `index` says where in the data; this says which knob. Without it the
    /// name lives only in `message`, which is the one field documented as free
    /// to change -- so a consumer wanting to point at the setting has to parse
    /// prose, or re-derive the rule itself.
    pub(crate) parameter: Option<std::borrow::Cow<'static, str>>,
    /// Human-readable description.
    pub(crate) message: String,
    /// The values behind the reason, by name: `min` / `max` (inclusive
    /// bounds, `null` on an unbounded or open side), `exclusive_min` /
    /// `exclusive_max` (only on an open side) and `got` for a value out of
    /// range, `got` and `expected`
    /// for an unknown option name, `min` and `got` for too few values. Set
    /// as properties next to `code` on the WebAssembly `Error`, and as keys
    /// next to `code` in the C error body.
    #[serde(skip)]
    pub(crate) details: Vec<(&'static str, Detail)>,
}

/// A value carried in [`WireError::details`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Detail {
    Num(f64),
    Text(String),
    List(Vec<&'static str>),
    Null,
}

impl Detail {
    /// The value as JSON — the C error body's rendering.
    #[cfg(feature = "ffi")]
    pub(crate) fn to_json(&self) -> serde_json::Value {
        match self {
            Detail::Num(n) => serde_json::json!(n),
            Detail::Text(s) => serde_json::json!(s),
            Detail::List(v) => serde_json::json!(v),
            Detail::Null => serde_json::Value::Null,
        }
    }
}

/// One end of the range a number must fall in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Bound {
    /// The bound itself is accepted: sent as `min` / `max`.
    Closed(f64),
    /// The bound itself is refused: sent as `exclusive_min` / `exclusive_max`,
    /// with `min` / `max` `null`.
    Open(f64),
    /// No limit on this side: `min` / `max` `null`.
    Unbounded,
}

impl Bound {
    /// The end a public error type states as an inclusive / exclusive pair.
    pub(crate) fn from_pair(inclusive: Option<f64>, exclusive: Option<f64>) -> Self {
        match (inclusive, exclusive) {
            (Some(v), _) => Bound::Closed(v),
            (None, Some(v)) => Bound::Open(v),
            (None, None) => Bound::Unbounded,
        }
    }
}

/// Whether `v` lies in `low`..`high` (a NaN never does).
pub(crate) fn within(v: f64, low: Bound, high: Bound) -> bool {
    let above = match low {
        Bound::Closed(b) => v >= b,
        Bound::Open(b) => v > b,
        Bound::Unbounded => !v.is_nan(),
    };
    let below = match high {
        Bound::Closed(b) => v <= b,
        Bound::Open(b) => v < b,
        Bound::Unbounded => !v.is_nan(),
    };
    above && below
}

/// The range in words, for a message: `> 0`, `>= 0`, `in (0, 1]`.
pub(crate) fn describe(low: Bound, high: Bound) -> String {
    match (low, high) {
        (Bound::Unbounded, Bound::Unbounded) => "a finite number".to_owned(),
        (Bound::Closed(a), Bound::Unbounded) => format!(">= {a}"),
        (Bound::Open(a), Bound::Unbounded) => format!("> {a}"),
        (Bound::Unbounded, Bound::Closed(b)) => format!("<= {b}"),
        (Bound::Unbounded, Bound::Open(b)) => format!("< {b}"),
        (low, high) => {
            let (l, a) = match low {
                Bound::Closed(a) => ('[', a),
                Bound::Open(a) => ('(', a),
                Bound::Unbounded => unreachable!("matched above"),
            };
            let (h, b) = match high {
                Bound::Closed(b) => (']', b),
                Bound::Open(b) => (')', b),
                Bound::Unbounded => unreachable!("matched above"),
            };
            format!("in {l}{a}, {b}{h}")
        }
    }
}

/// A whole number as the caller sent it: any JSON integer, or a float with no
/// fractional part (`3.0`).
///
/// Count options are read as this rather than as `usize`. An unsigned type
/// refuses `-1` while deserializing -- as a shape error, before the range
/// check that refuses `0` or `1` for the same option ever runs -- so two
/// values wrong for the same reason left by different doors. A fraction is
/// still refused while deserializing (`malformed_input` at its path, "expected
/// a whole number"): whether a value is whole is a matter of its type, whether
/// it is in range a matter of its value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Whole(pub(crate) f64);

/// On the wire a [`Whole`] is a whole number -- its range is the field's to
/// check.
#[cfg(all(test, feature = "wasm"))]
impl schemars::JsonSchema for Whole {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Whole".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "integer" })
    }
}

impl Whole {
    /// The value as a count, once a range check has accepted it as `>= 0`.
    pub(crate) fn count(self) -> usize {
        debug_assert!(self.0 >= 0.0, "a count is checked non-negative first");
        // Saturates above `usize::MAX`, which no range a count option has
        // reaches.
        self.0 as usize
    }
}

impl From<usize> for Whole {
    fn from(n: usize) -> Self {
        Whole(n as f64)
    }
}

impl<'de> Deserialize<'de> for Whole {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = Whole;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a whole number")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Whole, E> {
                Ok(Whole(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Whole, E> {
                Ok(Whole(v as f64))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Whole, E> {
                if v.is_finite() && v.fract() == 0.0 {
                    Ok(Whole(v))
                } else {
                    Err(E::invalid_type(serde::de::Unexpected::Float(v), &self))
                }
            }
        }
        deserializer.deserialize_f64(Visitor)
    }
}

/// What an argument is to the request, which decides how a refusal names a
/// place inside it. Every reason names one place the same way.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
pub(crate) enum Arg {
    /// An object whose fields are the request's own: a place is named from the
    /// field down (`jobs[0].id`).
    Request(&'static str),
    /// One part of the request -- an array, a record beside the others: a place
    /// is named from the argument down (`design[1]`, `reference.m`).
    Part(&'static str),
}

impl Arg {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Arg::Request(name) | Arg::Part(name) => name,
        }
    }

    /// What the path to a place inside the argument starts from.
    pub(crate) fn root(self) -> &'static str {
        match self {
            Arg::Request(_) => "",
            Arg::Part(name) => name,
        }
    }
}

/// The name of the field `key` of the object at `path`.
pub(crate) fn field_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

/// Where in the argument `arg` a request stopped deserializing (both
/// transports read requests through `serde_path_to_error`), as the
/// refusal reports it: the field (`design[1]`, `points[0].y`) and, when the
/// failure sits in an array, its position there -- the same `parameter` /
/// `index` a number array read element by element reports. Without it a
/// `null` three levels down was "invalid type: null, expected f64" with no
/// way to say which row (the gap `read_numbers` closed for bare arrays).
pub(crate) fn failure_site(arg: Arg, path: &serde_path_to_error::Path) -> (String, Option<usize>) {
    use serde_path_to_error::Segment;
    let segments: Vec<&Segment> = path.iter().collect();
    let index = segments.iter().rev().find_map(|s| match s {
        Segment::Seq { index } => Some(*index),
        _ => None,
    });
    // A trailing `[i]` is the index, not part of the name.
    let named = match segments.last() {
        Some(Segment::Seq { .. }) => &segments[..segments.len() - 1],
        _ => &segments[..],
    };
    let mut name = arg.root().to_string();
    for segment in named {
        match segment {
            Segment::Seq { index } => name.push_str(&format!("[{index}]")),
            Segment::Map { key } | Segment::Enum { variant: key } => {
                name = field_path(&name, key);
            }
            Segment::Unknown => name.push_str(".?"),
        }
    }
    // A failure at the root (a missing field) is named by the argument itself.
    if name.is_empty() {
        name.push_str(arg.name());
    }
    (name, index)
}

/// A refusal reason: the `code` a refusal carries (the WebAssembly `Error`'s,
/// the C error body's) and the fields that can
/// stand beside it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct RefusalCode {
    pub(crate) code: String,
    pub(crate) fields: Vec<String>,
}

/// A violation a checker reports. This package has no checker; the type is
/// here so every engine's [`Codes`] has one shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct ViolationCode {
    pub(crate) code: String,
    pub(crate) fields: Vec<String>,
    pub(crate) checkers: Vec<String>,
}

/// What this package can answer with besides a result: every refusal
/// `code`, and no violations -- it has no checker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct Codes {
    pub(crate) refusals: Vec<RefusalCode>,
    pub(crate) violations: Vec<ViolationCode>,
}

pub(crate) fn code_catalog() -> Codes {
    Codes {
        refusals: Code::ALL
            .into_iter()
            .map(|c| RefusalCode {
                code: c.name().to_string(),
                fields: c.fields().iter().map(|f| f.to_string()).collect(),
            })
            .collect(),
        violations: vec![],
    }
}

/// Every reason the crate's transports refuse with: the stable `code` a
/// refusal carries, and the fields that can stand beside it. A [`WireError`]
/// holds one of these (named through [`code`]), so the published list
/// ([`Code::ALL`]) is the list the crate refuses from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Code {
    InvalidInput,
    DegenerateData,
    MalformedInput,
    CountNotWhole,
    SampleSizeNotWhole,
    DefectivesExceedSample,
    UnitsNotPositive,
    ValueNotFinite,
    InsufficientData,
    ParameterOutOfRange,
    EmptyInput,
    NonPositiveData,
    NoSpecification,
    InvalidOption,
    DimensionMismatch,
    UnknownOption,
    EventsUnordered,
    EventAfterEnd,
    /// The package failed, not the input.
    Internal,
}

impl Code {
    pub(crate) const ALL: [Code; 19] = [
        Code::InvalidInput,
        Code::DegenerateData,
        Code::MalformedInput,
        Code::CountNotWhole,
        Code::SampleSizeNotWhole,
        Code::DefectivesExceedSample,
        Code::UnitsNotPositive,
        Code::ValueNotFinite,
        Code::InsufficientData,
        Code::ParameterOutOfRange,
        Code::EmptyInput,
        Code::NonPositiveData,
        Code::NoSpecification,
        Code::InvalidOption,
        Code::DimensionMismatch,
        Code::UnknownOption,
        Code::EventsUnordered,
        Code::EventAfterEnd,
        Code::Internal,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Code::InvalidInput => "invalid_input",
            Code::DegenerateData => "degenerate_data",
            Code::MalformedInput => "malformed_input",
            Code::CountNotWhole => "count_not_whole",
            Code::SampleSizeNotWhole => "sample_size_not_whole",
            Code::DefectivesExceedSample => "defectives_exceed_sample",
            Code::UnitsNotPositive => "units_not_positive",
            Code::ValueNotFinite => "value_not_finite",
            Code::InsufficientData => "insufficient_data",
            Code::ParameterOutOfRange => "parameter_out_of_range",
            Code::EmptyInput => "empty_input",
            Code::NonPositiveData => "non_positive_data",
            Code::NoSpecification => "no_specification",
            Code::InvalidOption => "invalid_option",
            Code::DimensionMismatch => "dimension_mismatch",
            Code::UnknownOption => "unknown_option",
            Code::EventsUnordered => "events_unordered",
            Code::EventAfterEnd => "event_after_end",
            Code::Internal => "internal",
        }
    }

    /// The fields a refusal with this code can carry besides `code` and
    /// `message` (`index` and `parameter` are always there, `null` when they
    /// do not apply).
    pub(crate) fn fields(self) -> &'static [&'static str] {
        match self {
            Code::InvalidInput => &["index", "parameter"],
            Code::DegenerateData => &["index", "parameter"],
            Code::MalformedInput => &["index", "parameter"],
            Code::CountNotWhole => &["index", "parameter"],
            Code::SampleSizeNotWhole => &["index", "parameter"],
            Code::DefectivesExceedSample => &["index", "parameter"],
            Code::UnitsNotPositive => &["index", "parameter"],
            Code::ValueNotFinite => &["index", "parameter"],
            Code::InsufficientData => &["index", "parameter", "min", "got"],
            Code::ParameterOutOfRange => &[
                "index",
                "parameter",
                "min",
                "max",
                "exclusive_min",
                "exclusive_max",
                "got",
            ],
            Code::EmptyInput => &["index", "parameter"],
            Code::NonPositiveData => &["index", "parameter", "got"],
            Code::NoSpecification => &["index", "parameter", "expected"],
            Code::InvalidOption => &["index", "parameter"],
            Code::DimensionMismatch => &["index", "parameter", "expected", "got"],
            Code::UnknownOption => &["index", "parameter", "got", "expected"],
            Code::EventsUnordered => &["index", "parameter"],
            Code::EventAfterEnd => &["index", "parameter"],
            Code::Internal => &["index", "parameter"],
        }
    }
}

impl PartialEq<&str> for Code {
    fn eq(&self, other: &&str) -> bool {
        self.name() == *other
    }
}

impl PartialEq<Code> for &str {
    fn eq(&self, other: &Code) -> bool {
        *self == other.name()
    }
}

/// The codes by their constant names, as the transports and their tests name
/// them.
pub(crate) mod code {
    /// Any refusal without a more specific code.
    pub(crate) const INVALID_INPUT: super::Code = super::Code::InvalidInput;
    /// The data lack the variation or information the statistic needs: every
    /// value the same, a singular regression, a table margin of 0.
    pub(crate) const DEGENERATE_DATA: super::Code = super::Code::DegenerateData;
    /// The input is not the shape the function takes (not an array, a pair
    /// with the wrong arity, a value of the wrong type).
    pub(crate) const MALFORMED_INPUT: super::Code = super::Code::MalformedInput;
    /// A count that is not a whole number >= 0.
    pub(crate) const COUNT_NOT_WHOLE: super::Code = super::Code::CountNotWhole;
    /// A sample size that is not a whole number >= 1.
    ///
    /// One code for the whole field, not one per way of being wrong: a size of
    /// `0`, `-3`, `10.5` or a NaN are the same mistake to whoever typed the row,
    /// and splitting them made `code` insufficient on its own -- the consumer
    /// had to read `message` to learn whether a `count_not_whole` was about the
    /// defectives or the size beside them.
    pub(crate) const SAMPLE_SIZE_NOT_WHOLE: super::Code = super::Code::SampleSizeNotWhole;
    /// More defectives than the sample has items.
    pub(crate) const DEFECTIVES_EXCEED_SAMPLE: super::Code = super::Code::DefectivesExceedSample;
    /// Units inspected that are not a positive, finite number.
    pub(crate) const UNITS_NOT_POSITIVE: super::Code = super::Code::UnitsNotPositive;
    /// A NaN or an infinity where a measurement belongs.
    pub(crate) const VALUE_NOT_FINITE: super::Code = super::Code::ValueNotFinite;
    /// Fewer samples than the chart needs.
    pub(crate) const INSUFFICIENT_DATA: super::Code = super::Code::InsufficientData;
    /// A value outside its domain -- an option, a Phase I standard, a subgroup
    /// size the factor tables do not cover, an array element. `parameter`
    /// names which, `min` / `max` / `exclusive_*` the domain, `got` the value.
    pub(crate) const PARAMETER_OUT_OF_RANGE: super::Code = super::Code::ParameterOutOfRange;
    /// An argument with nothing in it.
    pub(crate) const EMPTY_INPUT: super::Code = super::Code::EmptyInput;
    /// A value that must be `> 0` is not (Box-Cox data, failure times).
    pub(crate) const NON_POSITIVE_DATA: super::Code = super::Code::NonPositiveData;
    /// A capability index with neither specification limit: there is nothing
    /// to measure the spread against. `expected` lists the two options.
    pub(crate) const NO_SPECIFICATION: super::Code = super::Code::NoSpecification;
    /// A setting refused for a reason a range cannot state (`[lo, hi]` with
    /// `lo >= hi`).
    pub(crate) const INVALID_OPTION: super::Code = super::Code::InvalidOption;
    /// Arrays that must have the same length do not.
    pub(crate) const DIMENSION_MISMATCH: super::Code = super::Code::DimensionMismatch;
    /// An option given a name the function does not know. `parameter` names it.
    pub(crate) const UNKNOWN_OPTION: super::Code = super::Code::UnknownOption;
    /// Event times that go backwards.
    pub(crate) const EVENTS_UNORDERED: super::Code = super::Code::EventsUnordered;
    /// An event time after the end of observation.
    pub(crate) const EVENT_AFTER_END: super::Code = super::Code::EventAfterEnd;
    /// The package failed, not the input: a result it could not hand back.
    pub(crate) const INTERNAL: super::Code = super::Code::Internal;
}

impl WireError {
    pub(crate) fn new(code: Code, index: Option<usize>, message: impl Into<String>) -> Self {
        WireError {
            code: code.name(),
            reason: code,
            index,
            parameter: None,
            message: message.into(),
            details: Vec::new(),
        }
    }

    /// Adds one of the values behind the reason.
    pub(crate) fn with(mut self, key: &'static str, value: Detail) -> Self {
        debug_assert!(
            self.reason.fields().contains(&key),
            "{} refusal with an undeclared field: {key}",
            self.code
        );
        self.details.push((key, value));
        self
    }

    /// An option given a name the function does not know: `parameter`, `got`
    /// and the names it does know as `expected`.
    pub(crate) fn unknown_option(
        parameter: &'static str,
        got: &str,
        expected: &[&'static str],
    ) -> Self {
        Self::new(
            code::UNKNOWN_OPTION,
            None,
            format!(
                "{parameter}: unknown name {got:?}; expected one of {}",
                expected.join(", ")
            ),
        )
        .about(parameter)
        .with("got", Detail::Text(got.to_string()))
        .with("expected", Detail::List(expected.to_vec()))
    }

    /// A number outside the range `low`..`high`. `min` and `max` are always
    /// sent -- the bound when that end is closed, `null` otherwise -- and an
    /// open end adds `exclusive_min` / `exclusive_max`.
    pub(crate) fn out_of_range(
        parameter: impl Into<std::borrow::Cow<'static, str>>,
        low: Bound,
        high: Bound,
        got: f64,
        message: impl Into<String>,
    ) -> Self {
        let mut e = Self::new(code::PARAMETER_OUT_OF_RANGE, None, message).about(parameter);
        for (closed, open, end) in [
            ("min", "exclusive_min", low),
            ("max", "exclusive_max", high),
        ] {
            match end {
                Bound::Closed(v) => e = e.with(closed, Detail::Num(v)),
                Bound::Open(v) => e = e.with(closed, Detail::Null).with(open, Detail::Num(v)),
                Bound::Unbounded => e = e.with(closed, Detail::Null),
            }
        }
        e.with("got", Detail::Num(got))
    }

    /// Fewer values than needed: `parameter`, `min` and `got`.
    pub(crate) fn too_few(
        parameter: impl Into<std::borrow::Cow<'static, str>>,
        min: usize,
        got: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::new(code::INSUFFICIENT_DATA, None, message)
            .about(parameter)
            .with("min", Detail::Num(min as f64))
            .with("got", Detail::Num(got as f64))
    }

    /// An argument with nothing in it.
    pub(crate) fn empty_input(parameter: &'static str) -> Self {
        Self::new(
            code::EMPTY_INPUT,
            None,
            format!("{parameter} must not be empty"),
        )
        .about(parameter)
    }

    /// Names the option a refusal is about, alongside its code.
    pub(crate) fn about(mut self, parameter: impl Into<std::borrow::Cow<'static, str>>) -> Self {
        self.parameter = Some(parameter.into());
        self
    }

    /// A refusal without a more specific code.
    pub(crate) fn invalid_input(message: impl Into<String>) -> Self {
        Self::new(code::INVALID_INPUT, None, message)
    }

    /// Data without the variation or information the statistic needs.
    pub(crate) fn degenerate_data(message: impl Into<String>) -> Self {
        Self::new(code::DEGENERATE_DATA, None, message)
    }

    /// Too few samples, with the message naming how many are needed.
    pub(crate) fn insufficient_data(message: impl Into<String>) -> Self {
        Self::new(code::INSUFFICIENT_DATA, None, message)
    }

    /// A chart's refusal of one element, placed at `label[index]`, or of the
    /// input as a whole when `index` is `None`.
    pub(crate) fn chart(
        label: &str,
        index: Option<usize>,
        error: &crate::spc::ControlChartError,
    ) -> Self {
        let message = match index {
            Some(i) => format!("{label}[{i}]: {error}"),
            None => error.to_string(),
        };
        use crate::spc::ControlChartError as E;
        let mut wire = match error {
            // The domain error names the parameter and carries the domain; the
            // wire record should not make a consumer read either back out of
            // the message.
            E::InvalidStandard {
                parameter,
                got,
                min,
                exclusive_min,
                max,
                exclusive_max,
                ..
            } => Self::out_of_range(
                *parameter,
                Bound::from_pair(*min, *exclusive_min),
                Bound::from_pair(*max, *exclusive_max),
                *got,
                message,
            ),
            // The size is the width of the subgroups given.
            E::SubgroupSizeOutOfRange { got, min, max } => Self::out_of_range(
                label.to_string(),
                Bound::Closed(*min as f64),
                Bound::Closed(*max as f64),
                *got as f64,
                message,
            ),
            // Same reason as every other pair of lengths that must agree.
            E::SampleLengthMismatch { expected, got } => {
                Self::new(code::DIMENSION_MISMATCH, index, message)
                    .about(label.to_string())
                    .with("expected", Detail::Num(*expected as f64))
                    .with("got", Detail::Num(*got as f64))
            }
            _ => Self::new(chart_error_code(error), index, message),
        };
        wire.index = index;
        wire
    }

    /// A whole-slice chart's refusal.
    pub(crate) fn chart_input(label: &str, error: &crate::spc::ChartInputError) -> Self {
        use crate::spc::ChartInputError;
        match error {
            ChartInputError::Sample { index, error } => Self::chart(label, Some(*index), error),
            ChartInputError::TooFewSamples { min, got } => {
                Self::new(code::INSUFFICIENT_DATA, None, format!("{label}: {error}"))
                    .about(label.to_string())
                    .with("min", Detail::Num(*min as f64))
                    .with("got", Detail::Num(*got as f64))
            }
            ChartInputError::Standard(error) => Self::chart(label, None, error),
            ChartInputError::TooFewInspections { index, min, got } => Self::new(
                code::INSUFFICIENT_DATA,
                Some(*index),
                format!("{label}: {error}"),
            )
            .about(label.to_string())
            .with("min", Detail::Num(*min as f64))
            .with("got", Detail::Num(*got as f64)),
            ChartInputError::NoVariation => {
                Self::degenerate_data(format!("{label}: {error}")).about(label.to_string())
            }
        }
    }
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for WireError {
    fn from(message: String) -> Self {
        Self::invalid_input(message)
    }
}

impl From<&String> for WireError {
    fn from(message: &String) -> Self {
        Self::invalid_input(message.as_str())
    }
}

impl From<&WireError> for WireError {
    fn from(error: &WireError) -> Self {
        error.clone()
    }
}

impl From<&str> for WireError {
    fn from(message: &str) -> Self {
        Self::invalid_input(message)
    }
}

/// `values` with at least `min` entries, or `insufficient_data` naming both.
pub(crate) fn at_least(
    values: Vec<f64>,
    min: usize,
    param: &'static str,
) -> Result<Vec<f64>, WireError> {
    if values.len() >= min {
        Ok(values)
    } else {
        let got = values.len();
        Err(WireError::too_few(
            param,
            min,
            got,
            format!("{param}: at least {min} values are needed, got {got}"),
        ))
    }
}

/// The first value outside `low`..`high`, as `parameter_out_of_range` at its
/// index with the bounds and the value.
pub(crate) fn each_within(
    values: &[f64],
    param: &'static str,
    low: Bound,
    high: Bound,
) -> Result<(), WireError> {
    match values.iter().position(|&v| !within(v, low, high)) {
        Some(i) => {
            let got = values[i];
            let mut e = WireError::out_of_range(
                param,
                low,
                high,
                got,
                format!("{param}[{i}]: must be {}, got {got}", describe(low, high)),
            );
            e.index = Some(i);
            Err(e)
        }
        None => Ok(()),
    }
}
