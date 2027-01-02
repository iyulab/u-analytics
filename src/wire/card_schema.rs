//! Wire shapes JSON Schema cannot read off a Rust type (the engine card's
//! schemas; tests only).

use schemars::{Schema, SchemaGenerator};

fn names<T>(table: &[(&'static str, T)]) -> Schema {
    crate::engine_card::string_enum(table.iter().map(|(n, _)| *n))
}

fn or_null(schema: Schema) -> Schema {
    Schema::try_from(serde_json::json!({ "anyOf": [schema.to_value(), { "type": "null" }] }))
        .expect("an object is a schema")
}

pub(crate) fn adf_model(_: &mut SchemaGenerator) -> Schema {
    names(&super::hypothesis::ADF_MODELS)
}

pub(crate) fn kpss_model(_: &mut SchemaGenerator) -> Schema {
    names(&super::hypothesis::KPSS_MODELS)
}

pub(crate) fn kpss_lag_rule_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(crate::engine_card::string_enum(
        super::hypothesis::KPSS_LAG_RULES.iter().map(|(n, _)| *n),
    ))
}

pub(crate) fn capability_model_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(crate::engine_card::string_enum(
        super::CAPABILITY_MODELS.iter().copied(),
    ))
}

pub(crate) fn side(_: &mut SchemaGenerator) -> Schema {
    names(&super::SIDES)
}

pub(crate) fn side_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(names(&super::SIDES))
}

/// The side of an EWMA signal: one statistic, so never both.
pub(crate) fn one_side_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(names(&super::SIDES[1..]))
}

pub(crate) fn after_signal(_: &mut SchemaGenerator) -> Schema {
    names(&super::AFTER_SIGNAL)
}

pub(crate) fn pelt_cost(_: &mut SchemaGenerator) -> Schema {
    names(&super::PELT_COSTS)
}

pub(crate) fn smoothing_method(_: &mut SchemaGenerator) -> Schema {
    names(&super::SMOOTHING_METHODS)
}

/// `crossing.of`.
pub(crate) fn passage_of(_: &mut SchemaGenerator) -> Schema {
    names(&super::PASSAGES)
}

pub(crate) fn smoothing_trend(_: &mut SchemaGenerator) -> Schema {
    names(&super::TRENDS)
}

/// `exponential_smoothing`'s optional `trend`.
pub(crate) fn smoothing_trend_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(names(&super::TRENDS))
}

/// `exponential_smoothing`'s optional `seasonality`.
pub(crate) fn seasonality_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(names(&super::SEASONALITIES))
}

pub(crate) fn correlation_method(_: &mut SchemaGenerator) -> Schema {
    names(&super::CORRELATION_METHODS)
}

/// `correlation_matrix`'s optional `method`.
pub(crate) fn correlation_method_or_null(_: &mut SchemaGenerator) -> Schema {
    or_null(names(&super::CORRELATION_METHODS))
}

pub(crate) fn interval_method(_: &mut SchemaGenerator) -> Schema {
    crate::engine_card::string_enum(super::reliability::INTERVAL_METHODS)
}

/// A PELT penalty: `"bic"` or a number.
pub(crate) fn penalty(_: &mut SchemaGenerator) -> Schema {
    schemars::json_schema!({
        "anyOf": [{ "type": "string", "enum": ["bic"] }, { "type": "number" }]
    })
}
