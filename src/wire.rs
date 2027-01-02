//! The JSON wire contract shared by the C FFI and the WASM bindings.
//!
//! Both transports carry the *same* analyses, so they must carry the same
//! shapes. They did not: the X-bar/R chart answered `x_bar_cl` over the FFI and
//! `xbar_cl` over WASM, the P chart took `[inspected, defective]` over one and
//! `[defectives, size]` over the other, and only the WASM side reported point
//! indices, rule violations or an in-control verdict. A consumer moving between
//! the two rewrote its parsing; a consumer reading the P chart pair in the wrong
//! order got a plausible number that was wrong.
//!
//! The types and functions here are the single definition. A transport module is
//! a thin shell over them: it decodes its own input representation, calls one of
//! these, and encodes the result. Nothing in this module names `JsValue` or a raw
//! pointer, which is what lets both sides compile it.
//!
//! **Where the two shapes disagreed, the crate's own model decided.** The pair
//! order follows `PChart::add_sample(defectives, sample_size)`; the field names
//! follow the chart types; the richer per-point payload is kept because dropping
//! it would lose the index a caller needs to line a violation up with its input
//! row.

use serde::{Deserialize, Serialize};

mod capability;
#[cfg(all(test, feature = "wasm"))]
pub(crate) mod card_schema;
mod charts;
#[cfg(test)]
mod count_wire_tests;
pub(crate) mod counter;
#[cfg(test)]
mod counter_wire_tests;
mod counts;
mod detection;
mod distribution;
mod gage;
pub(crate) mod hotelling;
#[cfg(test)]
mod hotelling_contributions_wire;
#[cfg(test)]
mod hotelling_wire;
pub(crate) mod hypothesis;
#[cfg(test)]
mod input_error_tests;
#[cfg(test)]
mod kde_refusals;
pub(crate) mod point_process;
mod refusal;
mod relation;
pub(crate) mod reliability;
mod series;
pub(crate) mod short_run;
mod smoothing;
pub(crate) mod survival;
pub(crate) mod tolerance;
pub(crate) mod type1_gage;

pub(crate) use capability::*;
pub(crate) use charts::*;
pub(crate) use counts::*;
pub(crate) use detection::*;
pub(crate) use distribution::*;
pub(crate) use gage::*;
pub(crate) use refusal::*;
pub(crate) use relation::*;
pub(crate) use series::*;
pub(crate) use smoothing::*;
