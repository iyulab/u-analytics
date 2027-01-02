//! FFI module for u-analytics — JSON-in/JSON-out pattern
//!
//! Error codes:
//!   0 = OK
//!  -1 = null pointer input
//!  -2 = JSON parse error
//!  -3 = computation error
//!  -4 = internal panic
//!
//! All FFI entry points are wrapped in `catch_unwind` to prevent panic propagation.

#[cfg(feature = "ffi")]
use std::ffi::{CStr, CString};
#[cfg(feature = "ffi")]
use std::panic;

#[cfg(feature = "ffi")]
use serde::{Deserialize, Serialize};

// ── Helpers ──────────────────────────────────────────────────

#[cfg(feature = "ffi")]
unsafe fn read_json(ptr: *const libc::c_char) -> Result<String, i32> {
    if ptr.is_null() {
        return Err(-1);
    }
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map(|s| s.to_string()).map_err(|_| -2)
}

#[cfg(feature = "ffi")]
fn write_json<T: Serialize>(result_ptr: *mut *mut libc::c_char, value: &T) -> i32 {
    if result_ptr.is_null() {
        return -1;
    }
    #[cfg(test)]
    crate::finite_out::assert_finite(value);
    match serde_json::to_string(value) {
        Ok(json) => match CString::new(json) {
            Ok(cstr) => {
                unsafe { *result_ptr = cstr.into_raw() };
                0
            }
            Err(_) => -3,
        },
        Err(_) => -3,
    }
}

/// Status for a request whose JSON could not be read into the expected shape.
#[cfg(feature = "ffi")]
const ERR_PARSE: i32 = -2;

/// Status for a well-formed request the computation rejected.
#[cfg(feature = "ffi")]
const ERR_COMPUTE: i32 = -3;

/// Writes `{"error": message, "code": code, "index": index}` and returns
/// `status`.
///
/// `error` keeps the human-readable text the body has always carried; `code`
/// (stable) and `index` (the offending array position, or `null`) are the
/// shape every transport reports -- see [`crate::wire::WireError`].
///
/// The status is the caller's to choose and is returned as given: the error
/// body is a diagnostic, not a result, so writing it successfully must not
/// turn the call into a success.
#[cfg(feature = "ffi")]
fn write_error(
    result_ptr: *mut *mut libc::c_char,
    status: i32,
    error: impl Into<crate::wire::WireError>,
) -> i32 {
    let e = error.into();
    let mut err = serde_json::json!({
        "error": e.message, "code": e.code, "index": e.index, "parameter": e.parameter,
    });
    for (key, value) in &e.details {
        err[*key] = value.to_json();
    }
    match write_json(result_ptr, &err) {
        0 => status,
        write_failure => write_failure,
    }
}

/// Parses a request body, reporting a malformed one under [`ERR_PARSE`].
///
/// A body that is valid JSON but the wrong shape names where it went wrong
/// -- `parameter` the field (`max_lags`, `signals[1]`), `index` the array
/// position -- as the WebAssembly binding does for the same request.
#[cfg(feature = "ffi")]
fn parse_request<T: serde::de::DeserializeOwned>(
    json: &str,
    result_ptr: *mut *mut libc::c_char,
) -> Result<T, i32> {
    let refuse = |message: String, site: Option<(String, Option<usize>)>| {
        let mut error =
            crate::wire::WireError::new(crate::wire::code::MALFORMED_INPUT, None, message);
        if let Some((parameter, index)) = site {
            error.index = index;
            error = error.about(parameter);
        }
        write_error(result_ptr, ERR_PARSE, error)
    };
    let mut de = serde_json::Deserializer::from_str(json);
    match serde_path_to_error::deserialize(crate::objects_only::ObjectsOnly(&mut de)) {
        Ok(value) => match de.end() {
            Ok(()) => Ok(value),
            Err(e) => Err(refuse(format!("Invalid JSON: {e}"), None)),
        },
        Err(e) => {
            // A value of the wrong type or range names where it sits. The
            // request is an object, so the site is named from its first field
            // down; there is no argument name to prefix. Text that is not
            // JSON, and a failure at the root (a missing field), have none.
            let site = (e.inner().is_data() && e.path().iter().next().is_some())
                .then(|| crate::wire::failure_site(crate::wire::Arg::Request(""), e.path()));
            Err(refuse(format!("Invalid JSON: {e}"), site))
        }
    }
}

/// Wraps an FFI body in `catch_unwind`, initializing `result_ptr` to null.
#[cfg(feature = "ffi")]
fn ffi_catch(
    result_ptr: *mut *mut libc::c_char,
    f: impl FnOnce() -> i32 + panic::UnwindSafe,
) -> i32 {
    if !result_ptr.is_null() {
        unsafe { *result_ptr = std::ptr::null_mut() };
    }
    match panic::catch_unwind(f) {
        Ok(code) => code,
        // A panic is the library's fault: `internal`, not the `invalid_input`
        // a bare message would be read as.
        Err(_) => write_error(
            result_ptr,
            -4,
            crate::wire::WireError::new(crate::wire::code::INTERNAL, None, "internal panic"),
        ),
    }
}

// ── SPC: X-bar/R Chart ──────────────────────────────────────

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpcChartRequest {
    subgroups: Vec<Vec<f64>>,
    /// Which run tests to apply, as the WASM binding's optional second
    /// argument takes them: a named set (`"rules": "western_electric"`) or the
    /// tests spelt out (`"rules": ["BeyondLimits", ...]`). Absent means
    /// `"shewhart"`, the 3-sigma test alone.
    #[serde(default)]
    rules: Option<serde_json::Value>,
    /// The within sigma fixed by an earlier (Phase I) study, greater than 0:
    /// the limits are then built on it rather than on the subgroups' own
    /// spread (see the WASM binding's `sigma` option). Absent: estimated.
    #[serde(default)]
    sigma: Option<f64>,
}

/// SPC X-bar/R control chart.
///
/// A thin adapter over [`crate::spc::XBarRChart`]: the supported subgroup
/// sizes, the factor tables and the arithmetic are all the crate's. This entry
/// point used to carry its own copy of each, which stayed at n <= 10 with
/// three-decimal constants after the crate had moved on.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_xbar_r_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: SpcChartRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::xbar_r_dto(req.subgroups, rules, req.sigma) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── SPC: X-bar/S · I-MR · run rules ─────────────────────────

/// Request for the individual-observations charts and the run-rule engine.
/// `values` is the series in order; `rules` is the optional run-test list,
/// exactly as `uanalytics_xbar_r_chart` takes it.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ValuesRequest {
    values: Vec<f64>,
    #[serde(default)]
    rules: Option<serde_json::Value>,
    /// As for `SpcChartRequest`; read by the I-MR chart only.
    #[serde(default)]
    sigma: Option<f64>,
}

/// Request for `uanalytics_run_rules`: a series, one set of limits, and the
/// optional run-test list.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunRulesRequest {
    values: Vec<f64>,
    limits: crate::wire::LimitsInputDto,
    #[serde(default)]
    rules: Option<serde_json::Value>,
}

#[cfg(feature = "ffi")]
fn rules_of(
    rules: Option<serde_json::Value>,
) -> Result<crate::spc::RuleSet, crate::wire::WireError> {
    crate::wire::rules_from_json(rules.map(|r| serde_json::json!({ "rules": r })))
}

/// SPC X-bar/S control chart -- the same request as `uanalytics_xbar_r_chart`
/// and the same response shape with `s_*` limits in place of `r_*`. Returns
/// `sigma_hat` (`S-bar / c4`) for `uanalytics_process_capability`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_xbar_s_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: SpcChartRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::xbar_s_dto(req.subgroups, rules, req.sigma) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// SPC Individual / Moving-Range chart for a series of single observations.
/// Returns `sigma_hat` (`MR-bar / d2(2)`) -- the short-term sigma that
/// `uanalytics_process_capability` needs for individual data, now that it no
/// longer estimates one itself.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_imr_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: ValuesRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::imr_dto(req.values, rules, req.sigma) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// `{ "values", "groups", "targets", "rules"?, "sigma"? }` for the variable-aim
/// short-run chart. `groups` is one whole number per value, an index into
/// `targets`; read as JSON numbers so a group that is not a whole number is
/// refused with its row.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortRunDeviationRequest {
    values: Vec<f64>,
    groups: serde_json::Value,
    targets: Vec<f64>,
    #[serde(default)]
    rules: Option<serde_json::Value>,
    /// The sigma of the deviations fixed by an earlier study.
    #[serde(default)]
    sigma: Option<f64>,
}

/// `{ "values", "groups", "targets", "rules"?, "spreads"? }` for the
/// standardized short-run chart; `spreads` is the known spread of each
/// group, `null` for one to estimate.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortRunStandardizedRequest {
    values: Vec<f64>,
    groups: serde_json::Value,
    targets: Vec<f64>,
    #[serde(default)]
    rules: Option<serde_json::Value>,
    #[serde(default)]
    spreads: Option<Vec<Option<f64>>>,
}

/// `{ "samples", "groups", "centers"?, "phi"? }` for the standardized P and U
/// short-run charts; `samples` as for the P and U charts, `centers` the known
/// centre line of each group (`null`: estimated), `phi` a number or `"estimate"`.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortRunAttributeRequest {
    samples: serde_json::Value,
    groups: serde_json::Value,
    #[serde(default)]
    centers: Option<Vec<Option<f64>>>,
    #[serde(default)]
    phi: Option<serde_json::Value>,
}

/// Short-run variable-aim chart: `x - target` of each value on one I-MR chart
/// centred at 0, for a process that runs in groups. Exactly the WASM
/// `short_run_deviation_chart`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_short_run_deviation_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: ShortRunDeviationRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::short_run::group_rows(&req.groups, "groups").and_then(|groups| {
            crate::wire::short_run::deviation_dto(
                &req.values,
                &groups,
                &req.targets,
                rules,
                req.sigma,
            )
        }) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Short-run standardized (Z-MR) chart: `(x - target) / spread` of each value
/// on one I-MR chart centred at 0 with sigma 1. Exactly the WASM
/// `short_run_standardized_chart`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_short_run_standardized_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: ShortRunStandardizedRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::short_run::group_rows(&req.groups, "groups").and_then(|groups| {
            crate::wire::short_run::standardized_dto(
                &req.values,
                &groups,
                &req.targets,
                req.spreads.as_deref(),
                rules,
            )
        }) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Short-run standardized P chart: each `[defectives, sample_size]` sample
/// against the proportion of its own group. Exactly the WASM `short_run_p_chart`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_short_run_p_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: ShortRunAttributeRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::count_pairs(&req.samples, "samples").and_then(|samples| {
            let groups = crate::wire::short_run::group_rows(&req.groups, "groups")?;
            let dispersion = crate::wire::short_run::dispersion(req.phi.as_ref())?;
            crate::wire::short_run::standardized_p_dto(
                &samples,
                &groups,
                req.centers.as_deref(),
                dispersion,
            )
        }) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Short-run standardized U chart: each `[defects, units]` sample against the
/// rate of its own group. Exactly the WASM `short_run_u_chart`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_short_run_u_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: ShortRunAttributeRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::rate_pairs(&req.samples, "samples").and_then(|samples| {
            let groups = crate::wire::short_run::group_rows(&req.groups, "groups")?;
            let dispersion = crate::wire::short_run::dispersion(req.phi.as_ref())?;
            crate::wire::short_run::standardized_u_dto(
                &samples,
                &groups,
                req.centers.as_deref(),
                dispersion,
            )
        }) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Applies the run tests to a series against one set of limits -- the engine
/// the charts use, callable on its own. One point per value, in order.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_run_rules(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: RunRulesRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        let rules = match rules_of(req.rules) {
            Ok(r) => r,
            Err(e) => return write_error(result_ptr, ERR_COMPUTE, &e),
        };
        match crate::wire::run_rules_dto(req.values, req.limits, rules) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── SPC: P Chart ────────────────────────────────────────────

/// A P chart request. `samples` carries `[defectives, sample_size]` pairs --
/// the order `PChart::add_sample` takes, and the order the WASM binding has
/// always used. This entry point used to accept the pair reversed, which
/// produced a plausible-looking chart from a caller that read the field names
/// the other way round.
///
/// Each chart's request type has exactly the keys that chart reads, so a key
/// it does not take (`phi` on a P chart) is refused as unknown when the
/// request is read, like any other.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PChartRequest {
    /// `[[defectives, sample_size], ...]`, read as JSON numbers so a count that
    /// is not a whole number is refused with its row rather than by the parser.
    samples: serde_json::Value,
    /// Known centre line (Phase II); see the WASM `p_chart` options.
    #[serde(default)]
    p_bar: Option<f64>,
}

#[cfg(feature = "ffi")]
impl PChartRequest {
    fn standard(&self) -> crate::wire::AttributeStandardDto {
        crate::wire::AttributeStandardDto {
            p_bar: self.p_bar,
            u_bar: None,
            phi: None,
        }
    }
}

/// A Laney P' chart request: the P chart's, and the sigma-inflation factor.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LaneyPChartRequest {
    /// As [`PChartRequest::samples`].
    samples: serde_json::Value,
    /// Known centre line (Phase II), together with `phi`.
    #[serde(default)]
    p_bar: Option<f64>,
    /// Known sigma-inflation factor, together with `p_bar`.
    #[serde(default)]
    phi: Option<f64>,
}

#[cfg(feature = "ffi")]
impl LaneyPChartRequest {
    fn standard(&self) -> crate::wire::AttributeStandardDto {
        crate::wire::AttributeStandardDto {
            p_bar: self.p_bar,
            u_bar: None,
            phi: self.phi,
        }
    }
}

/// SPC P chart.
///
/// A thin adapter over [`crate::spc::PChart`]. Requests carry
/// `[defectives, sample_size]` pairs -- the same shape and order as the WASM
/// binding, and the order the crate's `add_sample` takes.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_p_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: PChartRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::count_pairs(&req.samples, "samples")
            .and_then(|s| crate::wire::p_chart_dto(&s, &req.standard()))
        {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── SPC: Laney P' Chart ─────────────────────────────────────

/// SPC Laney P' chart (delegates to crate's laney_p_chart)
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_laney_p_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };

        let req: LaneyPChartRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::count_pairs(&req.samples, "samples")
            .and_then(|s| crate::wire::laney_p_dto(&s, &req.standard()))
        {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// `{ "items": [[times_defective, times_inspected], …] }` for the standard of
/// a repeatedly inspected set.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LaneyPStandardRequest {
    items: serde_json::Value,
}

/// The Laney P' standard (`p_bar`, `phi`) of a fixed set of items inspected
/// again and again. Exactly the WASM `laney_p_standard_from_items`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_laney_p_standard_from_items(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: LaneyPStandardRequest = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::count_pairs(&req.items, "items")
            .and_then(|items| crate::wire::laney_p_standard_dto(&items))
        {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── SPC: NP, C, U, Laney U', G and T charts ─────────────────

/// `{ "defectives": [...], "sample_size": n }` for the NP chart.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NpChartRequest {
    defectives: serde_json::Value,
    sample_size: serde_json::Value,
}

/// `{ "defects": [...] }` for the C chart.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DefectsRequest {
    defects: serde_json::Value,
}

/// `{ "samples": [[defects, units], ...], "u_bar"? }` for the U chart.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UChartRequest {
    samples: serde_json::Value,
    #[serde(default)]
    u_bar: Option<f64>,
}

#[cfg(feature = "ffi")]
impl UChartRequest {
    fn standard(&self) -> crate::wire::AttributeStandardDto {
        crate::wire::AttributeStandardDto {
            p_bar: None,
            u_bar: self.u_bar,
            phi: None,
        }
    }
}

/// `{ "samples": [[defects, units], ...], "u_bar"?, "phi"? }` for the
/// Laney U' chart; `u_bar` and `phi` go together.
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LaneyUChartRequest {
    samples: serde_json::Value,
    #[serde(default)]
    u_bar: Option<f64>,
    #[serde(default)]
    phi: Option<f64>,
}

#[cfg(feature = "ffi")]
impl LaneyUChartRequest {
    fn standard(&self) -> crate::wire::AttributeStandardDto {
        crate::wire::AttributeStandardDto {
            p_bar: None,
            u_bar: self.u_bar,
            phi: self.phi,
        }
    }
}

/// `{ "gaps": [...] }` (G chart) or `{ "times": [...] }` (T chart).
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GapsRequest {
    gaps: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TimesRequest {
    times: Vec<f64>,
}

/// Parses `request_json` as `R` and writes what `compute` returns -- the
/// shape every chart entry point below shares.
#[cfg(feature = "ffi")]
unsafe fn chart_entry<R, T, F>(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
    compute: F,
) -> i32
where
    R: serde::de::DeserializeOwned,
    T: Serialize,
    F: FnOnce(R) -> Result<T, crate::wire::WireError>,
{
    let json = match unsafe { read_json(request_json) } {
        Ok(j) => j,
        Err(e) => return e,
    };
    let req: R = match parse_request(&json, result_ptr) {
        Ok(r) => r,
        Err(status) => return status,
    };
    match compute(req) {
        Ok(dto) => write_json(result_ptr, &dto),
        Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
    }
}

/// SPC NP chart: defectives per subgroup of one fixed `sample_size`.
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_np_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: NpChartRequest| {
            let defectives = crate::wire::count_rows(&req.defectives, "defectives")?;
            let size = crate::wire::sample_size_value(&req.sample_size, "sample_size")?;
            crate::wire::np_chart_dto(&defectives, size)
        })
    })
}

/// SPC C chart: defects per inspection unit of one size.
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_c_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: DefectsRequest| {
            let defects = crate::wire::count_rows(&req.defects, "defects")?;
            crate::wire::c_chart_dto(&defects)
        })
    })
}

/// SPC U chart: defects per unit when the quantity inspected varies; a known
/// `u_bar` fixes the centre line (Phase II).
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_u_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: UChartRequest| {
            let samples = crate::wire::rate_pairs(&req.samples, "samples")?;
            crate::wire::u_chart_dto(&samples, &req.standard())
        })
    })
}

/// SPC Laney U' chart; `u_bar` and `phi` together fix the limits (Phase II).
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_laney_u_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: LaneyUChartRequest| {
            let samples = crate::wire::rate_pairs(&req.samples, "samples")?;
            crate::wire::laney_u_dto(&samples, &req.standard())
        })
    })
}

/// SPC G chart: inter-event conforming counts (rare events).
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_g_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: GapsRequest| {
            crate::wire::g_chart_dto(&req.gaps)
        })
    })
}

/// SPC T chart: inter-event times (rare events).
///
/// # Safety
///
/// As [`uanalytics_p_chart`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_t_chart(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || unsafe {
        chart_entry(request_json, result_ptr, |req: TimesRequest| {
            crate::wire::t_chart_dto(&req.times)
        })
    })
}

// ── Process Capability ──────────────────────────────────────

/// Process capability analysis (Cp, Cpk, Pp, Ppk, Cpm).
///
/// The short-term indices need a within sigma, and a flat `data` vector cannot
/// supply one -- the subgroup structure is gone. `sigma_within` carries it
/// (the `sigma_hat` an X-bar/R, X-bar/S or I-MR chart returns). Without it the
/// short-term indices are `null` and `sigma_source` is `"overall"`, exactly as
/// over WASM. This entry point used to estimate a within sigma from the moving
/// range instead, which is right for individual observations and wrong for
/// data flattened out of subgroups -- and it could not tell the two apart. A
/// caller with individual observations gets the same number by running
/// `imr_chart` first and passing its `sigma_hat`.
///
/// `cpm` is `null` unless both limits and a `target` are given; it uses
/// neither sigma, but the spread of `data` about the target.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_process_capability(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::CapabilityInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::capability_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── Percentile Capability ───────────────────────────────────

/// Percentile-based process capability
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_percentile_capability(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::PercentileCapabilityInputDto = match parse_request(&json, result_ptr)
        {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::percentile_capability_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── MSA: Gage R&R X-bar/R ───────────────────────────────────

/// Gage R&R (X-bar/R method)
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_gage_rr_xbar_r(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::GageRRInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::gage_rr_xbar_r_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Gage R&R (ANOVA method)
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_gage_rr_anova(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::GageRRInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::gage_rr_anova_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

// ── Weibull MLE ─────────────────────────────────────────────

/// One FFI entry point whose request deserializes into `$req` and whose
/// response is `$body(request)` -- the shared wire function.
macro_rules! wire_export {
    ($(#[$doc:meta])* $name:ident, $req:ty, |$r:ident| $body:expr) => {
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// `request_json` must be null or point to a NUL-terminated string, and
        /// `result_ptr` must be null or valid for writing one pointer. A string written
        /// there is owned by the caller and must be released with
        /// [`uanalytics_free_string`].
        #[cfg(feature = "ffi")]
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            request_json: *const libc::c_char,
            result_ptr: *mut *mut libc::c_char,
        ) -> i32 {
            ffi_catch(result_ptr, || {
                let json = match unsafe { read_json(request_json) } {
                    Ok(j) => j,
                    Err(e) => return e,
                };
                let $r: $req = match parse_request(&json, result_ptr) {
                    Ok(r) => r,
                    Err(status) => return status,
                };
                match $body {
                    Ok(dto) => write_json(result_ptr, &dto),
                    Err(e) => write_error(result_ptr, ERR_COMPUTE, e),
                }
            })
        }
    };
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SigmaRequest {
    sigma: f64,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PpmRequest {
    ppm: f64,
}

wire_export!(
    /// Weibull maximum-likelihood fit: `{failure_times, suspension_times?,
    /// confidence?}` → `{shape, scale, log_likelihood, iterations, intervals}`;
    /// suspensions are right-censored units.
    uanalytics_weibull_mle,
    crate::wire::reliability::WeibullMleRequestDto,
    |r| crate::wire::reliability::weibull_mle_dto(
        &r.failure_times,
        &r.suspension_times,
        r.confidence,
        r.method.as_deref(),
        &r.fractions_failed
    )
);

wire_export!(
    /// Increments of a cumulative counter: `{times, values, modulus?, max_rate?,
    /// discontinuities?}` → `[{start, end, increase, kind}]`, `kind` one of
    /// `normal`, `declared`, `wrap`, `unexplained` (`increase` null).
    uanalytics_counter_increments,
    crate::wire::counter::CounterRequestDto,
    |r| crate::wire::counter::increments_dto(
        &r.times,
        &r.values,
        &crate::wire::counter::options_of(r.modulus, r.max_rate, &r.discontinuities)
    )
);

wire_export!(
    /// The stretches in which a counter that usually advances stood still, and how far the next
    /// step made up for it: `{times, values, modulus?, max_rate?, discontinuities?, window?,
    /// cycle?}` → `[{first, pairs, start, end, missing, excess, spread, score}]`.
    uanalytics_counter_stalls,
    crate::wire::counter::CounterStallsRequestDto,
    |r| crate::wire::counter::stalls_dto(
        &r.times,
        &r.values,
        crate::wire::counter::CounterStallOptionsDto {
            modulus: r.modulus,
            max_rate: r.max_rate,
            discontinuities: r.discontinuities,
            window: r.window,
            cycle: r.cycle,
        }
    )
);

wire_export!(
    /// A cumulative counter's increments summed over intervals: `{times, values,
    /// edges, modulus?, max_rate?, discontinuities?}` → `[{start, end, increase,
    /// pairs, unexplained}]`.
    uanalytics_counter_totals,
    crate::wire::counter::CounterTotalsRequestDto,
    |r| crate::wire::counter::totals_dto(
        &r.times,
        &r.values,
        &r.edges,
        &crate::wire::counter::options_of(r.modulus, r.max_rate, &r.discontinuities)
    )
);

wire_export!(
    /// Weibull median-rank-regression fit: `{failure_times, suspension_times?}`
    /// → `{shape, scale, r_squared}`; suspensions move the failures' ranks
    /// (Johnson).
    uanalytics_weibull_mrr,
    crate::wire::reliability::WeibullMrrRequestDto,
    |r| crate::wire::reliability::weibull_mrr_dto(&r.failure_times, &r.suspension_times)
);

wire_export!(
    /// Kaplan-Meier survival curve: `{failure_times, suspension_times?,
    /// confidence?, until?}` → `{failures, suspensions, confidence, points,
    /// median, median_interval, restricted_mean}`; suspensions are
    /// right-censored units, `until` the end of the restricted mean.
    uanalytics_kaplan_meier,
    crate::wire::survival::KaplanMeierRequestDto,
    |r| crate::wire::survival::kaplan_meier_dto(
        &r.failure_times,
        &r.suspension_times,
        r.confidence,
        r.until
    )
);

wire_export!(
    /// Cumulative incidence of causes that exclude one another: `{times[],
    /// causes[], confidence?}` → `{suspensions, confidence, longest_time,
    /// causes: [{cause, events, points}]}`; `causes[i]` is what unit `i` left
    /// by at `times[i]`, `null` when it was still there.
    uanalytics_cumulative_incidence,
    crate::wire::survival::CumulativeIncidenceRequestDto,
    |r| crate::wire::survival::cumulative_incidence_dto(&r.times, &r.causes, r.confidence)
);

wire_export!(
    /// Reliability metrics of a Weibull: `{shape, scale, times?, fractions_failed?}`
    /// → `{mtbf, reliability[], hazard_rate[], b_life[]}` aligned with the inputs.
    uanalytics_weibull_reliability,
    crate::wire::reliability::WeibullReliabilityInputDto,
    |r| crate::wire::reliability::weibull_reliability_dto(r)
);

wire_export!(
    /// Box-Cox (non-normal) process capability: `{data, usl?, lsl?, lambda_range?}`
    /// → `{lambda, lambda_at_bound, cp, cpk, ..., cpm}` on the transformed scale.
    uanalytics_boxcox_capability,
    crate::wire::reliability::BoxcoxCapabilityInputDto,
    |r| crate::wire::reliability::boxcox_capability_dto(r)
);

wire_export!(
    /// Defect rate in PPM at a sigma level (1.5σ shift): `{sigma}` → `{value}`.
    uanalytics_sigma_to_ppm,
    SigmaRequest,
    |r| crate::wire::reliability::sigma_to_ppm_value(r.sigma)
        .map(|v| serde_json::json!({ "value": v }))
);

wire_export!(
    /// Sigma level at a PPM strictly inside (0, 1 000 000): `{ppm}` → `{value}`.
    uanalytics_ppm_to_sigma,
    PpmRequest,
    |r| crate::wire::reliability::ppm_to_sigma_value(r.ppm)
        .map(|v| serde_json::json!({ "value": v }))
);

// ── Hypothesis tests ───────────────────────────────────────
#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TwoReqAB {
    a: Vec<f64>,
    b: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TwoReqXY {
    x: Vec<f64>,
    y: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DataReq {
    data: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OneSampleReq {
    data: Vec<f64>,
    mu0: f64,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupsReq {
    groups: Vec<Vec<f64>>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GofReq {
    observed: Vec<f64>,
    expected: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TableReq {
    table: Vec<Vec<f64>>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FisherReq {
    table: serde_json::Value,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TwoByTwoReq {
    table: serde_json::Value,
    #[serde(default)]
    confidence: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PValuesReq {
    p_values: Vec<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TostOneSampleReq {
    data: Vec<f64>,
    target: f64,
    low: f64,
    high: f64,
    #[serde(default)]
    alpha: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TostPairedReq {
    x: Vec<f64>,
    y: Vec<f64>,
    low: f64,
    high: f64,
    #[serde(default)]
    alpha: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TostTwoSampleReq {
    a: Vec<f64>,
    b: Vec<f64>,
    low: f64,
    high: f64,
    #[serde(default)]
    alpha: Option<f64>,
    #[serde(default)]
    equal_variance: Option<bool>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToleranceFactorReq {
    n: crate::wire::Whole,
    coverage: f64,
    confidence: f64,
    sided: String,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToleranceIntervalReq {
    data: Vec<f64>,
    coverage: f64,
    confidence: f64,
    sided: String,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Type1GageStudyReq {
    measurements: Vec<f64>,
    reference: f64,
    lsl: f64,
    usl: f64,
    #[serde(default)]
    tolerance_fraction: Option<f64>,
    #[serde(default)]
    sigma_multiple: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingPhaseIReq {
    data: Vec<Vec<f64>>,
    #[serde(default)]
    alpha: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingPhaseIIReq {
    observations: Vec<Vec<f64>>,
    reference: crate::wire::hotelling::HotellingReferenceDto,
    #[serde(default)]
    alpha: Option<f64>,
}

wire_export!(
    /// Hotelling T² chart for individual observations, Phase I: `{data, alpha?}` → `{t2, ucl,
    /// out_of_control, in_control, estimates: {mean, covariance, m}}`, the WebAssembly binding's
    /// result. `data` is one row per observation, at least `p + 2` rows; `alpha` in (0, 1),
    /// default 0.0027. `estimates` is the `reference` of Phase II.
    uanalytics_hotelling_phase_i,
    HotellingPhaseIReq,
    |r| crate::wire::hotelling::phase_i_dto(&r.data, r.alpha)
);

wire_export!(
    /// Hotelling T² chart for individual observations, Phase II: `{observations, reference:
    /// {mean, covariance, m}, alpha?}` → `{t2, ucl, out_of_control, in_control, estimates}`, the
    /// WebAssembly binding's result. `reference.m` is a whole number of at least `p + 1`;
    /// `alpha` in (0, 1), default 0.0027.
    uanalytics_hotelling_phase_ii,
    HotellingPhaseIIReq,
    |r| crate::wire::hotelling::phase_ii_dto(&r.observations, r.reference, r.alpha)
);

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingSubgroupPhaseIReq {
    subgroups: Vec<Vec<Vec<f64>>>,
    #[serde(default)]
    alpha: Option<f64>,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingSubgroupPhaseIIReq {
    subgroups: Vec<Vec<Vec<f64>>>,
    reference: crate::wire::hotelling::HotellingSubgroupReferenceDto,
    #[serde(default)]
    alpha: Option<f64>,
}

wire_export!(
    /// Hotelling T² chart for subgroups, Phase I: `{subgroups, alpha?}` → `{t2, ucl,
    /// out_of_control, in_control, estimates: {mean, covariance, m, n}}`, the WebAssembly
    /// binding's result. `subgroups` is `m` subgroups of `n >= 2` rows each; `alpha` in (0, 1),
    /// default 0.0027. `estimates` is the `reference` of Phase II.
    uanalytics_hotelling_subgroup_phase_i,
    HotellingSubgroupPhaseIReq,
    |r| crate::wire::hotelling::subgroup_phase_i_dto(&r.subgroups, r.alpha)
);

wire_export!(
    /// Hotelling T² chart for subgroups, Phase II: `{subgroups, reference: {mean, covariance, m,
    /// n}, alpha?}` → `{t2, ucl, out_of_control, in_control, estimates}`, the WebAssembly
    /// binding's result. `reference.m` and `reference.n` are whole numbers.
    uanalytics_hotelling_subgroup_phase_ii,
    HotellingSubgroupPhaseIIReq,
    |r| crate::wire::hotelling::subgroup_phase_ii_dto(&r.subgroups, r.reference, r.alpha)
);

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingContributionsReq {
    observation: Vec<f64>,
    reference: crate::wire::hotelling::HotellingReferenceDto,
}

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HotellingSubgroupContributionsReq {
    subgroup_mean: Vec<f64>,
    reference: crate::wire::hotelling::HotellingSubgroupReferenceDto,
}

wire_export!(
    /// Which variable moved after a Hotelling T² signal: `{observation, reference: {mean,
    /// covariance, m}}` → `{t2, drop_one, z, unconditional}`, the WebAssembly binding's result.
    /// `observation` is one number per variable; `reference` is the `estimates` of a Phase I
    /// result. A ranking, not a test: the entries do not add up to `t2` and have no limit.
    uanalytics_hotelling_contributions,
    HotellingContributionsReq,
    |r| crate::wire::hotelling::contributions_dto(&r.observation, r.reference)
);

wire_export!(
    /// Which variable moved after a Hotelling T² signal of a subgroup: `{subgroup_mean,
    /// reference: {mean, covariance, m, n}}` → `{t2, drop_one, z, unconditional}` of `T² = n (x̄ −
    /// μ)ᵀ S⁻¹ (x̄ − μ)`, the WebAssembly binding's result. `reference.m` and `reference.n` are
    /// whole numbers, `n >= 2`.
    uanalytics_hotelling_subgroup_contributions,
    HotellingSubgroupContributionsReq,
    |r| crate::wire::hotelling::subgroup_contributions_dto(&r.subgroup_mean, r.reference)
);

wire_export!(
    /// One-sample t test of `data` against `mu0`: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_one_sample_t_test,
    OneSampleReq,
    |r| crate::wire::hypothesis::one_sample_t_dto(&r.data, r.mu0)
);

wire_export!(
    /// Welch two-sample t test of `a` and `b`: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_two_sample_t_test,
    TwoReqAB,
    |r| crate::wire::hypothesis::two_sample_t_dto(&r.a, &r.b)
);

wire_export!(
    /// Mann-Whitney U test of `a` and `b`: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_mann_whitney_u_test,
    TwoReqAB,
    |r| crate::wire::hypothesis::mann_whitney_dto(&r.a, &r.b)
);

wire_export!(
    /// Paired t test of `x` and `y`: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_paired_t_test,
    TwoReqXY,
    |r| crate::wire::hypothesis::paired_t_dto(&r.x, &r.y)
);

wire_export!(
    /// Wilcoxon signed-rank test of `x` and `y`: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_wilcoxon_signed_rank_test,
    TwoReqXY,
    |r| crate::wire::hypothesis::wilcoxon_dto(&r.x, &r.y)
);

wire_export!(
    /// Equivalence of the mean of `data` to `target` by two one-sided tests (TOST):
    /// `{data, target, low, high, alpha?}` → `{estimate, std_error, df, t_lower, t_upper,
    /// p_lower, p_upper, p_value, ci_lower, ci_upper, equivalent}`, the WebAssembly
    /// binding's result. `alpha` in (0, 0.5), default 0.05.
    uanalytics_tost_one_sample,
    TostOneSampleReq,
    |r| crate::wire::hypothesis::tost_one_sample_dto(&r.data, r.target, r.low, r.high, r.alpha)
);

wire_export!(
    /// Equivalence of paired data (the mean of `x - y`) by TOST: `{x, y, low, high, alpha?}` →
    /// the result of `uanalytics_tost_one_sample`.
    uanalytics_tost_paired,
    TostPairedReq,
    |r| crate::wire::hypothesis::tost_paired_dto(&r.x, &r.y, r.low, r.high, r.alpha)
);

wire_export!(
    /// Equivalence of two independent means by TOST: `{a, b, low, high, alpha?,
    /// equal_variance?}` → the result of `uanalytics_tost_one_sample`. Welch unless
    /// `equal_variance` is `true`.
    uanalytics_tost_two_sample,
    TostTwoSampleReq,
    |r| crate::wire::hypothesis::tost_two_sample_dto(
        &r.a,
        &r.b,
        r.low,
        r.high,
        r.alpha,
        r.equal_variance
    )
);

wire_export!(
    /// The factor `k` of a normal tolerance interval `mean ± k * s`: `{n, coverage,
    /// confidence, sided}` → `{value}` (the number the WebAssembly binding returns). `n` is a
    /// whole number >= 2, `coverage` and `confidence` are in (0, 1), `sided` is
    /// `"two_sided"` or `"one_sided"`.
    uanalytics_tolerance_factor,
    ToleranceFactorReq,
    |r| crate::wire::tolerance::tolerance_factor_value(r.n, r.coverage, r.confidence, &r.sided)
        .map(|v| serde_json::json!({ "value": v }))
);

wire_export!(
    /// The normal tolerance interval of a sample: `{data, coverage, confidence, sided}` →
    /// `{mean, std_dev, n, k, lower, upper}`, the WebAssembly binding's result. A one-sided
    /// statement uses one of `lower` and `upper`.
    uanalytics_tolerance_interval,
    ToleranceIntervalReq,
    |r| crate::wire::tolerance::tolerance_interval_dto(&r.data, r.coverage, r.confidence, &r.sided)
);

wire_export!(
    /// Type 1 gage study of repeated measurements of one reference part: `{measurements,
    /// reference, lsl, usl, tolerance_fraction?, sigma_multiple?}` → `{n, mean, std_dev, bias,
    /// study_variation, cg, cgk, percent_var_repeatability,
    /// percent_var_repeatability_and_bias, t_statistic, df, p_value}`, the WebAssembly
    /// binding's result. `tolerance_fraction` in (0, 1], default 0.2; `sigma_multiple` above 0,
    /// default 6; `percent_var_repeatability_and_bias` is `null` when `cgk <= 0`.
    uanalytics_type1_gage_study,
    Type1GageStudyReq,
    |r| crate::wire::type1_gage::type1_gage_study_dto(
        &r.measurements,
        r.reference,
        r.lsl,
        r.usl,
        r.tolerance_fraction,
        r.sigma_multiple
    )
);

wire_export!(
    /// Jarque-Bera normality test: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_jarque_bera_test,
    DataReq,
    |r| crate::wire::hypothesis::jarque_bera_dto(&r.data)
);

wire_export!(
    /// Shapiro-Wilk normality test (Royston 1995): → `{w, p_value}`, the WebAssembly binding's result.
    uanalytics_shapiro_wilk_test,
    DataReq,
    |r| crate::wire::hypothesis::shapiro_wilk_dto(&r.data)
);

wire_export!(
    /// Anderson-Darling normality test (at least 8 values): → `{statistic,
    /// statistic_modified, p_value}`, the WebAssembly binding's result.
    uanalytics_anderson_darling_test,
    DataReq,
    |r| crate::wire::hypothesis::anderson_darling_dto(&r.data)
);

wire_export!(
    /// Augmented Dickey-Fuller unit-root test: `{data, model?, max_lags?}` →
    /// `{statistic, n_lags, n_obs, levels[{level, critical_value, rejected}]}`.
    uanalytics_adf_test,
    crate::wire::hypothesis::AdfInputDto,
    |r| crate::wire::hypothesis::adf_dto(r)
);

wire_export!(
    /// KPSS stationarity test: `{data, model?, lag_rule?, lags?}` → `{statistic,
    /// n_lags, p_value, p_value_bound, levels[{level, critical_value, rejected}]}`.
    uanalytics_kpss_test,
    crate::wire::hypothesis::KpssInputDto,
    |r| crate::wire::hypothesis::kpss_dto(r)
);

wire_export!(
    /// Mann-Kendall trend test with Sen's slope: → `{s_statistic, variance, z_statistic, p_value, kendall_tau, sen_slope}`, the WebAssembly binding's result.
    uanalytics_mann_kendall_test,
    DataReq,
    |r| crate::wire::hypothesis::mann_kendall_dto(&r.data)
);

wire_export!(
    /// One-way ANOVA: → `{f_statistic, df_between, df_within, p_value, ss_between, ss_within}`, the WebAssembly binding's result.
    uanalytics_one_way_anova,
    GroupsReq,
    |r| crate::wire::hypothesis::one_way_anova_dto(&r.groups)
);

wire_export!(
    /// Kruskal-Wallis test: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_kruskal_wallis_test,
    GroupsReq,
    |r| crate::wire::hypothesis::groups_test_dto("kruskal_wallis_test", &r.groups)
);

wire_export!(
    /// Levene test of equal variances: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_levene_test,
    GroupsReq,
    |r| crate::wire::hypothesis::groups_test_dto("levene_test", &r.groups)
);

wire_export!(
    /// Bartlett test of equal variances: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_bartlett_test,
    GroupsReq,
    |r| crate::wire::hypothesis::groups_test_dto("bartlett_test", &r.groups)
);

wire_export!(
    /// Chi-squared goodness of fit: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_chi_squared_goodness_of_fit,
    GofReq,
    |r| crate::wire::hypothesis::chi_squared_gof_dto(&r.observed, &r.expected)
);

wire_export!(
    /// Chi-squared test of independence on a contingency table: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_chi_squared_independence,
    TableReq,
    |r| crate::wire::hypothesis::chi_squared_independence_dto(&r.table)
);

wire_export!(
    /// Fisher's exact test on a 2×2 table of whole counts: → `{statistic, df, p_value}`, the WebAssembly binding's result.
    uanalytics_fisher_exact_test,
    FisherReq,
    |r| crate::wire::hypothesis::fisher_exact_dto(&r.table)
);

wire_export!(
    /// Relative risk, odds ratio and risk difference of a 2×2 table of whole counts, with score
    /// intervals: `{table, confidence?}` → `{risk1, risk2, relative_risk, odds_ratio,
    /// risk_difference}`, each measure `{estimate, lower, upper}` (`null` where a ratio divides by
    /// 0 or the data put no upper bound on it).
    uanalytics_two_by_two_effects,
    TwoByTwoReq,
    |r| crate::wire::hypothesis::two_by_two_effects_dto(&r.table, r.confidence)
);

wire_export!(
    /// Bonferroni-adjusted p-values, input order: → `{values}`, the WebAssembly binding's result.
    uanalytics_bonferroni_correction,
    PValuesReq,
    |r| crate::wire::hypothesis::p_adjust_dto("bonferroni_correction", &r.p_values)
        .map(|v| serde_json::json!({ "values": v }))
);

wire_export!(
    /// Benjamini-Hochberg (FDR) adjusted p-values, input order: → `{values}`, the WebAssembly binding's result.
    uanalytics_benjamini_hochberg,
    PValuesReq,
    |r| crate::wire::hypothesis::p_adjust_dto("benjamini_hochberg", &r.p_values)
        .map(|v| serde_json::json!({ "values": v }))
);

// ── Point processes (event-time trend) ─────────────────────

#[cfg(feature = "ffi")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PointProcessRequest {
    times: Vec<f64>,
    observation: serde_json::Value,
}

/// Reads `{ times, observation }`, checking `observation.truncation` by name
/// first so an unknown one is `unknown_option` rather than a parse error.
#[cfg(feature = "ffi")]
fn point_process_request(
    json: &str,
    result_ptr: *mut *mut libc::c_char,
) -> Result<(Vec<f64>, crate::wire::point_process::ObservationDto), i32> {
    use crate::wire::point_process::check_truncation;
    let req: PointProcessRequest = parse_request(json, result_ptr)?;
    let name = req
        .observation
        .get("truncation")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    if let Err(e) = check_truncation(&name) {
        return Err(write_error(result_ptr, ERR_COMPUTE, e));
    }
    let observation = serde_json::from_value(req.observation).map_err(|e| {
        write_error(
            result_ptr,
            ERR_PARSE,
            crate::wire::WireError::new(
                crate::wire::code::MALFORMED_INPUT,
                None,
                format!("observation: {e}"),
            )
            .about("observation"),
        )
    })?;
    Ok((req.times, observation))
}

macro_rules! point_process_export {
    ($(#[$doc:meta])* $name:ident => $dto:path) => {
        $(#[$doc])*
        ///
        /// Request: `{"times": [t1, ...], "observation": {"truncation": "time", "end": T}}`
        /// or `{"truncation": "failure"}` (observation stopped at the last event).
        ///
        /// # Safety
        ///
        /// `request_json` must be null or point to a NUL-terminated string, and
        /// `result_ptr` must be null or valid for writing one pointer. A string written
        /// there is owned by the caller and must be released with
        /// [`uanalytics_free_string`].
        #[cfg(feature = "ffi")]
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            request_json: *const libc::c_char,
            result_ptr: *mut *mut libc::c_char,
        ) -> i32 {
            ffi_catch(result_ptr, || {
                let json = match unsafe { read_json(request_json) } {
                    Ok(j) => j,
                    Err(e) => return e,
                };
                let (times, observation) = match point_process_request(&json, result_ptr) {
                    Ok(r) => r,
                    Err(status) => return status,
                };
                match $dto(&times, observation) {
                    Ok(dto) => write_json(result_ptr, &dto),
                    Err(e) => write_error(result_ptr, ERR_COMPUTE, e),
                }
            })
        }
    };
}

point_process_export!(
    /// Laplace trend test of event times against a constant rate:
    /// `{statistic, p_value, direction, events_used, df: null}`.
    uanalytics_laplace_trend_test => crate::wire::point_process::laplace_dto
);

point_process_export!(
    /// MIL-HDBK-189 trend test of event times against a constant rate:
    /// `{statistic, p_value, direction, events_used, df}`.
    uanalytics_mil_hdbk_189_test => crate::wire::point_process::mil_hdbk_189_dto
);

point_process_export!(
    /// Power-law process (Crow-AMSAA) fit of event times:
    /// `{beta, beta_unbiased, lambda, intensity_at_end, end, events}`.
    uanalytics_power_law_process_fit => crate::wire::point_process::power_law_dto
);

// ── Change-Point Detection (PELT) ───────────────────────────

/// PELT change-point detection
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_detect_changepoints(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::PeltInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::pelt_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

wire_export!(
    /// PELT over several aligned signals, one set of changepoints for all:
    /// `{signals, cost?, penalty?, min_segment_len?}` → `{changepoints, n_segments}`,
    /// the WebAssembly binding's result. Signals of different lengths are refused
    /// as `dimension_mismatch` at the first one that differs.
    uanalytics_detect_changepoints_multi,
    crate::wire::MultiPeltInputDto,
    |r| crate::wire::multi_pelt_dto(r)
);

// ── CUSUM / EWMA (online shift detection) ─────────────────────

wire_export!(
    /// CUSUM chart (Page 1954) on the standardized scale: `{data, target, sigma, k?, h?,
    /// side?, after_signal?}` → `{h, points[{index, s_upper, s_lower, signal, signal_side}],
    /// signal_indices, in_control}`.
    uanalytics_cusum,
    crate::wire::CusumInputDto,
    |r| crate::wire::cusum_dto(r)
);

wire_export!(
    /// CUSUM chart of event counts, each against its own expected count (Poisson): `{counts,
    /// expected, ratio, h?, side?, after_signal?}` → the result of `uanalytics_cusum`.
    uanalytics_poisson_cusum,
    crate::wire::PoissonCusumInputDto,
    |r| crate::wire::poisson_cusum_dto(r)
);

wire_export!(
    /// EWMA chart (Roberts 1959) with exact, widening limits: `{data, target, sigma,
    /// lambda?, l_factor?, side?, after_signal?}` → `{points[{index, ewma, ucl, lcl, signal,
    /// signal_side}], signal_indices, in_control}`.
    uanalytics_ewma,
    crate::wire::EwmaInputDto,
    |r| crate::wire::ewma_dto(r)
);

// ── Seasonality ─────────────────────────────────────────────

/// Dominant-period estimation (AutoPeriod)
///
/// Request `{ "data": [...] }` (at least 8 finite values); response
/// `{ "period": 7 | null, "candidates": [...], "n", "acf_threshold",
/// "power_threshold" }` — the same shape as the WASM `estimate_period`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_estimate_period(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::SeasonalityInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::seasonality_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

/// Spectral residual anomaly scoring (Ren et al. 2019)
///
/// Request `{ "data": [...], "averaging_window"?, "judgement_window"?,
/// "threshold"?, "min_zscore"?, "sensitivity"?, "batch_size"? }`; response
/// `{ "points": [...], "anomalies": [...] }` — the same shape as the WASM
/// `spectral_residual`.
///
/// # Safety
///
/// `request_json` must be null or point to a NUL-terminated string, and
/// `result_ptr` must be null or valid for writing one pointer. A string written
/// there is owned by the caller and must be released with
/// [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_spectral_residual(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
) -> i32 {
    ffi_catch(result_ptr, || {
        let json = match unsafe { read_json(request_json) } {
            Ok(j) => j,
            Err(e) => return e,
        };
        let req: crate::wire::SpectralResidualInputDto = match parse_request(&json, result_ptr) {
            Ok(r) => r,
            Err(status) => return status,
        };
        match crate::wire::spectral_residual_dto(req) {
            Ok(dto) => write_json(result_ptr, &dto),
            Err(e) => write_error(result_ptr, ERR_COMPUTE, &e),
        }
    })
}

wire_export!(
    /// STL seasonal-trend decomposition: `{data, period, seasonal?, trend?, low_pass?,
    /// seasonal_degree?, trend_degree?, low_pass_degree?, robust?, inner_iterations?,
    /// outer_iterations?}` → `{trend, seasonal, residual, weights, trend_strength,
    /// seasonal_strength, period, seasonal_span, trend_span, low_pass_span}`, the
    /// WebAssembly binding's `stl`.
    uanalytics_stl,
    crate::wire::StlInputDto,
    |r| crate::wire::stl_dto(r)
);

// ── Correlation, simple regression, distribution fitting ─────

wire_export!(
    /// Correlation matrix: `{variables, method?}` (`"pearson"` default, `"spearman"`,
    /// `"kendall"`) → `{matrix}` with `matrix[i][j]` the correlation of variables i and j.
    uanalytics_correlation_matrix,
    crate::wire::CorrelationInputDto,
    |r| crate::wire::correlation_matrix_dto(r)
);

wire_export!(
    /// Simple linear regression `{x, y}` → slope, intercept, fit statistics, their
    /// t and p values, the F test, residuals and fitted values.
    uanalytics_simple_regression,
    crate::wire::RegressionInputDto,
    |r| crate::wire::simple_regression_dto(r)
);

wire_export!(
    /// Multiple linear regression `{predictors, y, predict?, level?}` →
    /// coefficients (intercept first), their standard errors, t and p values,
    /// R², the F test, residuals, fitted values, VIF, the coefficients'
    /// covariance and, for each `predict` point, the fit with the confidence
    /// interval of the mean and the prediction interval — the WebAssembly
    /// binding's `multiple_regression`.
    uanalytics_multiple_regression,
    crate::wire::MultipleRegressionInputDto,
    |r| crate::wire::multiple_regression_dto(r)
);

wire_export!(
    /// Error measures of predictions `{observed, predicted, parameters?}` →
    /// `{n, mean_error, mean_absolute_error, rmse, cv_rmse, nmbe, parameters}`,
    /// the WebAssembly binding's `prediction_errors`.
    uanalytics_prediction_errors,
    crate::wire::PredictionErrorsInputDto,
    |r| crate::wire::prediction_errors_dto(r)
);

wire_export!(
    /// Exponential smoothing `{data, method, alpha?, beta?, gamma?, period?,
    /// seasonality?, trend?, horizon?, level?, crossing?}` → `{alpha, beta,
    /// gamma, phi, form, estimated, components: {level, trend, seasonal},
    /// fitted, residuals, sigma, level, forecasts, first_passage}`, the
    /// WebAssembly binding's `exponential_smoothing`. Method `"ets"` estimates
    /// the initial states with the constants and chooses the form (`trend`,
    /// season of `period`) unless told.
    uanalytics_exponential_smoothing,
    crate::wire::SmoothingInputDto,
    |r| crate::wire::exponential_smoothing_dto(r)
);

wire_export!(
    /// Every continuous family that fits `{data}`, best AIC first:
    /// `[{distribution, parameters: {name: value}, log_likelihood, aic, bic,
    /// anderson_darling}]`.
    uanalytics_fit_best,
    DataReq,
    |r| crate::wire::fit_best_dto(&r.data)
);

wire_export!(
    /// Gaussian kernel density `{data, rule?, bandwidth?, n_points?}` → `{x,
    /// density, bandwidth}` (Silverman's rule by default, Scott's, or a
    /// bandwidth of your own; 512 points by default).
    uanalytics_kde,
    crate::wire::KdeInputDto,
    |r| crate::wire::kde_dto(r)
);

wire_export!(
    /// Sample autocorrelation `{data, max_lag?}` → `{acf, confidence_threshold,
    /// bartlett_limits}` (lags 0 to max_lag; Bartlett's 95 % limits per lag).
    uanalytics_acf,
    crate::wire::AutocorrelationInputDto,
    |r| crate::wire::acf_dto(r)
);

wire_export!(
    /// Sample partial autocorrelation `{data, max_lag?}` → `{pacf,
    /// confidence_threshold}` (lags 1 to max_lag, below n / 2).
    uanalytics_pacf,
    crate::wire::AutocorrelationInputDto,
    |r| crate::wire::pacf_dto(r)
);

wire_export!(
    /// Whether a family describes `{data}`: `{data, distribution, replicates?,
    /// seed?}` → `{distribution, parameters, statistic, p_value, replicates}` —
    /// Anderson–Darling A² against the fit, parametric-bootstrap p-value.
    uanalytics_goodness_of_fit,
    crate::wire::GoodnessOfFitInputDto,
    |r| crate::wire::goodness_of_fit_dto(r)
);

// ── Memory Management ───────────────────────────────────────

/// Free a string allocated by u-analytics FFI functions
///
/// # Safety
///
/// `ptr` must be null or a string returned by this library that has not
/// already been freed.
#[cfg(feature = "ffi")]
#[no_mangle]
pub unsafe extern "C" fn uanalytics_free_string(ptr: *mut libc::c_char) {
    if !ptr.is_null() {
        unsafe { drop(CString::from_raw(ptr)) };
    }
}

/// Every refusal `code` this library answers with, and the fields beside
/// each, as JSON: `{"refusals": [{"code", "fields"}], "violations": []}` --
/// built from the table the refusals are made from, so a caller that
/// translates codes can check its list against the library's. Release the
/// string with [`uanalytics_free_string`].
#[cfg(feature = "ffi")]
#[no_mangle]
pub extern "C" fn uanalytics_codes() -> *mut libc::c_char {
    let json = serde_json::to_string(&crate::wire::code_catalog()).expect("codes serialize");
    CString::new(json)
        .expect("JSON has no interior NUL")
        .into_raw()
}

/// Get u-analytics version string
#[cfg(feature = "ffi")]
#[no_mangle]
pub extern "C" fn uanalytics_version() -> *mut libc::c_char {
    let version = env!("CARGO_PKG_VERSION");
    CString::new(version)
        .expect("version string has no interior NUL")
        .into_raw()
}

// ── Tests ───────────────────────────────────────────────────
//
// These drive the exported symbols exactly as a C caller does -- a C string
// in, a C string out, a status code -- so they pin the wire contract rather
// than the Rust functions behind it.

#[cfg(all(test, feature = "ffi"))]
mod tests {
    use super::*;

    type Entry = unsafe extern "C" fn(*const libc::c_char, *mut *mut libc::c_char) -> i32;

    #[test]
    fn the_codes_are_the_wire_catalog() {
        let ptr = uanalytics_codes();
        let json = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("UTF-8")
            .to_owned();
        unsafe { uanalytics_free_string(ptr) };
        let codes: crate::wire::Codes = serde_json::from_str(&json).expect("a catalog");
        assert_eq!(codes, crate::wire::code_catalog());
        assert!(codes.refusals.iter().any(|r| r.code == "value_not_finite"));
        assert!(codes.violations.is_empty());
    }

    fn call(entry: Entry, request: &str) -> (i32, serde_json::Value) {
        let request = CString::new(request).expect("test request has no interior NUL");
        let mut out: *mut libc::c_char = std::ptr::null_mut();
        let code = unsafe { entry(request.as_ptr(), &mut out) };
        assert!(!out.is_null(), "every status must come with a JSON body");
        let body = unsafe { CStr::from_ptr(out) }
            .to_str()
            .expect("body is UTF-8")
            .to_owned();
        unsafe { uanalytics_free_string(out) };
        let value = serde_json::from_str(&body).expect("body is JSON");
        (code, value)
    }

    #[test]
    fn hypothesis_tests_round_trip_with_the_wasm_codes() {
        let (code, b) = call(
            uanalytics_two_sample_t_test,
            r#"{"a": [5.1, 4.9, 5.3, 5.0], "b": [5.6, 5.8, 5.5, 5.9, 5.7]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(b["p_value"].as_f64().unwrap() < 0.05);
        let (code, b) = call(
            uanalytics_one_way_anova,
            r#"{"groups": [[1, 2, 3], [2, 3, 4], [5, 6, 7]]}"#,
        );
        assert_eq!((code, b["df_between"].as_u64()), (0, Some(2)), "{b}");
        let (_, b) = call(
            uanalytics_fisher_exact_test,
            r#"{"table": [[8, 2], [1, 5]]}"#,
        );
        assert!(b["p_value"].as_f64().unwrap() < 0.05, "{b}");
        let (_, b) = call(
            uanalytics_benjamini_hochberg,
            r#"{"p_values": [0.01, 0.04, 0.03, 0.2]}"#,
        );
        let v: Vec<f64> = serde_json::from_value(b["values"].clone()).unwrap();
        assert!((v[1] - 0.04 / 3.0 * 4.0).abs() < 1e-12 && (v[3] - 0.2).abs() < 1e-12);
        let (code, b) = call(uanalytics_paired_t_test, r#"{"x": [1, 2, 3], "y": [1, 2]}"#);
        assert_eq!(
            (code, b["code"].as_str()),
            (-3, Some("dimension_mismatch")),
            "{b}"
        );
        let (code, b) = call(uanalytics_mann_kendall_test, r#"{"data": [1, 2]}"#);
        assert_eq!(
            (code, b["code"].as_str(), b["min"].as_f64()),
            (-3, Some("insufficient_data"), Some(4.0))
        );
        let (code, b) = call(
            uanalytics_bonferroni_correction,
            r#"{"p_values": [0.5, 1.5]}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["index"].as_u64()),
            (-3, Some("parameter_out_of_range"), Some(1))
        );
    }

    #[test]
    fn equivalence_tests_round_trip_with_the_wasm_codes() {
        let (code, b) = call(
            uanalytics_tost_one_sample,
            r#"{"data": [99.8, 100.1, 100.3, 99.9, 100.0, 100.2, 99.7, 100.1, 100.0, 99.9],
                "target": 100, "low": -0.5, "high": 0.5}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["equivalent"], true, "{b}");
        assert_eq!(b["df"].as_f64(), Some(9.0));
        let p = b["p_value"].as_f64().unwrap();
        assert_eq!(
            p,
            b["p_lower"]
                .as_f64()
                .unwrap()
                .max(b["p_upper"].as_f64().unwrap())
        );
        // `alpha` and `equal_variance` are optional and change the answer.
        let (_, narrow) = call(
            uanalytics_tost_two_sample,
            r#"{"a": [5.1, 4.9, 5.3, 5.0], "b": [5.2, 5.0, 5.4, 5.1, 5.3],
                "low": -1, "high": 1, "alpha": 0.2, "equal_variance": true}"#,
        );
        let (_, welch) = call(
            uanalytics_tost_two_sample,
            r#"{"a": [5.1, 4.9, 5.3, 5.0], "b": [5.2, 5.0, 5.4, 5.1, 5.3], "low": -1, "high": 1}"#,
        );
        assert_eq!(narrow["df"].as_f64(), Some(7.0), "{narrow}");
        assert_ne!(welch["df"], narrow["df"]);
        let (code, b) = call(
            uanalytics_tost_paired,
            r#"{"x": [1, 2, 3], "y": [1, 2], "low": -1, "high": 1}"#,
        );
        assert_eq!(
            (code, b["code"].as_str()),
            (-3, Some("dimension_mismatch")),
            "{b}"
        );
        let (code, b) = call(
            uanalytics_tost_one_sample,
            r#"{"data": [1, 2, 3], "target": 2, "low": 1, "high": -1}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("invalid_option"), Some("high")),
            "{b}"
        );
        let (code, b) = call(
            uanalytics_tost_one_sample,
            r#"{"data": [1, 2, 3], "target": 2, "low": -1, "high": 1, "alpha": 0.5}"#,
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["exclusive_min"].as_f64(),
                b["exclusive_max"].as_f64(),
                b["got"].as_f64()
            ),
            (
                -3,
                Some("parameter_out_of_range"),
                Some(0.0),
                Some(0.5),
                Some(0.5)
            ),
            "{b}"
        );
    }

    #[test]
    fn tolerance_intervals_round_trip_with_the_wasm_codes() {
        let (code, b) = call(
            uanalytics_tolerance_factor,
            r#"{"n": 10, "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(
            (b["value"].as_f64().unwrap() - 3.393429478712608).abs() < 1e-11,
            "{b}"
        );
        // A whole number written as a float is still whole.
        let (code, b) = call(
            uanalytics_tolerance_factor,
            r#"{"n": 10.0, "coverage": 0.95, "confidence": 0.95, "sided": "one_sided"}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(
            (b["value"].as_f64().unwrap() - 2.9109634130781664).abs() < 1e-11,
            "{b}"
        );

        let (code, b) = call(
            uanalytics_tolerance_interval,
            r#"{"data": [10.02, 9.98, 10.01, 10.00, 9.99, 10.03, 9.97, 10.01, 10.00, 9.99],
                "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["n"].as_u64(), Some(10));
        let (mean, s, k) = (
            b["mean"].as_f64().unwrap(),
            b["std_dev"].as_f64().unwrap(),
            b["k"].as_f64().unwrap(),
        );
        assert!(
            (b["lower"].as_f64().unwrap() - (mean - k * s)).abs() < 1e-15,
            "{b}"
        );
        assert!(
            (b["upper"].as_f64().unwrap() - (mean + k * s)).abs() < 1e-15,
            "{b}"
        );

        // The refusals are the WebAssembly binding's.
        let refused = |entry: Entry, request: &str| {
            let (code, b) = call(entry, request);
            (
                code,
                b["code"].as_str().map(str::to_owned),
                b["parameter"].as_str().map(str::to_owned),
                b,
            )
        };
        let (code, c, p, b) = refused(
            uanalytics_tolerance_factor,
            r#"{"n": 1, "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-3, Some("parameter_out_of_range"), Some("n")),
            "{b}"
        );
        assert_eq!(
            (b["min"].as_f64(), b["max"].is_null(), b["got"].as_f64()),
            (Some(2.0), true, Some(1.0))
        );
        let (code, c, p, b) = refused(
            uanalytics_tolerance_factor,
            r#"{"n": 2.5, "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-2, Some("malformed_input"), Some("n")),
            "{b}"
        );
        let (code, c, p, b) = refused(
            uanalytics_tolerance_factor,
            r#"{"n": 10, "coverage": 1, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-3, Some("parameter_out_of_range"), Some("coverage")),
            "{b}"
        );
        assert_eq!(
            (
                b["exclusive_min"].as_f64(),
                b["exclusive_max"].as_f64(),
                b["got"].as_f64()
            ),
            (Some(0.0), Some(1.0), Some(1.0))
        );
        let (code, c, p, b) = refused(
            uanalytics_tolerance_interval,
            r#"{"data": [1, 2, 3], "coverage": 0.95, "confidence": 0.95, "sided": "both"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-3, Some("unknown_option"), Some("sided")),
            "{b}"
        );
        assert_eq!(b["got"], "both", "{b}");
        assert_eq!(
            b["expected"],
            serde_json::json!(["two_sided", "one_sided"]),
            "{b}"
        );
        let (code, c, p, b) = refused(
            uanalytics_tolerance_interval,
            r#"{"data": [2, 2, 2], "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-3, Some("degenerate_data"), Some("data")),
            "{b}"
        );
        let (code, c, p, b) = refused(
            uanalytics_tolerance_interval,
            r#"{"data": [1], "coverage": 0.95, "confidence": 0.95, "sided": "two_sided"}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-3, Some("insufficient_data"), Some("data")),
            "{b}"
        );
        // A name is a string, not a number.
        let (code, c, p, b) = refused(
            uanalytics_tolerance_interval,
            r#"{"data": [1, 2, 3], "coverage": 0.95, "confidence": 0.95, "sided": 2}"#,
        );
        assert_eq!(
            (code, c.as_deref(), p.as_deref()),
            (-2, Some("malformed_input"), Some("sided")),
            "{b}"
        );
    }

    #[test]
    fn type1_gage_study_round_trips_with_the_wasm_codes() {
        let (code, b) = call(
            uanalytics_type1_gage_study,
            r#"{"measurements": [10.02, 9.98, 10.05, 10.01, 9.97, 10.03, 10.0, 10.04],
                "reference": 10.0, "lsl": 9.0, "usl": 11.0}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["n"].as_u64(), Some(8));
        assert_eq!(b["df"].as_f64(), Some(7.0));
        let (cg, cgk, s, bias) = (
            b["cg"].as_f64().unwrap(),
            b["cgk"].as_f64().unwrap(),
            b["std_dev"].as_f64().unwrap(),
            b["bias"].as_f64().unwrap(),
        );
        assert!((cg - 0.4 / (6.0 * s)).abs() < 1e-12, "{b}");
        assert!((cgk - (0.2 - bias.abs()) / (3.0 * s)).abs() < 1e-12, "{b}");
        // The options are optional and change the answer.
        let (code, other) = call(
            uanalytics_type1_gage_study,
            r#"{"measurements": [10.02, 9.98, 10.05, 10.01, 9.97, 10.03, 10.0, 10.04],
                "reference": 10.0, "lsl": 9.0, "usl": 11.0,
                "tolerance_fraction": 0.15, "sigma_multiple": 4}"#,
        );
        assert_eq!(code, 0, "{other}");
        assert!((other["cg"].as_f64().unwrap() - cg * 0.75 * 1.5).abs() < 1e-12);
        // A bias that fills the band leaves no repeatability-and-bias percentage: `null`.
        let (code, b) = call(
            uanalytics_type1_gage_study,
            r#"{"measurements": [10.02, 9.98, 10.05, 10.01], "reference": 9.5,
                "lsl": 9.0, "usl": 11.0}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(b["cgk"].as_f64().unwrap() < 0.0);
        assert!(b["percent_var_repeatability_and_bias"].is_null(), "{b}");
        // Refusals carry the WebAssembly codes.
        let refuse = |request: &str| {
            let (code, b) = call(uanalytics_type1_gage_study, request);
            assert_eq!(code, -3, "{b}");
            b
        };
        let b = refuse(r#"{"measurements": [1], "reference": 1, "lsl": 0, "usl": 2}"#);
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["got"].as_f64()
            ),
            (Some("insufficient_data"), Some("measurements"), Some(1.0))
        );
        let b = refuse(r#"{"measurements": [1, 2, 3], "reference": 1, "lsl": 2, "usl": 0}"#);
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("invalid_option"), Some("usl"))
        );
        let b = refuse(
            r#"{"measurements": [1, 2, 3], "reference": 1, "lsl": 0, "usl": 2,
                "tolerance_fraction": 0}"#,
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["exclusive_min"].as_f64(),
                b["max"].as_f64(),
                b["got"].as_f64()
            ),
            (
                Some("parameter_out_of_range"),
                Some("tolerance_fraction"),
                Some(0.0),
                Some(1.0),
                Some(0.0)
            )
        );
        let b = refuse(r#"{"measurements": [2, 2, 2], "reference": 2, "lsl": 0, "usl": 4}"#);
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("degenerate_data"), Some("measurements"))
        );
    }

    #[test]
    fn kaplan_meier_round_trips() {
        let (code, b) = call(
            uanalytics_kaplan_meier,
            r#"{"failure_times": [1, 2], "suspension_times": [2, 4], "until": 3}"#,
        );
        assert_eq!(code, 0, "{b}");
        // The unit suspended at 2 was still at risk when the other failed.
        assert_eq!(b["points"][1]["at_risk"].as_u64(), Some(3));
        assert_eq!(b["points"][1]["survival"].as_f64(), Some(0.5));
        assert_eq!(b["median"].as_f64(), Some(2.0));
        assert!(b["median_interval"]["upper"].is_null(), "{b}");
        assert_eq!(b["restricted_mean"]["mean"].as_f64(), Some(2.25));
        let (code, b) = call(
            uanalytics_kaplan_meier,
            r#"{"failure_times": [], "suspension_times": [4], "until": 5}"#,
        );
        assert_eq!(
            (code, b["parameter"].as_str(), b["max"].as_f64()),
            (-3, Some("until"), Some(4.0))
        );
    }

    #[test]
    fn cumulative_incidence_round_trips() {
        let (code, b) = call(
            uanalytics_cumulative_incidence,
            r#"{"times": [1, 2, 3, 4], "causes": ["seal", "motor", "seal", null]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["causes"][0]["cause"].as_str(), Some("motor"));
        let seal = &b["causes"][1];
        assert_eq!(seal["points"][1]["incidence"].as_f64(), Some(0.5));
        let (code, b) = call(
            uanalytics_cumulative_incidence,
            r#"{"times": [1, 2], "causes": ["seal", 3]}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["index"].as_u64()),
            (-2, Some("malformed_input"), Some(1)),
            "{b}"
        );
    }

    #[test]
    fn reliability_surface_round_trips() {
        let (code, b) = call(
            uanalytics_weibull_mrr,
            r#"{"failure_times": [150, 200, 250, 300, 350, 400]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(b["r_squared"].as_f64().unwrap() > 0.9);
        let (code, b) = call(
            uanalytics_weibull_reliability,
            r#"{"shape": 2, "scale": 100, "times": [100], "fractions_failed": [0.1]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!((b["reliability"][0].as_f64().unwrap() - (-1.0f64).exp()).abs() < 1e-12);
        let (_, b) = call(uanalytics_ppm_to_sigma, r#"{"ppm": 3.4}"#);
        assert!((b["value"].as_f64().unwrap() - 6.0).abs() < 1e-2);
        let (code, b) = call(uanalytics_ppm_to_sigma, r#"{"ppm": 0}"#);
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["exclusive_min"].as_f64(),
                b["exclusive_max"].as_f64()
            ),
            (-3, Some("parameter_out_of_range"), Some(0.0), Some(1e6))
        );
        assert!(b["min"].is_null() && b["max"].is_null(), "{b}");
        let (code, b) = call(
            uanalytics_boxcox_capability,
            r#"{"data": [1, 2, 0, 3], "usl": 9}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["index"].as_u64()),
            (-3, Some("non_positive_data"), Some(2))
        );
        let (code, b) = call(uanalytics_weibull_mle, r#"{"failure_times": [10]}"#);
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["min"].as_f64(),
                b["got"].as_f64()
            ),
            (-3, Some("insufficient_data"), Some(2.0), Some(1.0))
        );
    }

    #[test]
    fn shift_detection_and_ad_normality_round_trip_with_the_wasm_codes() {
        let mut data = vec![10.0; 10];
        data.extend(vec![12.0; 10]);
        let req = serde_json::json!({ "data": data, "target": 10.0, "sigma": 1.0 });
        let (code, b) = call(uanalytics_cusum, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire = crate::wire::cusum_dto(serde_json::from_value(req.clone()).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        assert_eq!(
            (b["h"].as_f64(), b["in_control"].as_bool()),
            (Some(5.0), Some(false))
        );

        let (code, b) = call(uanalytics_ewma, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire = crate::wire::ewma_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());

        let (code, b) = call(
            uanalytics_ewma,
            r#"{"data": [1, 2], "target": 1, "sigma": 1, "lambda": 1.5}"#,
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["max"].as_f64()
            ),
            (
                -3,
                Some("parameter_out_of_range"),
                Some("lambda"),
                Some(1.0)
            ),
            "{b}"
        );
        // The fields in order are not the request.
        let (code, b) = call(uanalytics_cusum, "[[1, 2, 3], 1, 1]");
        assert_eq!(
            (code, b["code"].as_str()),
            (ERR_PARSE, Some("malformed_input")),
            "{b}"
        );

        let (code, b) = call(uanalytics_cusum, r#"{"data": [], "target": 1, "sigma": 1}"#);
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("empty_input"), Some("data"))
        );

        let multi = serde_json::json!({
            "signals": [[0, 0, 0, 0, 5, 5, 5, 5], [1, 1, 1, 1, 4, 4, 4, 4]]
        });
        let (code, b) = call(uanalytics_detect_changepoints_multi, &multi.to_string());
        assert_eq!(
            (code, b["changepoints"].clone()),
            (0, serde_json::json!([4])),
            "{b}"
        );
        let (code, b) = call(
            uanalytics_detect_changepoints_multi,
            r#"{"signals": [[0, 0, 5, 5], [0, 5]]}"#,
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["index"].as_u64(),
                b["got"].as_f64()
            ),
            (-3, Some("dimension_mismatch"), Some(1), Some(2.0))
        );

        let (code, b) = call(
            uanalytics_anderson_darling_test,
            r#"{"data": [2.1, 1.9, 2.0, 2.2, 1.8, 2.05, 1.95, 2.15]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!(b["p_value"].as_f64().unwrap() > 0.05, "{b}");
        let (code, b) = call(
            uanalytics_anderson_darling_test,
            r#"{"data": [3, 3, 3, 3, 3, 3, 3, 3]}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("degenerate_data"), Some("data"))
        );
        // Below 8 values the correction is not tabulated: refused, not extrapolated.
        let (code, b) = call(uanalytics_anderson_darling_test, r#"{"data": [1, 2, 3]}"#);
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["min"].as_f64(),
                b["got"].as_f64()
            ),
            (-3, Some("insufficient_data"), Some(8.0), Some(3.0))
        );
    }

    #[test]
    fn correlation_regression_and_fitting_round_trip_and_name_their_refusals() {
        let req = serde_json::json!({
            "variables": [[1, 2, 3, 4, 5], [2, 4, 5, 4, 5], [5, 4, 3, 2, 1]],
            "method": "spearman"
        });
        let (code, b) = call(uanalytics_correlation_matrix, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire =
            crate::wire::correlation_matrix_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        assert!(
            (b["matrix"][0][2].as_f64().unwrap() + 1.0).abs() < 1e-12,
            "{b}"
        );
        assert_eq!(b["matrix"][1][1].as_f64(), Some(1.0), "{b}");
        let (code, b) = call(
            uanalytics_correlation_matrix,
            r#"{"variables": [[1, 2, 3], [4, 4, 4]]}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["index"].as_u64()),
            (-3, Some("degenerate_data"), Some(1)),
            "{b}"
        );
        let (_, b) = call(
            uanalytics_correlation_matrix,
            r#"{"variables": [[1, 2, 3], [4, 5]]}"#,
        );
        assert_eq!(
            (b["code"].as_str(), b["index"].as_u64()),
            (Some("dimension_mismatch"), Some(1))
        );
        let (_, b) = call(
            uanalytics_correlation_matrix,
            r#"{"variables": [[1, 2, 3], [3, 2, 1]], "method": "rank"}"#,
        );
        assert_eq!(b["code"], "unknown_option");

        let (code, b) = call(
            uanalytics_simple_regression,
            r#"{"x": [1, 2, 3, 4, 5], "y": [2.1, 3.9, 6.2, 7.8, 10.1]}"#,
        );
        assert_eq!(code, 0, "{b}");
        assert!((b["slope"].as_f64().unwrap() - 1.99).abs() < 1e-9, "{b}");
        assert!(b["slope_p"].as_f64().unwrap() < 1e-3, "{b}");
        assert_eq!(b["residuals"].as_array().unwrap().len(), 5);
        // An exact fit: the t ratio has no finite value, and says so as null
        // (the C body and the WebAssembly value cannot disagree about infinity).
        let (_, b) = call(
            uanalytics_simple_regression,
            r#"{"x": [1, 2, 3], "y": [2, 4, 6]}"#,
        );
        assert!(b["slope_t"].is_null() && b["f_statistic"].is_null(), "{b}");
        let (_, b) = call(
            uanalytics_simple_regression,
            r#"{"x": [1, 2, 3], "y": [2, 4]}"#,
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["expected"].as_f64()
            ),
            (Some("dimension_mismatch"), Some("y"), Some(3.0))
        );
        let (_, b) = call(
            uanalytics_simple_regression,
            r#"{"x": [2, 2, 2], "y": [1, 2, 3]}"#,
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("degenerate_data"), Some("x"))
        );

        let (code, b) = call(
            uanalytics_fit_best,
            r#"{"data": [12, 25, 31, 44, 52, 60, 71, 85]}"#,
        );
        assert_eq!(code, 0, "{b}");
        let names: Vec<&str> = b
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["distribution"].as_str().unwrap())
            .collect();
        assert!(
            names.contains(&"Weibull") && !names.contains(&"Poisson"),
            "{names:?}"
        );
        let weibull = b
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["distribution"] == "Weibull")
            .unwrap();
        assert!(
            weibull["parameters"]["shape"].as_f64().unwrap() > 1.0,
            "{weibull}"
        );
        let (_, b) = call(uanalytics_fit_best, r#"{"data": [3, 3, 3]}"#);
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("degenerate_data"), Some("data"))
        );
    }

    #[test]
    fn multiple_regression_round_trips_and_names_what_it_refuses() {
        let req = serde_json::json!({
            "predictors": [[1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 3, 2, 4, 3, 5, 4]],
            "y": [5.1, 5.0, 9.2, 8.9, 13.1, 12.0, 17.2, 15.9],
            "predict": [[4.5, 9], [3, 6]],
            "level": 0.9
        });
        let (code, b) = call(uanalytics_multiple_regression, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire =
            crate::wire::multiple_regression_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        assert_eq!(b["coefficients"].as_array().unwrap().len(), 3);
        assert_eq!(b["covariance"].as_array().unwrap().len(), 3);
        assert_eq!(b["df_residual"], 5);
        let p = &b["predictions"][1];
        assert!(
            p["prediction"]["lower"].as_f64() < p["confidence"]["lower"].as_f64()
                && p["confidence"]["upper"].as_f64() < p["prediction"]["upper"].as_f64(),
            "{p}"
        );

        let refuse = |body: serde_json::Value| {
            let (code, b) = call(uanalytics_multiple_regression, &body.to_string());
            assert_eq!(code, ERR_COMPUTE, "{b}");
            b
        };
        let b = refuse(serde_json::json!({ "predictors": [[1, 2, 3], [1, 2]], "y": [1, 2, 3] }));
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_u64(),
                b["expected"].as_f64(),
                b["got"].as_f64()
            ),
            (
                Some("dimension_mismatch"),
                Some("predictors"),
                Some(1),
                Some(3.0),
                Some(2.0)
            ),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "predictors": [[1, 2, 3], [3, 1, 2]], "y": [1, 2, 3] }));
        assert_eq!(
            (b["code"].as_str(), b["min"].as_f64(), b["got"].as_f64()),
            (Some("insufficient_data"), Some(4.0), Some(3.0)),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "predictors": [[1, 2, 3, 4], [5, 5, 5, 5]], "y": [1, 2, 4, 3] }),
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_u64()
            ),
            (Some("degenerate_data"), Some("predictors"), Some(1)),
            "{b}"
        );
        // x2 = 2 · x1: no variable is constant, the design is still singular.
        let b = refuse(
            serde_json::json!({ "predictors": [[1, 2, 3, 4, 5], [2, 4, 6, 8, 10]], "y": [1, 3, 2, 5, 4] }),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("degenerate_data"), Some("predictors")),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "predictors": [[1, 2, 3, 4, 5]], "y": [1, 3, 2, 5, 4], "predict": [[1], [2]] }),
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["expected"].as_f64()
            ),
            (Some("dimension_mismatch"), Some("predict"), Some(1.0)),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "predictors": [[1, 2, 3, 4, 5]], "y": [1, 3, 2, 5, 4], "level": 1 }),
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["exclusive_max"].as_f64(),
                b["max"].is_null()
            ),
            (
                Some("parameter_out_of_range"),
                Some("level"),
                Some(1.0),
                true
            ),
            "{b}"
        );
    }

    #[test]
    fn prediction_errors_round_trip_and_name_what_they_refuse() {
        let req = serde_json::json!({
            "observed": [11, 9, 12, 8], "predicted": [10, 10, 10, 8], "parameters": 2
        });
        let (code, b) = call(uanalytics_prediction_errors, &req.to_string());
        assert_eq!(code, 0, "{b}");
        assert!(
            (b["rmse"].as_f64().unwrap() - 3f64.sqrt()).abs() < 1e-12,
            "{b}"
        );
        assert!((b["nmbe"].as_f64().unwrap() - 0.1).abs() < 1e-12, "{b}");
        let (_, b) = call(
            uanalytics_prediction_errors,
            &serde_json::json!({ "observed": [1, -1], "predicted": [0, 0] }).to_string(),
        );
        assert!(b["cv_rmse"].is_null() && b["nmbe"].is_null(), "{b}");

        let refuse = |body: serde_json::Value| {
            let (code, b) = call(uanalytics_prediction_errors, &body.to_string());
            assert_eq!(code, ERR_COMPUTE, "{b}");
            b
        };
        let b = refuse(serde_json::json!({ "observed": [1, 2, 3], "predicted": [1, 2] }));
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("dimension_mismatch"), Some("predicted")),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "observed": [1, 2, 3], "predicted": [1, 2, 3], "parameters": 3 }),
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["min"].as_f64(),
                b["max"].as_f64(),
                b["got"].as_f64()
            ),
            (
                Some("parameter_out_of_range"),
                Some("parameters"),
                Some(0.0),
                Some(2.0),
                Some(3.0)
            ),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "observed": [1, 2, 3], "predicted": [1, 2, 3], "parameters": -1 }),
        );
        assert_eq!(b["code"].as_str(), Some("parameter_out_of_range"), "{b}");
        let b = refuse(serde_json::json!({ "observed": [], "predicted": [] }));
        assert_eq!(b["code"].as_str(), Some("empty_input"), "{b}");
    }

    #[test]
    fn exponential_smoothing_round_trips_and_names_what_it_refuses() {
        let pattern = [6.0, -3.0, -4.0, 1.0];
        let data: Vec<f64> = (0..24)
            .map(|i| 100.0 + 1.5 * i as f64 + pattern[i % 4] + 0.3 * ((i * 7) % 5) as f64)
            .collect();
        let req = serde_json::json!({
            "data": data, "method": "holt_winters", "alpha": 0.3, "beta": 0.1, "gamma": 0.25,
            "period": 4, "horizon": 6, "level": 0.9
        });
        let (code, b) = call(uanalytics_exponential_smoothing, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire =
            crate::wire::exponential_smoothing_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        assert_eq!(b["forecasts"].as_array().unwrap().len(), 6);
        assert!(
            b["residuals"][3].is_null() && b["residuals"][4].is_number(),
            "{b}"
        );
        assert!(b["forecasts"][5]["prediction"]["lower"].is_number(), "{b}");
        // Multiplicative: point forecasts, no closed-form interval.
        let (_, b) = call(
            uanalytics_exponential_smoothing,
            &serde_json::json!({
                "data": data, "method": "holt_winters", "alpha": 0.3, "beta": 0.1,
                "gamma": 0.25, "period": 4, "seasonality": "multiplicative", "horizon": 2
            })
            .to_string(),
        );
        assert!(b["forecasts"][0]["prediction"].is_null(), "{b}");
        let (_, b) = call(
            uanalytics_exponential_smoothing,
            &serde_json::json!({ "data": [3, 5, 4], "method": "simple", "alpha": 0.5 }).to_string(),
        );
        assert!(
            b["components"]["trend"].is_null() && b["forecasts"].as_array().unwrap().is_empty(),
            "{b}"
        );

        let refuse = |body: serde_json::Value| {
            let (code, b) = call(uanalytics_exponential_smoothing, &body.to_string());
            assert_eq!(code, ERR_COMPUTE, "{b}");
            b
        };
        let b = refuse(
            serde_json::json!({ "data": data, "method": "holt_winters", "alpha": 0.3, "beta": 0.1, "gamma": 0.2, "period": 13 }),
        );
        assert_eq!(
            (b["code"].as_str(), b["min"].as_f64(), b["got"].as_f64()),
            (Some("insufficient_data"), Some(26.0), Some(24.0)),
            "{b}"
        );
        // A constant left out is estimated and named as such.
        let (code, b) = call(
            uanalytics_exponential_smoothing,
            &serde_json::json!({ "data": data, "method": "holt", "alpha": 0.3 }).to_string(),
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(
            (b["alpha"].as_f64(), b["estimated"].clone()),
            (Some(0.3), serde_json::json!(["beta"])),
            "{b}"
        );
        // The form is chosen, and what decided it is there.
        let (code, b) = call(
            uanalytics_exponential_smoothing,
            &serde_json::json!({ "data": data, "method": "ets", "period": 4, "horizon": 2 })
                .to_string(),
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(
            (b["form"]["trend"].as_str(), b["form"]["seasonal"].as_bool()),
            (Some("additive"), Some(true)),
            "{b}"
        );
        assert!(b["form"]["aicc"].is_number() && b["phi"].is_null(), "{b}");
        assert!(b["residuals"][0].is_number(), "{b}");
        for (body, parameter, reason) in [
            (
                serde_json::json!({ "data": data, "method": "ets", "alpha": 0.2 }),
                "alpha",
                "invalid_option",
            ),
            (
                serde_json::json!({ "data": data, "method": "holt", "trend": "damped" }),
                "trend",
                "invalid_option",
            ),
            (
                serde_json::json!({ "data": data, "method": "ets", "trend": "up" }),
                "trend",
                "unknown_option",
            ),
            (
                serde_json::json!({ "data": data, "method": "ets", "period": 1 }),
                "period",
                "parameter_out_of_range",
            ),
            (
                serde_json::json!({ "data": [1, 2, 3, 4], "method": "ets" }),
                "data",
                "insufficient_data",
            ),
        ] {
            let b = refuse(body);
            assert_eq!(
                (b["code"].as_str(), b["parameter"].as_str()),
                (Some(reason), Some(parameter)),
                "{b}"
            );
        }
        let b = refuse(serde_json::json!({ "data": data, "method": "holt_winters" }));
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("invalid_option"), Some("period")),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "data": data, "method": "simple", "alpha": 0.3, "period": 4 }),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("invalid_option"), Some("period")),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "method": "simple", "alpha": 1 }));
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["exclusive_max"].as_f64()
            ),
            (Some("parameter_out_of_range"), Some("alpha"), Some(1.0)),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "method": "arima", "alpha": 0.3 }));
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("unknown_option"), Some("method")),
            "{b}"
        );
        let mut negative = data.clone();
        negative[5] = -1.0;
        let b = refuse(serde_json::json!({
            "data": negative, "method": "holt_winters", "alpha": 0.3, "beta": 0.1, "gamma": 0.2,
            "period": 4, "seasonality": "multiplicative"
        }));
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_u64(),
                b["exclusive_min"].as_f64()
            ),
            (
                Some("parameter_out_of_range"),
                Some("data"),
                Some(5),
                Some(0.0)
            ),
            "{b}"
        );
        let b = refuse(
            serde_json::json!({ "data": data, "method": "simple", "alpha": 0.3, "horizon": -1 }),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("parameter_out_of_range"), Some("horizon")),
            "{b}"
        );
    }

    #[test]
    fn stl_round_trips_and_names_what_it_refuses() {
        let pattern = [2.0, -1.0, 0.5, -1.5];
        let data: Vec<f64> = (0..48).map(|i| 0.3 * i as f64 + pattern[i % 4]).collect();
        let req = serde_json::json!({ "data": data, "period": 4, "robust": true });
        let (code, b) = call(uanalytics_stl, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire = crate::wire::stl_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        assert_eq!(
            (&b["seasonal_span"], &b["trend_span"], &b["low_pass_span"]),
            (&7.into(), &9.into(), &5.into()),
            "{b}"
        );
        assert_eq!(b["trend"].as_array().unwrap().len(), 48);

        let refuse = |body: serde_json::Value| {
            let (code, b) = call(uanalytics_stl, &body.to_string());
            assert_eq!(code, ERR_COMPUTE, "{b}");
            b
        };
        // An open bound is `exclusive_min`, never `min`.
        let b = refuse(serde_json::json!({ "data": data, "period": 4, "trend": 3 }));
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["min"].is_null(),
                b["exclusive_min"].as_f64(),
                b["got"].as_f64()
            ),
            (
                Some("parameter_out_of_range"),
                Some("trend"),
                true,
                Some(4.0),
                Some(3.0)
            ),
            "{b}"
        );
        // A negative count is a range refusal with the builder's domain.
        let b = refuse(serde_json::json!({ "data": data, "period": 4, "trend": -1 }));
        assert_eq!(
            (
                b["parameter"].as_str(),
                b["exclusive_min"].as_f64(),
                b["got"].as_f64()
            ),
            (Some("trend"), Some(4.0), Some(-1.0)),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "period": -2 }));
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["min"].as_f64(),
                b["got"].as_f64()
            ),
            (
                Some("parameter_out_of_range"),
                Some("period"),
                Some(2.0),
                Some(-2.0)
            ),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "period": 4, "trend_degree": -1 }));
        assert_eq!(
            (
                b["parameter"].as_str(),
                b["min"].as_f64(),
                b["max"].as_f64(),
                b["got"].as_f64()
            ),
            (Some("trend_degree"), Some(0.0), Some(1.0), Some(-1.0)),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "period": 4, "outer_iterations": -3 }));
        assert_eq!(
            (
                b["parameter"].as_str(),
                b["min"].as_f64(),
                b["got"].as_f64()
            ),
            (Some("outer_iterations"), Some(0.0), Some(-3.0)),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": data, "period": 4, "seasonal": 8 }));
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("invalid_option"), Some("seasonal")),
            "{b}"
        );
        let b = refuse(serde_json::json!({ "data": [1, 2, 3, 4, 5, 6, 7], "period": 4 }));
        assert_eq!(
            (b["code"].as_str(), b["min"].as_f64(), b["got"].as_f64()),
            (Some("insufficient_data"), Some(8.0), Some(7.0)),
            "{b}"
        );
        let (_, b) = call(
            uanalytics_stl,
            &serde_json::json!({ "data": data, "period": 4.5 }).to_string(),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("malformed_input"), Some("period")),
            "{b}"
        );
    }

    #[test]
    fn kpss_round_trips_and_names_what_it_refuses() {
        let walk: Vec<f64> = (0..40)
            .scan(0.0, |y, i| {
                *y += 1.0 + 0.3 * (((i * 7919) % 13) as f64 - 6.0);
                Some(*y)
            })
            .collect();
        let req = serde_json::json!({ "data": walk });
        let (code, b) = call(uanalytics_kpss_test, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire = crate::wire::hypothesis::kpss_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        let levels: Vec<f64> = b["levels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["level"].as_f64().unwrap())
            .collect();
        assert_eq!(levels, vec![0.01, 0.025, 0.05, 0.10]);

        let refuse = |body: serde_json::Value| call(uanalytics_kpss_test, &body.to_string()).1;
        let b = refuse(serde_json::json!({ "data": walk, "lags": 2, "lag_rule": "schwert" }));
        assert_eq!(
            (b["code"].clone(), b["parameter"].clone()),
            ("invalid_option".into(), "lags".into())
        );
        let b = refuse(serde_json::json!({ "data": walk, "lags": 40 }));
        assert_eq!(
            (b["code"].clone(), b["max"].clone()),
            ("parameter_out_of_range".into(), 39.0.into())
        );
        // A negative count is judged against the same domain; a range refusal
        // comes before the refusal of giving both options.
        let b = refuse(serde_json::json!({ "data": walk, "lags": -1 }));
        assert_eq!(
            (
                b["code"].clone(),
                b["min"].clone(),
                b["max"].clone(),
                b["got"].clone()
            ),
            (
                "parameter_out_of_range".into(),
                0.0.into(),
                39.0.into(),
                (-1.0).into()
            )
        );
        let b = refuse(serde_json::json!({ "data": walk, "lags": 40, "lag_rule": "hobijn" }));
        assert_eq!(
            (b["code"].clone(), b["parameter"].clone()),
            ("parameter_out_of_range".into(), "lags".into())
        );
        // Too few values come before the option's range.
        let b = refuse(serde_json::json!({ "data": [1, 2, 3], "lags": 40 }));
        assert_eq!(b["code"], "insufficient_data", "{b}");
        let b = refuse(serde_json::json!({ "data": walk, "model": "drift" }));
        assert_eq!(b["code"], "unknown_option", "{b}");
        let b = refuse(serde_json::json!({ "data": vec![5.0; 12] }));
        assert_eq!(b["code"], "degenerate_data", "{b}");
        let b = refuse(serde_json::json!({ "data": [1, 2, 3] }));
        assert_eq!(b["code"], "insufficient_data", "{b}");
    }

    #[test]
    fn acf_and_pacf_default_their_lags_and_name_what_they_refuse() {
        let data: Vec<f64> = (0..40)
            .map(|i| ((i as f64) * 0.9).sin() + 0.01 * i as f64)
            .collect();
        // Default max_lag: min(floor(10 log10 40) = 16, 39) for acf, and below
        // n / 2 = 20 for pacf.
        let (code, b) = call(
            uanalytics_acf,
            &serde_json::json!({ "data": data }).to_string(),
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["acf"].as_array().unwrap().len(), 17);
        assert_eq!(b["bartlett_limits"].as_array().unwrap().len(), 16);
        let (code, b) = call(
            uanalytics_pacf,
            &serde_json::json!({ "data": data }).to_string(),
        );
        assert_eq!(code, 0, "{b}");
        assert_eq!(b["pacf"].as_array().unwrap().len(), 16);

        let (_, b) = call(
            uanalytics_pacf,
            &serde_json::json!({ "data": data, "max_lag": 20 }).to_string(),
        );
        assert_eq!(b["code"], "parameter_out_of_range", "{b}");
        assert_eq!(
            (b["parameter"].clone(), b["max"].clone()),
            ("max_lag".into(), 19.0.into())
        );
        let (_, b) = call(
            uanalytics_acf,
            &serde_json::json!({ "data": data, "max_lag": 0 }).to_string(),
        );
        assert_eq!(
            (b["code"].clone(), b["min"].clone()),
            ("parameter_out_of_range".into(), 1.0.into())
        );
        let (_, b) = call(uanalytics_acf, r#"{"data": [2, 2, 2, 2]}"#);
        assert_eq!(b["code"], "degenerate_data", "{b}");
        let (_, b) = call(uanalytics_pacf, r#"{"data": [1, 2, 3]}"#);
        assert_eq!(b["code"], "insufficient_data", "{b}");
    }

    #[test]
    fn adf_round_trips_and_names_what_it_refuses() {
        // Pseudo-random shocks, so neither series is one a few lags fit exactly.
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut shock = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        // Strong mean reversion: the unit root is rejected at 5 %.
        let mut data = vec![0.0_f64; 60];
        for i in 1..data.len() {
            data[i] = 0.3 * data[i - 1] + shock();
        }
        let req = serde_json::json!({ "data": data });
        let (code, b) = call(uanalytics_adf_test, &req.to_string());
        assert_eq!(code, 0, "{b}");
        let wire = crate::wire::hypothesis::adf_dto(serde_json::from_value(req).unwrap()).unwrap();
        assert_eq!(b, serde_json::to_value(&wire).unwrap());
        let levels: Vec<f64> = b["levels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["level"].as_f64().unwrap())
            .collect();
        assert_eq!(levels, vec![0.01, 0.05, 0.10]);
        assert_eq!(b["levels"][1]["rejected"], true, "{b}");

        // A random walk is not rejected.
        let mut walk = vec![0.0_f64; 60];
        for i in 1..walk.len() {
            walk[i] = walk[i - 1] + shock();
        }
        let (_, b) = call(
            uanalytics_adf_test,
            &serde_json::json!({ "data": walk, "model": "constant_trend" }).to_string(),
        );
        assert_eq!(b["levels"][1]["rejected"], false, "{b}");

        // Ten values leave room for three lags beside a constant (nine rows
        // less the lags, against two columns plus the lags), two with a trend.
        let ten = r#"[1, 3, 2, 5, 4, 6, 5, 8, 7, 9]"#;
        let (code, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "lags": 2}}"#),
        );
        assert_eq!((code, b["n_lags"].as_u64()), (0, Some(2)), "{b}");
        // `max_lags` bounds the AIC search: the count chosen is at most it.
        let (code, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "model": "none", "max_lags": 3}}"#),
        );
        assert_eq!(code, 0, "{b}");
        assert!(b["n_lags"].as_u64().is_some_and(|p| p <= 3), "{b}");
        let (_, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "lags": 1, "max_lags": 3}}"#),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("invalid_option"), Some("lags")),
            "{b}"
        );
        let (code, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "max_lags": 4}}"#),
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["max"].as_f64()
            ),
            (
                -3,
                Some("parameter_out_of_range"),
                Some("max_lags"),
                Some(3.0)
            )
        );
        let (_, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "model": "trend"}}"#),
        );
        assert_eq!(
            (b["code"].as_str(), b["got"].as_str()),
            (Some("unknown_option"), Some("trend"))
        );
        let (_, b) = call(uanalytics_adf_test, r#"{"data": [1, 2, 3]}"#);
        assert_eq!(
            (b["code"].as_str(), b["min"].as_f64()),
            (Some("insufficient_data"), Some(10.0))
        );
    }

    #[test]
    fn a_negative_count_is_out_of_range_in_the_c_body() {
        let ten = r#"[1, 3, 2, 5, 4, 6, 5, 8, 7, 9]"#;
        let (code, b) = call(
            uanalytics_adf_test,
            &format!(r#"{{"data": {ten}, "max_lags": -1}}"#),
        );
        assert_eq!(code, -3, "{b}");
        assert_eq!(
            b,
            serde_json::json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "index": null,
                "parameter": "max_lags",
                "min": 0.0,
                "max": 3.0,
                "got": -1.0,
            })
        );

        // `-1` and `1` leave by the same door: the floor of 2.
        for got in [-1.0, 1.0] {
            let (code, b) = call(
                uanalytics_detect_changepoints,
                &format!(r#"{{"data": [0, 0, 5, 5], "min_segment_len": {got}}}"#),
            );
            assert_eq!(code, -3, "{b}");
            assert_eq!(
                b,
                serde_json::json!({
                    "error": b["error"],
                    "code": "parameter_out_of_range",
                    "index": null,
                    "parameter": "min_segment_len",
                    "min": 2.0,
                    "max": null,
                    "got": got,
                })
            );
        }

        let (code, b) = call(
            uanalytics_spectral_residual,
            &serde_json::json!({ "data": vec![1.0; 20], "judgement_window": -1 }).to_string(),
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["min"].as_f64(),
                b["got"].as_f64()
            ),
            (
                -3,
                Some("parameter_out_of_range"),
                Some("judgement_window"),
                Some(1.0),
                Some(-1.0)
            ),
            "{b}"
        );

        // Whole numbers read as given, `2` and `2.0` alike.
        for lags in ["2", "2.0"] {
            let (code, b) = call(
                uanalytics_adf_test,
                &format!(r#"{{"data": {ten}, "lags": {lags}}}"#),
            );
            assert_eq!((code, b["n_lags"].as_u64()), (0, Some(2)), "{b}");
        }
    }

    #[test]
    fn a_fractional_count_is_malformed_at_its_path_in_the_c_body() {
        let (code, b) = call(
            uanalytics_adf_test,
            r#"{"data": [1, 3, 2, 5, 4, 6, 5, 8, 7, 9], "max_lags": 2.5}"#,
        );
        assert_eq!(code, -2, "{b}");
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str(), &b["index"]),
            (
                Some("malformed_input"),
                Some("max_lags"),
                &serde_json::Value::Null
            ),
            "{b}"
        );
        assert!(
            b["error"]
                .as_str()
                .is_some_and(|m| m.contains("expected a whole number")),
            "{b}"
        );

        // Inside an array the position is the index, as over WebAssembly.
        let (_, b) = call(
            uanalytics_detect_changepoints_multi,
            r#"{"signals": [[1, 2], [3, "4"]]}"#,
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_u64()
            ),
            (Some("malformed_input"), Some("signals[1]"), Some(1)),
            "{b}"
        );
        // Not JSON, or a field missing: no site to name.
        let (code, b) = call(uanalytics_adf_test, "{");
        assert_eq!((code, &b["parameter"]), (-2, &serde_json::Value::Null));
        let (_, b) = call(uanalytics_adf_test, "{}");
        assert_eq!(b["parameter"], serde_json::Value::Null, "{b}");
    }

    #[test]
    fn refusal_details_reach_the_c_body() {
        let (code, b) = call(
            uanalytics_detect_changepoints,
            r#"{"data": [0, 0, 5, 5], "penalty": -1}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("parameter_out_of_range"), Some("penalty"))
        );
        // `penalty > 0`: the exact body, open end as `exclusive_min`.
        assert_eq!(
            b,
            serde_json::json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "index": null,
                "parameter": "penalty",
                "min": null,
                "exclusive_min": 0.0,
                "max": null,
                "got": -1.0,
            })
        );

        // `lambda` in (0, 1]: open below, closed above.
        let (code, b) = call(
            uanalytics_ewma,
            r#"{"data": [1, 2], "target": 1, "sigma": 1, "lambda": 0}"#,
        );
        assert_eq!((code, b["parameter"].as_str()), (-3, Some("lambda")), "{b}");
        assert_eq!(
            (
                b["min"].is_null(),
                b["exclusive_min"].as_f64(),
                b["max"].as_f64(),
                b.get("exclusive_max")
            ),
            (true, Some(0.0), Some(1.0), None),
            "{b}"
        );

        // `usl > lsl`: `lsl` is the exclusive floor.
        let (code, b) = call(
            uanalytics_process_capability,
            r#"{"data": [1, 2, 3], "usl": 1, "lsl": 2}"#,
        );
        assert_eq!((code, b["parameter"].as_str()), (-3, Some("usl")), "{b}");
        assert_eq!(
            (
                b["min"].is_null(),
                b["exclusive_min"].as_f64(),
                b["got"].as_f64()
            ),
            (true, Some(2.0), Some(1.0)),
            "{b}"
        );
        let (_, b) = call(
            uanalytics_detect_changepoints,
            r#"{"data": [0, 0, 5, 5], "cost": "l1"}"#,
        );
        assert_eq!(b["code"], "unknown_option");
        assert_eq!(b["expected"], serde_json::json!(["l2", "normal"]));
        assert_eq!(b["got"], "l1");
    }

    #[test]
    fn point_process_tests_round_trip_and_refuse_with_codes() {
        let req = r#"{"times": [12, 15, 27, 34, 44, 53], "observation": {"truncation": "time", "end": 60}}"#;
        let (code, b) = call(uanalytics_mil_hdbk_189_test, req);
        assert_eq!(code, 0, "{b}");
        assert!((b["statistic"].as_f64().unwrap() - 9.593).abs() < 1e-3);
        assert_eq!(
            (b["df"].as_f64(), b["direction"].as_str()),
            (Some(12.0), Some("increasing"))
        );
        let (_, b) = call(uanalytics_laplace_trend_test, req);
        assert!((b["p_value"].as_f64().unwrap() - 0.906).abs() < 5e-4);
        assert!(b["df"].is_null());
        let (_, b) = call(uanalytics_power_law_process_fit, req);
        assert!((b["beta"].as_f64().unwrap() - 1.25093).abs() < 5e-6);

        let (code, b) = call(
            uanalytics_laplace_trend_test,
            r#"{"times": [1, 2], "observation": {"truncation": "timed", "end": 3}}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("unknown_option"), Some("observation.truncation"))
        );
        // The name given and the names known, as every unknown option.
        assert_eq!(b["got"], "timed", "{b}");
        assert_eq!(b["expected"], serde_json::json!(["time", "failure"]), "{b}");
        let (code, b) = call(
            uanalytics_laplace_trend_test,
            r#"{"times": [2, 1], "observation": {"truncation": "failure"}}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["index"].as_u64()),
            (-3, Some("events_unordered"), Some(1))
        );
        let (code, b) = call(
            uanalytics_laplace_trend_test,
            r#"{"times": [1, 0, 2], "observation": {"truncation": "failure"}}"#,
        );
        assert_eq!(
            (
                code,
                b["code"].as_str(),
                b["index"].as_u64(),
                b["parameter"].as_str()
            ),
            (-3, Some("parameter_out_of_range"), Some(1), Some("times")),
            "{b}"
        );
        assert_eq!(
            (
                b["min"].is_null(),
                b["exclusive_min"].as_f64(),
                b["got"].as_f64()
            ),
            (true, Some(0.0), Some(0.0)),
            "{b}"
        );
        let (code, b) = call(
            uanalytics_laplace_trend_test,
            r#"{"times": [1], "observation": {"truncation": "time"}}"#,
        );
        assert_eq!(
            (code, b["code"].as_str(), b["parameter"].as_str()),
            (-2, Some("malformed_input"), Some("observation"))
        );
    }

    fn subgroups(n: usize, count: usize) -> String {
        let groups: Vec<Vec<f64>> = (0..count)
            .map(|g| {
                (0..n)
                    .map(|i| 10.0 + 0.1 * ((g * 7 + i * 3) % 5) as f64)
                    .collect()
            })
            .collect();
        serde_json::json!({ "subgroups": groups }).to_string()
    }

    // -- status codes ---------------------------------------------------

    #[test]
    fn a_rejected_request_reports_a_failure_status() {
        // An error body under status 0 reaches a caller as a successful
        // result whose fields are all missing. The C# client, for one, only
        // raises on a non-zero status.
        let (code, body) = call(uanalytics_xbar_r_chart, r#"{"subgroups": []}"#);
        assert_eq!(code, -3);
        assert!(body["error"].is_string());
    }

    #[test]
    fn malformed_json_reports_the_parse_status() {
        let (code, body) = call(uanalytics_xbar_r_chart, "{not json");
        assert_eq!(code, -2);
        assert!(body["error"].is_string());
    }

    #[test]
    fn a_chart_refuses_the_laney_factor_as_an_unknown_key() {
        // `phi` belongs to the Laney charts; the P and U charts' requests do
        // not have it, so it is refused when the request is read.
        for (entry, request) in [
            (
                uanalytics_p_chart as Entry,
                r#"{"samples": [[3, 50], [5, 50]], "phi": 1.2}"#,
            ),
            (
                uanalytics_u_chart,
                r#"{"samples": [[3, 1.5], [5, 2]], "phi": 1.2}"#,
            ),
        ] {
            let (code, body) = call(entry, request);
            assert_eq!(code, -2, "{request}: {body}");
            assert_eq!(body["code"], "malformed_input", "{body}");
            assert!(
                body["error"]
                    .as_str()
                    .unwrap()
                    .contains("unknown field `phi`"),
                "{body}"
            );
        }
    }

    // -- NP, C, U, Laney U', G, T ----------------------------------------

    #[test]
    fn every_attributes_chart_the_wasm_binding_has_is_reachable_from_c() {
        let cases: [(Entry, &str, &str); 6] = [
            (
                uanalytics_np_chart,
                r#"{"defectives": [2, 3, 1, 4], "sample_size": 50}"#,
                "cl",
            ),
            (uanalytics_c_chart, r#"{"defects": [3, 5, 2, 4]}"#, "cl"),
            (
                uanalytics_u_chart,
                r#"{"samples": [[3, 1.5], [5, 2], [2, 1]]}"#,
                "u_bar",
            ),
            (
                uanalytics_laney_u_chart,
                r#"{"samples": [[3, 1.5], [5, 2], [2, 1], [6, 2.5]]}"#,
                "phi",
            ),
            (uanalytics_g_chart, r#"{"gaps": [10, 20, 30, 15]}"#, "g_bar"),
            (
                uanalytics_t_chart,
                r#"{"times": [1.5, 2.0, 0.5, 3.0]}"#,
                "t_bar",
            ),
        ];
        for (entry, request, field) in cases {
            let (code, body) = call(entry, request);
            assert_eq!(code, 0, "{request}: {body}");
            assert!(body[field].is_number(), "{request}: {body}");
            assert!(
                body["points"].as_array().is_some_and(|p| !p.is_empty()),
                "{body}"
            );
        }
    }

    /// The same refusal, code and row as over WebAssembly: both transports
    /// call one core in `wire`.
    #[test]
    fn attributes_refusals_carry_their_row() {
        let (code, body) = call(uanalytics_c_chart, r#"{"defects": [3, 2.5, 4]}"#);
        assert_eq!(code, -3, "{body}");
        assert_eq!(body["code"], "count_not_whole", "{body}");
        assert_eq!(body["index"], 1, "{body}");

        let (code, body) = call(
            uanalytics_u_chart,
            r#"{"samples": [[3, 1.5]], "u_bar": -1}"#,
        );
        assert_eq!(code, -3, "{body}");
        // A Phase I standard outside its domain carries the domain: u_bar > 0.
        assert_eq!(body["code"], "parameter_out_of_range", "{body}");
        assert_eq!(body["parameter"], "u_bar", "{body}");
        assert_eq!(
            (
                body["min"].is_null(),
                body["exclusive_min"].as_f64(),
                body["got"].as_f64()
            ),
            (true, Some(0.0), Some(-1.0)),
            "{body}"
        );

        let (code, body) = call(uanalytics_t_chart, r#"{"times": [1, 0, 2]}"#);
        assert_eq!(code, -3, "{body}");
        assert_eq!(body["code"], "parameter_out_of_range", "{body}");
        assert_eq!(body["index"], 1, "{body}");
        // Each time must be > 0: the bound and the value travel with it.
        assert_eq!(
            (
                body["min"].is_null(),
                body["exclusive_min"].as_f64(),
                body["max"].is_null(),
                body["got"].as_f64()
            ),
            (true, Some(0.0), true, Some(0.0)),
            "{body}"
        );
    }

    #[test]
    fn a_known_u_bar_fixes_the_centre_line() {
        let (code, body) = call(
            uanalytics_u_chart,
            r#"{"samples": [[3, 1.5], [5, 2], [2, 1]], "u_bar": 2.0}"#,
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["u_bar"], 2.0, "{body}");
        assert!(body["points"][0]["z"].is_number(), "{body}");
    }

    // -- X-bar-R ----------------------------------------------------------

    #[test]
    fn xbar_r_accepts_every_subgroup_size_the_crate_supports() {
        use crate::spc::{MAX_SUBGROUP_SIZE, MIN_SUBGROUP_SIZE};
        for n in MIN_SUBGROUP_SIZE..=MAX_SUBGROUP_SIZE {
            let (code, body) = call(uanalytics_xbar_r_chart, &subgroups(n, 5));
            assert_eq!(code, 0, "n={n}: {body}");
        }
        let (code, _) = call(
            uanalytics_xbar_r_chart,
            &subgroups(MAX_SUBGROUP_SIZE + 1, 5),
        );
        assert_eq!(code, -3);
    }

    #[test]
    fn xbar_r_limits_are_the_crate_chart_limits() {
        use crate::spc::{ControlChart, XBarRChart};
        let request = subgroups(12, 6);
        let (code, body) = call(uanalytics_xbar_r_chart, &request);
        assert_eq!(code, 0, "{body}");

        let parsed: SpcChartRequest = serde_json::from_str(&request).expect("request parses");
        let mut chart = XBarRChart::new(12).expect("12 is in range");
        for g in &parsed.subgroups {
            chart.add_sample(g).unwrap();
        }
        let x = chart.control_limits().expect("limits");
        let r = chart.r_limits().expect("limits");
        // Field names are the wire contract's -- the ones the WASM binding
        // has always used -- not this entry point's former `x_bar_*`.
        assert_eq!(body["xbar_ucl"].as_f64(), Some(x.ucl));
        assert_eq!(body["xbar_lcl"].as_f64(), Some(x.lcl));
        assert_eq!(body["r_ucl"].as_f64(), Some(r.ucl));
        assert_eq!(body["r_lcl"].as_f64(), Some(r.lcl));
        assert_eq!(body["sigma_hat"].as_f64(), chart.sigma_hat());
        assert!(
            body.get("x_bar_ucl").is_none(),
            "the old spelling must be gone"
        );
        // The per-point payload that used to exist only over WASM.
        assert_eq!(body["xbar_points"].as_array().map(Vec::len), Some(6));
        assert!(body["xbar_points"][0]["violations"].is_array());
        assert!(body["in_control"].is_boolean());
    }

    #[test]
    fn xbar_r_rejects_ragged_or_non_finite_subgroups() {
        // The crate chart skips such subgroups; the response arrays carry no
        // index, so a skipped subgroup would shift every later value onto the
        // wrong input row. The adapter refuses them instead.
        let (code, _) = call(
            uanalytics_xbar_r_chart,
            r#"{"subgroups": [[1.0, 2.0, 3.0], [1.0, 2.0]]}"#,
        );
        assert_eq!(code, -3);
        let (code, _) = call(
            uanalytics_xbar_r_chart,
            r#"{"subgroups": [[1.0, 2.0, 3.0], [1.0, 1e400, 2.0]]}"#,
        );
        assert_ne!(code, 0);
    }

    // -- Short-run charts ---------------------------------------------------

    #[test]
    fn short_run_charts_answer_like_the_wire() {
        let (code, body) = call(
            uanalytics_short_run_standardized_chart,
            r#"{"values": [10.2, 20.1, 10.0, 19.9, 10.1, 20.1], "groups": [0, 1, 0, 1, 0, 1],
                "targets": [10, 20], "spreads": [0.2, 0.1]}"#,
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["scale"], "standardized");
        assert_eq!(body["i_ucl"].as_f64(), Some(3.0));
        assert_eq!(body["group_spreads"], serde_json::json!([0.2, 0.1]));
        let (code, body) = call(
            uanalytics_short_run_deviation_chart,
            r#"{"values": [10.2, 20.1, 9.9, 19.8], "groups": [0, 1, 0, 1], "targets": [10, 20],
                "sigma": 0.1}"#,
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["scale"], "deviation");
        assert_eq!(body["i_cl"].as_f64(), Some(0.0));
        let (code, body) = call(
            uanalytics_short_run_p_chart,
            r#"{"samples": [[10, 100], [25, 50], [19, 100]], "groups": [0, 1, 0],
                "centers": [0.1, 0.5]}"#,
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["group_centers"], serde_json::json!([0.1, 0.5]));
        let (code, body) = call(
            uanalytics_short_run_u_chart,
            r#"{"samples": [[4, 2.0], [8, 2.0]], "groups": [0, 0]}"#,
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["group_centers"][0].as_f64(), Some(3.0));
    }

    #[test]
    fn hotelling_round_trips_with_the_wasm_codes() {
        let rows = r#"[[1.0, 1.1], [2.0, 1.9], [3.0, 3.2], [4.0, 3.9], [5.0, 5.1],
                        [6.0, 5.8], [7.0, 7.2], [8.0, 7.9], [4.5, 1.5]]"#;
        let (code, one) = call(
            uanalytics_hotelling_phase_i,
            &format!(r#"{{"data": {rows}, "alpha": 0.0027}}"#),
        );
        assert_eq!(code, 0, "{one}");
        assert_eq!(one["out_of_control"], serde_json::json!([8]), "{one}");
        assert_eq!(one["in_control"], false);
        assert_eq!(one["estimates"]["m"].as_u64(), Some(9));
        // The estimates are what Phase II takes, and alpha is optional.
        let (code, two) = call(
            uanalytics_hotelling_phase_ii,
            &format!(
                r#"{{"observations": {rows}, "reference": {}}}"#,
                one["estimates"]
            ),
        );
        assert_eq!(code, 0, "{two}");
        assert_eq!(two["t2"], one["t2"]);
        assert!(two["ucl"].as_f64() > one["ucl"].as_f64(), "{two}");
        // Refusals carry the WebAssembly codes.
        let refuse = |entry: Entry, request: &str| {
            let (code, b) = call(entry, request);
            assert_eq!(code, -3, "{b}");
            b
        };
        let b = refuse(
            uanalytics_hotelling_phase_i,
            &format!(r#"{{"data": {rows}, "alpha": 1.0}}"#),
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("parameter_out_of_range"), Some("alpha")),
            "{b}"
        );
        let b = refuse(
            uanalytics_hotelling_phase_ii,
            r#"{"observations": [[1, 2]], "reference":
                {"mean": [0, 0], "covariance": [[1, 0], [0, 1]], "m": 30.5}}"#,
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("malformed_input"), Some("reference.m")),
            "{b}"
        );
        let b = refuse(
            uanalytics_hotelling_phase_i,
            r#"{"data": [[1, 2], [3, 4], [5, 6]]}"#,
        );
        assert_eq!(
            (b["code"].as_str(), b["min"].as_f64(), b["got"].as_f64()),
            (Some("insufficient_data"), Some(4.0), Some(3.0)),
            "{b}"
        );
    }

    #[test]
    fn hotelling_subgroups_round_trip_with_the_wasm_codes() {
        let groups = r#"[[[1.0, 1.1], [1.2, 1.0], [0.9, 1.3]], [[2.0, 2.2], [2.1, 1.9], [1.8, 2.1]],
                         [[3.1, 3.0], [2.9, 3.3], [3.0, 3.1]], [[4.0, 4.2], [4.2, 3.9], [3.8, 4.1]],
                         [[5.0, 5.2], [5.1, 4.9], [4.9, 5.1]]]"#;
        let (code, one) = call(
            uanalytics_hotelling_subgroup_phase_i,
            &format!(r#"{{"subgroups": {groups}}}"#),
        );
        assert_eq!(code, 0, "{one}");
        assert_eq!(one["t2"].as_array().map(Vec::len), Some(5), "{one}");
        assert_eq!(one["estimates"]["m"].as_u64(), Some(5));
        assert_eq!(one["estimates"]["n"].as_u64(), Some(3));
        let (code, two) = call(
            uanalytics_hotelling_subgroup_phase_ii,
            &format!(
                r#"{{"subgroups": {groups}, "reference": {}, "alpha": 0.01}}"#,
                one["estimates"]
            ),
        );
        assert_eq!(code, 0, "{two}");
        assert_eq!(two["t2"], one["t2"]);
        let refuse = |entry: Entry, request: &str| {
            let (code, b) = call(entry, request);
            assert_eq!(code, -3, "{b}");
            b
        };
        let b = refuse(
            uanalytics_hotelling_subgroup_phase_ii,
            r#"{"subgroups": [[[1, 2], [3, 4]]], "reference":
                {"mean": [0, 0], "covariance": [[1, 0], [0, 1]], "m": 10, "n": 2.5}}"#,
        );
        assert_eq!(
            (b["code"].as_str(), b["parameter"].as_str()),
            (Some("malformed_input"), Some("reference.n")),
            "{b}"
        );
        let b = refuse(
            uanalytics_hotelling_subgroup_phase_i,
            r#"{"subgroups": [[[1, 2], [3, 4]], [[1, 2]]]}"#,
        );
        assert_eq!(
            (
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_u64()
            ),
            (Some("dimension_mismatch"), Some("subgroups"), Some(1)),
            "{b}"
        );
    }

    #[test]
    fn short_run_refusals_carry_the_vocabulary() {
        let refused = |entry: Entry, request: &str| {
            let (code, body) = call(entry, request);
            assert_eq!(code, -3, "{request}: {body}");
            body
        };
        // A group beyond the targets names the row.
        let body = refused(
            uanalytics_short_run_deviation_chart,
            r#"{"values": [1, 2], "groups": [0, 2], "targets": [0, 1]}"#,
        );
        assert_eq!(body["code"], "parameter_out_of_range", "{body}");
        assert_eq!(
            (body["parameter"].as_str(), body["index"].as_u64()),
            (Some("groups"), Some(1))
        );
        // A fractional or negative group is not a whole number.
        let body = refused(
            uanalytics_short_run_deviation_chart,
            r#"{"values": [1, 2], "groups": [0, -1], "targets": [0, 1]}"#,
        );
        assert_eq!(body["code"], "count_not_whole", "{body}");
        // A group too small to estimate a spread names the group.
        let body = refused(
            uanalytics_short_run_standardized_chart,
            r#"{"values": [1, 2, 3], "groups": [0, 1, 1], "targets": [0, 1]}"#,
        );
        assert_eq!(body["code"], "insufficient_data", "{body}");
        assert_eq!(body["index"].as_u64(), Some(0));
        // A key the request does not have is refused when it is read: the
        // deviation chart has no `spreads`, the standardized chart no `sigma`.
        for (entry, request) in [
            (
                uanalytics_short_run_deviation_chart as Entry,
                r#"{"values": [1, 2], "groups": [0, 0], "targets": [0], "spreads": [1]}"#,
            ),
            (
                uanalytics_short_run_standardized_chart,
                r#"{"values": [1, 2], "groups": [0, 0], "targets": [0], "sigma": 1}"#,
            ),
            (
                uanalytics_short_run_p_chart,
                r#"{"samples": [[1, 10]], "groups": [0], "sigma": 1}"#,
            ),
        ] {
            let (code, body) = call(entry, request);
            assert_eq!(code, -2, "{request}: {body}");
            assert_eq!(body["code"], "malformed_input", "{body}");
        }
    }

    // -- P chart ----------------------------------------------------------

    #[test]
    fn p_chart_matches_the_crate_chart() {
        use crate::spc::PChart;
        // `[defectives, sample_size]` -- the crate's order.
        let (code, body) = call(
            uanalytics_p_chart,
            r#"{"samples": [[3, 100], [5, 120], [2, 80], [4, 100]]}"#,
        );
        assert_eq!(code, 0, "{body}");
        let mut chart = PChart::new();
        for (d, n) in [(3, 100), (5, 120), (2, 80), (4, 100)] {
            chart.add_sample(d, n).unwrap();
        }
        assert_eq!(body["p_bar"].as_f64(), chart.p_bar());
        let ucls: Vec<f64> = chart.points().iter().map(|p| p.ucl).collect();
        let got: Vec<f64> = body["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["ucl"].as_f64().unwrap())
            .collect();
        assert_eq!(got, ucls);
    }

    #[test]
    fn p_chart_pair_order_is_the_crate_order_and_the_reverse_is_refused() {
        // This entry point used to take `[inspected, defective]`. A caller
        // sending that order now gets an error naming the row, not a chart
        // built from proportions above one.
        let (code, body) = call(uanalytics_p_chart, r#"{"samples": [[100, 3], [120, 5]]}"#);
        assert_eq!(code, -3, "{body}");
        assert!(
            body["error"].as_str().unwrap().contains("samples[0]"),
            "{body}"
        );

        let (code, body) = call(uanalytics_p_chart, r#"{"samples": [[3, 100], [5, 120]]}"#);
        assert_eq!(code, 0, "{body}");
        let p0 = body["points"][0]["value"].as_f64().unwrap();
        assert!((p0 - 0.03).abs() < 1e-12, "3 of 100 is 0.03, got {p0}");
    }

    #[test]
    fn p_chart_rejects_an_impossible_sample() {
        // More defectives than inspected, or nothing inspected, has no
        // proportion. Computing one anyway produced p > 1 or NaN.
        let (code, body) = call(uanalytics_p_chart, r#"{"samples": [[100, 3], [10, 12]]}"#);
        assert_eq!(code, -3, "{body}");
        let (code, body) = call(uanalytics_p_chart, r#"{"samples": [[3, 100], [0, 0]]}"#);
        assert_eq!(code, -3, "{body}");
        assert_eq!(body["code"], "sample_size_not_whole", "{body}");
        assert_eq!(body["index"], 1, "{body}");
        // A size that is negative or fractional is the same mistake, and now
        // leaves by the same code instead of arriving as `count_not_whole`.
        for bad in ["-3", "10.5"] {
            let req = format!(r#"{{"samples": [[3, 100], [1, {bad}]]}}"#);
            let (code, body) = call(uanalytics_p_chart, &req);
            assert_eq!(code, -3, "{body}");
            assert_eq!(body["code"], "sample_size_not_whole", "{body}");
            assert_eq!(body["index"], 1, "{body}");
        }
    }

    #[test]
    fn error_bodies_carry_a_code_and_the_row() {
        // A fractional count used to fail in the request parser with no row.
        let (code, body) = call(uanalytics_p_chart, r#"{"samples": [[3, 100], [1.5, 100]]}"#);
        assert_eq!(code, -3, "{body}");
        assert_eq!(body["code"], "count_not_whole", "{body}");
        assert_eq!(body["index"], 1, "{body}");
        assert!(
            body["error"].as_str().unwrap().contains("samples[1]"),
            "{body}"
        );

        let (code, body) = call(uanalytics_laney_p_chart, r#"{"samples": [[3, 100]]}"#);
        assert_eq!(code, -3, "{body}");
        assert_eq!(body["code"], "insufficient_data", "{body}");
        assert!(body["index"].is_null(), "{body}");

        // A request that is not JSON at all keeps its parse status.
        let (code, body) = call(uanalytics_p_chart, "{");
        assert_eq!(code, -2, "{body}");
        assert_eq!(body["code"], "malformed_input", "{body}");
    }

    #[test]
    fn laney_p_chart_reads_pairs_in_the_order_the_p_chart_does() {
        // Both entry points now take `[defectives, sample_size]`, which is
        // also what the crate function takes -- no swap anywhere.
        use crate::spc::laney_p_chart;
        let pairs = [(3, 100), (9, 120), (2, 80), (7, 100), (4, 110)];
        let request = serde_json::json!({ "samples": pairs });
        let (code, body) = call(uanalytics_laney_p_chart, &request.to_string());
        assert_eq!(code, 0, "{body}");
        let expected = laney_p_chart(&pairs, None).expect("valid samples");
        assert_eq!(body["p_bar"].as_f64(), Some(expected.p_bar));
        assert_eq!(body["phi"].as_f64(), Some(expected.phi));

        let (code, body) = call(
            uanalytics_laney_p_chart,
            r#"{"samples": [[3, 100], [12, 10], [2, 90]]}"#,
        );
        assert_eq!(code, -3, "{body}");
    }

    // -- one contract, two transports ---------------------------------------

    /// What this module returns over the C boundary must be byte-for-byte the
    /// JSON the WASM binding returns for the same logical request. Both are
    /// `serde_json` renderings of the same `crate::wire` value, so this pins
    /// that neither side has grown a private shape again.
    #[test]
    fn ffi_bodies_are_the_wire_contract_the_wasm_binding_emits() {
        use crate::spc::RuleSet;

        let groups: Vec<Vec<f64>> = (0..6)
            .map(|g| {
                (0..5)
                    .map(|i| 10.0 + 0.1 * ((g * 7 + i * 3) % 5) as f64)
                    .collect()
            })
            .collect();
        let (code, body) = call(
            uanalytics_xbar_r_chart,
            &serde_json::json!({ "subgroups": groups }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::xbar_r_dto(groups, RuleSet::nelson(), None).expect("chart");
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let samples = [[3_u64, 100], [5, 120], [2, 80], [4, 100]];
        let (code, body) = call(
            uanalytics_p_chart,
            &serde_json::json!({ "samples": samples }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let pairs: Vec<(u64, u64)> = samples.iter().map(|&[d, n]| (d, n)).collect();
        let wire = crate::wire::p_chart_dto(&pairs, &Default::default()).expect("chart");
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let (code, body) = call(
            uanalytics_laney_p_chart,
            &serde_json::json!({ "samples": samples }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::laney_p_dto(&pairs, &Default::default()).expect("chart");
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        // -- capability, percentile, gage R&R (both methods), changepoints --
        let cap = serde_json::json!({
            "data": [10.1, 9.8, 10.3, 10.0, 9.7, 10.2, 10.1, 9.9],
            "usl": 11.0, "lsl": 9.0, "sigma_within": 0.2, "target": 10.0
        });
        let (code, body) = call(uanalytics_process_capability, &cap.to_string());
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::capability_dto(serde_json::from_value(cap).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let pct = serde_json::json!({
            "data": (0..40).map(|i| 10.0 + (i as f64 * 0.37).sin()).collect::<Vec<_>>(),
            "usl": 11.5, "lsl": 8.5
        });
        let (code, body) = call(uanalytics_percentile_capability, &pct.to_string());
        assert_eq!(code, 0, "{body}");
        let wire =
            crate::wire::percentile_capability_dto(serde_json::from_value(pct).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let grr = serde_json::json!({
            "measurements": (0..5).map(|p| (0..3).map(|o| (0..3).map(|t|
                10.0 + p as f64 + 0.1 * o as f64 + 0.03 * ((p * 7 + o * 3 + t * 5) % 4) as f64
            ).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            "tolerance": 6.0
        });
        let (code, body) = call(uanalytics_gage_rr_xbar_r, &grr.to_string());
        assert_eq!(code, 0, "{body}");
        let wire =
            crate::wire::gage_rr_xbar_r_dto(serde_json::from_value(grr.clone()).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());
        let (code, body) = call(uanalytics_gage_rr_anova, &grr.to_string());
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::gage_rr_anova_dto(serde_json::from_value(grr).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let pelt = serde_json::json!({ "data": [1.0, 1.1, 0.9, 1.0, 5.0, 5.1, 4.9, 5.0] });
        let (code, body) = call(uanalytics_detect_changepoints, &pelt.to_string());
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::pelt_dto(serde_json::from_value(pelt).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        // -- seasonality: the sawtooth a well-known library answers with "none" --
        let saw =
            serde_json::json!({ "data": (0..40).map(|i| (i % 7) as f64).collect::<Vec<_>>() });
        let (code, body) = call(uanalytics_estimate_period, &saw.to_string());
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["period"], 7, "{body}");
        let wire = crate::wire::seasonality_dto(serde_json::from_value(saw).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());
        let line = serde_json::json!({ "data": (0..40).map(|i| i as f64).collect::<Vec<_>>() });
        let (code, body) = call(uanalytics_estimate_period, &line.to_string());
        assert_eq!(code, 0, "{body}");
        assert!(body["period"].is_null(), "a line has no period: {body}");
        let short = serde_json::json!({ "data": [1.0, 2.0, 3.0] });
        let (code, body) = call(uanalytics_estimate_period, &short.to_string());
        assert_eq!(code, ERR_COMPUTE, "{body}");

        // -- spectral residual: a spike on a flat series --
        let mut spiked = vec![1.0; 40];
        spiked[25] = 9.0;
        let sr = serde_json::json!({ "data": spiked, "sensitivity": 90 });
        let (code, body) = call(uanalytics_spectral_residual, &sr.to_string());
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["anomalies"], serde_json::json!([25]), "{body}");
        assert_eq!(body["points"].as_array().unwrap().len(), 40);
        let wire = crate::wire::spectral_residual_dto(serde_json::from_value(sr).unwrap()).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());
        let bad = serde_json::json!({ "data": vec![1.0; 40], "threshold": 0.0 });
        let (code, body) = call(uanalytics_spectral_residual, &bad.to_string());
        assert_eq!(code, ERR_COMPUTE, "{body}");
        assert_eq!(
            (
                body["parameter"].as_str(),
                body["min"].is_null(),
                body["exclusive_min"].as_f64(),
                body["max"].is_null(),
                body["got"].as_f64()
            ),
            (Some("threshold"), true, Some(0.0), true, Some(0.0)),
            "{body}"
        );
        let bad = serde_json::json!({ "data": vec![1.0; 40], "sensitivity": 100 });
        let (_, body) = call(uanalytics_spectral_residual, &bad.to_string());
        assert_eq!(
            (
                body["parameter"].as_str(),
                body["exclusive_min"].as_f64(),
                body["exclusive_max"].as_f64(),
                body["got"].as_f64()
            ),
            (Some("sensitivity"), Some(0.0), Some(100.0), Some(100.0)),
            "{body}"
        );

        // -- X-bar/S, I-MR, run rules --
        let groups: Vec<Vec<f64>> = (0..6)
            .map(|g| {
                (0..12)
                    .map(|i| 10.0 + 0.1 * ((g * 7 + i * 3) % 5) as f64)
                    .collect()
            })
            .collect();
        let (code, body) = call(
            uanalytics_xbar_s_chart,
            &serde_json::json!({ "subgroups": groups }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::xbar_s_dto(groups, RuleSet::shewhart(), None).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let values: Vec<f64> = (0..20).map(|i| 10.0 + 0.3 * ((i * 7) % 5) as f64).collect();
        let (code, body) = call(
            uanalytics_imr_chart,
            &serde_json::json!({ "values": values, "rules": "nelson" }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::imr_dto(values.clone(), RuleSet::nelson(), None).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());

        let limits = serde_json::json!({ "ucl": 11.0, "cl": 10.5, "lcl": 10.0 });
        let (code, body) = call(
            uanalytics_run_rules,
            &serde_json::json!({ "values": values, "limits": limits, "rules": "western_electric" })
                .to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::run_rules_dto(
            values,
            serde_json::from_value(limits).unwrap(),
            RuleSet::western_electric(),
        )
        .unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());
    }

    #[test]
    fn imr_sigma_hat_feeds_capability_the_number_the_old_default_produced() {
        // The route the changelog points individual-data callers to: the I-MR
        // chart owns the moving-range estimate, capability takes it as
        // `sigma_within`. This is the number `process_capability` used to
        // compute silently on its own.
        use crate::spc::{ControlChart, IndividualMRChart};
        let data = [10.1, 9.8, 10.3, 10.0, 9.7, 10.2, 10.1, 9.9];
        let (code, body) = call(
            uanalytics_imr_chart,
            &serde_json::json!({ "values": data }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let sigma_hat = body["sigma_hat"]
            .as_f64()
            .expect("eight values give a sigma");
        let mut imr = IndividualMRChart::new();
        for x in data {
            imr.add_sample(&[x]).unwrap();
        }
        assert_eq!(Some(sigma_hat), imr.sigma_hat());

        let (code, body) = call(
            uanalytics_process_capability,
            &serde_json::json!({ "data": data, "usl": 11.0, "lsl": 9.0, "sigma_within": sigma_hat })
                .to_string(),
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["sigma_source"], "within");
        assert!(body["cp"].is_f64(), "{body}");
    }

    #[test]
    fn xbar_r_honours_the_rules_option_like_the_wasm_binding() {
        // A steady upward drift trips Nelson's trend test. `rules: []` keeps
        // only the limit check -- as the WASM binding documents it -- so no
        // pattern test may fire.
        let groups: Vec<Vec<f64>> = (0..12)
            .map(|g| {
                let base = 10.0 + 0.05 * g as f64;
                vec![base - 0.3, base + 0.2, base - 0.1, base + 0.4]
            })
            .collect();
        let with_nelson = serde_json::json!({ "subgroups": groups, "rules": "nelson" });
        let limits_only = serde_json::json!({ "subgroups": groups, "rules": [] });

        let (code, body) = call(uanalytics_xbar_r_chart, &with_nelson.to_string());
        assert_eq!(code, 0, "{body}");
        let fired: Vec<String> = body["xbar_points"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|p| p["violations"].as_array().unwrap().clone())
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert!(
            fired.iter().any(|v| v == "SixTrend"),
            "drift should trip the trend test: {fired:?}"
        );

        let (code, body) = call(uanalytics_xbar_r_chart, &limits_only.to_string());
        assert_eq!(code, 0, "{body}");
        for p in body["xbar_points"].as_array().unwrap() {
            for v in p["violations"].as_array().unwrap() {
                assert_eq!(v, "BeyondLimits", "only the limit check may fire: {p}");
            }
        }

        let (code, body) = call(
            uanalytics_xbar_r_chart,
            &serde_json::json!({ "subgroups": [[1.0, 2.0]], "rules": ["NoSuchRule"] }).to_string(),
        );
        assert_eq!(code, -3, "{body}");
    }

    // -- capability -------------------------------------------------------

    #[test]
    fn capability_reports_no_short_term_indices_without_a_within_sigma() {
        use crate::spc::{ControlChart, IndividualMRChart};
        let data = [10.1, 9.8, 10.3, 10.0, 9.7, 10.2, 10.1, 9.9];

        // No `sigma_within`: the long-term indices only, and the source says
        // so. This entry point used to estimate one from the moving range and
        // report it as `"moving_range"`; the WASM binding never did.
        let request = serde_json::json!({ "data": data, "usl": 11.0, "lsl": 9.0 });
        let (code, body) = call(uanalytics_process_capability, &request.to_string());
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["sigma_source"], "overall");
        assert!(body["cp"].is_null() && body["cpk"].is_null(), "{body}");
        assert!(body["std_dev_within"].is_null(), "{body}");
        assert!(body["pp"].is_f64() && body["ppk"].is_f64(), "{body}");

        // The moving-range estimate is still one call away -- through the chart
        // that owns it, so the assumption is the caller's and visible.
        let mut imr = IndividualMRChart::new();
        for x in data {
            imr.add_sample(&[x]).unwrap();
        }
        let sigma_hat = imr.sigma_hat().expect("eight values");
        let request = serde_json::json!({
            "data": data, "usl": 11.0, "lsl": 9.0, "sigma_within": sigma_hat
        });
        let (code, body) = call(uanalytics_process_capability, &request.to_string());
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["sigma_source"], "within");
        assert_eq!(body["std_dev_within"].as_f64(), Some(sigma_hat));
        assert!(body["cp"].is_f64(), "{body}");
    }

    #[test]
    fn capability_rejects_a_non_positive_sigma_within() {
        let request = r#"{"data": [1.0, 2.0, 3.0], "usl": 5.0, "sigma_within": 0.0}"#;
        let (code, _) = call(uanalytics_process_capability, request);
        assert_eq!(code, -3);
    }

    // -- change points ----------------------------------------------------

    #[test]
    fn changepoints_takes_the_wire_penalty_and_cost_like_the_wasm_binding() {
        // "AIC" and "MBIC" used to be documented and then computed as BIC.
        // The contract is now the WASM one: `"bic"` or a JSON number, and an
        // optional `cost` of `"l2"` (default) or `"normal"`.
        let data = [1.0, 1.0, 1.0, 5.0, 5.0, 5.0];
        for penalty in [
            serde_json::json!("AIC"),
            serde_json::json!("MBIC"),
            serde_json::json!("3.5"),
        ] {
            let request = serde_json::json!({ "data": data, "penalty": penalty });
            let (code, body) = call(uanalytics_detect_changepoints, &request.to_string());
            assert_eq!(code, -3, "{penalty}: {body}");
        }
        for penalty in [serde_json::json!("bic"), serde_json::json!(3.5)] {
            let request = serde_json::json!({ "data": data, "penalty": penalty });
            let (code, body) = call(uanalytics_detect_changepoints, &request.to_string());
            assert_eq!(code, 0, "{penalty}: {body}");
            assert!(body["n_segments"].is_u64(), "{body}");
        }
        // This entry point used to default to the normal (mean+variance) cost
        // while WASM defaulted to L2 -- same input, different changepoints.
        // Both now default to L2, and `normal` is opt-in on both.
        let (code, body) = call(
            uanalytics_detect_changepoints,
            &serde_json::json!({ "data": data, "cost": "normal" }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let (code, body) = call(
            uanalytics_detect_changepoints,
            &serde_json::json!({ "data": data, "cost": "l1" }).to_string(),
        );
        assert_eq!(code, -3, "{body}");
    }

    #[test]
    fn ffi_rejects_unknown_request_fields_like_the_wasm_binding_does() {
        // Over WASM a misspelt option has always been an error. Over the FFI it
        // was silently ignored -- `sigmaWithin` produced a long-term-only
        // answer with no hint that the caller's sigma never arrived.
        let (code, body) = call(
            uanalytics_process_capability,
            r#"{"data": [1.0, 2.0, 3.0], "usl": 5.0, "sigmaWithin": 0.5}"#,
        );
        assert_eq!(code, -2, "{body}");
        assert!(
            body["error"].as_str().unwrap().contains("sigmaWithin"),
            "{body}"
        );

        // Every entry point holds the same line: a request type is a contract,
        // not a suggestion.
        let (code, body) = call(
            uanalytics_simple_regression,
            r#"{"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.1], "weights": [1.0, 1.0, 1.0]}"#,
        );
        assert_eq!(code, -2, "{body}");
        assert!(
            body["error"].as_str().unwrap().contains("weights"),
            "{body}"
        );
    }

    #[test]
    fn ffi_variables_charts_take_a_fixed_sigma() {
        use crate::spc::RuleSet;
        let groups: Vec<Vec<f64>> = (0..6)
            .map(|g| {
                (0..5)
                    .map(|i| 10.0 + 0.1 * ((g * 7 + i * 3) % 5) as f64)
                    .collect()
            })
            .collect();
        let (code, body) = call(
            uanalytics_xbar_r_chart,
            &serde_json::json!({ "subgroups": groups, "sigma": 0.2 }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        let wire = crate::wire::xbar_r_dto(groups.clone(), RuleSet::default(), Some(0.2)).unwrap();
        assert_eq!(body, serde_json::to_value(&wire).unwrap());
        assert_eq!(body["sigma_hat"], 0.2);
        assert!(body["sigma_hat_df"].is_null());

        let (code, body) = call(
            uanalytics_xbar_s_chart,
            &serde_json::json!({ "subgroups": groups, "sigma": 0.2 }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["sigma_hat"], 0.2);

        let (code, body) = call(
            uanalytics_imr_chart,
            &serde_json::json!({ "values": [1.0, 1.4, 0.9, 1.2], "sigma": 0.2 }).to_string(),
        );
        assert_eq!(code, 0, "{body}");
        assert_eq!(body["sigma_hat"], 0.2);

        // Not above 0: refused with the bounds, not estimated instead.
        let (code, body) = call(
            uanalytics_imr_chart,
            &serde_json::json!({ "values": [1.0, 1.4], "sigma": 0.0 }).to_string(),
        );
        assert_ne!(code, 0);
        assert_eq!(body["code"], "parameter_out_of_range");
        assert_eq!(body["parameter"], "sigma");
    }
}

#[cfg(all(test, feature = "ffi"))]
mod request_keys;

#[cfg(all(test, feature = "ffi"))]
mod degenerate_inputs;
