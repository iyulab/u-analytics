//! Distribution fitting and kernel density.

use super::*;

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct DistributionFitDto {
    /// `"Normal"`, `"Exponential"`, `"Gamma"`, `"LogNormal"`, `"Weibull"` or `"Beta"`.
    #[cfg_attr(
        feature = "wasm",
        tsify(
            type = "\"Normal\" | \"LogNormal\" | \"Weibull\" | \"Gamma\" | \"Exponential\" | \"Beta\""
        )
    )]
    #[cfg_attr(all(test, feature = "wasm"), schemars(extend("enum" = ["Normal", "LogNormal", "Weibull", "Gamma", "Exponential", "Beta"])))]
    pub(crate) distribution: String,
    /// Estimated parameters by name (`mu`/`sigma`, `lambda`, `alpha`/`beta`,
    /// `shape`/`scale`).
    #[cfg_attr(feature = "wasm", tsify(type = "Record<string, number>"))]
    pub(crate) parameters: std::collections::BTreeMap<String, f64>,
    pub(crate) log_likelihood: f64,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
    /// Anderson–Darling A² against this fit — smaller is closer. Whether the
    /// family fits at all is `goodness_of_fit`'s p-value.
    pub(crate) anderson_darling: f64,
}

/// Every continuous family that fits `data`, best AIC first.
pub(crate) fn fit_best_dto(data: &[f64]) -> Result<Vec<DistributionFitDto>, WireError> {
    let data = at_least(data.to_vec(), 2, "data")?;
    if first_constant(std::slice::from_ref(&data)).is_some() {
        return Err(WireError::degenerate_data(
            "data: every value is the same, so no distribution can be fitted",
        )
        .about("data"));
    }
    let fits = crate::distribution::fit_best(&data);
    debug_assert!(!fits.is_empty(), "Normal fits any non-constant finite data");
    Ok(fits
        .into_iter()
        .map(|f| DistributionFitDto {
            anderson_darling: crate::distribution::anderson_darling_fit(&data, &f)
                .expect("fit_best's families on finite data"),
            distribution: f.distribution,
            parameters: f.parameters.into_iter().collect(),
            log_likelihood: f.log_likelihood,
            aic: f.aic,
            bic: f.bic,
        })
        .collect())
}

/// Input for `kde`.
#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct KdeInputDto {
    /// At least 2 values.
    pub(crate) data: Vec<f64>,
    /// The rule that picks the bandwidth: `"silverman"` (default) or
    /// `"scott"`. Not with `bandwidth`.
    #[serde(default)]
    #[cfg_attr(
        feature = "wasm",
        tsify(optional, type = "\"silverman\" | \"scott\" | null")
    )]
    pub(crate) rule: Option<String>,
    /// A bandwidth of your own (`> 0`) instead of a rule's.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) bandwidth: Option<f64>,
    /// How many evenly spaced points the density is evaluated at (`>= 2`,
    /// default 512), from 3 bandwidths below the smallest value to 3 above
    /// the largest.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) n_points: Option<Whole>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct KdeDto {
    /// The evaluation points.
    pub(crate) x: Vec<f64>,
    /// The density at each point of `x`.
    pub(crate) density: Vec<f64>,
    /// The bandwidth used.
    pub(crate) bandwidth: f64,
}

/// The rules `kde` picks a bandwidth by, as the wire names them.
pub(super) const KDE_RULES: [(&str, crate::distribution::BandwidthMethod); 2] = [
    ("silverman", crate::distribution::BandwidthMethod::Silverman),
    ("scott", crate::distribution::BandwidthMethod::Scott),
];

pub(crate) fn kde_dto(input: KdeInputDto) -> Result<KdeDto, WireError> {
    let data = input.data;
    if data.len() < 2 {
        return Err(WireError::too_few(
            "data",
            2,
            data.len(),
            format!(
                "data: a density needs at least 2 values, got {}",
                data.len()
            ),
        ));
    }
    if let Some(index) = data.iter().position(|v| !v.is_finite()) {
        return Err(WireError::new(
            code::VALUE_NOT_FINITE,
            Some(index),
            format!("data[{index}] is not a finite number"),
        )
        .about("data"));
    }
    let method = match (input.rule.as_deref(), input.bandwidth) {
        (Some(_), Some(_)) => {
            return Err(WireError::new(
                code::INVALID_OPTION,
                None,
                "rule and bandwidth are given together -- a rule picks the bandwidth, so give \
                 one or the other",
            )
            .about("bandwidth"))
        }
        (_, Some(h)) => {
            if !within(h, Bound::Open(0.0), Bound::Unbounded) {
                return Err(WireError::out_of_range(
                    "bandwidth",
                    Bound::Open(0.0),
                    Bound::Unbounded,
                    h,
                    format!("bandwidth must be > 0, got {h}"),
                ));
            }
            crate::distribution::BandwidthMethod::Manual(h)
        }
        (Some(rule), None) => named("rule", rule, &KDE_RULES)?,
        (None, None) => crate::distribution::BandwidthMethod::Silverman,
    };
    let n_points = match input.n_points {
        None => 512,
        Some(Whole(v)) if v >= 2.0 => Whole(v).count(),
        Some(Whole(v)) => {
            return Err(WireError::out_of_range(
                "n_points",
                Bound::Closed(2.0),
                Bound::Unbounded,
                v,
                format!("n_points must be at least 2, got {v}"),
            ))
        }
    };
    let r = crate::distribution::kde(&data, method, n_points).ok_or_else(|| {
        WireError::degenerate_data(
            "data: every value is the same, so a rule has no spread to pick a bandwidth from \
             -- give a bandwidth",
        )
        .about("data")
    })?;
    Ok(KdeDto {
        x: r.x,
        density: r.density,
        bandwidth: r.bandwidth,
    })
}
