//! Gage repeatability and reproducibility.

use super::*;

#[derive(Deserialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct GageRRInputDto {
    pub(crate) measurements: Vec<Vec<Vec<f64>>>,
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) tolerance: Option<f64>,
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct GageChartLimitsDto {
    pub(crate) center: f64,
    pub(crate) ucl: f64,
    pub(crate) lcl: f64,
}

impl From<crate::msa::GageChartLimits> for GageChartLimitsDto {
    fn from(l: crate::msa::GageChartLimits) -> Self {
        GageChartLimitsDto {
            center: l.center,
            ucl: l.ucl,
            lcl: l.lcl,
        }
    }
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct GageRRResultDto {
    /// The range chart the method plots, from the same R̄ the components use.
    pub(crate) range_chart: GageChartLimitsDto,
    /// The average chart the method plots.
    pub(crate) average_chart: GageChartLimitsDto,
    pub(crate) ev: f64,
    pub(crate) av: f64,
    pub(crate) grr: f64,
    pub(crate) pv: f64,
    pub(crate) tv: f64,
    pub(crate) percent_ev: f64,
    pub(crate) percent_av: f64,
    pub(crate) percent_grr: f64,
    pub(crate) percent_pv: f64,
    pub(crate) percent_tolerance: Option<f64>,
    pub(crate) ndc: u32,
    pub(crate) status: String,
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct GageRRAnovaResultDto {
    pub(crate) anova_table: Vec<AnovaRowDto>,
    pub(crate) variance_components: VarianceComponentsDto,
    pub(crate) ev: f64,
    pub(crate) av: f64,
    pub(crate) grr: f64,
    pub(crate) pv: f64,
    pub(crate) tv: f64,
    pub(crate) percent_grr: f64,
    pub(crate) percent_tolerance: Option<f64>,
    pub(crate) ndc: u32,
    pub(crate) status: String,
    pub(crate) interaction_significant: bool,
    pub(crate) interaction_pooled: bool,
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct AnovaRowDto {
    pub(crate) source: String,
    pub(crate) df: f64,
    pub(crate) ss: f64,
    pub(crate) ms: f64,
    pub(crate) f_value: Option<f64>,
    pub(crate) p_value: Option<f64>,
}

#[derive(Serialize)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct VarianceComponentsDto {
    pub(crate) part: f64,
    pub(crate) operator: f64,
    pub(crate) interaction: f64,
    pub(crate) repeatability: f64,
    pub(crate) reproducibility: f64,
    pub(crate) total: f64,
}

pub(crate) fn grr_status_str(status: crate::msa::GrrStatus) -> &'static str {
    match status {
        crate::msa::GrrStatus::Acceptable => "Acceptable",
        crate::msa::GrrStatus::Marginal => "Marginal",
        crate::msa::GrrStatus::Unacceptable => "Unacceptable",
    }
}

/// The measurements of a Gage R&R study, `measurements[part][operator][trial]`,
/// refused where they go wrong: too few parts, operators or trials, or a cell
/// of another size than the first (`dimension_mismatch` naming the part).
pub(super) fn check_gage_shape(
    measurements: &[Vec<Vec<f64>>],
) -> Result<(usize, usize, usize), WireError> {
    let parts = measurements.len();
    if parts < 2 {
        return Err(WireError::too_few(
            "measurements",
            2,
            parts,
            format!("measurements: at least 2 parts are needed, got {parts}"),
        ));
    }
    let operators = measurements[0].len();
    if operators < 2 {
        return Err(WireError::too_few(
            "measurements[0]",
            2,
            operators,
            format!("measurements[0]: at least 2 operators are needed, got {operators}"),
        ));
    }
    let trials = measurements[0][0].len();
    if trials < 2 {
        return Err(WireError::too_few(
            "measurements[0][0]",
            2,
            trials,
            format!("measurements[0][0]: at least 2 trials are needed, got {trials}"),
        ));
    }
    for (p, part) in measurements.iter().enumerate() {
        if part.len() != operators {
            return Err(WireError::new(
                code::DIMENSION_MISMATCH,
                Some(p),
                format!(
                    "measurements[{p}] has {} operators; measurements[0] has {operators}",
                    part.len()
                ),
            )
            .about("measurements")
            .with("expected", Detail::Num(operators as f64))
            .with("got", Detail::Num(part.len() as f64)));
        }
        if let Some(o) = part.iter().position(|cell| cell.len() != trials) {
            return Err(WireError::new(
                code::DIMENSION_MISMATCH,
                Some(o),
                format!(
                    "measurements[{p}][{o}] has {} trials; measurements[0][0] has {trials}",
                    part[o].len()
                ),
            )
            .about(format!("measurements[{p}]"))
            .with("expected", Detail::Num(trials as f64))
            .with("got", Detail::Num(part[o].len() as f64)));
        }
    }
    Ok((parts, operators, trials))
}

pub(crate) fn gage_rr_xbar_r_dto(dto: GageRRInputDto) -> Result<GageRRResultDto, WireError> {
    let (parts, operators, trials) = check_gage_shape(&dto.measurements)?;
    // The method's K-factor tables cover these sizes only.
    for (name, at, got, max) in [
        ("trials", "measurements[0][0]", trials, 3),
        ("operators", "measurements[0]", operators, 3),
        ("parts", "measurements", parts, 10),
    ] {
        if got > max {
            return Err(WireError::out_of_range(
                // `parameter` names the array whose length it is.
                match at {
                    "measurements" => "measurements",
                    "measurements[0]" => "measurements[0]",
                    _ => "measurements[0][0]",
                },
                Bound::Closed(2.0),
                Bound::Closed(max as f64),
                got as f64,
                format!("{at}: the X̄-R method supports 2 to {max} {name}, got {got}"),
            ));
        }
    }
    let input = crate::msa::GageRRInput {
        measurements: dto.measurements,
        tolerance: dto.tolerance,
    };
    let result = crate::msa::gage_rr_xbar_r(&input)
        .map_err(|e| WireError::invalid_input(e).about("measurements"))?;
    Ok(GageRRResultDto {
        range_chart: result.range_chart.into(),
        average_chart: result.average_chart.into(),
        ev: result.ev,
        av: result.av,
        grr: result.grr,
        pv: result.pv,
        tv: result.tv,
        percent_ev: result.percent_ev,
        percent_av: result.percent_av,
        percent_grr: result.percent_grr,
        percent_pv: result.percent_pv,
        percent_tolerance: result.percent_tolerance,
        ndc: result.ndc,
        status: grr_status_str(result.status).to_owned(),
    })
}

pub(crate) fn gage_rr_anova_dto(dto: GageRRInputDto) -> Result<GageRRAnovaResultDto, WireError> {
    check_gage_shape(&dto.measurements)?;
    let input = crate::msa::GageRRInput {
        measurements: dto.measurements,
        tolerance: dto.tolerance,
    };
    let result = crate::msa::gage_rr_anova(&input)
        .map_err(|e| WireError::invalid_input(e).about("measurements"))?;
    let anova_table = result
        .anova_table
        .rows
        .iter()
        .map(|r| AnovaRowDto {
            source: r.source.clone(),
            df: r.df,
            ss: r.ss,
            ms: r.ms,
            f_value: r.f_value,
            p_value: r.p_value,
        })
        .collect();
    let vc = &result.variance_components;
    Ok(GageRRAnovaResultDto {
        anova_table,
        variance_components: VarianceComponentsDto {
            part: vc.part,
            operator: vc.operator,
            interaction: vc.interaction,
            repeatability: vc.repeatability,
            reproducibility: vc.reproducibility,
            total: vc.total,
        },
        ev: result.ev,
        av: result.av,
        grr: result.grr,
        pv: result.pv,
        tv: result.tv,
        percent_grr: result.percent_grr,
        percent_tolerance: result.percent_tolerance,
        ndc: result.ndc,
        status: grr_status_str(result.status).to_owned(),
        interaction_significant: result.interaction_significant,
        interaction_pooled: result.interaction_pooled,
    })
}
