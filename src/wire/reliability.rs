use super::*;

/// The first problem with values that must be finite and `> 0`, placed.
fn positive_values(param: &'static str, values: &[f64], min: usize) -> Result<(), WireError> {
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(WireError::new(
                code::VALUE_NOT_FINITE,
                Some(i),
                format!("{param}[{i}]: expected a finite number, got {v}"),
            )
            .about(param));
        }
        if v <= 0.0 {
            return Err(WireError::new(
                code::NON_POSITIVE_DATA,
                Some(i),
                format!("{param}[{i}]: must be > 0, got {v}"),
            )
            .about(param)
            .with("got", Detail::Num(v)));
        }
    }
    if values.len() < min {
        return Err(WireError::too_few(
            param,
            min,
            values.len(),
            format!(
                "{param}: at least {min} values are needed, got {}",
                values.len()
            ),
        ));
    }
    Ok(())
}

/// A finite number `> 0`, or `parameter_out_of_range`.
fn positive(param: &'static str, x: f64) -> Result<f64, WireError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(WireError::out_of_range(
            param,
            Bound::Open(0.0),
            Bound::Unbounded,
            x,
            format!("{param} must be a finite number > 0, got {x}"),
        ))
    }
}

// ── Weibull fits ──────────────────────────────────────────────────────

/// `{ failure_times }` — the C ABI request (WebAssembly takes the array).
#[cfg(feature = "ffi")]
/// `{ failure_times, suspension_times? }` — the C ABI request of the
/// median-rank regression, which also takes right-censored units.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct WeibullMrrRequestDto {
    pub(crate) failure_times: Vec<f64>,
    #[serde(default)]
    pub(crate) suspension_times: Vec<f64>,
}

/// `{ failure_times, suspension_times? }` — the C ABI request of the MLE,
/// which also takes right-censored units.
#[cfg(feature = "ffi")]
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct WeibullMleRequestDto {
    pub(crate) failure_times: Vec<f64>,
    #[serde(default)]
    pub(crate) suspension_times: Vec<f64>,
    #[serde(default)]
    pub(crate) confidence: Option<f64>,
    #[serde(default)]
    pub(crate) method: Option<String>,
    #[serde(default)]
    pub(crate) fractions_failed: Vec<f64>,
}

/// The interval methods `weibull_mle` takes, as `method` names them.
pub(crate) const INTERVAL_METHODS: [&str; 2] = ["wald", "likelihood_ratio"];

/// Two-sided intervals of the Weibull MLE at `confidence`: `wald` --
/// normal on the log scale from the observed Fisher information -- or
/// `likelihood_ratio` -- the profile-likelihood interval.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WeibullIntervalsDto {
    pub(crate) confidence: f64,
    #[cfg_attr(feature = "wasm", tsify(type = "\"wald\" | \"likelihood_ratio\""))]
    #[cfg_attr(
        all(test, feature = "wasm"),
        schemars(schema_with = "crate::wire::card_schema::interval_method")
    )]
    pub(crate) method: &'static str,
    pub(crate) shape: crate::wire::IntervalDto,
    pub(crate) scale: crate::wire::IntervalDto,
    /// The B-life intervals, aligned with `fractions_failed`.
    pub(crate) b_life: Vec<crate::wire::IntervalDto>,
}

/// Weibull maximum-likelihood fit.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WeibullMleDto {
    pub(crate) shape: f64,
    pub(crate) scale: f64,
    pub(crate) log_likelihood: f64,
    pub(crate) iterations: usize,
    /// The B-life at each of the requested `fractions_failed`.
    pub(crate) b_life: Vec<f64>,
    pub(crate) intervals: WeibullIntervalsDto,
    /// Asymptotic covariance of `(shape, scale)` -- the inverse of the
    /// observed Fisher information, rows and columns shape, scale. Pass
    /// it to `weibull_reliability` for B-life and reliability intervals.
    #[cfg_attr(feature = "wasm", tsify(type = "[[number, number], [number, number]]"))]
    pub(crate) covariance: [[f64; 2]; 2],
}

/// Weibull median-rank-regression fit.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WeibullMrrDto {
    pub(crate) shape: f64,
    pub(crate) scale: f64,
    pub(crate) r_squared: f64,
}

fn degenerate(method: &str) -> WireError {
    WireError::degenerate_data(format!(
        "{method}: failure_times has no spread (every value is the same), so the shape is undefined"
    ))
    .about("failure_times")
}

/// `suspensions` are right-censored units -- still running, or removed
/// unfailed, at that time; empty fits the failures alone.
pub(crate) fn weibull_mle_dto(
    times: &[f64],
    suspensions: &[f64],
    confidence: Option<f64>,
    method: Option<&str>,
    fractions_failed: &[f64],
) -> Result<WeibullMleDto, WireError> {
    let method = match method.unwrap_or("wald") {
        m @ ("wald" | "likelihood_ratio") => INTERVAL_METHODS
            .into_iter()
            .find(|n| *n == m)
            .expect("listed"),
        other => {
            return Err(WireError::unknown_option(
                "method",
                other,
                &INTERVAL_METHODS,
            ))
        }
    };
    positive_values("failure_times", times, 2)?;
    positive_values("suspension_times", suspensions, 0)?;
    fractions("fractions_failed", fractions_failed)?;
    let confidence = confidence.unwrap_or(0.95);
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(WireError::out_of_range(
            "confidence",
            Bound::Open(0.0),
            Bound::Open(1.0),
            confidence,
            format!("confidence must be strictly between 0 and 1, got {confidence}"),
        ));
    }
    let r = crate::weibull::weibull_mle_censored(times, suspensions)
        .ok_or_else(|| degenerate("weibull_mle"))?;
    let dto = |i: crate::weibull::WeibullInterval| crate::wire::IntervalDto {
        lower: i.lower,
        upper: i.upper,
    };
    let ra = crate::weibull::ReliabilityAnalysis::from_mle(&r);
    let b_life: Vec<f64> = fractions_failed
        .iter()
        .map(|&f| ra.b_life(f).expect("fraction checked inside (0, 1)"))
        .collect();
    let (shape, scale, b_life_intervals) = if method == "wald" {
        let checked = "confidence and fractions were checked above";
        (
            dto(r.shape_interval(confidence).expect(checked)),
            dto(r.scale_interval(confidence).expect(checked)),
            fractions_failed
                .iter()
                .map(|&f| dto(ra.b_life_interval(f, confidence).expect(checked).1))
                .collect(),
        )
    } else {
        use crate::weibull::{weibull_likelihood_interval, WeibullQuantity};
        let profile = |q| {
            weibull_likelihood_interval(times, suspensions, q, confidence)
                .map(|(_, i)| dto(i))
                .ok_or_else(|| {
                    WireError::invalid_input(
                        "weibull_mle: the likelihood does not fall far enough on one side for a \
                         likelihood-ratio limit (too few failures for it); use method \"wald\"",
                    )
                    .about("method")
                })
        };
        (
            profile(WeibullQuantity::Shape)?,
            profile(WeibullQuantity::Scale)?,
            fractions_failed
                .iter()
                .map(|&f| profile(WeibullQuantity::BLife(f)))
                .collect::<Result<_, _>>()?,
        )
    };
    let intervals = WeibullIntervalsDto {
        confidence,
        method,
        shape,
        scale,
        b_life: b_life_intervals,
    };
    Ok(WeibullMleDto {
        shape: r.shape,
        scale: r.scale,
        log_likelihood: r.log_likelihood,
        iterations: r.iterations,
        b_life,
        intervals,
        covariance: r.covariance,
    })
}

/// `suspensions` move the failures' ranks (Johnson); empty fits the
/// failures alone.
pub(crate) fn weibull_mrr_dto(
    times: &[f64],
    suspensions: &[f64],
) -> Result<WeibullMrrDto, WireError> {
    positive_values("failure_times", times, 2)?;
    positive_values("suspension_times", suspensions, 0)?;
    let r = crate::weibull::weibull_mrr_censored(times, suspensions)
        .ok_or_else(|| degenerate("weibull_mrr"))?;
    Ok(WeibullMrrDto {
        shape: r.shape,
        scale: r.scale,
        r_squared: r.r_squared,
    })
}

/// Fractions failed, each strictly inside (0, 1) -- the B-lives to report.
fn fractions(parameter: &'static str, values: &[f64]) -> Result<(), WireError> {
    for (i, &f) in values.iter().enumerate() {
        if !(f > 0.0 && f < 1.0) {
            let mut e = WireError::out_of_range(
                parameter,
                Bound::Open(0.0),
                Bound::Open(1.0),
                f,
                format!("{parameter}[{i}]: must be strictly inside (0, 1), got {f}"),
            );
            e.index = Some(i);
            return Err(e);
        }
    }
    Ok(())
}

// ── Weibull reliability ───────────────────────────────────────────────

/// `{ shape, scale, times?, fractions_failed?, covariance?, confidence? }`
/// — a fitted (or known) Weibull and the points to evaluate it at; with
/// the fit's `covariance`, intervals at `confidence`.
#[derive(Deserialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct WeibullReliabilityInputDto {
    pub(crate) shape: f64,
    pub(crate) scale: f64,
    /// Times at which to evaluate `R(t)` and `h(t)`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) times: Vec<f64>,
    /// Fractions failed (each in `(0, 1)`) whose B-life to report;
    /// `0.1` is B10. (The time to reliability `p` is the B-life at `1 − p`.)
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    pub(crate) fractions_failed: Vec<f64>,
    /// Covariance of the estimated `(shape, scale)` (`weibull_mle`'s
    /// `covariance`). With it the answer carries `intervals`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(
        feature = "wasm",
        tsify(type = "[[number, number], [number, number]] | null")
    )]
    pub(crate) covariance: Option<[[f64; 2]; 2]>,
    /// Confidence level of `intervals`, in (0, 1). Omitted: 0.95. Given
    /// without `covariance` it is refused -- there is nothing to apply it to.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional))]
    #[cfg_attr(feature = "wasm", tsify(type = "number | null"))]
    pub(crate) confidence: Option<f64>,
}

/// Two-sided intervals at `confidence`, aligned with the requested times
/// and fractions: delta method on `ln(−ln R)` and `ln t_p`.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WeibullReliabilityIntervalsDto {
    pub(crate) confidence: f64,
    pub(crate) reliability: Vec<crate::wire::IntervalDto>,
    pub(crate) b_life: Vec<crate::wire::IntervalDto>,
}

/// Reliability metrics of a Weibull, aligned with the input arrays.
#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct WeibullReliabilityDto {
    /// Mean time between (to) failure, `η·Γ(1 + 1/β)`.
    pub(crate) mtbf: f64,
    /// `R(t)` for each of `times`.
    pub(crate) reliability: Vec<f64>,
    /// `h(t)` for each of `times`.
    pub(crate) hazard_rate: Vec<f64>,
    /// The B-life for each of `fractions_failed`.
    pub(crate) b_life: Vec<f64>,
    /// Intervals for `reliability` and `b_life`; `null` without a
    /// `covariance`.
    pub(crate) intervals: Option<WeibullReliabilityIntervalsDto>,
}

pub(crate) fn weibull_reliability_dto(
    input: WeibullReliabilityInputDto,
) -> Result<WeibullReliabilityDto, WireError> {
    let shape = positive("shape", input.shape)?;
    let scale = positive("scale", input.scale)?;
    for (i, &t) in input.times.iter().enumerate() {
        if !t.is_finite() {
            return Err(WireError::new(
                code::VALUE_NOT_FINITE,
                Some(i),
                format!("times[{i}]: expected a finite number, got {t}"),
            )
            .about("times"));
        }
    }
    fractions("fractions_failed", &input.fractions_failed)?;
    let mut ra = crate::weibull::ReliabilityAnalysis::new(shape, scale)
        .expect("shape and scale were checked finite and > 0");
    let confidence = match (input.covariance, input.confidence) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(WireError::new(
                code::INVALID_OPTION,
                None,
                "confidence sets the level of the intervals, which need the fit's covariance",
            )
            .about("confidence"))
        }
        (Some(covariance), confidence) => {
            for (i, v) in covariance.iter().flatten().enumerate() {
                if !v.is_finite() {
                    return Err(WireError::new(
                        code::VALUE_NOT_FINITE,
                        Some(i),
                        format!("covariance: expected finite numbers, got {v}"),
                    )
                    .about("covariance"));
                }
            }
            ra = ra.with_covariance(covariance).ok_or_else(|| {
                WireError::new(
                    code::INVALID_OPTION,
                    None,
                    "covariance must be symmetric and positive definite",
                )
                .about("covariance")
            })?;
            let confidence = confidence.unwrap_or(0.95);
            if !(confidence > 0.0 && confidence < 1.0) {
                return Err(WireError::out_of_range(
                    "confidence",
                    Bound::Open(0.0),
                    Bound::Open(1.0),
                    confidence,
                    format!("confidence must be strictly between 0 and 1, got {confidence}"),
                ));
            }
            Some(confidence)
        }
    };
    let interval = |(_, i): (f64, crate::weibull::WeibullInterval)| crate::wire::IntervalDto {
        lower: i.lower,
        upper: i.upper,
    };
    let intervals = confidence.map(|confidence| WeibullReliabilityIntervalsDto {
        confidence,
        reliability: input
            .times
            .iter()
            .map(|&t| {
                interval(
                    ra.reliability_interval(t, confidence)
                        .expect("covariance, confidence and time were checked"),
                )
            })
            .collect(),
        b_life: input
            .fractions_failed
            .iter()
            .map(|&f| {
                interval(
                    ra.b_life_interval(f, confidence)
                        .expect("covariance, confidence and fraction were checked"),
                )
            })
            .collect(),
    });
    Ok(WeibullReliabilityDto {
        mtbf: ra.mtbf(),
        reliability: input.times.iter().map(|&t| ra.reliability(t)).collect(),
        hazard_rate: input.times.iter().map(|&t| ra.hazard_rate(t)).collect(),
        b_life: input
            .fractions_failed
            .iter()
            .map(|&f| ra.b_life(f).expect("fraction checked inside (0, 1)"))
            .collect(),
        intervals,
    })
}

// ── Sigma level ↔ PPM ─────────────────────────────────────────────────

/// PPM at a sigma level (1.5σ shift convention).
pub(crate) fn sigma_to_ppm_value(sigma: f64) -> Result<f64, WireError> {
    if !sigma.is_finite() {
        return Err(WireError::new(
            code::VALUE_NOT_FINITE,
            None,
            format!("sigma must be a finite number, got {sigma}"),
        )
        .about("sigma"));
    }
    Ok(crate::capability::sigma_to_ppm(sigma))
}

/// Sigma level at a PPM, for `ppm` strictly inside `(0, 1_000_000)`.
pub(crate) fn ppm_to_sigma_value(ppm: f64) -> Result<f64, WireError> {
    crate::capability::ppm_to_sigma(ppm).ok_or_else(|| {
        WireError::out_of_range(
            "ppm",
            Bound::Open(0.0),
            Bound::Open(1_000_000.0),
            ppm,
            format!("ppm must be finite and strictly inside (0, 1000000), got {ppm}"),
        )
    })
}

// ── Box-Cox capability ────────────────────────────────────────────────

#[derive(Deserialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
#[serde(deny_unknown_fields)]
pub(crate) struct BoxcoxCapabilityInputDto {
    pub(crate) data: Vec<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) usl: Option<f64>,
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "number | null"))]
    pub(crate) lsl: Option<f64>,
    /// `[min, max]` lambda search range; defaults to `[-5, 5]`.
    #[serde(default)]
    #[cfg_attr(feature = "wasm", tsify(optional, type = "[number, number] | null"))]
    pub(crate) lambda_range: Option<[f64; 2]>,
}

#[derive(Serialize, Debug)]
#[cfg_attr(feature = "wasm", derive(tsify::Tsify))]
#[cfg_attr(all(test, feature = "wasm"), derive(schemars::JsonSchema))]
#[cfg_attr(feature = "wasm", tsify(missing_as_null))]
pub(crate) struct BoxcoxCapabilityDto {
    /// Estimated optimal Box-Cox parameter. `0` is a log transform, `1` the
    /// identity, `0.5` approximately a square root.
    pub(crate) lambda: f64,
    /// `true` when the likelihood maximum is on an end of `lambda_range`, so
    /// `lambda` is that limit rather than an interior estimate.
    pub(crate) lambda_at_bound: bool,
    /// Every index below is on the **transformed** scale, which is where the
    /// normal-theory formulas are valid -- they are not comparable to indices
    /// computed on the raw non-normal data.
    pub(crate) cp: Option<f64>,
    pub(crate) cpk: Option<f64>,
    pub(crate) cpu: Option<f64>,
    pub(crate) cpl: Option<f64>,
    pub(crate) pp: Option<f64>,
    pub(crate) ppk: Option<f64>,
    pub(crate) ppu: Option<f64>,
    pub(crate) ppl: Option<f64>,
    pub(crate) cpm: Option<f64>,
}

pub(crate) fn boxcox_capability_dto(
    input: BoxcoxCapabilityInputDto,
) -> Result<BoxcoxCapabilityDto, WireError> {
    use crate::capability::NonNormalCapabilityError as E;
    positive_values("data", &input.data, 4)?;
    for (name, limit) in [("usl", input.usl), ("lsl", input.lsl)] {
        if let Some(v) = limit {
            positive(name, v)?;
        }
    }
    let range = input
        .lambda_range
        .map_or(crate::capability::DEFAULT_LAMBDA_RANGE, |[lo, hi]| (lo, hi));
    let result = crate::capability::boxcox_capability(&input.data, input.usl, input.lsl, range)
        .map_err(|e| {
            let message = format!("boxcox_capability: {e}");
            match e {
                E::InvalidLambdaRange => {
                    WireError::new(code::INVALID_OPTION, None, message).about("lambda_range")
                }
                E::CapabilityError => WireError::invalid_input(message).about("data"),
                // Checked above with their place; kept for completeness.
                E::NonPositiveData => {
                    WireError::new(code::NON_POSITIVE_DATA, None, message).about("data")
                }
                E::NonFiniteData => {
                    WireError::new(code::VALUE_NOT_FINITE, None, message).about("data")
                }
                E::InsufficientData => {
                    WireError::new(code::INSUFFICIENT_DATA, None, message).about("data")
                }
                E::SpecTransformError => WireError::invalid_input(message),
            }
        })?;
    let i = result.indices.as_ref();
    Ok(BoxcoxCapabilityDto {
        lambda: result.lambda,
        lambda_at_bound: result.lambda_at_bound,
        cp: i.and_then(|i| i.cp),
        cpk: i.and_then(|i| i.cpk),
        cpu: i.and_then(|i| i.cpu),
        cpl: i.and_then(|i| i.cpl),
        pp: i.and_then(|i| i.pp),
        ppk: i.and_then(|i| i.ppk),
        ppu: i.and_then(|i| i.ppu),
        ppl: i.and_then(|i| i.ppl),
        cpm: i.and_then(|i| i.cpm),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weibull_fits_refuse_with_the_place() {
        let e = weibull_mle_dto(&[10.0, 20.0], &[30.0, -1.0], None, None, &[]).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref(), e.index),
            ("non_positive_data", Some("suspension_times"), Some(1))
        );
        let fit = weibull_mle_dto(&[55.0, 187.0, 216.0], &[361.0, 373.0], None, None, &[]).unwrap();
        let alone = weibull_mle_dto(&[55.0, 187.0, 216.0], &[], None, None, &[]).unwrap();
        assert!(fit.scale > alone.scale);
        assert_eq!(fit.intervals.confidence, 0.95);
        assert!(fit.intervals.shape.lower < fit.shape && fit.shape < fit.intervals.shape.upper);
        assert!(fit.intervals.scale.lower < fit.scale && fit.scale < fit.intervals.scale.upper);
        let e = weibull_mle_dto(&[55.0, 187.0, 216.0], &[], Some(1.0), None, &[]).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("parameter_out_of_range", Some("confidence"))
        );
        let e = weibull_mle_dto(&[10.0, -1.0], &[], None, None, &[]).unwrap_err();
        assert_eq!(
            (e.code, e.index, e.parameter.as_deref()),
            ("non_positive_data", Some(1), Some("failure_times"))
        );
        let e = weibull_mrr_dto(&[10.0, f64::NAN], &[]).unwrap_err();
        assert_eq!((e.code, e.index), ("value_not_finite", Some(1)));
        let e = weibull_mrr_dto(&[10.0], &[]).unwrap_err();
        assert_eq!(
            e.details,
            vec![("min", Detail::Num(2.0)), ("got", Detail::Num(1.0))]
        );
        let e = weibull_mle_dto(&[5.0, 5.0, 5.0], &[], None, None, &[]).unwrap_err();
        assert_eq!(e.code, "degenerate_data");
        let ok = weibull_mrr_dto(&[150.0, 200.0, 250.0, 300.0, 350.0, 400.0], &[]).unwrap();
        assert!(ok.shape > 0.0 && ok.r_squared > 0.9);
        let censored =
            weibull_mrr_dto(&[150.0, 200.0, 250.0, 300.0, 350.0, 400.0], &[450.0, 450.0]).unwrap();
        assert!(censored.scale > ok.scale);
        let e = weibull_mrr_dto(&[150.0, 200.0], &[0.0]).unwrap_err();
        assert_eq!(e.parameter.as_deref(), Some("suspension_times"));
    }

    #[test]
    fn reliability_is_aligned_with_its_inputs() {
        let r = weibull_reliability_dto(WeibullReliabilityInputDto {
            shape: 2.0,
            scale: 100.0,
            times: vec![0.0, 100.0],
            fractions_failed: vec![0.1, 0.5],
            covariance: None,
            confidence: None,
        })
        .unwrap();
        assert!((r.reliability[1] - (-1.0f64).exp()).abs() < 1e-12);
        assert_eq!(r.reliability[0], 1.0);
        assert_eq!((r.hazard_rate.len(), r.b_life.len()), (2, 2));
        // B10 = η·(−ln 0.9)^(1/β)
        assert!((r.b_life[0] - 100.0 * (-(0.9f64).ln()).sqrt()).abs() < 1e-9);
        assert!((r.mtbf - 100.0 * 0.886_226_925_452_758).abs() < 1e-9);

        let e = weibull_reliability_dto(WeibullReliabilityInputDto {
            shape: 0.0,
            scale: 1.0,
            times: vec![],
            fractions_failed: vec![],
            covariance: None,
            confidence: None,
        })
        .unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("parameter_out_of_range", Some("shape"))
        );
        let e = weibull_reliability_dto(WeibullReliabilityInputDto {
            shape: 1.0,
            scale: 1.0,
            times: vec![],
            fractions_failed: vec![0.5, 1.0],
            covariance: None,
            confidence: None,
        })
        .unwrap_err();
        assert_eq!(
            (e.code, e.index, e.parameter.as_deref()),
            ("parameter_out_of_range", Some(1), Some("fractions_failed"))
        );
    }

    #[test]
    fn the_mle_s_intervals_take_a_method() {
        let (f, s) = (
            &[55.0, 187.0, 216.0, 240.0, 244.0, 335.0][..],
            &[361.0, 373.0][..],
        );
        let wald = weibull_mle_dto(f, s, Some(0.9), None, &[]).unwrap();
        assert_eq!(wald.intervals.method, "wald");
        let lr = weibull_mle_dto(f, s, Some(0.9), Some("likelihood_ratio"), &[]).unwrap();
        assert_eq!(lr.intervals.method, "likelihood_ratio");
        let (_, core) = crate::weibull::weibull_likelihood_interval(
            f,
            s,
            crate::weibull::WeibullQuantity::Scale,
            0.9,
        )
        .unwrap();
        assert_eq!(
            (lr.intervals.scale.lower, lr.intervals.scale.upper),
            (core.lower, core.upper)
        );
        // Same fit, same covariance: only the intervals differ.
        assert_eq!((lr.shape, lr.covariance), (wald.shape, wald.covariance));
        assert_ne!(lr.intervals.shape, wald.intervals.shape);
        let e = weibull_mle_dto(f, s, None, Some("bootstrap"), &[]).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("unknown_option", Some("method"))
        );
        // B-lives at the requested fractions, by the same method.
        let wald = weibull_mle_dto(f, s, Some(0.9), None, &[0.1, 0.5]).unwrap();
        let lr = weibull_mle_dto(f, s, Some(0.9), Some("likelihood_ratio"), &[0.1, 0.5]).unwrap();
        assert_eq!(wald.b_life, lr.b_life);
        assert_eq!(
            (wald.intervals.b_life.len(), lr.intervals.b_life.len()),
            (2, 2)
        );
        let core = crate::weibull::weibull_mle_censored(f, s).unwrap();
        let (b10, ci) = core.b_life_interval(0.1, 0.9).unwrap();
        assert_eq!(
            (
                wald.b_life[0],
                wald.intervals.b_life[0].lower,
                wald.intervals.b_life[0].upper
            ),
            (b10, ci.lower, ci.upper)
        );
        let (_, lr10) = crate::weibull::weibull_likelihood_interval(
            f,
            s,
            crate::weibull::WeibullQuantity::BLife(0.1),
            0.9,
        )
        .unwrap();
        assert_eq!(
            (lr.intervals.b_life[0].lower, lr.intervals.b_life[0].upper),
            (lr10.lower, lr10.upper)
        );
        let e = weibull_mle_dto(f, s, None, None, &[0.1, 1.0]).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref(), e.index),
            ("parameter_out_of_range", Some("fractions_failed"), Some(1))
        );
    }

    /// The fit's covariance, passed through, gives the intervals the
    /// core gives the fit -- one definition.
    #[test]
    fn reliability_intervals_come_from_the_fit_s_covariance() {
        let times = [55.0, 187.0, 216.0, 240.0, 244.0, 335.0, 361.0, 373.0];
        let fit = weibull_mle_dto(&times, &[400.0, 400.0], None, None, &[]).unwrap();
        let input = |covariance, confidence| WeibullReliabilityInputDto {
            shape: fit.shape,
            scale: fit.scale,
            times: vec![0.0, 150.0],
            fractions_failed: vec![0.1],
            covariance,
            confidence,
        };
        let r = weibull_reliability_dto(input(Some(fit.covariance), Some(0.9))).unwrap();
        let i = r.intervals.as_ref().expect("covariance given");
        assert_eq!(i.confidence, 0.9);
        assert_eq!((i.reliability.len(), i.b_life.len()), (2, 1));
        assert_eq!((i.reliability[0].lower, i.reliability[0].upper), (1.0, 1.0));
        assert!(
            i.reliability[1].lower < r.reliability[1] && r.reliability[1] < i.reliability[1].upper
        );
        let core = crate::weibull::weibull_mle_censored(&times, &[400.0, 400.0]).unwrap();
        let (b10, ci) = core.b_life_interval(0.1, 0.9).unwrap();
        assert_eq!(
            (r.b_life[0], i.b_life[0].lower, i.b_life[0].upper),
            (b10, ci.lower, ci.upper)
        );
        let r = weibull_reliability_dto(input(Some(fit.covariance), None)).unwrap();
        assert_eq!(r.intervals.expect("default level").confidence, 0.95);
        assert!(weibull_reliability_dto(input(None, None))
            .unwrap()
            .intervals
            .is_none());

        let refused = |covariance, confidence| {
            let e = weibull_reliability_dto(input(covariance, confidence)).unwrap_err();
            (e.code, e.parameter, e.index)
        };
        assert_eq!(
            refused(None, Some(0.9)),
            ("invalid_option", Some("confidence".into()), None)
        );
        assert_eq!(
            refused(Some([[0.04, 2.0], [2.0, 25.0]]), None),
            ("invalid_option", Some("covariance".into()), None)
        );
        assert_eq!(
            refused(Some([[0.04, 0.1], [0.1, f64::INFINITY]]), None),
            ("value_not_finite", Some("covariance".into()), Some(3))
        );
        assert_eq!(
            refused(Some(fit.covariance), Some(1.0)),
            ("parameter_out_of_range", Some("confidence".into()), None)
        );
    }

    #[test]
    fn sigma_and_ppm_refuse_by_code() {
        assert!((ppm_to_sigma_value(3.4).unwrap() - 6.0).abs() < 1e-2);
        let e = ppm_to_sigma_value(0.0).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("parameter_out_of_range", Some("ppm"))
        );
        // (0, 1 000 000): both ends open.
        assert_eq!(
            e.details,
            vec![
                ("min", Detail::Null),
                ("exclusive_min", Detail::Num(0.0)),
                ("max", Detail::Null),
                ("exclusive_max", Detail::Num(1_000_000.0)),
                ("got", Detail::Num(0.0)),
            ]
        );
        let e = sigma_to_ppm_value(f64::NAN).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("value_not_finite", Some("sigma"))
        );
    }

    #[test]
    fn boxcox_refusals_name_their_input() {
        let input =
            |data: Vec<f64>, usl: Option<f64>, range: Option<[f64; 2]>| BoxcoxCapabilityInputDto {
                data,
                usl,
                lsl: None,
                lambda_range: range,
            };
        let e =
            boxcox_capability_dto(input(vec![1.0, 2.0, 0.0, 3.0], Some(9.0), None)).unwrap_err();
        assert_eq!((e.code, e.index), ("non_positive_data", Some(2)));
        let e = boxcox_capability_dto(input(vec![1.0, 2.0, 3.0], Some(9.0), None)).unwrap_err();
        assert_eq!(
            e.details,
            vec![("min", Detail::Num(4.0)), ("got", Detail::Num(3.0))]
        );
        let e =
            boxcox_capability_dto(input(vec![1.0, 2.0, 3.0, 4.0], Some(-1.0), None)).unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("parameter_out_of_range", Some("usl"))
        );
        let e = boxcox_capability_dto(input(vec![1.0, 2.0, 3.0, 4.0], Some(9.0), Some([2.0, 1.0])))
            .unwrap_err();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("invalid_option", Some("lambda_range"))
        );
    }
}
