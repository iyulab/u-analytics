/// Every refusal names what it is about (C464): these were strings that
/// left `parameter` empty, several naming two settings in one sentence.
#[test]
fn refusals_name_their_parameter() {
    use super::*;
    let cap = |v: serde_json::Value| {
        capability_dto(serde_json::from_value(v).expect("valid shape")).expect_err("refused")
    };
    let e = cap(serde_json::json!({ "data": [1.0, 2.0, 3.0] }));
    assert_eq!((e.code, e.parameter.as_deref()), ("no_specification", None));
    let e = cap(serde_json::json!({ "data": [1.0, 2.0, 3.0], "usl": 1.0, "lsl": 2.0 }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("usl"))
    );
    let e = cap(serde_json::json!({ "data": [1.0], "usl": 2.0 }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("data"))
    );

    let e = percentile_capability_dto(
        serde_json::from_value(
            serde_json::json!({ "data": [1.0, 2.0, 3.0, 4.0, 5.0], "usl": 2.0 }),
        )
        .unwrap(),
    )
    .err()
    .expect("5 < 20");
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("data"))
    );

    // The family: named, refused by name, or refused at the first value its
    // support excludes -- and the result says which one it fitted.
    let pct = |extra: serde_json::Value| {
        let mut body = serde_json::json!({
            "data": (1..=30).map(|i| 10.0 + (i % 7) as f64 * 0.3).collect::<Vec<_>>(),
            "usl": 14.0, "lsl": 8.0,
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        percentile_capability_dto(serde_json::from_value(body).unwrap())
    };
    let ok = pct(serde_json::json!({ "distribution": "Normal" })).expect("normal fits");
    assert_eq!(ok.distribution, "Normal");
    assert_eq!(
        ok.parameters.keys().map(String::as_str).collect::<Vec<_>>(),
        ["mu", "sigma"]
    );
    assert_ne!(
        pct(serde_json::json!({})).expect("auto").distribution,
        "Auto"
    );
    let e = pct(serde_json::json!({ "distribution": "normal" }))
        .err()
        .expect("unknown");
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("unknown_option", Some("distribution"))
    );
    let mut low: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    low[4] = -2.0;
    let e = pct(serde_json::json!({ "data": low, "lsl": -5.0, "distribution": "Weibull" }))
        .err()
        .expect("weibull needs positive data");
    assert_eq!(
        (e.code, e.parameter.as_deref(), e.index),
        ("non_positive_data", Some("data"), Some(4))
    );

    let grr = |m: serde_json::Value| {
        gage_rr_xbar_r_dto(
            serde_json::from_value(serde_json::json!({ "measurements": m })).unwrap(),
        )
        .err()
        .expect("refused")
    };
    let e = grr(serde_json::json!([
        [[1.0, 2.0], [1.0, 2.0]],
        [[1.0, 2.0], [1.0]]
    ]));
    assert_eq!(
        (e.code, e.parameter.as_deref(), e.index),
        ("dimension_mismatch", Some("measurements[1]"), Some(1))
    );
    let e = grr(serde_json::json!([
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]
    ]));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("measurements[0][0]"))
    );

    let e = imr_dto(vec![1.0], crate::spc::RuleSet::default(), None).expect_err("one value");
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("values"))
    );

    let e = run_rules_dto(
        vec![1.0],
        LimitsInputDto {
            ucl: 1.0,
            cl: 2.0,
            lcl: 0.0,
        },
        crate::spc::RuleSet::default(),
    )
    .expect_err("ucl below cl");
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("limits.ucl"))
    );

    let e = seasonality_dto(SeasonalityInputDto { data: vec![1.0; 3] }).expect_err("too short");
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("data"))
    );
}

/// Row walkers reported the row (`index`) but not whose rows they were.
#[test]
fn count_rows_name_their_argument_alongside_the_row() {
    let e = super::count_pairs(&serde_json::json!([[1, 10], [2]]), "samples")
        .expect_err("a row that is not a pair");
    assert_eq!(
        (e.code, e.parameter.as_deref(), e.index),
        ("malformed_input", Some("samples"), Some(1))
    );
    let e = super::rate_pairs(&serde_json::json!([[1, 2.0], [1.5, 2.0]]), "samples")
        .expect_err("1.5 defects");
    assert_eq!(
        (e.parameter.as_deref(), e.index),
        (Some("samples"), Some(1))
    );
    let e = super::count_rows(&serde_json::json!([3, -1]), "defects").expect_err("negative");
    assert_eq!(
        (e.parameter.as_deref(), e.index),
        (Some("defects"), Some(1))
    );
}

#[test]
fn pelt_options_are_refused_by_name_with_their_values() {
    use super::{pelt_dto, Detail, PeltInputDto, PeltPenaltyDto, Whole};
    let input = |cost: &str, penalty: PeltPenaltyDto, min_segment_len: f64| PeltInputDto {
        data: vec![0.0, 0.0, 5.0, 5.0],
        cost: cost.to_string(),
        penalty,
        min_segment_len: Some(Whole(min_segment_len)),
    };
    let bic = || PeltPenaltyDto::Named("bic".into());

    let e = pelt_dto(input("l1", bic(), 2.0)).err().unwrap();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("unknown_option", Some("cost"))
    );
    assert_eq!(
        e.details[1],
        ("expected", Detail::List(vec!["l2", "normal"]))
    );

    let e = pelt_dto(input("l2", PeltPenaltyDto::Named("aic".into()), 2.0))
        .err()
        .unwrap();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("unknown_option", Some("penalty"))
    );
    assert_eq!(e.details[0], ("got", Detail::Text("aic".into())));

    let e = pelt_dto(input("l2", PeltPenaltyDto::Value(-1.0), 2.0))
        .err()
        .unwrap();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("penalty"))
    );
    assert_eq!(
        e.details,
        vec![
            ("min", Detail::Null),
            ("exclusive_min", Detail::Num(0.0)),
            ("max", Detail::Null),
            ("got", Detail::Num(-1.0))
        ]
    );

    // A closed bound keeps its shape: `min`, no `exclusive_min`. A
    // negative length is refused by the same check, in the same shape.
    for got in [1.0, 0.0, -1.0] {
        let e = pelt_dto(input("l2", bic(), got)).err().unwrap();
        assert_eq!(
            (e.code, e.parameter.as_deref()),
            ("parameter_out_of_range", Some("min_segment_len"))
        );
        assert_eq!(
            e.details,
            vec![
                ("min", Detail::Num(2.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(got))
            ]
        );
    }
    assert!(pelt_dto(input("l2", bic(), 2.0)).is_ok());

    let mut empty = input("l2", bic(), 2.0);
    empty.data.clear();
    let e = pelt_dto(empty).err().unwrap();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("empty_input", Some("data"))
    );
}

#[test]
fn too_few_values_carry_min_and_got() {
    let e = super::at_least(vec![1.0], 3, "data").unwrap_err();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("data"))
    );
    assert_eq!(
        e.details,
        vec![
            ("min", super::Detail::Num(3.0)),
            ("got", super::Detail::Num(1.0))
        ]
    );
}

use super::code;
use super::*;
use serde_json::json;

fn err<T: std::fmt::Debug>(r: Result<T, WireError>) -> (&'static str, Option<usize>, String) {
    let e = r.expect_err("must be refused");
    (e.code, e.index, e.message)
}

/// A count that failed to deserialize used to carry no row at all
/// (`invalid type: floating point 1.5, expected u64`): the count is now
/// read as a JSON number and refused with its position.
#[test]
fn a_count_that_is_not_a_whole_number_is_refused_with_its_row() {
    for bad in [json!(1.5), json!(-1), json!("3"), json!(null), json!(1e300)] {
        let (c, i, m) = err(count_rows(&json!([2, 0, bad]), "defects"));
        assert_eq!((c, i), (code::COUNT_NOT_WHOLE.name(), Some(2)), "{m}");
        assert!(m.starts_with("defects[2]"), "{m}");
    }
    let (c, i, _) = err(count_pairs(&json!([[1, 10], [2.5, 10]]), "samples"));
    assert_eq!((c, i), (code::COUNT_NOT_WHOLE.name(), Some(1)));
    let (c, i, _) = err(rate_pairs(&json!([[1, 1.0], [0.5, 2.0]]), "samples"));
    assert_eq!((c, i), (code::COUNT_NOT_WHOLE.name(), Some(1)));
}

/// The other half of a `[defectives, sample_size]` pair has its own domain,
/// so it has its own code: `count_not_whole` on a pair row used to mean
/// either member, and which one was readable only in the message.
#[test]
fn every_way_a_sample_size_can_be_wrong_carries_one_code() {
    for bad in [
        json!(0),
        json!(-3),
        json!(10.5),
        json!("10"),
        json!(null),
        json!(1e300),
    ] {
        let (c, i, m) = err(count_pairs(&json!([[1, 10], [1, bad]]), "samples"));
        assert_eq!((c, i), (code::SAMPLE_SIZE_NOT_WHOLE.name(), Some(1)), "{m}");
        assert!(m.contains("sample size"), "{m}");
        assert!(m.contains("at least 1"), "{m}");
    }
    // Defectives are checked first, and keep the count code.
    let (c, i, m) = err(count_pairs(&json!([[1, 10], [1.5, 0]]), "samples"));
    assert_eq!((c, i), (code::COUNT_NOT_WHOLE.name(), Some(1)), "{m}");
    assert!(m.contains("defectives"), "{m}");
    // An NP chart's single size is not an element, so it carries no position.
    for bad in [json!(0), json!(-3), json!(10.5)] {
        let (c, i, _) = err(sample_size_value(&bad, "sample_size"));
        assert_eq!((c, i), (code::SAMPLE_SIZE_NOT_WHOLE.name(), None));
    }
}

#[test]
fn whole_counts_written_as_floats_are_accepted() {
    // A JS number is a double; 3 and 3.0 are the same value.
    assert_eq!(
        count_rows(&json!([3.0, 0, 7]), "c").expect("whole"),
        vec![3, 0, 7]
    );
    assert_eq!(sample_size_value(&json!(100.0), "n").expect("whole"), 100);
    assert_eq!(
        count_pairs(&json!([[0, 1], [3.0, 10.0]]), "s").expect("whole"),
        vec![(0, 1), (3, 10)]
    );
}

#[test]
fn a_row_that_is_not_a_pair_is_malformed_at_its_row() {
    let (c, i, _) = err(count_pairs(&json!([[1, 10], [1, 2, 3]]), "samples"));
    assert_eq!((c, i), (code::MALFORMED_INPUT.name(), Some(1)));
    let (c, i, _) = err(rate_pairs(&json!([[1, 1.0], 4]), "samples"));
    assert_eq!((c, i), (code::MALFORMED_INPUT.name(), Some(1)));
    let (c, i, _) = err(count_pairs(&json!({ "samples": [] }), "samples"));
    assert_eq!((c, i), (code::MALFORMED_INPUT.name(), None));
    let (c, i, _) = err(rate_pairs(&json!([[1, 1.0], [2, "x"]]), "samples"));
    assert_eq!((c, i), (code::UNITS_NOT_POSITIVE.name(), Some(1)));
}

/// The code and `parameter` together tell every chart refusal apart. The
/// two that state a domain share `parameter_out_of_range` and differ by
/// `parameter` (the subgroups, or the standard named) and carry the
/// domain; every other reason has its own code.
#[test]
fn every_chart_error_is_told_apart_by_code_and_parameter() {
    use crate::spc::ControlChartError as E;
    let all = [
        E::SampleLengthMismatch {
            expected: 2,
            got: 3,
        },
        E::NonFiniteValue,
        E::DefectivesExceedSampleSize {
            defectives: 2,
            sample_size: 1,
        },
        E::NonPositiveUnits,
        E::SubgroupSizeOutOfRange {
            got: 1,
            min: 2,
            max: 25,
        },
        E::ZeroSampleSize,
        E::dispersion_standard("phi", -1.0),
        E::proportion_standard("p_bar", 1.5),
    ];
    let refusals: Vec<_> = all
        .iter()
        .map(|e| WireError::chart("subgroups", None, e))
        .collect();
    let reasons: std::collections::HashSet<_> = refusals
        .iter()
        .map(|w| (w.code, w.parameter.clone()))
        .collect();
    assert_eq!(reasons.len(), all.len(), "reasons must be told apart");
    assert!(!reasons.iter().any(|(c, _)| *c == code::INVALID_INPUT));
    // No range reason keeps a code of its own.
    assert!(refusals
        .iter()
        .all(|w| !w.code.ends_with("_out_of_range") || w.code == code::PARAMETER_OUT_OF_RANGE));

    let fields = |w: &WireError| -> std::collections::HashMap<&'static str, Detail> {
        w.details.iter().cloned().collect()
    };
    let num = Detail::Num;
    let size = fields(&refusals[4]);
    assert_eq!(
        (
            refusals[4].code,
            refusals[4].parameter.as_deref(),
            &size["min"],
            &size["max"],
            &size["got"]
        ),
        (
            code::PARAMETER_OUT_OF_RANGE.name(),
            Some("subgroups"),
            &num(2.0),
            &num(25.0),
            &num(1.0)
        )
    );
    let phi = fields(&refusals[6]);
    assert_eq!(refusals[6].parameter.as_deref(), Some("phi"));
    assert_eq!(
        (&phi["min"], &phi["max"], &phi["got"]),
        (&num(0.0), &Detail::Null, &num(-1.0))
    );
    assert!(!phi.contains_key("exclusive_min"));
    let p_bar = fields(&refusals[7]);
    assert_eq!(
        (
            &p_bar["min"],
            &p_bar["exclusive_min"],
            &p_bar["max"],
            &p_bar["exclusive_max"],
            &p_bar["got"]
        ),
        (
            &Detail::Null,
            &num(0.0),
            &Detail::Null,
            &num(1.0),
            &num(1.5)
        )
    );
}

#[test]
fn the_error_serializes_as_code_index_parameter_message() {
    // Both locators are always present: `index` says where in the data,
    // `parameter` says which option, and each is null when it does not
    // apply -- so a consumer reads a field rather than testing for one.
    let e = WireError::new(code::COUNT_NOT_WHOLE, Some(4), "defects[4]: nope");
    assert_eq!(
        serde_json::to_value(&e).expect("serializable"),
        json!({
            "code": "count_not_whole", "index": 4,
            "parameter": null, "message": "defects[4]: nope"
        })
    );

    let e = WireError::new(code::PARAMETER_OUT_OF_RANGE, None, "threshold must be > 0")
        .about("threshold");
    assert_eq!(
        serde_json::to_value(&e).expect("serializable"),
        json!({
            "code": "parameter_out_of_range", "index": null,
            "parameter": "threshold", "message": "threshold must be > 0"
        })
    );
}

/// Each refused option arrives naming itself, with the value given and
/// the bounds of its domain.
#[test]
fn a_refused_option_names_itself_on_the_wire() {
    let request = |extra: serde_json::Value| {
        let mut body = json!({ "data": vec![1.0_f64; 20] });
        let (map, extra) = (body.as_object_mut().expect("object"), extra);
        for (k, v) in extra.as_object().expect("object") {
            map.insert(k.clone(), v.clone());
        }
        let input: SpectralResidualInputDto = serde_json::from_value(body).expect("valid request");
        spectral_residual_dto(input)
    };

    for (option, body, details) in [
        (
            "threshold",
            json!({ "threshold": 0.0 }),
            vec![
                ("min", Detail::Null),
                ("exclusive_min", Detail::Num(0.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(0.0)),
            ],
        ),
        (
            "sensitivity",
            json!({ "sensitivity": 100.0 }),
            vec![
                ("min", Detail::Null),
                ("exclusive_min", Detail::Num(0.0)),
                ("max", Detail::Null),
                ("exclusive_max", Detail::Num(100.0)),
                ("got", Detail::Num(100.0)),
            ],
        ),
        (
            "sensitivity",
            json!({ "sensitivity": 0.0 }),
            vec![
                ("min", Detail::Null),
                ("exclusive_min", Detail::Num(0.0)),
                ("max", Detail::Null),
                ("exclusive_max", Detail::Num(100.0)),
                ("got", Detail::Num(0.0)),
            ],
        ),
        (
            "batch_size",
            json!({ "batch_size": 5 }),
            vec![
                ("min", Detail::Num(12.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(5.0)),
            ],
        ),
        // A negative count is refused by the check a too-small one is.
        (
            "batch_size",
            json!({ "batch_size": -1 }),
            vec![
                ("min", Detail::Num(12.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(-1.0)),
            ],
        ),
        (
            "averaging_window",
            json!({ "averaging_window": 0 }),
            vec![
                ("min", Detail::Num(1.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(0.0)),
            ],
        ),
        (
            "averaging_window",
            json!({ "averaging_window": -1 }),
            vec![
                ("min", Detail::Num(1.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(-1.0)),
            ],
        ),
        (
            "judgement_window",
            json!({ "judgement_window": -1 }),
            vec![
                ("min", Detail::Num(1.0)),
                ("max", Detail::Null),
                ("got", Detail::Num(-1.0)),
            ],
        ),
    ] {
        let e = request(body).expect_err("refused");
        assert_eq!(e.code, code::PARAMETER_OUT_OF_RANGE, "{}", e.message);
        assert_eq!(e.parameter.as_deref(), Some(option), "{}", e.message);
        assert!(e.message.starts_with(option), "{}", e.message);
        assert_eq!(e.details, details, "{}", e.message);
    }

    // Data problems keep their own codes and the position. A NaN has no
    // JSON spelling, so this request is built directly.
    let mut data = vec![1.0_f64; 20];
    data[7] = f64::NAN;
    let e = spectral_residual_dto(SpectralResidualInputDto {
        data,
        averaging_window: None,
        judgement_window: None,
        threshold: None,
        min_zscore: None,
        sensitivity: None,
        batch_size: None,
    })
    .expect_err("refused");
    assert_eq!(
        (e.code, e.index, e.parameter),
        (code::VALUE_NOT_FINITE.name(), Some(7), None)
    );

    let input: SpectralResidualInputDto =
        serde_json::from_value(json!({ "data": vec![1.0_f64; 11] })).expect("valid request");
    let e = spectral_residual_dto(input).expect_err("refused");
    assert_eq!(e.code, code::INSUFFICIENT_DATA);

    // And a valid request is still served, whole counts as given.
    assert!(request(json!({})).is_ok());
    assert!(request(json!({ "averaging_window": 3, "batch_size": 12 })).is_ok());
}

#[test]
fn a_count_is_read_as_a_whole_number_of_either_sign() {
    let read = |v: serde_json::Value| serde_json::from_value::<Whole>(v);
    assert_eq!(read(json!(3)).expect("integer"), Whole(3.0));
    assert_eq!(read(json!(-1)).expect("negative"), Whole(-1.0));
    assert_eq!(read(json!(3.0)).expect("whole float"), Whole(3.0));
    assert_eq!(read(json!(u64::MAX)).expect("large").0, u64::MAX as f64);
    // From text too, as the C ABI reads it.
    let text = serde_json::from_str::<Whole>("-1").expect("negative text");
    assert_eq!(text, Whole(-1.0));
    for refused in [json!(2.5), json!(null), json!("3")] {
        let e = read(refused.clone()).expect_err("not a whole number");
        assert!(
            e.to_string().contains("expected a whole number"),
            "{refused}: {e}"
        );
    }
}

fn standard(v: serde_json::Value) -> AttributeStandardDto {
    serde_json::from_value(v).expect("valid options")
}

#[test]
fn phase_two_options_reach_the_chart_and_are_checked() {
    let samples = [(11_u64, 170_u64)];
    let d = laney_p_dto(
        &samples,
        &standard(json!({ "p_bar": 0.0514, "phi": 0.236 })),
    )
    .expect("one sample with a standard");
    assert_eq!((d.p_bar, d.phi), (0.0514, 0.236));
    assert!(d.points[0].out_of_control);
    assert!(d.points[0].z.expect("scaled") > 3.0);

    let d =
        p_chart_dto(&[(2, 100), (20, 100)], &standard(json!({ "p_bar": 0.05 }))).expect("valid");
    assert_eq!(d.p_bar, 0.05);

    // Half a Laney standard is refused, not completed by estimation.
    let (c, _, m) = err(laney_p_dto(&samples, &standard(json!({ "p_bar": 0.05 }))));
    assert_eq!(c, code::INVALID_OPTION, "{m}");
    // A key the chart does not take is refused, not ignored.
    let (c, _, m) = err(p_chart_dto(&samples, &standard(json!({ "phi": 1.0 }))));
    assert_eq!(c, code::MALFORMED_INPUT, "{m}");
    assert!(m.contains("phi"), "{m}");
    // Outside its domain.
    let (c, i, _) = err(p_chart_dto(&samples, &standard(json!({ "p_bar": 1.5 }))));
    assert_eq!((c, i), (code::PARAMETER_OUT_OF_RANGE.name(), None));
    let (c, _, _) = err(laney_p_dto(
        &samples,
        &standard(json!({ "p_bar": 0.05, "phi": -2.0 })),
    ));
    assert_eq!(c, code::PARAMETER_OUT_OF_RANGE);
    // Unknown option keys are refused by the schema.
    assert!(serde_json::from_value::<AttributeStandardDto>(json!({ "pbar": 0.1 })).is_err());
}
