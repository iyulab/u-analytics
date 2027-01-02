use super::counter::{stalls_dto, CounterStallOptionsDto};
use super::hypothesis::two_by_two_effects_dto;
use super::*;
use serde_json::json;

fn refusal<T: std::fmt::Debug>(r: Result<T, WireError>) -> (&'static str, String, Option<usize>) {
    let e = r.unwrap_err();
    let parameter = e.parameter.clone().unwrap_or_default().into_owned();
    (e.code, parameter, e.index)
}

fn chart(v: serde_json::Value) -> Result<CusumDto, WireError> {
    poisson_cusum_dto(serde_json::from_value(v).expect("the request's shape"))
}

#[test]
fn a_poisson_cusum_answers_like_a_cusum_and_names_what_it_refuses() {
    let c = chart(json!({ "counts": [2, 9, 9], "expected": [2, 2, 2], "ratio": 2 })).unwrap();
    assert_eq!((c.h, c.signal_indices), (5.0, vec![2]));
    assert_eq!(c.points[2].signal_side, Some("upper"));

    let of = |counts: serde_json::Value, expected: serde_json::Value| {
        refusal(chart(
            json!({ "counts": counts, "expected": expected, "ratio": 2 }),
        ))
    };
    let at = |code, parameter: &str, index| (code, parameter.to_owned(), index);
    assert_eq!(of(json!([]), json!([])), at("empty_input", "counts", None));
    assert_eq!(
        of(json!([1, -1]), json!([1, 1])),
        at("count_not_whole", "counts", Some(1))
    );
    assert_eq!(
        of(json!([1]), json!([1, 1])),
        at("dimension_mismatch", "expected", None)
    );
    assert_eq!(
        of(json!([1, 1]), json!([1, -1])),
        at("parameter_out_of_range", "expected", Some(1))
    );
    assert_eq!(
        of(json!([0, 1]), json!([0, 0])),
        at("parameter_out_of_range", "expected", Some(1))
    );
    let ratio = refusal(chart(json!({ "counts": [1], "expected": [1], "ratio": 1 })));
    assert_eq!(ratio, at("parameter_out_of_range", "ratio", None));
}

#[test]
fn two_by_two_effects_name_what_they_refuse() {
    let of = |t: serde_json::Value, c| refusal(two_by_two_effects_dto(&t, c));
    let at = |code, parameter: &str, index| (code, parameter.to_owned(), index);
    assert_eq!(
        of(json!([[1, 2]]), None),
        at("dimension_mismatch", "table", None)
    );
    assert_eq!(
        of(json!([[1, 2], [1]]), None),
        at("dimension_mismatch", "table", Some(1))
    );
    assert_eq!(
        of(json!([[1, 2], [0, 0]]), None),
        at("degenerate_data", "table", Some(1))
    );
    assert_eq!(
        of(json!([[1, 2], [3, 4]]), Some(95.0)),
        at("parameter_out_of_range", "confidence", None)
    );
    let open = two_by_two_effects_dto(&json!([[3, 7], [0, 10]]), None).unwrap();
    assert!(open.relative_risk.upper.is_none() && open.relative_risk.estimate.is_none());
}

#[test]
fn stalls_take_the_counter_settings_and_refuse_small_windows() {
    let times: Vec<f64> = (0..10).map(f64::from).collect();
    // A register of 100 that passes 0 while it is read late.
    let values = [60.0, 70.0, 80.0, 90.0, 90.0, 10.0, 20.0, 31.0, 40.0, 51.0];
    let options = |v: serde_json::Value| -> CounterStallOptionsDto {
        serde_json::from_value(v).expect("the options' shape")
    };
    let s = stalls_dto(&times, &values, options(json!({ "modulus": 100 }))).unwrap();
    assert_eq!((s.len(), s[0].first, s[0].excess), (1, 3, Some(10.0)));
    for (given, name) in [
        (json!({ "window": -1 }), "window"),
        (json!({ "cycle": 1 }), "cycle"),
    ] {
        assert_eq!(
            refusal(stalls_dto(&times, &values, options(given))),
            ("parameter_out_of_range", name.to_owned(), None)
        );
    }
}
