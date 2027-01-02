use super::*;

fn kde(json: serde_json::Value) -> Result<KdeDto, WireError> {
    kde_dto(serde_json::from_value(json).expect("a request"))
}

#[test]
fn each_refusal_names_its_reason_and_option() {
    let data = serde_json::json!([1.0, 2.0, 4.0, 7.0]);
    let refused = |json| kde(json).expect_err("refused");
    let e = refused(serde_json::json!({ "data": [1.0] }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("data"))
    );
    let e = refused(serde_json::json!({ "data": data, "bandwidth": 0.0 }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("bandwidth"))
    );
    let e = refused(serde_json::json!({ "data": data, "n_points": 1 }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("parameter_out_of_range", Some("n_points"))
    );
    let e = refused(serde_json::json!({ "data": data, "rule": "terrell" }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("unknown_option", Some("rule"))
    );
    let e = refused(serde_json::json!({ "data": data, "rule": "scott", "bandwidth": 1.0 }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("invalid_option", Some("bandwidth"))
    );
    let e = refused(serde_json::json!({ "data": [3.0, 3.0, 3.0] }));
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("degenerate_data", Some("data"))
    );
    // A bandwidth of your own still works on equal values.
    let ok = kde(serde_json::json!({ "data": [3.0, 3.0, 3.0], "bandwidth": 0.5, "n_points": 5 }))
        .expect("a density");
    assert_eq!((ok.x.len(), ok.bandwidth), (5, 0.5));
    // 512 points by default.
    assert_eq!(
        kde(serde_json::json!({ "data": data }))
            .expect("a density")
            .x
            .len(),
        512
    );
}
