use super::counter::*;

#[test]
fn increments_carry_their_kind_on_the_wire() {
    let o = CounterOptionsDto {
        modulus: Some(1000.0),
        ..Default::default()
    };
    let out = increments_dto(&[0.0, 1.0, 2.0], &[990.0, 995.0, 4.0], &o).unwrap();
    assert_eq!(out[0].kind, "normal");
    assert_eq!((out[1].kind, out[1].increase), ("wrap", Some(9.0)));
    let out = increments_dto(&[0.0, 1.0], &[5.0, 4.0], &CounterOptionsDto::default()).unwrap();
    assert_eq!((out[0].kind, out[0].increase), ("unexplained", None));
}

#[test]
fn counter_refusals_use_the_shared_reasons() {
    let none = CounterOptionsDto::default();
    let e = increments_dto(&[0.0, 1.0], &[1.0], &none).unwrap_err();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("dimension_mismatch", Some("values"))
    );
    let e = increments_dto(&[1.0, 1.0], &[1.0, 2.0], &none).unwrap_err();
    assert_eq!((e.code, e.index), ("events_unordered", Some(1)));
    let o = CounterOptionsDto {
        modulus: Some(10.0),
        ..Default::default()
    };
    let e = increments_dto(&[0.0, 1.0], &[1.0, 12.0], &o).unwrap_err();
    assert_eq!((e.code, e.index), ("parameter_out_of_range", Some(1)));
    let o = CounterOptionsDto {
        discontinuities: vec![DiscontinuityDto {
            time: 5.0,
            start: 0.0,
            last: None,
        }],
        ..Default::default()
    };
    let e = increments_dto(&[0.0, 1.0], &[1.0, 2.0], &o).unwrap_err();
    assert_eq!(
        (e.code, e.parameter.as_deref(), e.index),
        (
            "parameter_out_of_range",
            Some("discontinuities.time"),
            Some(0)
        )
    );
    let e = totals_dto(&[0.0, 1.0], &[1.0, 2.0], &[0.0], &none).unwrap_err();
    assert_eq!(
        (e.code, e.parameter.as_deref()),
        ("insufficient_data", Some("edges"))
    );
}

#[test]
fn totals_sum_the_pairs_ending_in_each_interval() {
    let t = totals_dto(
        &[0.0, 6.0, 12.0, 24.0, 30.0],
        &[0.0, 1.0, 3.0, 4.0, 2.0],
        &[0.0, 24.0, 48.0],
        &CounterOptionsDto::default(),
    )
    .unwrap();
    assert_eq!((t[0].increase, t[0].pairs, t[0].unexplained), (3.0, 2, 0));
    assert_eq!((t[1].increase, t[1].pairs, t[1].unexplained), (1.0, 2, 1));
}
