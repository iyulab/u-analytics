use super::hotelling::{
    contributions_dto, phase_i_dto, subgroup_contributions_dto, HotellingReferenceDto,
    HotellingSubgroupReferenceDto,
};
use super::*;

fn reference(m: f64) -> HotellingReferenceDto {
    HotellingReferenceDto {
        mean: vec![0.0, 0.0],
        covariance: vec![vec![1.0, 0.9], vec![0.9, 1.0]],
        m,
    }
}

fn sub_reference(m: f64, n: f64) -> HotellingSubgroupReferenceDto {
    HotellingSubgroupReferenceDto {
        mean: vec![0.0, 0.0],
        covariance: vec![vec![1.0, 0.9], vec![0.9, 1.0]],
        m,
        n,
    }
}

fn refused(
    e: Result<impl std::fmt::Debug, WireError>,
) -> (&'static str, Option<String>, Option<usize>) {
    let e = e.expect_err("a refusal");
    (e.code, e.parameter.as_deref().map(str::to_owned), e.index)
}

#[test]
fn the_result_has_the_documented_keys_and_the_chart_t_squared() {
    let c = contributions_dto(&[1.0, -1.0], reference(50.0)).expect("contributions");
    let json = serde_json::to_value(&c).expect("serialises");
    let mut keys: Vec<&str> = json
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["drop_one", "t2", "unconditional", "z"]);
    assert!((c.t2 - 20.0).abs() < 1e-9);
    assert!(c.drop_one.iter().all(|v| (v - 19.0).abs() < 1e-9));
    // The reference a chart returned is what the contributions take.
    let data = vec![
        vec![1.0, 1.1],
        vec![2.0, 1.9],
        vec![3.0, 3.2],
        vec![4.0, 3.9],
        vec![5.0, 5.1],
        vec![6.0, 5.8],
        vec![7.0, 7.2],
        vec![8.0, 7.9],
        vec![4.5, 1.5],
    ];
    let chart = phase_i_dto(&data, None).expect("chart");
    let json = serde_json::to_value(&chart.estimates).expect("serialises");
    let reference: HotellingReferenceDto = serde_json::from_value(json).expect("reads back");
    let c = contributions_dto(&data[8], reference).expect("contributions");
    assert!((c.t2 - chart.t2[8]).abs() <= 1e-9 * chart.t2[8]);
    // The point that broke the correlation: the second variable is far below what the
    // first predicts, and that is what the ranking shows.
    assert!(c.drop_one[1] > c.unconditional[1]);
    assert!(c.z[1] < 0.0);
}

#[test]
fn refusals_name_their_reason_and_argument() {
    assert_eq!(
        refused(contributions_dto(&[1.0], reference(50.0))),
        ("dimension_mismatch", Some("observation".into()), None)
    );
    assert_eq!(
        refused(contributions_dto(&[1.0, f64::NAN], reference(50.0))),
        ("value_not_finite", Some("observation".into()), None)
    );
    assert_eq!(
        refused(contributions_dto(&[1.0, 2.0], reference(50.5))),
        ("malformed_input", Some("reference.m".into()), None)
    );
    let mut singular = reference(50.0);
    singular.covariance = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    assert_eq!(
        refused(contributions_dto(&[1.0, 2.0], singular)),
        ("degenerate_data", Some("observation".into()), None)
    );
    let mut short_mean = reference(50.0);
    short_mean.mean = vec![0.0, 0.0, 0.0];
    assert_eq!(
        refused(contributions_dto(&[1.0, 2.0], short_mean)),
        (
            "dimension_mismatch",
            Some("reference.covariance".into()),
            None
        )
    );
}

#[test]
fn a_subgroup_mean_carries_the_subgroup_size_and_names_its_own_argument() {
    let single = contributions_dto(&[1.0, -1.0], reference(50.0)).expect("contributions");
    let many =
        subgroup_contributions_dto(&[1.0, -1.0], sub_reference(20.0, 4.0)).expect("contributions");
    assert!((many.t2 - 4.0 * single.t2).abs() < 1e-9);
    assert!((many.z[0] - 2.0 * single.z[0]).abs() < 1e-9);
    assert_eq!(
        refused(subgroup_contributions_dto(&[1.0], sub_reference(20.0, 4.0))),
        ("dimension_mismatch", Some("subgroup_mean".into()), None)
    );
    assert_eq!(
        refused(subgroup_contributions_dto(
            &[1.0, 2.0],
            sub_reference(20.0, 4.5)
        )),
        ("malformed_input", Some("reference.n".into()), None)
    );
    assert_eq!(
        refused(subgroup_contributions_dto(
            &[1.0, 2.0],
            sub_reference(20.0, 1.0)
        )),
        ("insufficient_data", Some("reference.n".into()), None)
    );
}
