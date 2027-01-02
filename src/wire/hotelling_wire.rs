use super::hotelling::{phase_i_dto, phase_ii_dto, HotellingReferenceDto};
use super::*;

fn rows() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 1.1],
        vec![2.0, 1.9],
        vec![3.0, 3.2],
        vec![4.0, 3.9],
        vec![5.0, 5.1],
        vec![6.0, 5.8],
        vec![7.0, 7.2],
        vec![8.0, 7.9],
        vec![4.5, 1.5],
    ]
}

fn refused(
    e: Result<impl std::fmt::Debug, WireError>,
) -> (&'static str, Option<String>, Option<usize>) {
    let e = e.expect_err("a refusal");
    (e.code, e.parameter.as_deref().map(str::to_owned), e.index)
}

#[test]
fn phase_ii_takes_the_estimates_phase_i_returns_as_json() {
    let one = phase_i_dto(&rows(), Some(0.0027)).expect("chart");
    assert_eq!(one.out_of_control, vec![8]);
    assert!(!one.in_control);
    assert_eq!(one.estimates.m, 9.0);
    // The estimates survive a trip through JSON and are what Phase II reads.
    let json = serde_json::to_value(&one.estimates).expect("serialises");
    let reference: HotellingReferenceDto = serde_json::from_value(json).expect("reads back");
    let two = phase_ii_dto(&rows(), reference, Some(0.0027)).expect("chart");
    assert_eq!(two.t2.len(), 9);
    // The same estimates and observations, a different limit: Phase II's F
    // limit is larger than Phase I's Beta limit for the same m and p.
    assert_eq!(two.t2, one.t2);
    assert!(two.ucl > one.ucl);
}

#[test]
fn refusals_name_their_reason_and_argument() {
    let (data, a) = (rows(), Some(0.0027));
    assert_eq!(
        refused(phase_i_dto(&data, Some(0.0))),
        ("parameter_out_of_range", Some("alpha".into()), None)
    );
    assert_eq!(
        refused(phase_i_dto(&data[..3], a)),
        ("insufficient_data", Some("data".into()), None)
    );
    let mut ragged = data.clone();
    ragged[4].pop();
    assert_eq!(
        refused(phase_i_dto(&ragged, a)),
        ("dimension_mismatch", Some("data".into()), Some(4))
    );
    let mut nan = data.clone();
    nan[2][1] = f64::NAN;
    assert_eq!(
        refused(phase_i_dto(&nan, a)),
        ("value_not_finite", Some("data".into()), Some(2))
    );
    let constant: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64, 5.0]).collect();
    assert_eq!(
        refused(phase_i_dto(&constant, a)),
        ("degenerate_data", Some("data".into()), None)
    );
}

#[test]
fn the_reference_is_checked_where_it_is_read() {
    let reference = |mean: Vec<f64>, covariance: Vec<Vec<f64>>, m: f64| HotellingReferenceDto {
        mean,
        covariance,
        m,
    };
    let good = || reference(vec![0.0, 0.0], vec![vec![1.0, 0.0], vec![0.0, 1.0]], 30.0);
    let a = Some(0.0027);
    let obs = vec![vec![0.5, 0.5]];
    assert!(phase_ii_dto(&obs, good(), a).is_ok());
    let mut r = good();
    r.m = 30.5;
    assert_eq!(
        refused(phase_ii_dto(&obs, r, a)),
        ("malformed_input", Some("reference.m".into()), None)
    );
    let mut r = good();
    r.m = 2.0;
    assert_eq!(
        refused(phase_ii_dto(&obs, r, a)),
        ("insufficient_data", Some("reference.m".into()), None)
    );
    let mut r = good();
    r.m = -3.0;
    assert_eq!(
        refused(phase_ii_dto(&obs, r, a)),
        ("parameter_out_of_range", Some("reference.m".into()), None)
    );
    let r = reference(
        vec![0.0, 0.0, 0.0],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        30.0,
    );
    assert_eq!(
        refused(phase_ii_dto(&obs, r, a)),
        (
            "dimension_mismatch",
            Some("reference.covariance".into()),
            None
        )
    );
    let r = reference(
        vec![0.0, 0.0],
        vec![vec![1.0, 0.0], vec![0.0, f64::NAN]],
        30.0,
    );
    assert_eq!(
        refused(phase_ii_dto(&obs, r, a)),
        (
            "value_not_finite",
            Some("reference.covariance".into()),
            Some(1)
        )
    );
    assert_eq!(
        refused(phase_ii_dto(&[vec![1.0, 2.0, 3.0]], good(), a)),
        ("dimension_mismatch", Some("observations".into()), Some(0))
    );
    let singular = reference(vec![0.0, 0.0], vec![vec![1.0, 1.0], vec![1.0, 1.0]], 30.0);
    assert_eq!(
        refused(phase_ii_dto(&obs, singular, a)),
        ("degenerate_data", Some("observations".into()), None)
    );
}

fn groups() -> Vec<Vec<Vec<f64>>> {
    (0..6)
        .map(|i| {
            let b = i as f64 * 1.5;
            vec![
                vec![b + 0.1, b + 0.3],
                vec![b - 0.2, b + 0.1],
                vec![b + 0.3, b - 0.1],
            ]
        })
        .collect()
}

#[test]
fn a_subgroup_phase_ii_takes_the_estimates_phase_i_returns() {
    use super::hotelling::{subgroup_phase_i_dto, subgroup_phase_ii_dto};
    let one = subgroup_phase_i_dto(&groups(), None).expect("chart");
    assert_eq!((one.estimates.m, one.estimates.n), (6.0, 3.0));
    let json = serde_json::to_value(&one.estimates).expect("serialises");
    assert_eq!(json["m"], serde_json::json!(6));
    let reference = serde_json::from_value(json).expect("reads back");
    let two = subgroup_phase_ii_dto(&groups(), reference, None).expect("chart");
    assert_eq!(two.t2, one.t2);
    assert!(two.ucl > one.ucl);
}

#[test]
fn subgroup_refusals_name_their_reason_and_argument() {
    use super::hotelling::{subgroup_phase_i_dto, subgroup_phase_ii_dto};
    let a = Some(0.0027);
    let mut odd = groups();
    odd[3].pop();
    assert_eq!(
        refused(subgroup_phase_i_dto(&odd, a)),
        ("dimension_mismatch", Some("subgroups".into()), Some(3))
    );
    let mut nan = groups();
    nan[2][1][0] = f64::NAN;
    assert_eq!(
        refused(subgroup_phase_i_dto(&nan, a)),
        ("value_not_finite", Some("subgroups".into()), Some(2))
    );
    let single: Vec<Vec<Vec<f64>>> = groups().iter().map(|g| vec![g[0].clone()]).collect();
    assert_eq!(
        refused(subgroup_phase_i_dto(&single, a)),
        ("insufficient_data", Some("subgroups".into()), None)
    );
    assert_eq!(
        refused(subgroup_phase_i_dto(&groups(), Some(1.5))),
        ("parameter_out_of_range", Some("alpha".into()), None)
    );
    let reference = |m: f64, n: f64| super::hotelling::HotellingSubgroupReferenceDto {
        mean: vec![0.0, 0.0],
        covariance: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        m,
        n,
    };
    assert_eq!(
        refused(subgroup_phase_ii_dto(&groups(), reference(10.0, 2.5), a)),
        ("malformed_input", Some("reference.n".into()), None)
    );
    assert_eq!(
        refused(subgroup_phase_ii_dto(&groups(), reference(-1.0, 3.0), a)),
        ("parameter_out_of_range", Some("reference.m".into()), None)
    );
    assert_eq!(
        refused(subgroup_phase_ii_dto(&groups(), reference(10.0, 4.0), a)),
        ("dimension_mismatch", Some("subgroups".into()), Some(0))
    );
}
