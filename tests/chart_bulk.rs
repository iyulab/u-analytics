//! `add_samples` gives the chart `add_sample` gives, to the last bit, and
//! refuses at the position where `add_sample` would.

use u_analytics::spc::{
    CChart, ChartInputError, ControlChart, IndividualMRChart, NPChart, PChart, RuleSet, UChart,
    XBarRChart, XBarSChart,
};

/// Observations with many points that break a rule: a rise with a ripple.
fn rising(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 10.0 + 0.03 * i as f64 + ((i * 7919) % 13) as f64 / 7.0)
        .collect()
}

/// `f64`'s debug form names one value, so equal text is equal bits.
fn same(a: impl std::fmt::Debug, b: impl std::fmt::Debug) {
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

#[test]
fn variables_charts_agree() {
    let x = rising(240);
    let groups: Vec<&[f64]> = x.chunks(4).collect();
    for rules in [
        RuleSet::nelson(),
        RuleSet::western_electric(),
        RuleSet::none(),
    ] {
        let mut one = IndividualMRChart::new().with_rules(rules);
        let mut all = IndividualMRChart::new().with_rules(rules);
        x.iter().for_each(|&v| one.add_sample(&[v]).unwrap());
        all.add_samples(&x[..100]).unwrap();
        all.add_samples(&x[100..]).unwrap();
        same(
            (one.points(), one.mr_points()),
            (all.points(), all.mr_points()),
        );
        same(
            (one.control_limits(), one.mr_limits(), one.violations()),
            (all.control_limits(), all.mr_limits(), all.violations()),
        );

        let mut one = XBarRChart::new(4).unwrap().with_rules(rules);
        let mut all = XBarRChart::new(4).unwrap().with_rules(rules);
        groups.iter().for_each(|g| one.add_sample(g).unwrap());
        all.add_samples(&groups).unwrap();
        same(
            (one.points(), one.r_points()),
            (all.points(), all.r_points()),
        );
        same(
            (one.control_limits(), one.r_limits()),
            (all.control_limits(), all.r_limits()),
        );

        let mut one = XBarSChart::new(4).unwrap().with_rules(rules);
        let mut all = XBarSChart::new(4).unwrap().with_rules(rules);
        groups.iter().for_each(|g| one.add_sample(g).unwrap());
        all.add_samples(&groups).unwrap();
        same(
            (one.points(), one.s_points()),
            (all.points(), all.s_points()),
        );
        same(
            (one.control_limits(), one.s_limits()),
            (all.control_limits(), all.s_limits()),
        );
    }
}

/// Each rule hit is on the point it names, on a chart numbered from 0 and on
/// one numbered from 1.
#[test]
fn violations_are_on_their_points() {
    let mut x = [0.0, 1.0].repeat(20);
    x[25] = 50.0;
    let mut chart = IndividualMRChart::new();
    chart.add_samples(&x).unwrap();
    let hit = |points: &[u_analytics::spc::ChartPoint]| -> Vec<usize> {
        let beyond = u_analytics::spc::ViolationType::BeyondLimits;
        points
            .iter()
            .filter(|p| p.violations.contains(&beyond))
            .map(|p| p.index)
            .collect()
    };
    assert_eq!(hit(chart.points()), [25]);
    assert_eq!(hit(chart.mr_points()), [25, 26]);
}

#[test]
fn attribute_charts_agree() {
    let d: Vec<u64> = (0..60).map(|i| (i * 31) % 9 + i / 12).collect();
    let pairs: Vec<(u64, u64)> = d.iter().map(|&d| (d, 50 + d)).collect();
    let units: Vec<(u64, f64)> = d.iter().map(|&d| (d, 1.5 + d as f64 / 4.0)).collect();

    let (mut one, mut all) = (PChart::new(), PChart::new());
    pairs
        .iter()
        .for_each(|&(d, n)| one.add_sample(d, n).unwrap());
    all.add_samples(&pairs).unwrap();
    same((one.p_bar(), one.points()), (all.p_bar(), all.points()));

    let (mut one, mut all) = (UChart::new(), UChart::new());
    units
        .iter()
        .for_each(|&(d, u)| one.add_sample(d, u).unwrap());
    all.add_samples(&units).unwrap();
    same((one.u_bar(), one.points()), (all.u_bar(), all.points()));

    let (mut one, mut all) = (NPChart::new(50).unwrap(), NPChart::new(50).unwrap());
    d.iter().for_each(|&d| one.add_sample(d).unwrap());
    all.add_samples(&d).unwrap();
    same(
        (one.control_limits(), one.points()),
        (all.control_limits(), all.points()),
    );

    let (mut one, mut all) = (CChart::new(), CChart::new());
    d.iter().for_each(|&d| one.add_sample(d));
    all.add_samples(&d);
    same(
        (one.control_limits(), one.points()),
        (all.control_limits(), all.points()),
    );
}

#[test]
fn a_refused_sample_leaves_the_chart_unchanged() {
    let position = |e: ChartInputError| match e {
        ChartInputError::Sample { index, .. } => index,
        other => panic!("{other:?}"),
    };
    let mut imr = IndividualMRChart::new();
    imr.add_samples(&[1.0, 2.0, 4.0]).unwrap();
    let before = format!("{:?}", imr.points());
    assert_eq!(
        position(imr.add_samples(&[3.0, f64::NAN, f64::NAN]).unwrap_err()),
        1
    );
    same(&before, format!("{:?}", imr.points()));

    let mut xbar = XBarRChart::new(2).unwrap();
    let ragged = [vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0]];
    assert_eq!(position(xbar.add_samples(&ragged).unwrap_err()), 2);
    assert!(xbar.points().is_empty());

    let mut p = PChart::new();
    assert_eq!(position(p.add_samples(&[(1, 5), (6, 5)]).unwrap_err()), 1);
    let mut np = NPChart::new(5).unwrap();
    assert_eq!(position(np.add_samples(&[6]).unwrap_err()), 0);
    let mut u = UChart::new();
    assert_eq!(
        position(u.add_samples(&[(1, 1.0), (1, 0.0)]).unwrap_err()),
        1
    );
}
