//! How much two proportions differ: the relative risk, the odds ratio and the
//! risk difference of a 2×2 table, each with its interval.
//!
//! [`chi_squared_independence`](crate::testing::chi_squared_independence) and
//! [`fisher_exact_test`](crate::testing::fisher_exact_test) answer whether the
//! two rows differ at all. With many counts a ratio of 1.05 has a tiny p-value;
//! what is then wanted is the size, and the smallest size the data leave open.
//!
//! # Method
//!
//! The intervals are Miettinen and Nurminen's score intervals: the values of
//! the measure that a score test at the given confidence does not reject, its
//! variance taken at the proportions most likely under that value and scaled by
//! `N / (N - 1)`. The same test underlies all three, so they agree on whether
//! "no difference" is inside.
//!
//! **Cells of 0 are used as they are**; nothing is added to them. Where the
//! data put no bound on a ratio the interval is open at that end: with no event
//! in the second row the relative risk has a lower bound but no upper one.
//!
//! # Reference
//!
//! Miettinen, O. and Nurminen, M. (1985). "Comparative analysis of two rates",
//! *Statistics in Medicine* 4(2), pp. 213-226.

use u_numflow::special::inverse_normal_cdf;

/// A ratio and its interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatioEstimate {
    /// The ratio in the data; `None` when it divides by 0.
    pub estimate: Option<f64>,
    /// The lower end, 0 when the data put no bound on that side.
    pub lower: f64,
    /// The upper end; `None` when the data put no bound on that side.
    pub upper: Option<f64>,
}

/// A difference and its interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DifferenceEstimate {
    /// The difference in the data.
    pub estimate: f64,
    /// The lower end, at least -1.
    pub lower: f64,
    /// The upper end, at most 1.
    pub upper: f64,
}

/// The sizes [`two_by_two_effects`] gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoByTwoEffects {
    /// The first row's proportion, `a / (a + b)`.
    pub risk1: f64,
    /// The second row's proportion, `c / (c + d)`.
    pub risk2: f64,
    /// `risk1 / risk2`.
    pub relative_risk: RatioEstimate,
    /// `(a d) / (b c)`.
    pub odds_ratio: RatioEstimate,
    /// `risk1 - risk2`.
    pub risk_difference: DifferenceEstimate,
}

/// How much the proportion of the first column differs between the two rows.
///
/// ```text
///          event  none
///   Row1 |   a  |  b  |
///   Row2 |   c  |  d  |
/// ```
///
/// `confidence` is that of each two-sided interval, 0.95 for 95 %.
///
/// # Returns
///
/// `None` if a row is empty, or `confidence` is not inside (0, 1).
///
/// # Example
///
/// ```
/// use u_analytics::two_by_two::two_by_two_effects;
///
/// // 30 of 1000 parts of line A failed, 15 of 1000 of line B.
/// let e = two_by_two_effects(30, 970, 15, 985, 0.95).unwrap();
/// assert!((e.relative_risk.estimate.unwrap() - 2.0).abs() < 1e-12);
/// assert!((e.relative_risk.lower - 1.0934).abs() < 1e-3);
///
/// // No failure on line B: no upper bound, and nothing added to the table.
/// let e = two_by_two_effects(30, 970, 0, 1000, 0.95).unwrap();
/// assert_eq!((e.relative_risk.estimate, e.relative_risk.upper), (None, None));
/// assert!(e.relative_risk.lower > 7.0);
/// ```
pub fn two_by_two_effects(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    confidence: f64,
) -> Option<TwoByTwoEffects> {
    let t = Table {
        x1: a as f64,
        y1: b as f64,
        n1: a as f64 + b as f64,
        x2: c as f64,
        y2: d as f64,
        n2: c as f64 + d as f64,
    };
    if t.n1 == 0.0 || t.n2 == 0.0 || !(confidence > 0.0 && confidence < 1.0) {
        return None;
    }
    // The tail itself, not 1 - tail: accurate for a confidence near 1.
    let z = -inverse_normal_cdf((1.0 - confidence) / 2.0);
    let (risk1, risk2) = (t.x1 / t.n1, t.x2 / t.n2);
    let ratio = |top: f64, bottom: f64| (bottom > 0.0).then_some(top / bottom);
    let (none1, none2) = (t.x1 == 0.0, t.x2 == 0.0);
    let (all1, all2) = (t.y1 == 0.0, t.y2 == 0.0);
    Some(TwoByTwoEffects {
        risk1,
        risk2,
        relative_risk: ratio_interval(
            ratio(risk1, risk2),
            ((t.x1 + 0.5) / (t.n1 + 1.0)) / ((t.x2 + 0.5) / (t.n2 + 1.0)),
            |theta| t.score_relative_risk(theta),
            z,
            (none1, none2),
        ),
        odds_ratio: ratio_interval(
            ratio(t.x1 * t.y2, t.y1 * t.x2),
            ((t.x1 + 0.5) * (t.y2 + 0.5)) / ((t.y1 + 0.5) * (t.x2 + 0.5)),
            |psi| t.score_odds_ratio(psi),
            z,
            (none1 || all2, none2 || all1),
        ),
        risk_difference: DifferenceEstimate {
            estimate: risk1 - risk2,
            lower: difference_bound(&t, -1.0, risk1 - risk2, z),
            upper: difference_bound(&t, risk1 - risk2, 1.0, -z),
        },
    })
}

struct Table {
    x1: f64,
    y1: f64,
    n1: f64,
    x2: f64,
    y2: f64,
    n2: f64,
}

impl Table {
    /// Miettinen and Nurminen's `N / (N - 1)`.
    fn inflation(&self) -> f64 {
        let n = self.n1 + self.n2;
        n / (n - 1.0)
    }

    /// The signed score of a relative risk `theta`, falling in `theta`.
    fn score_relative_risk(&self, theta: f64) -> f64 {
        // The likeliest p2 with p1 = theta p2 solves A p² - B p + C = 0; its
        // smaller root, in the form that does not subtract.
        let a = (self.n1 + self.n2) * theta;
        let b = theta * (self.n1 + self.x2) + self.x1 + self.n2;
        let c = self.x1 + self.x2;
        let p2 = (2.0 * c / (b + (b * b - 4.0 * a * c).max(0.0).sqrt())).min(1.0);
        let p1 = (theta * p2).min(1.0);
        let variance = p1 * (1.0 - p1) / self.n1 + theta * theta * p2 * (1.0 - p2) / self.n2;
        let apart = self.x1 / self.n1 - theta * self.x2 / self.n2;
        // All of both rows have the property: no spread, and nothing apart.
        if apart == 0.0 {
            return 0.0;
        }
        apart / (variance * self.inflation()).sqrt()
    }

    /// The signed score of an odds ratio `psi`, falling in `psi`.
    fn score_odds_ratio(&self, psi: f64) -> f64 {
        // Each of p2 and 1 - p2 from its own equation: one of them can be
        // smaller than the rounding of the other.
        let p2 = likeliest(self.x1 + self.x2, self.n1, self.n2, psi);
        let q2 = likeliest(self.y1 + self.y2, self.n1, self.n2, 1.0 / psi);
        let whole = q2 + psi * p2;
        let (p1, q1) = (psi * p2 / whole, q2 / whole);
        let (v1, v2) = (self.n1 * p1 * q1, self.n2 * p2 * q2);
        // x1 - n1 p1, without the difference where p1 is near 1.
        let apart = self.x1 * q1 - self.y1 * p1;
        apart * ((1.0 / v1 + 1.0 / v2) / self.inflation()).sqrt()
    }

    /// The signed score of a risk difference `delta`, falling in `delta`.
    fn score_difference(&self, delta: f64) -> f64 {
        // The likeliest p2 with p1 = p2 + delta: the log-likelihood's slope
        // falls strictly between the ends, so its zero is bracketed.
        let (mut low, mut high) = ((-delta).max(0.0), (1.0 - delta).min(1.0));
        let part = |count: f64, p: f64| if count > 0.0 { count / p } else { 0.0 };
        while let Some(p2) = between(low, high) {
            let p1 = p2 + delta;
            let slope = part(self.x1, p1) - part(self.y1, 1.0 - p1) + part(self.x2, p2)
                - part(self.y2, 1.0 - p2);
            if slope > 0.0 {
                low = p2;
            } else {
                high = p2;
            }
        }
        let p2 = low;
        let p1 = (p2 + delta).clamp(0.0, 1.0);
        let variance = p1 * (1.0 - p1) / self.n1 + p2 * (1.0 - p2) / self.n2;
        (self.x1 / self.n1 - self.x2 / self.n2 - delta) / (variance * self.inflation()).sqrt()
    }
}

/// The likeliest proportion of the second row when the first row's odds are
/// `psi` times its odds and `count` of the `n1 + n2` have the property: the
/// root in [0, 1] of `A p² + B p - count = 0`.
fn likeliest(count: f64, n1: f64, n2: f64, psi: f64) -> f64 {
    let a = n2 * (psi - 1.0);
    let b = n1 * psi + n2 - count * (psi - 1.0);
    let root = (b * b + 4.0 * a * count).max(0.0).sqrt();
    if b > 0.0 {
        2.0 * count / (b + root)
    } else {
        (root - b) / (2.0 * a)
    }
}

/// The midpoint of `low` and `high` while it is still strictly between them
/// and the interval is wider than rounding of its ends.
fn between(low: f64, high: f64) -> Option<f64> {
    let middle = low + (high - low) / 2.0;
    (middle > low && middle < high && high - low > f64::EPSILON * 1e-6).then_some(middle)
}

/// Where a score falling in its argument passes `target`, given that it is
/// above it at `low` and below it at `high`.
fn crossing(score: impl Fn(f64) -> f64, mut low: f64, mut high: f64, target: f64) -> f64 {
    while let Some(middle) = between(low, high) {
        if score(middle) > target {
            low = middle;
        } else {
            high = middle;
        }
    }
    low + (high - low) / 2.0
}

/// The interval of a ratio whose `score` falls in the ratio. `near` is a ratio
/// to start from; `open` says at which ends (0, infinity) the data put no bound.
fn ratio_interval(
    estimate: Option<f64>,
    near: f64,
    score: impl Fn(f64) -> f64,
    z: f64,
    open: (bool, bool),
) -> RatioEstimate {
    let score = |log: f64| score(log.exp());
    // Outwards from `near` until the target lies between: a score far from the
    // data has lost its digits.
    let bound = |target: f64| {
        let (mut low, mut high) = (near.ln(), near.ln());
        let mut step = 1.0;
        while score(low) < target {
            high = low;
            low -= step;
            step *= 2.0;
        }
        step = 1.0;
        while score(high) > target {
            low = high;
            high += step;
            step *= 2.0;
        }
        crossing(score, low, high, target).exp()
    };
    RatioEstimate {
        estimate,
        lower: if open.0 { 0.0 } else { bound(z) },
        upper: (!open.1).then(|| bound(-z)),
    }
}

fn difference_bound(t: &Table, low: f64, high: f64, target: f64) -> f64 {
    crossing(|delta| t.score_difference(delta), low, high, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64) {
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1e-3),
            "{got} against {want}"
        );
    }

    type Bounds = (Option<f64>, Option<f64>);

    /// Each bound against the same definition worked out separately in
    /// 50-digit arithmetic. The ratios agree with the score statistic of
    /// statsmodels 0.15.0 to 12 digits as well.
    #[test]
    fn bounds_match_the_reference() {
        #[rustfmt::skip]
        let cases: [([u64; 4], f64, [Bounds; 3]); 8] = [
            ([30, 970, 15, 985], 0.95, [
                (Some(1.093434264802267), Some(3.6625942999619396)),
                (Some(1.0957787369180279), Some(3.763462315437347)),
                (Some(0.0020818240311656104), Some(0.02896634858329293)),
            ]),
            ([30, 970, 15, 985], 0.99, [
                (Some(0.9121677808817008), Some(4.393752610407482)),
                (Some(0.9101050639734541), Some(4.52988222154753)),
                (Some(-0.0022393628615266278), Some(0.03394515064064169)),
            ]),
            ([8, 2, 1, 5], 0.95, [
                (Some(1.233091795787719), Some(28.34240609318668)),
                (Some(1.5960413826782476), Some(221.67949451953254)),
                (Some(0.11563120491540775), Some(0.8764180059858836)),
            ]),
            ([3, 1, 1, 3], 0.95, [
                (Some(0.6262450004022734), Some(19.050503566422226)),
                (Some(0.4048833409503691), Some(200.05762600622543)),
                (Some(-0.2222664380453259), Some(0.8679360029786384)),
            ]),
            ([1, 9999, 4, 49996], 0.95, [
                (Some(0.18793044339239692), Some(8.312873857630127)),
                (Some(0.18791395560053256), Some(8.315873640771473)),
                (Some(-0.00013262860293121828), Some(0.0004880023888956197)),
            ]),
            ([45, 5, 30, 20], 0.95, [
                (Some(1.1959803373538584), Some(1.974286841898622)),
                (Some(2.0760160021007543), Some(17.178885044406815)),
                (Some(0.1356371175457679), Some(0.45586897821130723)),
            ]),
            ([5, 45, 0, 50], 0.95, [
                (Some(1.346335518888887), None),
                (Some(1.376519622235044), None),
                (Some(0.024428538659336207), Some(0.21431264427853844)),
            ]),
            ([0, 20, 3, 17], 0.95, [
                (None, Some(1.2064878244178876)),
                (None, Some(1.2350210002458446)),
                (Some(-0.3634911796263525), Some(0.02710318376351086)),
            ]),
        ];
        for ([a, b, c, d], confidence, [rr, or, rd]) in cases {
            let e = two_by_two_effects(a, b, c, d, confidence).unwrap();
            for (got, want) in [(e.relative_risk, rr), (e.odds_ratio, or)] {
                close(got.lower, want.0.unwrap_or(0.0));
                match (got.upper, want.1) {
                    (Some(got), Some(want)) => close(got, want),
                    (got, want) => assert_eq!(got, want),
                }
            }
            close(e.risk_difference.lower, rd.0.unwrap());
            close(e.risk_difference.upper, rd.1.unwrap());
        }
    }

    /// Newcombe (1998), "Interval estimation for the difference between
    /// independent proportions", *Statistics in Medicine* 17, Table II,
    /// Miettinen and Nurminen's method.
    #[test]
    fn differences_match_the_published_table() {
        for ([a, b, c, d], lower, upper) in [
            ([56, 14, 48, 32], 0.0528, 0.3382),
            ([9, 1, 3, 7], 0.1700, 0.8406),
            ([5, 51, 0, 29], -0.0326, 0.1933),
        ] {
            let e = two_by_two_effects(a, b, c, d, 0.95)
                .unwrap()
                .risk_difference;
            assert!(
                (e.lower - lower).abs() < 5.1e-5 && (e.upper - upper).abs() < 5.1e-5,
                "{e:?}"
            );
        }
    }

    #[test]
    fn counts_in_the_millions_keep_their_digits() {
        let e = two_by_two_effects(1_050, 9_998_950, 40_000, 399_960_000, 0.95).unwrap();
        let rr = e.relative_risk;
        assert!((rr.estimate.unwrap() - 1.05).abs() < 1e-12);
        // The large-sample (log) interval is the same here to four digits.
        let se = (1.0 / 1050.0 + 1.0 / 40_000.0_f64).sqrt() * 1.959_963_985;
        assert!(
            (rr.lower / (1.05 * (-se).exp()) - 1.0).abs() < 2e-3,
            "{rr:?}"
        );
        assert!(
            (rr.upper.unwrap() / (1.05 * se.exp()) - 1.0).abs() < 2e-3,
            "{rr:?}"
        );
        let rd = e.risk_difference;
        assert!((rd.estimate - 5e-6).abs() < 1e-15);
        assert!(rd.lower < 5e-6 && rd.lower > -2e-6 && rd.upper > 5e-6 && rd.upper < 12e-6);
    }

    #[test]
    fn swapping_the_rows_turns_every_measure_over() {
        for (a, b, c, d) in [
            (30, 970, 15, 985),
            (3, 1, 1, 3),
            (0, 10, 4, 6),
            (7, 0, 2, 5),
        ] {
            let e = two_by_two_effects(a, b, c, d, 0.9).unwrap();
            let f = two_by_two_effects(c, d, a, b, 0.9).unwrap();
            close(e.risk_difference.lower, -f.risk_difference.upper);
            for (x, y) in [
                (e.relative_risk, f.relative_risk),
                (e.odds_ratio, f.odds_ratio),
            ] {
                match y.upper {
                    Some(upper) => close(x.lower, 1.0 / upper),
                    None => assert_eq!(x.lower, 0.0),
                }
            }
            // Swapping the columns as well leaves the odds ratio as it was.
            let g = two_by_two_effects(d, c, b, a, 0.9).unwrap();
            close(e.odds_ratio.lower, g.odds_ratio.lower);
        }
    }

    #[test]
    fn the_three_agree_on_no_difference_and_with_the_score_test() {
        use u_numflow::special::inverse_normal_cdf;
        // Pearson's chi-squared, scaled by (N - 1) / N, is the score test.
        for (a, b, c, d) in [
            (30_u64, 970_u64, 15_u64, 985_u64),
            (30, 970, 17, 983),
            (8, 2, 1, 5),
            (5, 5, 4, 6),
        ] {
            let n = (a + b + c + d) as f64;
            let chi2 = crate::testing::chi_squared_independence(
                &[a as f64, b as f64, c as f64, d as f64],
                2,
                2,
            )
            .unwrap()
            .statistic
                * (n - 1.0)
                / n;
            let e = two_by_two_effects(a, b, c, d, 0.95).unwrap();
            let rejected = chi2.sqrt() > inverse_normal_cdf(0.975);
            assert_eq!(e.relative_risk.lower > 1.0, rejected);
            assert_eq!(e.odds_ratio.lower > 1.0, rejected);
            assert_eq!(e.risk_difference.lower > 0.0, rejected);
        }
    }

    #[test]
    fn cells_of_zero_leave_an_end_open() {
        let e = two_by_two_effects(5, 45, 0, 50, 0.95).unwrap();
        assert_eq!(
            (e.relative_risk.estimate, e.relative_risk.upper),
            (None, None)
        );
        assert_eq!((e.odds_ratio.estimate, e.odds_ratio.upper), (None, None));
        assert!(e.relative_risk.lower > 1.0 && e.risk_difference.lower > 0.0);

        let none = two_by_two_effects(0, 50, 0, 60, 0.95).unwrap();
        assert_eq!(none.relative_risk.estimate, None);
        assert_eq!(
            (none.relative_risk.lower, none.relative_risk.upper),
            (0.0, None)
        );
        assert_eq!(none.risk_difference.estimate, 0.0);
        assert!(none.risk_difference.lower < 0.0 && none.risk_difference.upper > 0.0);

        // Every one of the first row, none of the second.
        let all = two_by_two_effects(5, 0, 0, 5, 0.95).unwrap();
        assert!(all.risk_difference.upper <= 1.0 && all.risk_difference.lower > 0.0);
        assert!(all.odds_ratio.lower > 1.0 && all.odds_ratio.upper.is_none());
        // Everyone in both rows: a relative risk near 1, an odds ratio unknown.
        let full = two_by_two_effects(50, 0, 60, 0, 0.95).unwrap();
        assert!(full.relative_risk.lower < 1.0 && full.relative_risk.upper.unwrap() > 1.0);
        assert_eq!((full.odds_ratio.lower, full.odds_ratio.upper), (0.0, None));
    }

    /// Every table of up to 7 in a row, and very lopsided ones: each bound is
    /// where the score passes the quantile, and holds the estimate.
    #[test]
    fn every_bound_is_finite_ordered_and_around_the_estimate() {
        let mut tables: Vec<[u64; 4]> = Vec::new();
        for n1 in 1..=7 {
            for n2 in 1..=7 {
                for a in 0..=n1 {
                    tables.extend((0..=n2).map(|c| [a, n1 - a, c, n2 - c]));
                }
            }
        }
        for big in [1_000_000, 1_u64 << 50] {
            tables.extend([
                [1, big, big, 1],
                [big, 1, 1, big],
                [0, big, 1, 3],
                [big, 0, 3, 1],
            ]);
            tables.extend([[big, big, big, big], [1, 1, big, 2], [2, big, 2, big]]);
        }
        for [a, b, c, d] in tables {
            for confidence in [0.5, 0.95, 0.999_999] {
                let e = two_by_two_effects(a, b, c, d, confidence).unwrap();
                let at = format!("{:?} {confidence}: {e:?}", [a, b, c, d]);
                for r in [e.relative_risk, e.odds_ratio] {
                    assert!(r.lower.is_finite() && r.lower >= 0.0, "{at}");
                    let upper = r.upper.unwrap_or(f64::MAX);
                    assert!(upper.is_finite() && r.lower < upper, "{at}");
                    if let Some(estimate) = r.estimate {
                        assert!(r.lower <= estimate * (1.0 + 1e-9), "{at}");
                        assert!(upper >= estimate * (1.0 - 1e-9), "{at}");
                    }
                }
                let r = e.risk_difference;
                assert!(
                    r.lower >= -1.0 && r.upper <= 1.0 && r.lower < r.upper,
                    "{at}"
                );
                assert!(
                    r.lower <= r.estimate + 1e-9 && r.upper >= r.estimate - 1e-9,
                    "{at}"
                );
            }
        }
    }

    #[test]
    fn refusals() {
        assert!(two_by_two_effects(0, 0, 1, 2, 0.95).is_none());
        assert!(two_by_two_effects(1, 2, 0, 0, 0.95).is_none());
        for confidence in [0.0, 1.0, -1.0, f64::NAN] {
            assert!(two_by_two_effects(1, 2, 3, 4, confidence).is_none());
        }
    }
}
