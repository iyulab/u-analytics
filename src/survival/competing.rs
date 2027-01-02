//! The cumulative incidence of each of several causes that exclude one
//! another.

use super::SurvivalError;
use u_numflow::special::inverse_normal_cdf;

/// A step of a cause's cumulative incidence: one distinct time of its events.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncidencePoint {
    /// The time; the incidence has the values below from here to the next.
    pub time: f64,
    /// Units still watched just before it, those that leave at this very time
    /// included.
    pub at_risk: usize,
    /// Units this cause took at it.
    pub events: usize,
    /// The estimated share of all units that this cause has taken by `time`.
    pub incidence: f64,
    /// Standard error of `incidence`; `None` once the cause has taken every
    /// unit.
    pub std_error: Option<f64>,
    /// Pointwise limits of `incidence`, `(lower, upper)`; `None` as
    /// `std_error`.
    pub interval: Option<(f64, f64)>,
}

/// One cause of [`CumulativeIncidence`].
#[derive(Debug, Clone, PartialEq)]
pub struct CauseIncidence<C> {
    /// The cause.
    pub cause: C,
    /// How many units it took.
    pub events: usize,
    /// Its steps in time order: 0 before the first, constant between two.
    pub points: Vec<IncidencePoint>,
}

/// The cumulative incidence of every cause; see [`cumulative_incidence`].
#[derive(Debug, Clone, PartialEq)]
pub struct CumulativeIncidence<C> {
    causes: Vec<CauseIncidence<C>>,
    suspensions: usize,
    longest: f64,
    all_left: bool,
    confidence: f64,
}

/// What the running sums of one cause need between its steps.
#[derive(Clone, Default)]
struct Running {
    events: usize,
    /// Events since the last suspension, and the incidence up to it.
    since: usize,
    base: f64,
    incidence: f64,
    /// Sums over the event times so far, `F` the incidence at each:
    /// `F·g`, `F²·g`, `S₋²·(n − d)·d / n³`, `h` and `F·h`.
    fg: f64,
    ffg: f64,
    own: f64,
    h: f64,
    fh: f64,
}

/// Estimates, for units that can leave in one of several ways of which the
/// first rules out the others, the share that each way has taken by each time
/// (Aalen & Johansen 1978).
///
/// `times[i]` is how long unit `i` was watched, `>= 0`, and `causes[i]` what
/// it left by -- `None` for a unit still there when its watch ended. The
/// intervals are two-sided at `confidence`.
///
/// One curve per cause, in the order of `C`. At any time they add up to the
/// share that has left at all, `1 − S` of
/// [`kaplan_meier`](super::kaplan_meier) with every event a failure.
///
/// # Errors
/// [`SurvivalError::Causes`] when the two lists differ in length,
/// [`SurvivalError::NoObservations`] when they are empty,
/// [`SurvivalError::Time`] and [`SurvivalError::Confidence`] for a value out of
/// range.
///
/// # Complexity
/// O(n log n + m·c) for n units, m distinct event times and c causes.
///
/// # Examples
///
/// ```
/// use u_analytics::survival::cumulative_incidence;
///
/// // Two pumps fail by the seal and one by the motor; one still runs at 4.
/// let r = cumulative_incidence(
///     &[1.0, 2.0, 3.0, 4.0],
///     &[Some("seal"), Some("motor"), Some("seal"), None],
///     0.95,
/// )
/// .unwrap();
/// assert_eq!(r.incidence_at(&"seal", 3.0), Some(0.5));
/// assert_eq!(r.incidence_at(&"motor", 3.0), Some(0.25));
/// ```
pub fn cumulative_incidence<C: Ord + Clone>(
    times: &[f64],
    causes: &[Option<C>],
    confidence: f64,
) -> Result<CumulativeIncidence<C>, SurvivalError> {
    if times.len() != causes.len() {
        return Err(SurvivalError::Causes {
            times: times.len(),
            causes: causes.len(),
        });
    }
    if let Some(index) = times.iter().position(|t| !(t.is_finite() && *t >= 0.0)) {
        let got = times[index];
        return Err(SurvivalError::Time { index, got });
    }
    if times.is_empty() {
        return Err(SurvivalError::NoObservations);
    }
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(SurvivalError::Confidence { got: confidence });
    }
    let z = inverse_normal_cdf(1.0 - (1.0 - confidence) / 2.0);

    let mut names: Vec<&C> = causes.iter().flatten().collect();
    names.sort_unstable();
    names.dedup();
    // Each unit as its time and the position of its cause, events before
    // suspensions at one time: a unit suspended then was still at risk.
    let mut units: Vec<(f64, Option<usize>)> = times
        .iter()
        .zip(causes)
        .map(|(&t, c)| {
            let k = c.as_ref().map(|c| names.partition_point(|n| *n < c));
            (t, k)
        })
        .collect();
    units.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.is_none().cmp(&b.1.is_none())));

    let mut running = vec![Running::default(); names.len()];
    let mut points: Vec<Vec<IncidencePoint>> = vec![Vec::new(); names.len()];
    let mut taken = vec![0usize; names.len()];
    // Between suspensions the share still there is `base · left / at_base`,
    // as in the survival curve: one division in place of a running product.
    let (mut base, mut at_base) = (1.0, units.len());
    let (mut events, mut suspensions) = (0, 0);
    let mut g_sum = 0.0;
    let mut i = 0;
    while i < units.len() {
        let time = units[i].0;
        let at_risk = units.len() - i;
        if units[i].1.is_none() {
            // Suspensions: the next event's units at risk are without them.
            let share = base * (at_risk as f64 / at_base as f64);
            let gone = units[i..].iter().take_while(|u| u.1.is_none()).count();
            i += gone;
            suspensions += gone;
            (base, at_base) = (share, units.len() - i);
            for r in &mut running {
                (r.base, r.since) = (r.incidence, 0);
            }
            continue;
        }
        taken.fill(0);
        let mut all = 0;
        for k in units[i..]
            .iter()
            .take_while(|u| u.0 == time)
            .map_while(|u| u.1)
        {
            taken[k] += 1;
            all += 1;
        }
        i += all;
        events += all;
        let (n, left) = (at_risk as f64, at_risk - all);
        let before = base * (n / at_base as f64);
        // Without units left nothing follows, and the sums end here.
        let g = if left > 0 {
            all as f64 / (n * left as f64)
        } else {
            0.0
        };
        g_sum += g;
        for (k, r) in running.iter_mut().enumerate() {
            let d = taken[k];
            if d > 0 {
                r.events += d;
                r.since += d;
                r.incidence = r.base + base * (r.since as f64 / at_base as f64);
            }
            let f = r.incidence;
            r.fg += f * g;
            r.ffg += f * f * g;
            if d == 0 {
                continue;
            }
            let d_f = d as f64;
            let h = before * d_f / (n * n);
            r.own += before * before * (n - d_f) * d_f / (n * n * n);
            r.h += h;
            r.fh += f * h;
            let everyone = left == 0 && r.events == events;
            if everyone {
                r.incidence = 1.0;
            }
            let f = r.incidence;
            let (std_error, interval) = if everyone {
                (None, None)
            } else {
                // Σ (F − Fⱼ)²·g + own − 2·Σ (F − Fⱼ)·h, multiplied out.
                let variance =
                    f * f * g_sum - 2.0 * f * r.fg + r.ffg + r.own - 2.0 * (f * r.h - r.fh);
                let std_error = variance.max(0.0).sqrt();
                let log = f.ln();
                let factor = (z * std_error / (f * -log)).exp();
                let limits = ((log * factor).exp(), (log / factor).exp());
                (Some(std_error), Some(limits))
            };
            points[k].push(IncidencePoint {
                time,
                at_risk,
                events: d,
                incidence: f,
                std_error,
                interval,
            });
        }
    }
    let causes = names
        .into_iter()
        .zip(running)
        .zip(points)
        .map(|((cause, r), points)| CauseIncidence {
            cause: cause.clone(),
            events: r.events,
            points,
        })
        .collect();
    let (longest, last) = units[units.len() - 1];
    Ok(CumulativeIncidence {
        causes,
        suspensions,
        longest,
        all_left: last.is_some(),
        confidence,
    })
}

impl<C: Ord> CumulativeIncidence<C> {
    /// Every cause that took a unit, in order.
    pub fn causes(&self) -> &[CauseIncidence<C>] {
        &self.causes
    }

    /// How many units no cause had taken when their watch ended.
    pub fn suspensions(&self) -> usize {
        self.suspensions
    }

    /// The longest time watched. The curves are known up to here, and beyond
    /// only when every unit has left by then.
    pub fn longest_time(&self) -> f64 {
        self.longest
    }

    /// The level of the intervals.
    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The estimated share of all units that `cause` has taken by `time`.
    /// `None` for a cause that took none, for a NaN, and past
    /// [`Self::longest_time`] when a unit was still there then.
    pub fn incidence_at(&self, cause: &C, time: f64) -> Option<f64> {
        if time.is_nan() || (time > self.longest && !self.all_left) {
            return None;
        }
        let k = self.causes.binary_search_by(|c| c.cause.cmp(cause)).ok()?;
        let points = &self.causes[k].points;
        let steps = points.partition_point(|p| p.time <= time);
        Some(steps.checked_sub(1).map_or(0.0, |j| points[j].incidence))
    }
}

#[cfg(test)]
mod tests {
    use super::super::kaplan_meier;
    use super::*;
    use proptest::prelude::*;

    // Reference: scikit-survival 0.28.0
    // `cumulative_incidence_competing_risks(conf_type="log-log",
    // var_type="Dinse_Approx")` on a seeded sample of 40 with events of both
    // causes and suspensions at the same times.
    const TIMES: [f64; 40] = [
        8.0, 11.0, 7.0, 10.0, 3.0, 35.0, 1.0, 29.0, 7.0, 4.0, 6.0, 4.0, 10.0, 12.0, 20.0, 3.0,
        32.0, 8.0, 4.0, 10.0, 2.0, 2.0, 13.0, 9.0, 23.0, 6.0, 6.0, 13.0, 6.0, 1.0, 4.0, 11.0, 7.0,
        15.0, 1.0, 10.0, 4.0, 5.0, 32.0, 15.0,
    ];
    const CAUSES: [u8; 40] = [
        2, 2, 2, 1, 0, 0, 1, 0, 0, 1, 2, 1, 1, 2, 2, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 2, 1, 1,
        1, 2, 1, 1, 1, 1, 1, 1, 1, 2,
    ];
    /// `(time, at_risk, events, incidence, lower, upper)`.
    type Row = (f64, usize, usize, f64, f64, f64);
    #[rustfmt::skip]
    const FIRST: [Row; 12] = [
        (1.0, 40, 3, 0.075, 0.019391619415471666, 0.18238124028566355),
        (2.0, 37, 2, 0.125, 0.04575233896708669, 0.24613691460060869),
        (3.0, 35, 1, 0.15, 0.060882961730711144, 0.2763933306235934),
        (4.0, 33, 4, 0.25303030303030305, 0.1313023711339009, 0.39447260963318986),
        (5.0, 28, 1, 0.27970779220779224, 0.1510552021568691, 0.4236982883926894),
        (6.0, 27, 2, 0.3330627705627706, 0.19233446250900002, 0.48035787702144606),
        (7.0, 23, 1, 0.36090015057406366, 0.21437276550811268, 0.5094380062135232),
        (8.0, 20, 1, 0.39012939958592135, 0.23767079783626177, 0.5397657667580247),
        (10.0, 17, 3, 0.4829752493882929, 0.31406629334331576, 0.6329600509797043),
        (13.0, 10, 1, 0.5163045288045288, 0.3420793111042611, 0.66539335576021),
        (15.0, 8, 1, 0.5496338082207648, 0.3709566895634263, 0.6968293002962732),
        (32.0, 3, 2, 0.6607314062748846, 0.46117703542574623, 0.8010066290855707),
    ];
    #[rustfmt::skip]
    const SECOND: [Row; 8] = [
        (6.0, 27, 1, 0.02667748917748918, 0.0020743223259113, 0.11934794932508769),
        (7.0, 23, 1, 0.05451486918878223, 0.009822630948043424, 0.16028491483259885),
        (8.0, 20, 1, 0.08374411820063994, 0.02152371925702891, 0.2014453479595398),
        (11.0, 13, 2, 0.15040267703311183, 0.05476619215105105, 0.29067291763159153),
        (12.0, 11, 1, 0.18373195644934776, 0.07463784137043587, 0.33083054118963645),
        (13.0, 10, 1, 0.21706123586558368, 0.09617298867014738, 0.36915719567368704),
        (15.0, 8, 1, 0.2503905152818196, 0.1191537433317879, 0.40601955495420533),
        (20.0, 6, 1, 0.2837197946980555, 0.14343148813468584, 0.44164453987832525),
    ];

    fn coded(causes: &[u8]) -> Vec<Option<u8>> {
        causes.iter().map(|&c| (c > 0).then_some(c)).collect()
    }

    #[test]
    fn matches_reference_software() {
        let r = cumulative_incidence(&TIMES, &coded(&CAUSES), 0.95).unwrap();
        assert_eq!((r.causes().len(), r.suspensions()), (2, 9));
        for (c, rows) in r.causes().iter().zip([&FIRST[..], &SECOND[..]]) {
            assert_eq!(c.points.len(), rows.len());
            for (p, &(time, at_risk, events, share, lower, upper)) in c.points.iter().zip(rows) {
                assert_eq!((p.time, p.at_risk, p.events), (time, at_risk, events));
                let (l, u) = p.interval.unwrap();
                for (got, want) in [(p.incidence, share), (l, lower), (u, upper)] {
                    assert!((got - want).abs() < 1e-12, "{time}: {got} {want}");
                }
            }
        }
    }

    #[test]
    fn a_share_that_another_cause_took_is_not_counted_as_if_it_could_still_fail() {
        let r = cumulative_incidence(
            &[1.0, 2.0, 3.0, 4.0],
            &[Some('a'), Some('b'), Some('a'), None],
            0.95,
        )
        .unwrap();
        assert_eq!(r.incidence_at(&'a', 3.0), Some(0.5));
        let as_suspension = kaplan_meier(&[1.0, 3.0], &[2.0, 4.0], 0.95).unwrap();
        assert_eq!(as_suspension.survival_at(3.0), Some(0.375));
        assert_eq!(r.incidence_at(&'a', 0.5), Some(0.0));
        assert_eq!(r.incidence_at(&'a', 4.5), None);
        assert_eq!(r.incidence_at(&'c', 1.0), None);
    }

    #[test]
    fn what_cannot_be_read_is_refused() {
        let of = |t: &[f64], c: &[Option<u8>], level| cumulative_incidence(t, c, level);
        assert_eq!(
            of(&[1.0], &[], 0.95).unwrap_err(),
            SurvivalError::Causes {
                times: 1,
                causes: 0
            }
        );
        assert_eq!(
            of(&[], &[], 0.95).unwrap_err(),
            SurvivalError::NoObservations
        );
        assert_eq!(
            of(&[1.0, -1.0], &[None, None], 0.95).unwrap_err(),
            SurvivalError::Time {
                index: 1,
                got: -1.0
            }
        );
        assert_eq!(
            of(&[1.0], &[None], 1.0).unwrap_err(),
            SurvivalError::Confidence { got: 1.0 }
        );
        let none = of(&[1.0, 2.0], &[None, None], 0.95).unwrap();
        assert!(none.causes().is_empty() && none.suspensions() == 2);
    }

    fn sample() -> impl Strategy<Value = (Vec<f64>, Vec<u8>)> {
        proptest::collection::vec((0u32..12, 0u8..4), 1..40)
            .prop_map(|v| v.into_iter().map(|(t, c)| (f64::from(t), c)).unzip())
    }

    proptest! {
        #[test]
        fn follows_the_definition((times, causes) in sample()) {
            let causes = coded(&causes);
            let r = cumulative_incidence(&times, &causes, 0.9).unwrap();
            for c in r.causes() {
                let (mut s, mut f) = (1.0, 0.0);
                let mut terms: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
                let mut at = times.clone();
                at.sort_by(f64::total_cmp);
                at.dedup();
                let mut points = c.points.iter();
                for t in at {
                    let n = times.iter().filter(|&&u| u >= t).count() as f64;
                    let here = |k: &dyn Fn(&u8) -> bool| {
                        times.iter().zip(&causes)
                            .filter(|(u, c)| **u == t && c.as_ref().is_some_and(k))
                            .count() as f64
                    };
                    let (d, own) = (here(&|_| true), here(&|k| *k == c.cause));
                    if d == 0.0 { continue; }
                    f += s * own / n;
                    terms.push((f, s, n, d, own));
                    if own > 0.0 {
                        let p = points.next().unwrap();
                        prop_assert!((p.incidence - f).abs() < 1e-12);
                        prop_assert_eq!((p.time, p.at_risk as f64, p.events as f64), (t, n, own));
                        if let Some(e) = p.std_error {
                            let v: f64 = terms.iter().map(|&(fj, s, n, d, own)| {
                                let g = if n > d { d / (n * (n - d)) } else { 0.0 };
                                (f - fj).powi(2) * g
                                    + s * s * (n - own) / n * own / (n * n)
                                    - 2.0 * (f - fj) * s * own / (n * n)
                            }).sum();
                            prop_assert!((e * e - v).abs() < 1e-13, "{} {}", e * e, v);
                            let (l, u) = p.interval.unwrap();
                            prop_assert!(0.0 <= l && l <= f + 1e-12 && f <= u + 1e-12 && u <= 1.0);
                        } else {
                            prop_assert!(p.incidence == 1.0 && p.interval.is_none());
                        }
                    }
                    s *= 1.0 - d / n;
                }
                prop_assert!(points.next().is_none());
            }
        }

        /// The shares of the causes are the share that left at all, and one
        /// cause alone is the survival curve turned over.
        #[test]
        fn the_causes_add_up_to_the_survival_curve((times, causes) in sample()) {
            let causes = coded(&causes);
            let pick = |event: bool| -> Vec<f64> {
                times.iter().zip(&causes).filter(|(_, c)| c.is_some() == event).map(|(t, _)| *t).collect()
            };
            let curve = kaplan_meier(&pick(true), &pick(false), 0.95).unwrap();
            let r = cumulative_incidence(&times, &causes, 0.95).unwrap();
            let merged: Vec<Option<()>> = causes.iter().map(|c| c.map(|_| ())).collect();
            let one = cumulative_incidence(&times, &merged, 0.95).unwrap();
            for (k, p) in curve.points().iter().enumerate() {
                let sum: f64 = r.causes().iter().map(|c| r.incidence_at(&c.cause, p.time).unwrap()).sum();
                prop_assert!((sum + p.survival - 1.0).abs() < 1e-12);
                let q = one.causes()[0].points[k];
                prop_assert!((q.incidence + p.survival - 1.0).abs() < 1e-12);
                prop_assert_eq!(q.std_error.is_some(), p.std_error.is_some());
                if let (Some(a), Some(b)) = (q.std_error, p.std_error) {
                    prop_assert!((a * a - b * b).abs() < 1e-13);
                }
            }
        }

        #[test]
        fn neither_the_order_nor_the_unit_of_time_matters((times, causes) in sample(), e in -1000i32..1000) {
            let k = 2f64.powi(e);
            let causes = coded(&causes);
            let a = cumulative_incidence(&times, &causes, 0.95).unwrap();
            let scaled: Vec<f64> = times.iter().rev().map(|t| t * k).collect();
            let turned: Vec<Option<u8>> = causes.iter().rev().copied().collect();
            let b = cumulative_incidence(&scaled, &turned, 0.95).unwrap();
            for (c, d) in a.causes().iter().zip(b.causes()) {
                for (p, q) in c.points.iter().zip(&d.points) {
                    prop_assert_eq!(IncidencePoint { time: p.time * k, ..*p }, *q);
                }
            }
        }
    }
}
