//! Readings at which a counter stood still, and whether it then caught up.

use super::{CounterError, CounterIncrement, IncrementKind};

/// What [`counter_stalls`] compares an increment with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StallOptions {
    /// How many comparable pairs are taken on each side of the stall (default
    /// 7, at least 2).
    pub window: usize,
    /// The number of pairs after which the counter's habits repeat: 7 for
    /// daily readings with a weekly rhythm. A pair is then compared with the
    /// pairs at the same place of the cycles around it, so that a day on which
    /// the counter always rests is no stall and the larger step that always
    /// follows it no catching up. `None`: with the pairs next to the stall.
    pub cycle: Option<usize>,
}

impl Default for StallOptions {
    fn default() -> Self {
        Self {
            window: 7,
            cycle: None,
        }
    }
}

/// A stretch in which a counter that usually advances did not, and the step
/// after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CounterStall {
    /// The position of the first pair without an increase, in the increments
    /// given.
    pub first: usize,
    /// How many pairs in a row had none.
    pub pairs: usize,
    /// The time of the reading the counter stood still from.
    pub start: f64,
    /// The time of the last reading with the same value.
    pub end: f64,
    /// What the counter usually advances in that time: what is missing.
    pub missing: f64,
    /// How much more than usual it advanced in the next pair. Near `missing`,
    /// the counter ran on and its readings were late; near 0 or below, it had
    /// stopped. `None` when there is no next pair or its increase is unknown.
    pub excess: Option<f64>,
    /// How much an advance over the stall's time usually varies: a standard
    /// deviation, estimated by the median absolute deviation of the pairs
    /// compared with (by their mean absolute deviation where that is 0).
    pub spread: f64,
    /// The smaller of `missing` and `excess`, in units of `spread`: large when
    /// the counter both missed an advance and made up for it. `None` without an
    /// `excess`, or when every pair compared with advanced alike, so that there
    /// is no variation to measure by.
    pub score: Option<f64>,
}

/// Comparable pairs a usual advance is taken from, at the least.
const MIN_COMPARABLE: usize = 3;

/// The stretches in which a counter stood still though it usually advances,
/// each with the step that followed.
///
/// A value that does not change is [`IncrementKind::Normal`]: nothing fell.
/// But a counter that stands still at one reading and makes up for it at the
/// next was usually running all along, and its reading was not renewed. Such a
/// stretch is found here by comparing it with the pairs around it: the usual
/// rate is the median of their rates, so that neither a single wrong reading
/// nor a slow change of the rate moves it.
///
/// A stretch is listed when the counter usually advances in such pairs (a
/// median above 0) and at least three of them are known. One that reaches the
/// last reading is listed without an `excess`: the counter may be standing
/// still now. The list is in time order; to look at the likeliest late
/// readings first, sort it by `score`.
///
/// `score` measures the variation in the data itself. Where the readings are
/// counts of independent events, `missing` and `excess` can be held against
/// the square root of the count instead.
///
/// # Errors
///
/// [`CounterError::TooSmall`] for a `window` or a `cycle` below 2.
///
/// # Example
///
/// ```
/// use u_analytics::counter::{
///     counter_increments, counter_stalls, CounterOptions, StallOptions,
/// };
///
/// // About 10 a day; the fifth day's value was not renewed.
/// let times: Vec<f64> = (0..10).map(f64::from).collect();
/// let values = [0.0, 10.0, 19.0, 30.0, 40.0, 40.0, 61.0, 70.0, 81.0, 91.0];
/// let steps = counter_increments(&times, &values, &CounterOptions::default()).unwrap();
/// let stalls = counter_stalls(&steps, &StallOptions::default()).unwrap();
/// assert_eq!(stalls.len(), 1);
/// assert_eq!((stalls[0].start, stalls[0].end), (4.0, 5.0));
/// assert_eq!((stalls[0].missing, stalls[0].excess), (10.0, Some(11.0)));
/// ```
///
/// # Complexity
///
/// O(s w log w) for `s` pairs without an increase and a window of `w`.
pub fn counter_stalls(
    increments: &[CounterIncrement],
    options: &StallOptions,
) -> Result<Vec<CounterStall>, CounterError> {
    for (parameter, got) in [("window", Some(options.window)), ("cycle", options.cycle)] {
        if let Some(got) = got.filter(|&got| got < 2) {
            return Err(CounterError::TooSmall {
                parameter,
                min: 2,
                got,
            });
        }
    }
    let still = |i: &CounterIncrement| i.kind == IncrementKind::Normal && i.increase == Some(0.0);

    let mut stalls = Vec::new();
    let mut next = 0;
    while let Some(first) = (next..increments.len()).find(|&i| still(&increments[i])) {
        let after = (first..increments.len())
            .find(|&i| !still(&increments[i]))
            .unwrap_or(increments.len());
        next = after;
        // Without a cycle every pair has the same neighbours.
        let shared = match options.cycle {
            None => Some(usual(increments, first..after + 1, first, options)),
            Some(_) => None,
        };
        let usual_of =
            |pair| shared.unwrap_or_else(|| usual(increments, first..after + 1, pair, options));

        let (mut missing, mut variance) = (0.0, 0.0);
        let mut known = true;
        for (pair, step) in increments.iter().enumerate().take(after).skip(first) {
            match usual_of(pair) {
                Some((rate, spread)) => {
                    let time = step.end - step.start;
                    missing += rate * time;
                    variance += (spread * time).powi(2);
                }
                None => known = false,
            }
        }
        if !known || missing <= 0.0 {
            continue;
        }
        let excess = increments.get(after).and_then(|step| {
            let (rate, _) = usual_of(after)?;
            Some(step.increase? - rate * (step.end - step.start))
        });
        let spread = variance.sqrt();
        stalls.push(CounterStall {
            first,
            pairs: after - first,
            start: increments[first].start,
            end: increments[after - 1].end,
            missing,
            excess,
            spread,
            score: excess
                .filter(|_| spread > 0.0)
                .map(|excess| missing.min(excess) / spread),
        });
    }
    Ok(stalls)
}

/// The median rate of the pairs comparable with `pair` and how much a rate
/// varies about it; `None` with fewer than [`MIN_COMPARABLE`] of them. The
/// pairs in `left_out` -- the stall and the step after it -- are not compared
/// with.
fn usual(
    increments: &[CounterIncrement],
    left_out: std::ops::Range<usize>,
    pair: usize,
    options: &StallOptions,
) -> Option<(f64, f64)> {
    let step = options.cycle.unwrap_or(1);
    let rate = |i: &usize| {
        let i = &increments[*i];
        i.increase.map(|increase| increase / (i.end - i.start))
    };
    let before = (0..pair).rev().skip(step - 1).step_by(step);
    let behind = (pair + 1..increments.len()).skip(step - 1).step_by(step);
    let side = |pairs: &mut dyn Iterator<Item = usize>| -> Vec<f64> {
        pairs
            .filter(|i| !left_out.contains(i))
            .filter_map(|i| rate(&i))
            .take(options.window)
            .collect()
    };
    let mut rates = side(&mut { before });
    rates.extend(side(&mut { behind }));
    if rates.len() < MIN_COMPARABLE {
        return None;
    }
    let middle = median(&mut rates);
    let mut deviations: Vec<f64> = rates.iter().map(|r| (r - middle).abs()).collect();
    let mad = median(&mut deviations);
    // Both factors make the measure a standard deviation for normal data.
    let spread = if mad > 0.0 {
        mad * 1.482_602_218_505_602
    } else {
        let mean = deviations.iter().sum::<f64>() / deviations.len() as f64;
        mean * (std::f64::consts::PI / 2.0).sqrt()
    };
    Some((middle, spread))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        values[half - 1] + (values[half] - values[half - 1]) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::{counter_increments, CounterOptions};
    use super::*;

    fn stalls_of(steps: &[f64], options: &StallOptions) -> Vec<CounterStall> {
        let times: Vec<f64> = (0..=steps.len()).map(|i| i as f64).collect();
        let mut values = vec![1000.0];
        for s in steps {
            values.push(values[values.len() - 1] + s);
        }
        let increments = counter_increments(&times, &values, &CounterOptions::default()).unwrap();
        counter_stalls(&increments, options).unwrap()
    }

    const WEEKLY: StallOptions = StallOptions {
        window: 4,
        cycle: Some(7),
    };

    #[test]
    fn a_late_reading_is_told_from_a_stop() {
        let late = stalls_of(
            &[10.0, 11.0, 9.0, 0.0, 20.0, 10.0, 12.0, 9.0],
            &StallOptions::default(),
        );
        assert_eq!(late.len(), 1);
        assert_eq!((late[0].first, late[0].pairs), (3, 1));
        assert_eq!((late[0].missing, late[0].excess), (10.0, Some(10.0)));
        assert!(late[0].score.unwrap() > 5.0, "{late:?}");

        let stop = stalls_of(
            &[10.0, 11.0, 9.0, 0.0, 10.0, 10.0, 12.0, 9.0],
            &StallOptions::default(),
        );
        assert_eq!((stop[0].missing, stop[0].excess), (10.0, Some(0.0)));
        assert_eq!(stop[0].score, Some(0.0));
    }

    #[test]
    fn a_longer_stall_misses_every_one_of_its_pairs() {
        let s = stalls_of(
            &[10.0, 11.0, 9.0, 0.0, 0.0, 0.0, 41.0, 10.0, 12.0, 9.0],
            &StallOptions::default(),
        );
        assert_eq!((s[0].pairs, s[0].start, s[0].end), (3, 3.0, 6.0));
        assert_eq!((s[0].missing, s[0].excess), (30.0, Some(31.0)));
    }

    #[test]
    fn a_rest_day_is_no_stall_when_the_cycle_is_known() {
        // Nothing on the seventh day, twice as much on the day after.
        let mut steps: Vec<f64> = (0..42)
            .map(|d| match d % 7 {
                6 => 0.0,
                0 => 20.0 + (d % 3) as f64,
                _ => 10.0 + (d % 3) as f64,
            })
            .collect();
        assert!(stalls_of(&steps, &StallOptions::default()).len() >= 5);
        assert!(stalls_of(&steps, &WEEKLY).is_empty());
        // A day on which it does not rest is still found.
        (steps[17], steps[18]) = (0.0, steps[17] + steps[18]);
        let s = stalls_of(&steps, &WEEKLY);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].first, 17);
        assert!(s[0].score.unwrap() > 5.0, "{s:?}");
    }

    #[test]
    fn a_counter_that_seldom_advances_does_not_stall() {
        assert!(stalls_of(
            &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0],
            &StallOptions::default()
        )
        .is_empty());
        assert!(stalls_of(&[0.0; 9], &StallOptions::default()).is_empty());
    }

    #[test]
    fn a_stall_at_the_end_has_no_step_after_it() {
        let s = stalls_of(&[10.0, 11.0, 9.0, 10.0, 0.0, 0.0], &StallOptions::default());
        assert_eq!((s[0].missing, s[0].excess, s[0].score), (20.0, None, None));
    }

    #[test]
    fn no_variation_gives_no_score() {
        let s = stalls_of(
            &[5.0, 5.0, 5.0, 0.0, 10.0, 5.0, 5.0],
            &StallOptions::default(),
        );
        assert_eq!((s[0].missing, s[0].excess), (5.0, Some(5.0)));
        assert_eq!((s[0].spread, s[0].score), (0.0, None));
    }

    #[test]
    fn the_time_between_readings_counts_and_the_unit_does_not() {
        // Readings at uneven times, about 2 per unit of time.
        let times = [0.0, 1.0, 3.0, 4.0, 7.0, 8.0, 10.0, 11.0];
        let values = [0.0, 2.1, 6.0, 8.0, 8.0, 16.2, 20.1, 22.0];
        let run = |k: f64| {
            let values: Vec<f64> = values.iter().map(|v| v * k).collect();
            let steps = counter_increments(&times, &values, &CounterOptions::default()).unwrap();
            counter_stalls(&steps, &StallOptions::default()).unwrap()[0]
        };
        let s = run(1.0);
        assert!((s.missing - 6.0).abs() < 0.2, "{s:?}"); // three units of time
        assert!((s.excess.unwrap() - 6.2).abs() < 0.1, "{s:?}");
        let scaled = run(1024.0);
        assert_eq!(scaled.missing, s.missing * 1024.0);
        assert_eq!(scaled.score, s.score);
    }

    #[test]
    fn settings_below_two_are_refused() {
        for (window, cycle, parameter) in [
            (1, None, "window"),
            (7, Some(1), "cycle"),
            (7, Some(0), "cycle"),
        ] {
            let e = counter_stalls(&[], &StallOptions { window, cycle }).unwrap_err();
            assert!(
                matches!(e, CounterError::TooSmall { parameter: p, min: 2, .. } if p == parameter)
            );
        }
        assert!(counter_stalls(&[], &StallOptions::default())
            .unwrap()
            .is_empty());
    }
}
