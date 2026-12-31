//! Order statistics over all pairs of a series, without listing the pairs.
//!
//! A series of `n` values has `n(n-1)/2` pairs, so anything that visits them
//! all costs quadratic time, and anything that stores them quadratic memory.
//! Both quantities the trend test needs can be had from sorting instead:
//!
//! - the number of falling pairs is the number of inversions of the series;
//! - the pairs whose slope is below `m` are the inversions of `x[i] - m*i`, so
//!   the rank of any candidate slope costs one merge sort. The median slope is
//!   found by narrowing an interval of slopes around the wanted rank until the
//!   pairs left in it are few enough to list.
//!
//! The narrowing follows the sampling idea of Matousek (1991), "Randomized
//! optimal algorithm for slope selection", *Information Processing Letters*
//! 39(4), 183-187, with an evenly spaced sample in place of a random one: the
//! answer does not depend on a seed, and every interval is checked by counting
//! before it is used.

use std::cmp::Ordering;

/// Below this many values listing every pair is both simple and fast.
const LIST_ALL_BELOW: usize = 256;

fn ascending(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).expect("finite values")
}

/// Number of pairs `i < j` with `values[i] > values[j]`. Sorts `values`.
///
/// O(n log n) time, O(n) memory.
pub(crate) fn count_inversions(values: &mut [f64]) -> u64 {
    let mut buffer = vec![0.0; values.len()];
    merge_inversions(values, &mut buffer, |v| *v, |_, _| {})
}

/// Merge sort by `key`, calling `on_run(left_run, right_element)` for every
/// element taken from the right half ahead of a run of the left half: each
/// member of the run forms an inversion with it. Returns their number.
fn merge_inversions<T: Copy>(
    values: &mut [T],
    buffer: &mut [T],
    key: impl Fn(&T) -> f64,
    mut on_run: impl FnMut(&[T], &T),
) -> u64 {
    let n = values.len();
    let mut inversions = 0_u64;
    let mut width = 1;
    while width < n {
        let mut start = 0;
        while start + width < n {
            let mid = start + width;
            let end = (mid + width).min(n);
            let (left, right) = (&values[start..mid], &values[mid..end]);
            if key(&left[width - 1]) > key(&right[0]) {
                let out = &mut buffer[start..end];
                let (mut l, mut r) = (0, 0);
                for slot in out.iter_mut() {
                    if r < right.len() && (l == left.len() || key(&right[r]) < key(&left[l])) {
                        if l < left.len() {
                            inversions += (left.len() - l) as u64;
                            on_run(&left[l..], &right[r]);
                        }
                        *slot = right[r];
                        r += 1;
                    } else {
                        *slot = left[l];
                        l += 1;
                    }
                }
                values[start..end].copy_from_slice(&buffer[start..end]);
            }
            start = end;
        }
        width *= 2;
    }
    inversions
}

/// Sen's slope: the median of `(x[j] - x[i]) / (j - i)` over all `i < j`.
///
/// Expects at least two finite values. O(n log n) time for each of the few
/// narrowing steps, O(n) memory.
pub(crate) fn median_slope(x: &[f64]) -> f64 {
    if x.len() < LIST_ALL_BELOW {
        return median_slope_listed(x);
    }
    SlopeSelector::new(x).median()
}

fn median_slope_listed(x: &[f64]) -> f64 {
    let n = x.len();
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n - 1 {
        for j in (i + 1)..n {
            slopes.push((x[j] - x[i]) / (j - i) as f64);
        }
    }
    slopes.sort_unstable_by(ascending);
    let m = slopes.len();
    if m % 2 == 0 {
        (slopes[m / 2 - 1] + slopes[m / 2]) / 2.0
    } else {
        slopes[m / 2]
    }
}

/// An interval of slopes and how many pairs lie below each end.
#[derive(Clone, Copy)]
struct Bracket {
    lo: f64,
    hi: f64,
    below_lo: u64,
    below_hi: u64,
}

struct SlopeSelector {
    /// The series scaled by a power of two so that its largest magnitude is
    /// about one: no slope over- or underflows, and no digit changes.
    x: Vec<f64>,
    /// `x` less a central value. Ranks are counted on this, so that a large
    /// offset does not cost the digits that tell slopes apart.
    centred: Vec<f64>,
    /// Largest magnitude in `centred`.
    reach: f64,
    /// Multiplying by both undoes the scaling (one factor could overflow).
    unscale: (f64, f64),
    /// How many slopes may be listed at once.
    room: usize,
}

impl SlopeSelector {
    fn new(data: &[f64]) -> Self {
        let largest = data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let exponent = if largest > 0.0 {
            (largest.log2().floor() as i32).clamp(-1074, 1023)
        } else {
            0
        };
        let half = exponent / 2;
        let rest = exponent - half;
        let (a, b) = (2.0_f64.powi(-half), 2.0_f64.powi(-rest));
        let x: Vec<f64> = data.iter().map(|v| v * a * b).collect();
        let centre = {
            let mut copy = x.clone();
            let mid = copy.len() / 2;
            *copy.select_nth_unstable_by(mid, ascending).1
        };
        let centred: Vec<f64> = x.iter().map(|v| v - centre).collect();
        let reach = centred.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        Self {
            room: 4 * x.len(),
            x,
            centred,
            reach,
            unscale: (2.0_f64.powi(half), 2.0_f64.powi(rest)),
        }
    }

    fn pairs(&self) -> u64 {
        let n = self.x.len() as u64;
        n * (n - 1) / 2
    }

    fn median(&self) -> f64 {
        let m = self.pairs();
        let slope = if m % 2 == 0 {
            let (low, next) = self.select(m / 2 - 1);
            let high = next.unwrap_or_else(|| self.select(m / 2).0);
            (low + high) / 2.0
        } else {
            self.select(m / 2).0
        };
        slope * self.unscale.0 * self.unscale.1
    }

    /// How far rounding can move a pair across the slope `m` when counting.
    fn slack(&self, m: f64) -> f64 {
        8.0 * f64::EPSILON * (self.reach + m.abs() * self.x.len() as f64)
    }

    /// The series less a line of slope `m` through its middle.
    fn residual(&self, i: usize, m: f64) -> f64 {
        self.centred[i] - m * (i as f64 - (self.x.len() / 2) as f64)
    }

    /// Number of pairs with a slope below `m`.
    fn below(&self, m: f64) -> u64 {
        let mut residuals: Vec<f64> = (0..self.x.len()).map(|i| self.residual(i, m)).collect();
        count_inversions(&mut residuals)
    }

    /// Every `stride`-th slope of the bracket, ascending.
    fn slopes_in(&self, bracket: Bracket, stride: u64) -> Vec<f64> {
        let mut order: Vec<(f64, usize)> = (0..self.x.len())
            .map(|i| (self.residual(i, bracket.lo), i))
            .collect();
        order.sort_unstable_by(|a, b| ascending(&a.0, &b.0).then(a.1.cmp(&b.1)));
        for entry in &mut order {
            entry.0 = self.residual(entry.1, bracket.hi);
        }
        let mut slopes = Vec::with_capacity(self.room + 1);
        let mut to_skip = 0_u64;
        let mut buffer = order.clone();
        merge_inversions(
            &mut order,
            &mut buffer,
            |entry| entry.0,
            |run, right| {
                let len = run.len() as u64;
                while to_skip < len {
                    let (i, j) = (run[to_skip as usize].1, right.1);
                    let (i, j) = (i.min(j), i.max(j));
                    slopes.push((self.x[j] - self.x[i]) / (j - i) as f64);
                    to_skip += stride;
                }
                to_skip -= len;
            },
        );
        slopes.sort_unstable_by(ascending);
        slopes
    }

    /// The bracket `[lo, hi]` if the slope of rank `rank` lies in it.
    fn bracket(&self, lo: f64, hi: f64, rank: u64) -> Option<Bracket> {
        let below_lo = self.below(lo);
        if below_lo > rank {
            return None;
        }
        let below_hi = self.below(hi);
        (below_hi > rank).then_some(Bracket {
            lo,
            hi,
            below_lo,
            below_hi,
        })
    }

    /// The slope of rank `rank` (from zero, ascending), and the one after it
    /// when that is known as well.
    fn select(&self, rank: u64) -> (f64, Option<f64>) {
        // Every slope is a mean of slopes between neighbours.
        let (min, max) = self
            .x
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), d| {
                (lo.min(d), hi.max(d))
            });
        let mut current = Bracket {
            lo: min - 2.0 * self.slack(min),
            hi: max + 2.0 * self.slack(max),
            below_lo: 0,
            below_hi: self.pairs(),
        };
        loop {
            let held = current.below_hi - current.below_lo;
            let offset = rank - current.below_lo;
            let stride = held.div_ceil(self.room as u64);
            let slopes = self.slopes_in(current, stride);
            let last = slopes.len() - 1;
            let at = ((offset / stride) as usize).min(last);
            let value = slopes[at];
            if stride == 1 {
                return (value, slopes.get(at + 1).copied());
            }

            // Many pairs may share one slope (counts, readings on a coarse
            // scale, a straight line): then no interval gets small enough.
            let slack = 2.0 * self.slack(value);
            if let Some(tied) = self.bracket(value - slack, value + slack, rank) {
                return (value, (tied.below_hi > rank + 1).then_some(value));
            }

            let margin = 4 * (slopes.len() as f64).sqrt() as usize + 4;
            let lo = slopes[at.saturating_sub(margin)];
            let hi = slopes[(at + margin).min(last)];
            let narrowed = self
                .bracket(lo - 2.0 * self.slack(lo), hi + 2.0 * self.slack(hi), rank)
                .filter(|b| b.below_hi - b.below_lo <= held / 2);
            current = match narrowed {
                Some(bracket) => bracket,
                None => {
                    // The sample misled: halve the interval by value instead.
                    let middle = current.lo + (current.hi - current.lo) / 2.0;
                    if current.hi - current.lo <= slack {
                        return (value, None);
                    }
                    let below = self.below(middle);
                    if below > rank {
                        Bracket {
                            hi: middle,
                            below_hi: below,
                            ..current
                        }
                    } else {
                        Bracket {
                            lo: middle,
                            below_lo: below,
                            ..current
                        }
                    }
                }
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn falling_pairs(x: &[f64]) -> u64 {
        (0..x.len())
            .map(|i| x[i + 1..].iter().filter(|&&v| v < x[i]).count() as u64)
            .sum()
    }

    /// Uniform on [0, 1), from a fixed sequence.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
            })
            .collect()
    }

    fn shapes(n: usize) -> Vec<(&'static str, Vec<f64>)> {
        let u = noise(n, 7);
        let index = |f: &dyn Fn(usize, f64) -> f64| -> Vec<f64> {
            u.iter().enumerate().map(|(i, &v)| f(i, v)).collect()
        };
        let mut walk = 0.0;
        vec![
            ("noise", u.clone()),
            ("rising", index(&|i, v| 0.01 * i as f64 + v)),
            ("falling steeply", index(&|i, v| v - 3.0 * i as f64)),
            ("large offset", index(&|_, v| 1.0e6 + v)),
            ("whole numbers", index(&|_, v| (v * 5.0).floor())),
            ("mostly zero", index(&|_, v| if v < 0.97 { 0.0 } else { v })),
            ("one spike", index(&|i, _| f64::from(u8::from(i == n / 3)))),
            (
                "a step",
                index(&|i, v| v + if i < n / 2 { 0.0 } else { 50.0 }),
            ),
            (
                "heavy tails",
                index(&|_, v| (v - 0.5) / (v * (1.0 - v) + 1e-9)),
            ),
            ("periodic", index(&|i, _| (i % 7) as f64)),
            (
                "random walk",
                u.iter()
                    .map(|v| {
                        walk += v - 0.5;
                        walk
                    })
                    .collect(),
            ),
        ]
    }

    #[test]
    fn selects_the_same_slope_as_listing_every_pair() {
        for n in [256, 257, 700, 1501] {
            for (name, x) in shapes(n) {
                let listed = median_slope_listed(&x);
                let selected = SlopeSelector::new(&x).median();
                assert_eq!(selected, listed, "{name}, n = {n}");
            }
        }
    }

    #[test]
    fn a_straight_line_gives_its_slope_to_rounding() {
        for slope in [0.1, -1.0 / 3.0, 1e-9, 2.0] {
            let x: Vec<f64> = (0..2000).map(|i| 5.0 + slope * i as f64).collect();
            let got = median_slope(&x);
            assert!(
                (got - slope).abs() <= 1e-12 * slope.abs().max(1e-3),
                "{slope} {got}"
            );
        }
    }

    #[test]
    fn the_unit_of_the_series_scales_the_slope_exactly() {
        let x = &shapes(900)[1].1;
        let base = median_slope(x);
        for exponent in [-900, -40, 40, 900] {
            let unit = 2.0_f64.powi(exponent);
            let scaled: Vec<f64> = x.iter().map(|v| v * unit).collect();
            assert_eq!(median_slope(&scaled), base * unit, "2^{exponent}");
        }
    }

    #[test]
    fn a_long_series_needs_no_room_for_its_pairs() {
        // Two hundred million pairs: listing them would take 1.6 GB.
        for (name, x) in shapes(20_000) {
            let slope = median_slope(&x);
            let selector = SlopeSelector::new(&x);
            let scaled = slope / selector.unscale.0 / selector.unscale.1;
            let slack = 4.0 * selector.slack(scaled);
            let half = selector.pairs() / 2;
            assert!(selector.below(scaled - slack) <= half, "{name}");
            assert!(selector.below(scaled + slack) >= half, "{name}");
        }
    }

    proptest! {
        #[test]
        fn inversions_are_the_falling_pairs(
            x in proptest::collection::vec(-5_i32..5, 0..60)
        ) {
            let x: Vec<f64> = x.into_iter().map(f64::from).collect();
            prop_assert_eq!(count_inversions(&mut x.clone()), falling_pairs(&x));
        }

        #[test]
        fn selection_agrees_with_listing_on_short_series(
            x in proptest::collection::vec(-1.0e3_f64..1.0e3, 2..60),
            coarse in proptest::bool::ANY,
        ) {
            let x: Vec<f64> = if coarse {
                x.iter().map(|v| (v / 250.0).round()).collect()
            } else {
                x
            };
            prop_assume!(x.iter().any(|v| *v != x[0]));
            let listed = median_slope_listed(&x);
            let mut selector = SlopeSelector::new(&x);
            selector.room = 8; // narrow even though the series is short
            let selected = selector.median();
            prop_assert!((selected - listed).abs() <= 1e-9, "{} {}", selected, listed);
        }
    }
}
