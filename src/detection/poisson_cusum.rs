//! CUSUM chart of event counts whose expected number differs from point to point.
//!
//! # Algorithm
//!
//! Point `i` has a count `x_i`, Poisson with mean `E_i` in control. The chart
//! accumulates the log-likelihood ratio of a rate `R` times the expected one
//! against the expected one, and starts again at 0 whenever the evidence is
//! against a shift:
//!
//! ```text
//! S_H(i) = max(0, S_H(i-1) + x_i ln R - E_i (R - 1))      rate up to R E
//! S_L(i) = max(0, S_L(i-1) - x_i ln R + E_i (1 - 1/R))    rate down to E / R
//! ```
//!
//! A signal is generated when a sum exceeds `h`.
//!
//! # How often it signals without a shift
//!
//! For independent counts with the means given, the average number of points to
//! a false signal is **at least `e^h`** on one side and `e^h / 2` on both,
//! whatever the expected counts are and however they vary: `e^S` never exceeds
//! the Shiryaev-Roberts sum of the same likelihood ratios, and that sum less the
//! number of points is a martingale. Small expected counts make it longer, not shorter.
//! A chart of `(x - E) / sqrt(E)` has no such bound: with `E = 0.05` one event
//! is 4 standard deviations out.
//!
//! The bound is for known means. Counts that vary more than Poisson counts do,
//! or means estimated from little data, signal more often.
//!
//! # References
//!
//! - Lucas, J.M. (1985). "Counted Data CUSUM's", *Technometrics* 27(2), pp. 129-144.
//! - Lorden, G. (1971). "Procedures for Reacting to a Change in Distribution",
//!   *Annals of Mathematical Statistics* 42(6), pp. 1897-1908 (the bound `e^h`).

use super::{AfterSignal, CusumResult, Side};

/// CUSUM chart of Poisson counts, each against its own expected count.
///
/// # Examples
///
/// ```
/// use u_analytics::detection::PoissonCusum;
///
/// // Events expected from the exposure of each month, and those seen.
/// let expected = [2.0, 2.5, 1.5, 2.0, 2.0, 3.0, 2.0, 2.5];
/// let counts = [2, 3, 1, 2, 5, 8, 5, 6];
/// let chart = PoissonCusum::new(2.0).unwrap(); // watches for a doubled rate
/// assert_eq!(chart.signal_points(&counts, &expected).unwrap(), [6, 7]);
/// ```
#[derive(Debug, Clone)]
pub struct PoissonCusum {
    ratio: f64,
    h: f64,
    side: Side,
    after_signal: AfterSignal,
}

impl PoissonCusum {
    /// The decision interval of [`PoissonCusum::new`]: at least 148 points
    /// between false signals on one side, 74 on both.
    pub const DEFAULT_H: f64 = 5.0;

    /// A chart that looks for a rate `ratio` times the expected one (and, on
    /// the lower side, for the expected one divided by `ratio`), with the
    /// decision interval [`PoissonCusum::DEFAULT_H`].
    ///
    /// `None` unless `ratio` is finite and above 1.
    pub fn new(ratio: f64) -> Option<Self> {
        Self::with_params(ratio, Self::DEFAULT_H)
    }

    /// A chart with its own decision interval `h`, on the scale of the
    /// log-likelihood ratio. For at least `a` points between false signals on
    /// one side take `h = ln a`; on both, `ln(2 a)`.
    ///
    /// `None` unless `ratio` is finite and above 1 and `h` finite and above 0.
    pub fn with_params(ratio: f64, h: f64) -> Option<Self> {
        let valid = ratio.is_finite() && ratio > 1.0 && h.is_finite() && h > 0.0;
        valid.then(|| Self {
            ratio,
            h,
            side: Side::default(),
            after_signal: AfterSignal::default(),
        })
    }

    /// Signals only on shifts to `side` (default [`Side::Both`]).
    #[must_use]
    pub fn with_side(mut self, side: Side) -> Self {
        self.side = side;
        self
    }

    /// What the chart does after a signal (default [`AfterSignal::Continue`]).
    #[must_use]
    pub fn with_after_signal(mut self, after_signal: AfterSignal) -> Self {
        self.after_signal = after_signal;
        self
    }

    /// The chart's two sums at each point.
    ///
    /// An expected count of 0 (no exposure) goes with a count of 0 and leaves
    /// the sums as they are.
    ///
    /// `None` if the lengths differ, an expected count is negative or not
    /// finite, or a count above 0 stands against an expected count of 0, which
    /// no rate explains.
    ///
    /// # Complexity
    ///
    /// Time: O(n), Space: O(n)
    pub fn analyze(&self, counts: &[u64], expected: &[f64]) -> Option<Vec<CusumResult>> {
        if counts.len() != expected.len() {
            return None;
        }
        let ln_ratio = self.ratio.ln();
        let (rise, fall) = (self.ratio - 1.0, (self.ratio - 1.0) / self.ratio);
        let (mut s_upper, mut s_lower) = (0.0_f64, 0.0_f64);
        counts
            .iter()
            .zip(expected)
            .enumerate()
            .map(|(index, (&count, &mean))| {
                if !mean.is_finite() || mean < 0.0 || (mean == 0.0 && count > 0) {
                    return None;
                }
                let evidence = count as f64 * ln_ratio;
                s_upper = (s_upper + (evidence - mean * rise)).max(0.0);
                s_lower = (s_lower + (mean * fall - evidence)).max(0.0);
                let signal_side = self.side.crossed(s_upper > self.h, s_lower > self.h);
                let result = CusumResult {
                    s_upper,
                    s_lower,
                    signal: signal_side.is_some(),
                    signal_side,
                    index,
                };
                if signal_side.is_some() && self.after_signal == AfterSignal::Restart {
                    (s_upper, s_lower) = (0.0, 0.0);
                }
                Some(result)
            })
            .collect()
    }

    /// The indices of the points that signal; `None` as in
    /// [`PoissonCusum::analyze`].
    pub fn signal_points(&self, counts: &[u64], expected: &[f64]) -> Option<Vec<usize>> {
        let results = self.analyze(counts, expected)?;
        Some(
            results
                .iter()
                .filter(|r| r.signal)
                .map(|r| r.index)
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use u_numflow::distributions::{Exponential, Sample};
    use u_numflow::random::create_rng;

    #[test]
    fn the_sums_are_log_likelihood_ratios() {
        // ln of Poisson(x; R E) / Poisson(x; E), written out from the densities.
        let ln_density = |x: f64, m: f64| x * m.ln() - m; // without ln x!, the same in both
        let (counts, expected) = ([3_u64, 0, 7, 2], [1.5, 0.4, 2.0, 2.5]);
        let chart = PoissonCusum::with_params(1.5, 50.0).unwrap();
        let (mut up, mut down) = (0.0_f64, 0.0_f64);
        for (r, (&x, &e)) in chart
            .analyze(&counts, &expected)
            .unwrap()
            .iter()
            .zip(counts.iter().zip(&expected))
        {
            let x = x as f64;
            up = (up + ln_density(x, 1.5 * e) - ln_density(x, e)).max(0.0);
            down = (down + ln_density(x, e / 1.5) - ln_density(x, e)).max(0.0);
            assert!((r.s_upper - up).abs() < 1e-12 && (r.s_lower - down).abs() < 1e-12);
        }
    }

    /// A Poisson count by counting exponential waiting times.
    fn poisson(mean: f64, mut wait: impl FnMut() -> f64) -> u64 {
        let (mut n, mut t) = (0, 0.0);
        loop {
            t += wait();
            if t > mean {
                return n;
            }
            n += 1;
        }
    }

    #[test]
    fn false_signals_are_as_rare_as_the_bound_says_at_every_expected_count() {
        const N: usize = 200_000;
        let waiting = Exponential::new(1.0).unwrap();
        let mut rng = create_rng(7);
        let h = 100.0_f64.ln();
        let means: [fn(usize) -> f64; 5] = [
            |_| 0.02,
            |_| 0.2,
            |_| 2.0,
            |_| 20.0,
            |i| [0.0, 0.05, 1.0, 30.0][i % 4], // a different one at every point
        ];
        for (case, mean) in means.iter().enumerate() {
            let expected: Vec<f64> = (0..N).map(mean).collect();
            let counts: Vec<u64> = expected
                .iter()
                .map(|&e| poisson(e, || waiting.sample(&mut rng)))
                .collect();
            for (side, floor) in [
                (Side::Upper, 100.0),
                (Side::Lower, 100.0),
                (Side::Both, 50.0),
            ] {
                let chart = PoissonCusum::with_params(2.0, h)
                    .unwrap()
                    .with_side(side)
                    .with_after_signal(AfterSignal::Restart);
                let signals = chart.signal_points(&counts, &expected).unwrap().len();
                let between = N as f64 / signals.max(1) as f64;
                assert!(between > floor, "case {case} {side:?}: {between}");
            }
        }
    }

    #[test]
    fn each_side_finds_its_shift() {
        let expected = vec![4.0; 40];
        let mut counts = vec![4_u64; 20];
        counts.extend([8; 20]);
        let signals = |side, counts: &[u64]| {
            PoissonCusum::new(2.0)
                .unwrap()
                .with_side(side)
                .signal_points(counts, &expected)
                .unwrap()
        };
        assert_eq!(signals(Side::Upper, &counts).first(), Some(&23)); // 1.545 a point
        assert!(signals(Side::Lower, &counts).is_empty());
        counts.truncate(20);
        counts.extend([2; 20]);
        assert_eq!(signals(Side::Lower, &counts).first(), Some(&28)); // 0.614 a point
        assert!(signals(Side::Upper, &counts).is_empty());
    }

    #[test]
    fn refusals() {
        for (ratio, h) in [
            (1.0, 5.0),
            (0.5, 5.0),
            (f64::NAN, 5.0),
            (2.0, 0.0),
            (2.0, f64::INFINITY),
        ] {
            assert!(PoissonCusum::with_params(ratio, h).is_none());
        }
        let chart = PoissonCusum::new(2.0).unwrap();
        assert!(chart.analyze(&[1], &[1.0, 2.0]).is_none());
        assert!(chart.analyze(&[1], &[-1.0]).is_none());
        assert!(chart.analyze(&[1], &[0.0]).is_none());
        assert_eq!(chart.analyze(&[0], &[0.0]).unwrap()[0].s_upper, 0.0);
    }
}
