//! Exponential smoothing with its initial states estimated and its form chosen
//! by the data.
//!
//! [`SimpleExponentialSmoothing`](super::SimpleExponentialSmoothing),
//! [`HoltLinear`](super::HoltLinear) and [`HoltWinters`](super::HoltWinters)
//! are the textbook recursions: the caller names the form, and the first
//! observations set the initial states. Here every observation has its say in
//! the initial states, the trend may be damped, and [`EtsModel::select`]
//! chooses among the forms.
//!
//! # Model
//!
//! The additive-error state-space models (Hyndman et al. 2008, Table 2.2), in
//! the constants of the component form used throughout this module:
//!
//! ```text
//! forecast: f_t = l + φ b + s_{t-m},   e_t = x_t − f_t
//! level:    l ← l + φ b + α e_t
//! trend:    b ← φ b + α β e_t
//! season:   s ← s_{t-m} + γ (1 − α) e_t
//! ```
//!
//! with `φ = 1` for a trend that goes on and `φ` in [0.8, 0.98] for a damped
//! one, whose forecasts level off (Gardner & McKenzie 1985).
//!
//! # Estimation
//!
//! For given constants the errors are linear in the initial states, so the
//! states that minimise their sum of squares solve a linear least-squares
//! problem. Only the constants are searched, which leaves at most four
//! dimensions whatever the period. When one such solution is a lot of work (a
//! long period), the states are solved for only between searches of the
//! constants, a few times in turn. Time grows with `n m²`.
//!
//! # Selection
//!
//! By the small-sample Akaike criterion over the same `n` errors,
//!
//! ```text
//! AICc = n ln(SSE / n) + 2k + 2k(k + 1) / (n − k − 1)
//! ```
//!
//! where `k` counts the constants, the free initial states (a season has
//! `m − 1`, its level being the series') and the error variance.
//!
//! # References
//!
//! - Gardner, E.S. & McKenzie, E. (1985). "Forecasting Trends in Time Series",
//!   *Management Science* 31(10), 1237-1246.
//! - Hyndman, R.J., Koehler, A.B., Snyder, R.D. & Grose, S. (2002). "A state
//!   space framework for automatic forecasting using exponential smoothing
//!   methods", *International Journal of Forecasting* 18(3), 439-454.
//! - Hyndman, R.J., Koehler, A.B., Ord, J.K. & Snyder, R.D. (2008).
//!   *Forecasting with Exponential Smoothing: The State Space Approach*.
//!   Springer.

use super::forecast::{
    first_passage, passage_arguments, valid_level, with_intervals, FirstPassage, InnovationWeights,
    PassageOf, SmoothingForecast,
};
use u_numflow::matrix::Matrix;
use u_numflow::optimize::{nelder_mead, NelderMeadOptions};

/// Damping is kept where it is told apart from none and from no trend at all.
const DAMPING: (f64, f64) = (0.8, 0.98);

/// Up to this many observations times squared states -- the work of solving for
/// the initial states once, about a millisecond -- they are solved for at every
/// step of the search for the constants.
const SOLVED_WORK: usize = 1_000_000;

/// Turns of constants and states beyond that.
const TURNS: usize = 6;

/// The trend of an [`EtsModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trend {
    /// The level wanders, with no direction.
    None,
    /// The forecasts go on by the last slope.
    Additive,
    /// The slope fades, and the forecasts level off.
    Damped,
}

/// The form of an exponential smoothing model with additive errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EtsModel {
    /// The trend.
    pub trend: Trend,
    /// The period of an additive season (at least 2), or `None` for no season.
    pub period: Option<usize>,
}

/// A fitted [`EtsModel`].
#[derive(Debug, Clone)]
pub struct EtsResult {
    /// The form fitted.
    pub model: EtsModel,
    /// The level smoothing constant α.
    pub alpha: f64,
    /// The trend smoothing constant β; `None` without a trend.
    pub beta: Option<f64>,
    /// The seasonal smoothing constant γ; `None` without a season.
    pub gamma: Option<f64>,
    /// The damping φ; `None` unless the trend is damped.
    pub phi: Option<f64>,
    /// The level after each observation.
    pub level: Vec<f64>,
    /// The slope after each observation; `None` without a trend.
    pub trend: Option<Vec<f64>>,
    /// The seasonal component updated by each observation; `None` without a
    /// season.
    pub seasonal: Option<Vec<f64>>,
    /// The one-step-ahead forecast of each observation, the first included.
    pub fitted: Vec<f64>,
    /// The standard deviation of the one-step errors: their sum of squares over
    /// the number of observations less the parameters estimated.
    pub sigma: f64,
    /// The small-sample Akaike criterion; smaller is better, among fits to the
    /// same series.
    pub aicc: f64,
}

/// The constants of the recursion; `beta`, `gamma` 0 and `phi` 0 or 1 where the
/// model has none.
#[derive(Debug, Clone, Copy)]
struct Constants {
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
}

/// Level, slope and one seasonal value per phase.
#[derive(Debug, Clone)]
struct States {
    level: f64,
    slope: f64,
    season: Vec<f64>,
}

impl EtsModel {
    /// The forms [`select`](Self::select) weighs, from the fewest parameters
    /// on: no trend, a trend, a damped trend; each without a season and, given
    /// a `period`, with one.
    pub fn candidates(period: Option<usize>) -> Vec<Self> {
        let seasons = std::iter::once(None).chain(period.map(Some));
        seasons
            .flat_map(|period| {
                [Trend::None, Trend::Additive, Trend::Damped].map(|trend| Self { trend, period })
            })
            .collect()
    }

    /// The fit of the form with the smallest AICc, the earliest on a tie. A
    /// form the series is too short for is passed over; `None` when that is
    /// every one.
    pub fn select(data: &[f64], models: &[Self]) -> Option<EtsResult> {
        models.iter().filter_map(|m| m.fit(data)).fold(
            None,
            |best: Option<EtsResult>, r| match best {
                Some(b) if b.aicc <= r.aicc => Some(b),
                _ => Some(r),
            },
        )
    }

    /// Fewest observations the form can be fitted to: two more than its
    /// parameters, and two periods of a season.
    pub fn min_observations(&self) -> usize {
        (self.parameters() + 2).max(2 * self.period.unwrap_or(0))
    }

    /// Constants, free initial states and the error variance.
    fn parameters(&self) -> usize {
        self.constants() + self.free_states() + 1
    }

    fn constants(&self) -> usize {
        1 + match self.trend {
            Trend::None => 0,
            Trend::Additive => 1,
            Trend::Damped => 2,
        } + usize::from(self.period.is_some())
    }

    fn free_states(&self) -> usize {
        1 + usize::from(self.trend != Trend::None) + self.period.map_or(0, |m| m - 1)
    }

    /// Fits the form to `data`: the constants and the initial states with the
    /// smallest sum of squared one-step errors.
    ///
    /// `None` with a period below 2, fewer than
    /// [`min_observations`](Self::min_observations) values, or a non-finite
    /// one.
    pub fn fit(&self, data: &[f64]) -> Option<EtsResult> {
        if self.period.is_some_and(|m| m < 2)
            || data.len() < self.min_observations()
            || data.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        // Fitted near one, by a power of two, so that no square leaves double
        // precision and the unit of the series does not matter.
        let largest = data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let exponent = if largest > 0.0 {
            largest.log2().floor() as i32
        } else {
            0
        };
        let (half, rest) = (exponent / 2, exponent - exponent / 2);
        let near_one: Vec<f64> = data
            .iter()
            .map(|v| v * 2.0_f64.powi(-half) * 2.0_f64.powi(-rest))
            .collect();
        let mut r = self.fit_scaled(&near_one)?;
        let back = |v: &mut f64| *v = *v * 2.0_f64.powi(half) * 2.0_f64.powi(rest);
        r.level.iter_mut().for_each(back);
        r.trend.iter_mut().flatten().for_each(back);
        r.seasonal.iter_mut().flatten().for_each(back);
        r.fitted.iter_mut().for_each(back);
        back(&mut r.sigma);
        r.aicc += 2.0 * data.len() as f64 * f64::from(exponent) * std::f64::consts::LN_2;
        Some(r)
    }

    fn fit_scaled(&self, data: &[f64]) -> Option<EtsResult> {
        let solved = |c| {
            self.best_states(data, c)
                .map_or(f64::INFINITY, |(_, sse)| sse)
        };
        let starts = self.starts(solved);
        let constants = if data.len() * self.free_states().pow(2) <= SOLVED_WORK {
            self.search(solved, &starts)
        } else {
            let mut constants = self.constants_at(&starts[0]);
            for _ in 0..TURNS {
                let states = self.best_states(data, constants)?.0;
                constants = self.search(
                    |c| sum_of_squares(data, c, &states),
                    &[self.point_of(constants)],
                );
            }
            constants
        };
        let states = self.best_states(data, constants)?.0;
        Some(self.run(data, constants, states))
    }

    /// The constants at a point of the search space (the real line for each).
    fn constants_at(&self, u: &[f64]) -> Constants {
        let unit = |v: f64| 1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp());
        let mut u = u.iter().map(|&v| unit(v));
        let mut next = || u.next().expect("one coordinate per constant");
        let alpha = next();
        let (beta, phi) = match self.trend {
            Trend::None => (0.0, 1.0),
            Trend::Additive => (next(), 1.0),
            Trend::Damped => (next(), DAMPING.0 + (DAMPING.1 - DAMPING.0) * next()),
        };
        let gamma = if self.period.is_some() { next() } else { 0.0 };
        Constants {
            alpha,
            beta,
            gamma,
            phi,
        }
    }

    fn point_of(&self, c: Constants) -> Vec<f64> {
        let line = |p: f64| (p / (1.0 - p)).ln().clamp(-20.0, 20.0);
        let mut u = vec![line(c.alpha)];
        if self.trend != Trend::None {
            u.push(line(c.beta));
        }
        if self.trend == Trend::Damped {
            u.push(line((c.phi - DAMPING.0) / (DAMPING.1 - DAMPING.0)));
        }
        if self.period.is_some() {
            u.push(line(c.gamma));
        }
        u
    }

    /// Where to start a search: the two best values of the level's constant on
    /// a coarse grid, best first. A level that hardly moves and one that follows
    /// the series are often both local minima.
    fn starts(&self, objective: impl Fn(Constants) -> f64) -> Vec<Vec<f64>> {
        let others = self.constants() - 1;
        let mut best: Vec<(f64, Vec<f64>)> = [-2.5, 0.0, 2.0]
            .iter()
            .map(|&level| {
                (0..1_usize << others)
                    .map(|corner| {
                        let mut u = vec![level];
                        u.extend((0..others).map(|k| [-2.0, 0.5][(corner >> k) & 1]));
                        (objective(self.constants_at(&u)), u)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .expect("at least one corner")
            })
            .collect();
        best.sort_by(|a, b| a.0.total_cmp(&b.0));
        best.into_iter().take(2).map(|(_, u)| u).collect()
    }

    /// Minimises over the constants from each of `starts`.
    fn search(&self, objective: impl Fn(Constants) -> f64, starts: &[Vec<f64>]) -> Constants {
        // Constants are of use to three digits, and the sum of squares is flat
        // at its foot.
        let options = NelderMeadOptions {
            f_tolerance: 1e-9,
            x_tolerance: 1e-4,
            ..NelderMeadOptions::for_dimension(self.constants())
        };
        let found = starts
            .iter()
            .map(|start| nelder_mead(|u| objective(self.constants_at(u)), start, options))
            .min_by(|a, b| a.value.total_cmp(&b.value))
            .expect("at least one start");
        self.constants_at(&found.x)
    }

    /// The initial states with the least sum of squared errors for the given
    /// constants, and that sum. The seasonal values add up to zero.
    fn best_states(&self, data: &[f64], c: Constants) -> Option<(States, f64)> {
        let m = self.period.unwrap_or(0);
        let k = self.free_states();
        let sloped = usize::from(self.trend != Trend::None);
        // Errors from zero states, and what one unit of each state takes off.
        let zero = States {
            level: 0.0,
            slope: 0.0,
            season: vec![0.0; m],
        };
        let mut base = Vec::with_capacity(data.len());
        walk(data, c, zero, |step| base.push(step.error));
        let mut effect = vec![0.0; data.len() * k];
        let mut level = vec![0.0; k];
        let mut slope = vec![0.0; k];
        let mut season = vec![0.0; m * k];
        level[0] = 1.0;
        if sloped == 1 {
            slope[1] = 1.0;
        }
        for j in 0..m.saturating_sub(1) {
            season[j * k + 1 + sloped + j] = 1.0;
            season[(m - 1) * k + 1 + sloped + j] = -1.0;
        }
        for (t, row) in effect.chunks_exact_mut(k).enumerate() {
            let phase = if m > 0 { t % m * k } else { 0 };
            for i in 0..k {
                let ahead = level[i] + c.phi * slope[i];
                let s = if m > 0 { season[phase + i] } else { 0.0 };
                let f = ahead + s;
                row[i] = f;
                level[i] = ahead - c.alpha * f;
                slope[i] = c.phi * slope[i] - c.alpha * c.beta * f;
                if m > 0 {
                    season[phase + i] = s - c.gamma * (1.0 - c.alpha) * f;
                }
            }
        }
        // Normal equations in columns of unit length.
        let mut gram = vec![0.0; k * k];
        let mut right = vec![0.0; k];
        for (row, e) in effect.chunks_exact(k).zip(&base) {
            for i in 0..k {
                right[i] += row[i] * e;
                for j in 0..=i {
                    gram[i * k + j] += row[i] * row[j];
                }
            }
        }
        let size: Vec<f64> = (0..k).map(|i| gram[i * k + i].sqrt()).collect();
        if size.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return None;
        }
        for i in 0..k {
            right[i] /= size[i];
            for j in 0..i {
                let v = gram[i * k + j] / (size[i] * size[j]);
                gram[i * k + j] = v;
                gram[j * k + i] = v;
            }
            // Enough to keep states the errors do not tell apart finite.
            gram[i * k + i] = 1.0 + 1e-12;
        }
        let solved = Matrix::new(k, k, gram).ok()?.cholesky_solve(&right).ok()?;
        let x: Vec<f64> = solved.iter().zip(&size).map(|(v, s)| v / s).collect();
        let sse = effect
            .chunks_exact(k)
            .zip(&base)
            .map(|(row, e)| {
                let f: f64 = row.iter().zip(&x).map(|(d, v)| d * v).sum();
                (e - f).powi(2)
            })
            .sum();
        let mut season = x[1 + sloped..].to_vec();
        if m > 0 {
            season.push(-season.iter().sum::<f64>());
        }
        let states = States {
            level: x[0],
            slope: if sloped == 1 { x[1] } else { 0.0 },
            season,
        };
        Some((states, sse))
    }

    fn run(&self, data: &[f64], c: Constants, states: States) -> EtsResult {
        let n = data.len();
        let mut level = Vec::with_capacity(n);
        let mut trend = Vec::with_capacity(n);
        let mut seasonal = Vec::with_capacity(n);
        let mut fitted = Vec::with_capacity(n);
        let mut sse = 0.0;
        walk(data, c, states, |step| {
            level.push(step.level);
            trend.push(step.slope);
            seasonal.push(step.season);
            fitted.push(step.forecast);
            sse += step.error * step.error;
        });
        // Errors of the size of rounding are none: without the floor their
        // logarithm would choose among forms that all fit exactly.
        let floor = 1e-13_f64.powi(2);
        let (nf, k) = (n as f64, self.parameters() as f64);
        let sloped = self.trend != Trend::None;
        EtsResult {
            model: *self,
            alpha: c.alpha,
            beta: sloped.then_some(c.beta),
            gamma: self.period.map(|_| c.gamma),
            phi: (self.trend == Trend::Damped).then_some(c.phi),
            level,
            trend: sloped.then_some(trend),
            seasonal: self.period.map(|_| seasonal),
            fitted,
            sigma: (sse / (nf - (k - 1.0))).sqrt(),
            aicc: nf * (sse / nf).max(floor).ln() + 2.0 * k + 2.0 * k * (k + 1.0) / (nf - k - 1.0),
        }
    }
}

/// One observation taken in: its forecast and error, and the states after it.
struct Step {
    forecast: f64,
    error: f64,
    level: f64,
    slope: f64,
    season: f64,
}

/// Runs the recursion of the [module documentation](self) over `data`.
fn walk(data: &[f64], c: Constants, mut at: States, mut visit: impl FnMut(Step)) {
    let m = at.season.len();
    for (t, x) in data.iter().enumerate() {
        let ahead = at.level + c.phi * at.slope;
        let season = if m > 0 { at.season[t % m] } else { 0.0 };
        let forecast = ahead + season;
        let error = x - forecast;
        at.level = ahead + c.alpha * error;
        at.slope = c.phi * at.slope + c.alpha * c.beta * error;
        let season = season + c.gamma * (1.0 - c.alpha) * error;
        if m > 0 {
            at.season[t % m] = season;
        }
        visit(Step {
            forecast,
            error,
            level: at.level,
            slope: at.slope,
            season,
        });
    }
}

fn sum_of_squares(data: &[f64], c: Constants, states: &States) -> f64 {
    let mut sse = 0.0;
    walk(data, c, states.clone(), |step| {
        sse += step.error * step.error
    });
    sse
}

impl EtsResult {
    /// Returns a forecast h steps ahead (from 1) of the last observation.
    pub fn forecast(&self, h: usize) -> f64 {
        let n = self.level.len();
        let slope = self
            .trend
            .as_ref()
            .map_or(0.0, |b| b[n - 1] * self.weights().steps_of_slope(h));
        let season = match (self.model.period, &self.seasonal) {
            (Some(m), Some(s)) => s[n - m + (h - 1) % m],
            _ => 0.0,
        };
        self.level[n - 1] + slope + season
    }

    /// `data[t] − fitted[t]`, for every observation.
    pub fn residuals(&self, data: &[f64]) -> Vec<f64> {
        data.iter().zip(&self.fitted).map(|(x, f)| x - f).collect()
    }

    /// Forecasts 1..=`horizon` steps ahead with the model's prediction interval
    /// at two-sided `level` ([module documentation](super#prediction-intervals)).
    /// `None` when `level` is not in (0, 1).
    pub fn forecasts(&self, horizon: usize, level: f64) -> Option<Vec<SmoothingForecast>> {
        if !valid_level(level) {
            return None;
        }
        let weights = self.weights();
        let c = move |j: usize| weights.c(j);
        Some(with_intervals(
            horizon,
            level,
            Some(self.sigma.powi(2)),
            Some(&c),
            |h| self.forecast(h),
        ))
    }

    fn weights(&self) -> InnovationWeights {
        InnovationWeights {
            level: self.alpha,
            slope: self.alpha * self.beta.unwrap_or(0.0),
            damping: self.phi.unwrap_or(1.0),
            season: self.gamma.unwrap_or(0.0) * (1.0 - self.alpha),
            period: self.model.period.unwrap_or(0),
        }
    }

    /// When the series, or its total over steps 1, 2, … -- `of` says which --
    /// first reaches `threshold`, as [`HoltResult::first_passage`](super::HoltResult::first_passage)
    /// answers it; `last` is the last observation. `None` when an argument is
    /// outside the ranges given there.
    #[allow(clippy::too_many_arguments)]
    pub fn first_passage(
        &self,
        last: f64,
        horizon: usize,
        of: PassageOf,
        threshold: f64,
        quantiles: &[f64],
        paths: usize,
        seed: u64,
    ) -> Option<FirstPassage> {
        if !passage_arguments(horizon, of, threshold, quantiles, paths) {
            return None;
        }
        let means: Vec<f64> = (1..=horizon).map(|h| self.forecast(h)).collect();
        Some(first_passage(
            &means,
            self.sigma.powi(2),
            self.weights(),
            of,
            last,
            threshold,
            quantiles,
            paths,
            seed,
        ))
    }
}

#[cfg(test)]
#[allow(clippy::approx_constant)] // seeded data, not mathematical constants
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A period-6 seasonal line with noise.
    const SERIES: &[f64] = &[
        54.041, 52.526, 49.687, 46.041, 48.653, 53.357, 59.842, 54.564, 52.027, 51.279, 50.912,
        56.422, 58.583, 57.37, 54.356, 51.113, 54.242, 57.343, 62.011, 58.622, 57.0, 53.567,
        54.037, 59.86, 64.447, 60.463, 59.352, 56.267, 59.016, 63.27, 68.032, 65.084, 61.567,
        58.568, 61.01, 64.063, 68.956, 66.112, 63.484, 61.251, 63.204, 67.139, 71.318, 70.241,
        66.962, 65.065, 65.899, 70.269, 74.911, 70.691, 69.215, 66.879, 67.432, 72.993, 76.296,
        74.423, 71.018, 69.041, 69.612, 72.759,
    ];

    fn model(trend: Trend, period: Option<usize>) -> EtsModel {
        EtsModel { trend, period }
    }

    fn sse(r: &EtsResult, data: &[f64]) -> f64 {
        r.residuals(data).iter().map(|e| e * e).sum()
    }

    /// statsmodels 0.15.0 `ETSModel(..., error="add",
    /// initialization_method="estimated").fit()`, the best of six starts: no
    /// form leaves a larger sum of squares here.
    #[test]
    fn no_form_fits_worse_than_statsmodels() {
        for (trend, period, reference) in [
            (Trend::None, None, 662.701830457179),
            (Trend::Additive, None, 601.6998547618412),
            (Trend::Damped, None, 652.4800172073667),
            (Trend::None, Some(6), 67.19155516105235),
            (Trend::Additive, Some(6), 37.724190816936506),
            (Trend::Damped, Some(6), 43.590530100191266),
        ] {
            let r = model(trend, period).fit(SERIES).expect("long enough");
            let ours = sse(&r, SERIES);
            assert!(
                ours <= reference * (1.0 + 1e-6),
                "{trend:?} {period:?}: {ours} vs {reference}"
            );
        }
    }

    /// The same class with known states and constants: `smooth(...)` and its
    /// prediction intervals (90 %), over more than two periods.
    #[test]
    fn the_damped_seasonal_recursion_and_its_intervals_match_statsmodels() {
        const LAST_FITTED: &[f64] = &[68.29528486127963, 70.12586034204193, 74.35046241065452];
        const SSE: f64 = 104.0568910551102;
        const MEAN: &[f64] = &[
            77.48164682261596,
            74.4379047382701,
            71.53454939049693,
            68.78254726767693,
            69.97883061491271,
            74.02562218810162,
            77.86964080287316,
            74.7870993205016,
            71.84882451450528,
            69.06539487928444,
            70.23339346535947,
            74.25472875350371,
            78.07583671173505,
            74.97267563847728,
        ];
        const UPPER: &[f64] = &[
            79.6477894789203,
            76.73576863445287,
            73.9923365593962,
            71.42366253161796,
            72.82179070989814,
            77.08449985748904,
            81.31110256947099,
            78.45199773032387,
            75.74284922981657,
            73.19219063930235,
            74.59497041211259,
            78.8518018805022,
            83.03804611733331,
            80.16312040534125,
        ];
        let c = Constants {
            alpha: 0.3,
            beta: 0.2,
            gamma: 0.25,
            phi: 0.9,
        };
        let states = States {
            level: 50.0,
            slope: 0.8,
            season: vec![3.0, 1.0, -1.0, -4.0, -1.0, 2.0],
        };
        let mut r = model(Trend::Damped, Some(6)).run(SERIES, c, states);
        let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} vs {b}");
        near(sse(&r, SERIES), SSE);
        for (a, b) in r.fitted[SERIES.len() - 3..].iter().zip(LAST_FITTED) {
            near(*a, *b);
        }
        // The reference divides by n, not by the degrees of freedom.
        r.sigma = (SSE / SERIES.len() as f64).sqrt();
        let forecasts = r.forecasts(MEAN.len(), 0.9).expect("a level");
        for ((f, mean), upper) in forecasts.iter().zip(MEAN).zip(UPPER) {
            near(f.mean, *mean);
            near(f.upper.expect("additive errors"), *upper);
        }
    }

    #[test]
    fn the_states_are_the_least_squares_ones() {
        let m = model(Trend::Damped, Some(6));
        let c = Constants {
            alpha: 0.4,
            beta: 0.3,
            gamma: 0.2,
            phi: 0.95,
        };
        let (states, least) = m.best_states(SERIES, c).expect("solvable");
        assert!((sum_of_squares(SERIES, c, &states) - least).abs() < 1e-9 * least);
        for i in 0..8 {
            for by in [-0.01, 0.01] {
                let mut other = states.clone();
                match i {
                    0 => other.level += by,
                    1 => other.slope += by,
                    _ => other.season[i - 2] += by,
                }
                assert!(
                    sum_of_squares(SERIES, c, &other) > least,
                    "state {i} by {by}"
                );
            }
        }
    }

    #[test]
    fn the_form_of_the_series_is_chosen() {
        let choose = |x: &[f64], period| {
            EtsModel::select(x, &EtsModel::candidates(period))
                .expect("long enough")
                .model
        };
        // Exactly fitted by more than one form: the plainest.
        assert_eq!(choose(&[5.0; 30], Some(6)), model(Trend::None, None));
        let line: Vec<f64> = (0..30).map(|t| 3.0 + 0.7 * t as f64).collect();
        assert_eq!(choose(&line, Some(6)), model(Trend::Additive, None));
        let wave: Vec<f64> = (0..36).map(|t| 1e6 + [4.0, -1.0, -3.0][t % 3]).collect();
        assert_eq!(choose(&wave, Some(3)), model(Trend::None, Some(3)));
        assert_eq!(choose(SERIES, Some(6)), model(Trend::Additive, Some(6)));
        let fading: Vec<f64> = (0..60)
            .map(|t| 100.0 - 60.0 * 0.9_f64.powi(t) + SERIES[t as usize] % 0.5)
            .collect();
        assert_eq!(choose(&fading, None), model(Trend::Damped, None));
    }

    #[test]
    fn a_line_is_followed_whatever_its_first_steps() {
        // 100 falling by 0.5 a step with noise that starts off the line: the
        // textbook start takes the slope of the first two values.
        let x: Vec<f64> = (0..42)
            .map(|t| 100.0 - 0.5 * t as f64 + 2.0 * (SERIES[t] % 1.0 - 0.5))
            .collect();
        let r = EtsModel::select(&x, &EtsModel::candidates(None)).expect("long enough");
        assert_eq!(r.model.trend, Trend::Additive);
        assert!(
            (r.forecast(100) - (100.0 - 0.5 * 141.0)).abs() < 3.0,
            "{}",
            r.forecast(100)
        );
    }

    #[test]
    fn a_long_period_is_fitted_nearly_as_well() {
        let period = 60;
        let x: Vec<f64> = (0..300)
            .map(|t| {
                let phase = (t % period) as f64;
                0.1 * t as f64 + (phase * 0.35).sin() * 5.0 + SERIES[t % 59] % 1.0
            })
            .collect();
        let m = model(Trend::Additive, Some(period));
        assert!(x.len() * m.free_states().pow(2) > SOLVED_WORK);
        let turned = sse(&m.fit(&x).expect("long enough"), &x);
        let solved = |c| m.best_states(&x, c).map_or(f64::INFINITY, |b| b.1);
        let least = solved(m.search(solved, &m.starts(solved)));
        assert!(turned <= 1.02 * least, "{turned} vs {least}");
    }

    #[test]
    fn too_short_or_unusable_series_are_refused() {
        let m = model(Trend::None, None);
        assert_eq!(m.min_observations(), 5);
        assert!(m.fit(&[1.0, 2.0, 1.0, 3.0]).is_none());
        assert!(m.fit(&[1.0, 2.0, f64::NAN, 3.0, 2.0]).is_none());
        assert!(model(Trend::None, Some(1)).fit(SERIES).is_none());
        assert_eq!(model(Trend::Damped, Some(12)).min_observations(), 24);
        // Passed over in a selection, not fatal to it.
        let r = EtsModel::select(&SERIES[..10], &EtsModel::candidates(Some(6)))
            .expect("the short forms fit");
        assert_eq!(r.model.period, None);
        assert!(EtsModel::select(&[1.0, 2.0], &EtsModel::candidates(None)).is_none());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn the_unit_of_the_series_does_not_matter(
            x in proptest::collection::vec(-10.0_f64..10.0, 14..40),
            power in -400_i32..400,
        ) {
            let models = EtsModel::candidates(Some(4));
            let a = EtsModel::select(&x, &models).expect("long enough");
            let unit = 2.0_f64.powi(power);
            let scaled: Vec<f64> = x.iter().map(|v| v * unit).collect();
            let b = EtsModel::select(&scaled, &models).expect("long enough");
            prop_assert_eq!(a.model, b.model);
            prop_assert_eq!(a.forecast(5) * unit, b.forecast(5));
            prop_assert!(a.alpha > 0.0 && a.alpha < 1.0);
        }
    }
}
