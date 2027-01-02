# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Maintained from 0.5.0 onward; earlier entries list release dates only (see git history).

## [Unreleased]

## [0.42.0] - 2027-01-02

The .NET client is `UAnalytics` 0.36.0.

### Added

- `cumulative_incidence`, on every surface (C ABI `uanalytics_cumulative_incidence`, .NET `CumulativeIncidence`): for
  units that can leave in one of several ways of which the first rules out the others, the share of all units each cause
  has taken by each time, with pointwise intervals. Handing the units another cause took to `kaplan_meier` as suspensions
  overstates that share; its documentation now says so.
  - Rust: `SurvivalError` has the variants `Time` and `Causes`.

## [0.41.0] - 2027-01-02

The .NET client is `UAnalytics` 0.35.0.

### Changed

- **Breaking**: `crossing` of `exponential_smoothing` says what it follows, in a required `of`: `"value"` (when the
  series itself is at the threshold) or `"total"` (when the steps from now on add up to it, which is what it always did).
  Without it, a question about the value was answered with the time of the total. For the previous result add
  `of: "total"`. `first_passage` in the result carries `of` too. A `value` is reached from the side the last observation
  is on, and its threshold may be 0.
  - Rust: `first_passage` of `SesResult`, `HoltResult` and `HoltWintersResult` takes a `PassageOf` after the horizon, and `FirstPassage` has `of`.
  - .NET: `Crossing` and `FirstPassage` start with a `PassageOf`.
- **Breaking**: `xbar_r_chart`, `xbar_s_chart`, `imr_chart` and `run_rules` refuse an `options` field they do not take (`malformed_input`, at the
  field), as the other functions do. WebAssembly only: a misspelt `rules` or `sigma` was ignored and the chart drawn without it. The four short-run
  charts, which refused it as `unknown_option` at `options`, say the same.
- **Breaking** (.NET): `spreads` and `centers` of the short-run charts are `double?[]`, and their results have `GroupEstimated`.
- **Breaking** (Rust): `CounterError` has the variant `TooSmall`, for a setting of `counter_stalls` below its least value.
- `mann_kendall_test` takes O(n log n) time and O(n) memory in place of O(n² log n) and O(n²): it no longer lists every pair of points.
  The statistic is the same integer; Sen's slope is the same to rounding.

### Added

- `poisson_cusum` (`detection::PoissonCusum`, C ABI `uanalytics_poisson_cusum`, .NET `PoissonCusum`): a CUSUM chart of event counts, each
  against its own expected count. The average number of points to a false signal is at least `e^h` on one side and `e^h / 2` on both, whatever
  the expected counts are.
- `two_by_two_effects` (`two_by_two::two_by_two_effects`, C ABI `uanalytics_two_by_two_effects`, .NET `TwoByTwoEffects`): relative risk, odds
  ratio and risk difference of a 2×2 table with Miettinen-Nurminen score intervals. Cells of 0 are used as they are, and an interval the data
  leave open has no upper end.
- `counter_stalls` (`counter::counter_stalls`, C ABI `uanalytics_counter_stalls`, .NET `CounterStalls`): the stretches in which a cumulative
  counter stood still though it usually advances, with what is missing and how far the next step made up for it, so that a late reading is told
  from a counter that stopped.
- Short-run charts with a standard for some groups: a `null` in `spreads` or `centers` (Rust: `GroupStandard::Partly`) has that group estimated from
  its own samples and the others taken as given. `group_estimated` in the result says which were.
- The documentation of `cusum` and `ewma` says that their run lengths are for normal data, and what they are for counts.
- `exponential_smoothing` takes `method: "ets"`: it chooses among no trend, a trend and a damped trend, without a season and, given a `period`,
  with one, by the small-sample Akaike criterion, and estimates the initial states together with the constants. The result has the `form` chosen
  and the damping `phi`; both are `null` for the other methods. `trend` holds the trend to one of the three.
  - Rust: `smoothing::EtsModel` (`fit`, `select`, `candidates`), `EtsResult`, `Trend`.
  - .NET: `SmoothingMethod.Ets`, `SmoothingTrend`, `SmoothingForm`; `ExponentialSmoothingResult` has `Phi` and `Form`.
- `add_samples` on every control chart that has `add_sample` (`XBarRChart`, `XBarSChart`, `IndividualMRChart`, `PChart`, `NPChart`, `CChart`,
  `UChart`): takes many samples and computes the chart once, with the same result.

### Fixed

- WebAssembly and C ABI: an array where an object belongs (`cusum([data, 10, 1])`) was read as the object's fields in order; it is refused
  (`malformed_input`, at its position).
- The control charts of the WebAssembly, C and .NET packages, and the short-run charts, computed the whole chart again for every point, and
  the time grew with the cube of the length when many points broke a rule.

## [0.40.0] - 2026-12-29

The .NET client is `UAnalytics` 0.34.0.

### Added

- The NuGet and npm packages carry `LICENSE` and `THIRD-PARTY-NOTICES`: the crates compiled into the native libraries
  and the WebAssembly module, with their licence texts, taken from the build being packed.

### Fixed

- `weibull_mle`, `weibull_mle_censored`, `weibull_likelihood_interval` and with them `fit_weibull` and `fit_best` no longer depend on the unit
  of the data: a narrow sample (shape above about 50 near 1000, for example) gave no fit, because the times were raised to
  the shape as they were. The iteration now runs on the times relative to the longest one.
- `wilcoxon_signed_rank_test` ties two differences, and drops a zero, up to the rounding of the values they were taken
  from. Data with one decimal around 1000 had equal differences ranked apart.

### Changed

- The BIC penalty of the changepoint search (`Pelt`, `detect_changepoints`, `detect_changepoints_multi`) counts the place of the change as a
  parameter: `2·σ²·ln n` with the `l2` cost and `3·ln n` with `normal`, where it was 1 and 2. Of normal noise in which
  nothing changes, 500 values long, 4% of the series are now said to change with `l2`; it was 77%. Weak changes found before may no
  longer be found; a number given as `penalty` is taken as before.
- With the `normal` cost the shortest segment looked for is 5 values unless `min_segment_len` says otherwise; it was 2, and a pair of
  values close together by chance was taken for a change of variance.
- `ks_test_normal` returns the p-value of the Lilliefors test. It fits the mean and the standard deviation to the data, and its p-value was
  that for parameters known beforehand, by which normal data were never rejected. The statistic is the same.

## [0.39.0] - 2026-12-26

The .NET client is `UAnalytics` 0.33.0.

### Added

- The short-run P and U charts correct for overdispersion, on every surface: `phi: "estimate"` (`DispersionFactor::Estimated`) scales
  every standard error by one factor for all groups, estimated from the moving ranges within each group; `phi` as a number
  is the factor of a Phase I study. The chart reports the `phi` it used. Without `phi` the limits are those of before.
- `laney_p_standard_from_items(items)`, on every surface (C ABI `uanalytics_laney_p_standard_from_items`, .NET
  `LaneyPStandardFromItems`): the `p_bar` and `phi` of a fixed set of items that is inspected again and again, from how
  often each one failed -- the standard `laney_p_chart` takes for later rounds, from fewer rounds than its moving ranges need.
- `survival` module with the Kaplan-Meier estimator, on every surface (`kaplan_meier`, C ABI `uanalytics_kaplan_meier`,
  .NET `KaplanMeier`): from failure times and the times of units that had not failed yet, the survival curve with
  Greenwood intervals, the median (absent when the curve stays above one half) and the mean up to a chosen time, each
  with its interval. It takes the times the Weibull fits take, also when nothing failed, and assumes no distribution.

### Changed

- **Breaking (Rust):** `standardized_p_chart` and `standardized_u_chart` take a `DispersionFactor` as their last argument
  (`DispersionFactor::default()` for the chart of before); `ShortRunAttributeChart` has a `phi` field;
  `ShortRunError::Degenerate { group }` is an `Option`, `None` for the shared factor; `ChartInputError` has the variants
  `TooFewInspections` and `NoVariation`.
- **Breaking (.NET):** `ShortRunAttributeChartResult` has a `Phi` property before `Points`.

- WebAssembly refusals name one place one way, whatever the reason: a field of an `input` or `options` object by its own
  name (`data`, `sigma`), a place in another argument from that argument (`reference.mean`, `limits.cl`) -- the names
  the C ABI's request gives them. A NaN in an `input` was `input.data`, and a value of the wrong type in `reference`,
  `limits` or `observation` was named without the argument.

## [0.38.0] - 2026-12-21

The .NET client is `UAnalytics` 0.32.0.

### Added

- `detection::Cusum` and `Ewma` say which way a signal went and can monitor past one, on every surface. `signal_side` of a point is `upper` or
  `lower` (`both` when both CUSUM sums are past the interval), absent without a signal. `side` (`with_side`; default both) signals on shifts
  one way only. `after_signal: "restart"` (`with_after_signal(AfterSignal::Restart)`) starts the chart over at the observation after a signal,
  so each signal is one alarm; by default the statistic carries on, and points can signal long after the shift has ended. The defaults give
  the results of before.
- `spc::hotelling::contributions(observation, estimates)` and `subgroup_contributions(subgroup_mean, estimates)`, on every surface
  (WebAssembly `hotelling_contributions(observation, reference)` / `hotelling_subgroup_contributions(subgroup_mean, reference)`, C ABI
  `uanalytics_hotelling_contributions` / `uanalytics_hotelling_subgroup_contributions`, .NET `HotellingContributions` /
  `HotellingSubgroupContributions` returning `HotellingContributionsResult`; the `reference` is the `estimates` of a Phase I chart,
  refusals use the shared vocabulary and the engine card lists both operations): which variable
  moved after a T² signal. Per variable they give `drop_one` (T² minus the T² of the other variables, which equals the squared
  deviation of the variable from what the others predict, whatever the order of the variables), `z` (that deviation in standard
  deviations, signed; `z² = drop_one`) and `unconditional` (the variable's own squared standardised distance from its mean), with the
  `t2` they belong to; the estimates are the ones `phase_ii` takes. A ranking to read after a signal, not a test: the entries do not
  add up to `t2` and have no limit, and with strongly correlated variables one that did not move still gets a large `drop_one`.
  One Cholesky factor and `O(p³)` in all; the identity is checked in the tests against the definition (the two statistics by
  Gaussian elimination).

### Changed

- **Breaking** (Rust) `CusumResult` and `EwmaResult` have the new field `signal_side` and are `#[non_exhaustive]`.
- **Breaking** (.NET) the `CusumPoint` and `EwmaPoint` records have the new member `SignalSide`.

## [0.37.0] - 2026-11-18

The .NET client is `UAnalytics` 0.31.0.

### Added

- `spc::hotelling`: Hotelling's T² control chart for individual observations of correlated variables, in the Rust API and on every
  surface: WebAssembly `hotelling_phase_i(data, alpha?)` / `hotelling_phase_ii(observations, reference, alpha?)` (the result's
  `estimates` is the `reference` Phase II takes, so a cleaned Phase I chart feeds it directly), C ABI `uanalytics_hotelling_phase_i` /
  `uanalytics_hotelling_phase_ii`, and .NET `HotellingPhaseI` / `HotellingPhaseII` returning `HotellingChartResult`. Refusals use the
  shared vocabulary (`insufficient_data`, `dimension_mismatch`, `value_not_finite`, `parameter_out_of_range` on `alpha`,
  `degenerate_data` for a covariance that cannot be inverted, `malformed_input` for a `reference.m` that is not whole) and the engine
  card lists both operations. `phase_i(data, alpha)` charts `m` historical rows against their own mean and
  covariance with the exact Beta limit `(m − 1)²/m · B⁻¹(1 − α; p/2, (m − p − 1)/2)` (Tracy, Young & Mason 1992; needs
  `m > p + 1`); `phase_ii(observations, estimates, alpha)` charts new rows against estimates from `m` earlier ones with the exact F limit
  `p(m + 1)(m − 1)/(m(m − p)) · F⁻¹(1 − α; p, m − p)` (needs `m > p`); `estimate_from` takes the estimates of a cleaned Phase I data set,
  and `phase_i_limit` / `phase_ii_limit` give the limits alone. `T²` is the squared Mahalanobis distance from a Cholesky
  factorisation of the covariance; a singular covariance (a constant variable, one that is a linear combination of others, or
  collinear to rounding) is `HotellingError::Degenerate` rather than a meaningless number. The tests check `T²` against a
  Gaussian-elimination solve of the definition, that `p = 1` is the squared z-score, invariance under an affine map of the variables,
  that each limit is the `1 − α` quantile of its distribution, the arcsine case (`m = 3`, `p = 1`) and the in-control signal rate.
  MEWMA is not part of this cut.
- `spc::hotelling::subgroup_phase_i` / `subgroup_phase_ii`: the same chart for observations taken in subgroups of `n >= 2`. `T² = n (x̄ − μ)ᵀ S⁻¹
  (x̄ − μ)` of each subgroup mean, with `S` the average of the within-subgroup covariance matrices, against `p(m − 1)(n − 1) /
  (mn − m − p + 1) · F⁻¹(1 − α; p, mn − m − p + 1)` for the subgroups that made the estimates and the same with `m + 1` for new ones
  (Alt 1985); `subgroup_phase_i_limit` / `subgroup_phase_ii_limit` give the limits alone. A shift between subgroups does not enter
  the pooled covariance, so it signals instead of being absorbed. Checked against NumPy and SciPy for three shapes at three levels. On every surface: WebAssembly `hotelling_subgroup_phase_i(subgroups, alpha?)` / `hotelling_subgroup_phase_ii(subgroups, reference, alpha?)` (the result's `estimates` `{mean, covariance, m, n}` is the Phase II `reference`), C ABI `uanalytics_hotelling_subgroup_phase_i` / `uanalytics_hotelling_subgroup_phase_ii`, and .NET `HotellingSubgroupPhaseI` / `HotellingSubgroupPhaseII` returning `HotellingSubgroupChartResult`; refusals use the shared vocabulary with the subgroup as `index`.

### Changed

- Requires u-numflow 0.17.
- Documented that the `xbar_r_chart` and `imr_chart` limits use the published three-digit table factors (`A2`, `E2`) while `sigma_hat` divides by the unrounded `d2`, so the limit half-width is within 0.05 % of, not exactly, `3 * sigma_hat`; passing `sigma` gives exact `3 * sigma / sqrt(n)` limits. No behaviour change.
- The Anderson-Darling statistic (`anderson_darling_fit`, and the family ranking and goodness-of-fit test built on it) takes each tail from the family's own `cdf` and survival function in u-numflow instead of a hand-written copy per family; the values agree to rounding, and the Beta upper tail is now formed from the exact side of the pair.

## [0.36.0] - 2026-11-14

The .NET client is `UAnalytics` 0.30.0.

### Added

- `spc::short_run`: charts for a process that runs in groups (a part number, a recipe), each group with a target and a spread of its
  own. `deviation_chart` (variable aim: `x − target`) and `standardized_chart` (Z-MR: `(x − target) / spread`) chart the
  transformed values on an individuals and moving-range chart centred at 0 — with sigma 1 for the standardized one, so its
  limits are ±3 — and `standardized_p_chart` / `standardized_u_chart` plot each sample against the centre of its own group
  (`z = (p − p̄ᵍ) / √(p̄ᵍ(1 − p̄ᵍ)/n)` and the U analogue; each point keeps its own group's centre and limits). A spread or a
  centre is `GroupStandard::Known` per group or `Estimated`: a spread from the moving ranges of the group's *own* successive
  values (a range across two groups is never used; at least 3 observations per group), a centre as the group's total events over
  its total exposure (at least 2 samples per group). A group is an index into the targets; a group no observation names is
  ignored. Refusals use the existing vocabulary — `dimension_mismatch`, `parameter_out_of_range` (a group beyond the targets, a
  non-positive spread, a centre outside its domain), `insufficient_data` and `degenerate_data` (a group too small, or whose
  successive values are all equal; the group as `index`), `count_not_whole` — and a key an options object does not take is
  `unknown_option`. Through the WebAssembly binding as `short_run_deviation_chart`, `short_run_standardized_chart`,
  `short_run_p_chart` and `short_run_u_chart`, the C ABI as `uanalytics_short_run_*`, and the .NET client as
  `ShortRunDeviationChart`, `ShortRunStandardizedChart`, `ShortRunPChart` and `ShortRunUChart`; each is an engine-card
  operation. The tests check hand-computed examples, that a single group equals the ordinary I-MR and P charts, and the refusals.
- `IndividualMRChart::with_center`: fixes the individuals chart's centre line at an aim or an earlier study's mean instead of the
  mean of the observations (the moving-range chart is unchanged), the counterpart of `with_sigma`. A shift from a known centre
  then stays visible rather than pulling the centre toward itself.

## [0.35.0] - 2026-11-10

Depends on u-numflow 0.16.3. The .NET client is `UAnalytics` 0.29.0.

### Added

- `msa::type1`: the Type 1 gage study — `type1_gage_study(measurements, reference, lsl, usl, &Type1Options)` for repeated
  measurements of one reference part. It returns the mean, standard deviation and `bias = x̄ − reference`, the study variation
  `L·s`, the capability indices `Cg = K·T / (L·s)` and `Cgk = (K·T/2 − |bias|) / (L·s/2)` for the tolerance `T = USL − LSL`,
  `%Var (Repeatability)` (`100·L·s / T`) and `%Var (Repeatability and Bias)` (`100·K / Cgk`, `None` when `Cgk ≤ 0`), and the
  one-sample t test of `bias = 0` (signed statistic, `n − 1` degrees of freedom, two-sided p-value formed from the tail
  directly). The multipliers are parameters with Minitab's defaults — `tolerance_fraction` 0.2 (`K`, in (0, 1]) and
  `sigma_multiple` 6 (`L`; `Cgk` uses half of it) — so another edition of the procedure is a configuration; the defaults give the
  familiar `0.2·T / 6s` and `(0.1·T − |x̄ − x_ref|) / 3s`. The formulas are those of Minitab's "Methods and formulas for Type 1 Gage
  Study" and the SPC for Excel "Type 1 Gage Study" publication, and the tests reproduce that publication's worked example (50
  readings, `Cg` 0.343, `Cgk` 0.240, `t` 2.185, `p` 0.0337, `%Var` 58.2 and 83.22); the VDA 5 measurement-uncertainty statistics are
  a different analysis and are not computed. Against an independent NumPy / SciPy computation (p-values cross-checked with a 50-digit
  `mpmath` incomplete beta, down to 1e-74) the agreement is 1e-12 for `Cg` and 1e-10 for `Cgk` and `t`; the indices are unchanged by
  scaling and shifting the data, reference and limits. `None` for fewer than 2 readings, a value that is not finite, `USL ≤ LSL`,
  readings that are all equal, a `tolerance_fraction` outside (0, 1] or a `sigma_multiple` that is not positive. The WebAssembly
  function `type1_gage_study(measurements, reference, lsl, usl, tolerance_fraction?, sigma_multiple?)` (a `Type1GageDto`), the C ABI
  entry point `uanalytics_type1_gage_study`, and the .NET method `Type1GageStudy` (a `Type1GageResult`) carry it too. `USL ≤ LSL` is
  refused as `invalid_option` on `usl`, the two options as `parameter_out_of_range` (`exclusive_min` 0, and `max` 1 for the fraction), and
  equal readings as `degenerate_data` on `measurements`; no new refusal codes.
- `equivalence`: two one-sided tests (TOST, Schuirmann 1987) to show that a difference is *inside* a margin rather than merely
  not significant — `tost_one_sample` (a mean against a target), `tost_paired` and `tost_two_sample` (Welch or pooled). The result
  carries the estimate, standard error and degrees of freedom, both one-sided statistics and p-values, the procedure's
  p-value (the larger of the two), the `1 − 2α` interval and the decision at `α`. Margins are on the difference; `low < high`
  and `0 < α < 0.5` are required (otherwise `None`). Against statsmodels' `ttost_mean`, `ttost_paired` and `ttost_ind`
  the agreement is 10⁻¹² for the statistics and 10⁻⁹ in relative terms for the p-values, including a p-value of 10⁻⁶⁰ (the
  tails are formed directly, not as `1 − cdf`). The WebAssembly functions `tost_one_sample`, `tost_paired` and `tost_two_sample` (an optional trailing
  `alpha`, default 0.05, and for two samples `equal_variance`, default `false`; they return an `EquivalenceDto`), the C ABI
  entry points `uanalytics_tost_one_sample`, `uanalytics_tost_paired` and `uanalytics_tost_two_sample`, and the .NET methods
  `TostOneSample`, `TostPaired` and `TostTwoSample` (returning `EquivalenceResult`) carry it too. Margins with `low >= high`
  are refused as `invalid_option` on `high`, and an `alpha` outside (0, 0.5) as `parameter_out_of_range` (`exclusive_min`
  0, `exclusive_max` 0.5 and `got`); data with no variation is `degenerate_data`.
- `tolerance`: normal (P, γ) tolerance intervals — `tolerance_factor(n, coverage, confidence, Sided)` and
  `tolerance_interval_normal(data, coverage, confidence, Sided)` (a `ToleranceInterval` of `mean`, `std_dev`, `n`, `k`, `lower`
  and `upper`; a one-sided statement uses one of the two bounds). The factor `k` is the root of the exact confidence
  integral, not Howe's approximation (which is only the starting point of the root search): the one-sided one is the
  noncentral-`t` quantile `t'_{γ; n−1, z_P√n}/√n` integrated directly, so it holds where the noncentral-`t` series gives out
  (`z_P√n` beyond about 37), and the two-sided one is the Eisenhart–Hastay–Wallis / Wald–Wolfowitz condition solved exactly. Against
  40-digit `mpmath` computations (both orders of integration for the two-sided case; `scipy.stats.nct` for the one-sided) the
  factor agrees to a relative 3e-15 for `n` from 2 to 100 000 and `P`, `γ` from 0.5 to 0.9999, and it tends to `z_P` and
  `z_{(1+P)/2}` as `n` grows. The two-sided factors commonly quoted for 95 % / 95 % (3.379, 2.752 and 2.379 for `n` = 10, 20 and 50) are, to the digits printed,
  the Wald–Wolfowitz approximation and are 0.4 %, 0.3 % and 0.1 % low — the exact factors are 3.3934, 2.7603 and 2.3816 (a Monte
  Carlo puts the confidence of the quoted ones at 94.86 %, 94.84 % and 94.91 %); the one-sided factors are the quoted ones
  (2.911, 2.396). `None` for `n < 2`, non-finite data, no variation, or `coverage` or
  `confidence` outside (0, 1). The WebAssembly functions `tolerance_factor(n, coverage, confidence, sided)` (a number) and
  `tolerance_interval(data, coverage, confidence, sided)` (a `ToleranceIntervalDto` of `mean`, `std_dev`, `n`, `k`, `lower`
  and `upper`), the C ABI entry points `uanalytics_tolerance_factor` (`{value}`) and `uanalytics_tolerance_interval`, and the
  .NET methods `ToleranceFactor` (a `double`) and `ToleranceInterval` (a `ToleranceIntervalResult`, with the closed
  vocabulary `Sided`) carry it too. `sided` is `"two_sided"` or `"one_sided"` and any other name is refused as
  `unknown_option` (`parameter`, `got`, `expected`); `n` is a whole number (a fraction is `malformed_input`) of at least 2
  (`parameter_out_of_range` with `min` 2 and `got`, negative numbers included); `coverage` and `confidence` outside (0, 1)
  are `parameter_out_of_range` with `exclusive_min` 0, `exclusive_max` 1 and `got`; data with no variation is
  `degenerate_data`. No new refusal codes.

### Changed

- Requires u-numflow 0.16.3, which keeps the digits of the normal tails, of the exponential and Weibull distributions at a small
  failure probability and of the gamma, chi-squared, beta and t quantiles at a small probability, and whose `ln_beta` keeps its digits
  when a shape is large (the beta fit's log-likelihood relies on it). The WebAssembly and native builds carry that code, so the
  limits, p-values and fits built on those functions take the fixes with this release.

### Fixed

- The beta fit's log-likelihood (and so its AIC and BIC) took `ln B(α, β)` as `ln Γ(α+β) − ln Γ(α) − ln Γ(β)`, three
  numbers whose rounding exceeds the term once a shape is large; it uses `ln_beta` of u-numflow, which subtracts
  their Stirling series first.
- The median-rank regression (`weibull_mrr`, `weibull_mrr_censored`) called identical failure times degenerate only when
  `n·Σx² − (Σx)²` of `x = ln t` came out below 10⁻³⁰, but that difference of two numbers the size of `n·Σx²` is rounding
  noise (around 10⁻¹⁶ of them), never 0: the fit went on, and the sign of the noise decided whether it returned a Weibull
  with a random shape or `None`. It is degenerate when the difference is below 10⁻¹² of `n·Σx²`, at any time scale.
- The Weibull percentile life, the plotting-position transforms of the regression fits and the profile likelihood took
  `ln(1 − p)` of a probability, and the beta fit took `ln(1 − x)` of each observation: a small `p` or `x` keeps its
  digits now (`ln_1p`) — the B-life of a ppm-level failure fraction was off in the 10th digit.

## [0.34.0] - 2026-11-08

Depends on u-numflow 0.16. The .NET client is `UAnalytics` 0.28.0.

### Added

- `XBarRChart`, `XBarSChart` and `IndividualMRChart` take a within sigma fixed by an earlier (Phase I) study:
  `with_sigma(sigma)`. This is the two-stage procedure of ISO 7870-2 (§7.5) -- the dispersion chart is
  homogenised first and its sigma fixed, and the location chart is built on the subgroups that remain with that
  sigma, however many it drops. The location chart's centre line is still the grand mean of the subgroups given,
  its limits are `CL ± 3 sigma / sqrt(n)`, and the dispersion chart is that of `sigma`; `sigma_hat()` returns it.
  WebAssembly: `xbar_r_chart`, `xbar_s_chart` and `imr_chart` take `{ sigma? }` in their options (declared
  `VariablesChartOptions`); C ABI: `sigma` in the request of `uanalytics_xbar_r_chart`, `uanalytics_xbar_s_chart`
  and `uanalytics_imr_chart`; .NET: `sigma` on `XbarRChart`, `XbarSChart` and `ImrChart`. A sigma that is not
  above 0 is refused (`parameter_out_of_range`, `parameter: "sigma"`).
- `regression::vif_from_correlation`: the variance inflation factors of a correlation matrix (the diagonal of its
  inverse), by one eigendecomposition. A variable that is a linear combination of the others is infinite.

### Changed

- **Breaking** `sigma_hat_df` of the three variables charts is absent (`None`, `null`, .NET `double?`) when the chart
  was given its sigma: the degrees of freedom belong to the study that produced it. It is a number otherwise, as
  before; `XbarRChartResult.SigmaHatDf`, `XbarSChartResult.SigmaHatDf` and `ImrChartResult.SigmaHatDf` became
  `double?` and `XbarRChartDto`, `XbarSChartDto` and `ImrChartDto` declare `number | null`.

### Fixed

- `adf_test` with the lag count chosen by AIC took time between linear and cubic in the number of lags (a design
  matrix and its `X'X` per candidate): 100,000 points 18.7 s, now 1.0 s; the lag search accumulates `X'X` once
  and holds no design matrix. The statistic and the chosen count are unchanged.
- `acf` with many lags of a long series summed `n × lags` products (100,000 points at `n / 2` lags 4.4 s); from
  about four million products it takes the sums by FFT (0.03 s). `estimate_period` was quadratic through it:
  100,000 points 10.1 s, now 3.8 s. The values agree with the direct sums to 1e-12; shorter calls are unchanged.

- `regression::vif` and the `vif` of every multiple regression took time factorial in the number of predictors
  (each predictor was regressed on the others by a regression that computed its own VIFs, which recursed): 8
  predictors 0.8 s, 9 predictors 6.5 s, 10 predictors 65 s. They now read the VIFs off the correlation matrix and
  return at once for any practical count. The values are the same for predictors that are not linearly dependent.
  A constant predictor's VIF is `NaN` and no longer spoils the others'; a predictor that is a combination of the
  others is infinite, and the rest keep their own finite values.
- `process_capability` and `boxcox_capability` of data whose values are all the same answered with an
  infinite `pp`, which JSON carries as `null` in a field declared a number. Without a within sigma they are
  now refused (`degenerate_data`, `parameter: "data"`, as documented); with one, the short-term indices are
  reported and the long-term ones (`pp`, `ppk`, `ppu`, `ppl`) are `null`. Rust:
  `ProcessCapability::compute_overall` returns `None` for such data, and `compute` leaves the long-term
  indices `None`.
- `one_way_anova` and `levene_test` with no spread within any group answered with an infinite F statistic;
  they are now refused (`degenerate_data`, `parameter: "groups"`), and the Rust functions return `None`.
  Whether a group varies is judged on its values (a sample of equal values whose mean rounds no longer
  passes for spread), and the F statistic no longer depends on the unit: data of 1e-200 used to underflow to
  no spread at all.

## [0.33.0] - 2026-11-02

Depends on u-numflow 0.16. The .NET client is `UAnalytics` 0.27.0.

### Added

- `kde`: a Gaussian kernel density estimate on every transport (WASM, C ABI `uanalytics_kde`, .NET
  `AnalyticsClient.Kde`). It returns `{ x, density, bandwidth }` on `n_points` (default 512) evenly spaced
  points. The bandwidth comes from Silverman's rule (default), Scott's (`rule: "scott"`), or is your own
  (`bandwidth`). Refusals: `insufficient_data` (fewer than 2 values), `value_not_finite`,
  `parameter_out_of_range` (`bandwidth` ≤ 0, `n_points` < 2), `unknown_option` (`rule`), `invalid_option`
  (`rule` with `bandwidth`) and `degenerate_data` (all values equal under a rule). Checked against SciPy's
  `gaussian_kde` to 1e-12.

### Fixed

- `estimate_period` on a series with nothing left after linear detrending (a straight line) sent
  `power_threshold: null`, where the result declared a number: the threshold is infinite there, and JSON has no
  infinity. It is now declared `number | null` (.NET `PeriodResult.PowerThreshold` is `double?`). Before, the
  .NET client failed to read the result.

### Changed

- `Pelt` with the L2 cost on one or two channels is near-linear in the length whether the series
  changes or not. It now prunes candidate changepoints by the mean of the last segment
  (functional pruning, Maidstone et al. 2017; the rectangle rule of Pishchagina et al. for two
  channels), where the inequality rule kept every candidate on a series without changes. The
  changepoints are the same: the answer is still the exact optimum, and a test checks it against
  the unpruned recurrence. On 10,000 points of noise: one channel 552 ms → 24 ms, two channels
  766 ms → 268 ms; on 50,000, 0.11 s and 2.9 s. On three channels or more, and for the Normal cost, pruning stays the inequality
  rule (the functional one costs more than it saves there), at about half the time it took before:
  each candidate's cost is now computed once per step instead of twice.

## [0.32.0] - 2026-11-02

Depends on u-numflow 0.16. The .NET client is `UAnalytics` 0.26.0.

### Added

- The forecast of a total: every forecast of `exponential_smoothing` (and `SmoothingForecast` in
  Rust) carries `cumulative` -- the forecast of the sum of steps 1 to that step and its interval.
  The interval comes from the covariances of the step errors, σ² Σ (1 + C_k)², so it is neither
  the sum of the steps' intervals (each innovation affects every later step, which that
  overstates) nor that of their variances. A total consumed, worn or spent is forecast directly.
- When a forecast total reaches a level: `crossing: { threshold, quantiles?, paths?, seed? }`
  adds `first_passage` -- over simulated futures of the fitted additive model, the share that
  reach the level within the horizon and the quantiles of the time, interpolated within the step,
  in O(paths · horizon) with at most 10^9 simulated steps
  (Rust: `SesResult` / `HoltResult` / `HoltWintersResult::first_passage`). Multiplicative
  seasonality is refused (`invalid_option`). .NET: `Crossing`, `FirstPassage`, `CumulativeForecast`.

### Changed

- **Breaking** `SmoothingForecast` has three more fields (`cumulative_mean`, `cumulative_lower`,
  `cumulative_upper`); .NET `SmoothingForecast` and `ExponentialSmoothingResult` have one more
  parameter each (`Cumulative`, `FirstPassage`).

### Fixed

- `gage_rr_anova` called a mean square degenerate below a fixed 1e-12, so a study
  of small variation -- micrometres written in metres -- returned no F or p for
  its sources. The backstop is now in proportion to the size of the grand mean
  (variation below 1e-8 of it is rounding), and the same study in units from 1e-12
  to 1e9 gives the same verdict.
- `correlation::kendall_tau_b` reports the exact two-sided p-value when nothing is tied and
  there are at most 33 observations (at any size when at most one pair is on the minority
  side), the cases in which SciPy's `kendalltau` default is exact. It used the normal
  approximation everywhere, which is 34 % too high at 30 observations and tau 0.43
  (6.6e-4 against the exact 4.9e-4) and can move a small sample across a significance level.
  The Kendall correlation matrices of `correlation_matrix` follow.
- With tied data the normal approximation of the same p-value now uses the full variance of
  Kendall's S (the terms shared by the tied groups of both variables were missing); it equals
  SciPy's `method="asymptotic"` on the tested samples.
- `testing::mann_kendall_test` called two values tied when they were within an absolute 1e-10,
  while its S statistic compares them exactly: a series written in small units (volts as
  picovolts, amperes as 1e-15) was one tie group and came back as `None` or with a wrong
  variance. Ties are now equal values, so the result does not depend on the unit.
- `mann_whitney_u_test`, `wilcoxon_signed_rank_test` and `kruskal_wallis_test` grouped tied
  ranks by an absolute 1e-12 gap, which merged distinct values of a sample in small units into
  one rank. The gap is now relative (1e-12 of the values), so the same samples in any unit tie
  the same pairs.
- `detection::SpectralResidual` floored the log of the amplitude spectrum at an absolute 1e-8,
  which is nothing for a series of order one and most of the spectrum for the same series in
  nanoamperes: its saliency, scores and anomalies changed with the unit. The floor is now 1e-8
  of the spectrum's peak (the same for data of order one; the published method's saliency is
  reproduced to 1e-6 instead of 1e-8), and a test runs one series at scales from 1e-15 to 1e12.
- `detection::Pelt` with the L2 cost and the BIC penalty (the default of `detect_changepoints`)
  compared a sum of squares in the data's units squared with a penalty of `ln(n)` in none: the
  same series in millivolts found its level shifts and in volts found none (or in picovolts
  every wiggle). The BIC penalty of L2 is now multiplied by the noise variance, estimated from
  the median of the first differences (which the shifts searched for hardly move) and floored at
  a millionth of the range; the changepoints of a series are the same in any unit. A custom
  penalty is taken as given, in the cost's units. A signal that does not vary has no changepoint.
- `testing::adf_test` called a series in small units "singular" (an absolute pivot floor of
  1e-15 in the normal equations, in data units squared): the floor is now relative to the sizes
  of the two regressors the pivot couples.

## [0.31.0] - 2026-10-29

Depends on u-numflow 0.16. The .NET client is `UAnalytics` 0.25.0.

### Added

- `regression::predict_simple_intervals` and `regression::predict_multiple_intervals`: at new
  points, the fit, its standard error, the confidence interval of the mean response and the
  prediction interval of a new observation (Student's t on the residual degrees of freedom), as
  statsmodels' `get_prediction`. `MultipleRegressionResult::covariance` (the coefficients'
  covariance, MSE (X'X)⁻¹ -- R's `vcov`) and `SimpleRegressionResult::intercept_slope_covariance`
  carry what they need. **Breaking** for code that builds either result as a struct literal.
- `accuracy::prediction_errors`: mean error, mean absolute error, RMSE, CV(RMSE) and NMBE of
  predictions against observations, the RMSE and NMBE over n − p for a model with p parameters
  (ASHRAE Guideline 14's CV(RMSE) and NMBE).
- Multiple regression through every transport: WebAssembly `multiple_regression`, C
  `uanalytics_multiple_regression`, .NET `AnalyticsClient.MultipleRegression` (returning
  `MultipleRegressionResult`) -- coefficients, standard errors, t and p values, R², the F test,
  residuals, fitted values, VIF, the covariance and, for the points given as `predict`, the
  predictions with both intervals at `level` (default 0.95). A constant predictor, or one the
  others determine exactly, is refused as `degenerate_data` (`parameter` `"predictors"`, the
  index when one is constant); a predictor of another length as `dimension_mismatch` at its
  index; too few observations as `insufficient_data` (`min` p + 2).
- `simple_regression` (all transports; .NET `SimpleRegression(x, y, predict, level)`) takes the
  same optional `predict` and `level` and returns `predictions`, `level` and
  `intercept_slope_covariance`.
- Prediction errors through every transport: WebAssembly `prediction_errors`, C
  `uanalytics_prediction_errors`, .NET `AnalyticsClient.PredictionErrors` (returning
  `PredictionErrorsResult`). `cv_rmse` and `nmbe` are fractions, `null` when the observations
  average 0; `parameters` outside 0..n − 1 is `parameter_out_of_range`.
- `level` outside (0, 1) is `parameter_out_of_range` with `exclusive_min` 0 and `exclusive_max` 1.
- Exponential smoothing through every transport: WebAssembly `exponential_smoothing`, C
  `uanalytics_exponential_smoothing`, .NET `AnalyticsClient.ExponentialSmoothing` (returning
  `ExponentialSmoothingResult`; enums `SmoothingMethod`, `Seasonality`). `method` `"simple"`,
  `"holt"` or `"holt_winters"` with the constants given; the components, one-step fitted values,
  residuals (`null` over the initialisation), the RMS one-step error and `horizon` forecasts with
  prediction intervals at `level`. A constant the method does not read, or one it needs and
  lacks, is `invalid_option`; too few values for the method is `insufficient_data` (Holt-Winters:
  `min` 2 · period); multiplicative seasonality on a value <= 0 is `parameter_out_of_range` at
  its index.
- `SimpleExponentialSmoothing`, `HoltLinear` and `HoltWinters` results have `forecasts(data,
  horizon, level)`: point forecasts with the prediction intervals of ETS(A,N,N), ETS(A,A,N) and
  ETS(A,A,A) (Hyndman et al. 2008, class 1) -- as statsmodels' `ETSModel` with the same initial
  states -- and none for multiplicative seasonality, which has no closed form; and
  `residuals(data)`, `None` over the initialisation. `SesResult` gains `fitted` (one-step) and
  `alpha`; `HoltResult` `alpha` and `beta`.

- Estimated smoothing constants: `SimpleExponentialSmoothing::fit(data)`,
  `HoltLinear::fit(data, alpha, beta)` and `HoltWinters::fit(data, alpha, beta, gamma, period,
  seasonality)` hold the constants given and set the others by least squares of the one-step
  errors (as statsmodels' `ExponentialSmoothing.fit`; Holt-Winters as `ETSModel.fit`, whose
  additive seasonal update is the one here). `exponential_smoothing` (every transport; .NET
  `alpha` now optional) estimates any constant left out and returns `alpha`, `beta`, `gamma` and
  `estimated` (the names estimated); Holt-Winters without `period` is `invalid_option`.

### Changed

- **Breaking**: `HoltWintersResult::forecast(h)` takes only the step -- the result now carries
  its `alpha`, `beta`, `gamma`, `period` and `seasonality` instead of the caller passing the
  period and the seasonality again (a mismatched pair gave a wrong forecast silently). Results
  built as struct literals need the new fields.


## [0.30.0] - 2026-10-28

Depends on u-numflow 0.15. The .NET client is `UAnalytics` 0.24.1 (this engine; no C ABI change).

### Added

- The domain of each count option of the time-series statistics, for the
  data at hand: `correlation::acf_max_lag_domain(data)` and
  `pacf_max_lag_domain(data)`, `testing::adf_lags_domain(data, model)` (for
  `lags` and `max_lags` alike) and `testing::kpss_lags_domain(data)` --
  `Result<RangeInclusive<usize>, TimeSeriesError>`, refusing the data as the
  statistic itself would. A caller that reads an option before the
  statistic runs can judge it against the same range the statistic applies.
- `TimeSeriesError::out_of(option, got, domain)` -- the refusal of an option
  outside such a domain.

### Changed

- **Breaking (Rust API):** `testing::adf_max_lags(n, model)` is replaced by
  `testing::adf_lags_domain(data, model)`; the largest count is
  `*adf_lags_domain(data, model)?.end()`.

## [0.29.0] - 2026-10-28

Depends on u-numflow 0.15. The .NET client is `UAnalytics` 0.24.0.

### Added

- `decomposition::Stl` -- seasonal-trend decomposition by Loess (STL; Cleveland
  et al. 1990): trend, seasonal and remainder of a series with a known period,
  statsmodels' `STL` defaults (spans, degrees, iterations), an optional robust
  outer loop with bisquare weights, and the strengths of trend and seasonality
  (Wang, Smith & Hyndman 2006). Matches statsmodels' `STL` on plain, robust,
  explicit-span and degree-0 settings. Robustness weights stay 1 when the
  remainder is at the data's rounding level, where statsmodels marks that noise
  as outliers. WASM `stl`, C ABI `uanalytics_stl`, .NET `AnalyticsClient.Stl`.

### Changed

- **Breaking:** data without the variation or information a statistic needs is
  refused as `degenerate_data` (`parameter`, and `index` for one of several
  variables) instead of `invalid_input` -- every value the same (t, F, rank,
  normality and stationarity tests, ACF/PACF, regression slope, distribution and
  Weibull fits, capability spread, a constant variable in `correlation_matrix`),
  a singular ADF test regression, and a contingency-table row or column, or the
  observed counts, summing to 0. A host that reports "no variation" can branch on
  the code; `invalid_input` now means only a refusal without a more specific
  reason.
- **Breaking (Rust API):** `correlation::acf`, `correlation::pacf`,
  `testing::adf_test` and `testing::kpss_test` return
  `Result<_, error::TimeSeriesError>` instead of `Option`, saying why they
  refuse: a non-finite value (`index`), too few values (`needed`, `got`), a lag
  option outside its domain (`option`, `min`, `max`, `got`), a series without
  variation, or a degenerate ADF regression. The data is checked before the
  options and the options before any computation. Along with it:
  - `acf` and `pacf` take `max_lag: Option<usize>`; `None` is statsmodels'
    default `min(⌊10·log₁₀ n⌋, highest)`. A lag outside `[1, n − 1]` (`acf`) or
    `[1, n / 2 − 1]` (`pacf`, statsmodels' limit) is refused instead of clamped,
    and `pacf` takes at least 4 values.
  - `adf_test` refuses a fixed lag count, or an AIC search bound, past
    `testing::adf_max_lags(n, model)` (the room the regression leaves) instead
    of failing in the regression.

  To migrate: `acf(&x, 8)` → `acf(&x, Some(8))`, `.is_none()` →
  `.is_err()`, and match on `TimeSeriesError` where the reason matters. The
  WASM, C and .NET refusals are unchanged.

### Fixed

- README: the C ABI's status `-4` (a caught panic) carries `code: "internal"`, as
  the library returns, not `invalid_input`.

## [0.28.0] - 2026-10-27

Depends on u-numflow 0.15. The .NET client is `UAnalytics` 0.23.0.

### Added

- `kpss_test` -- the KPSS stationarity test (Kwiatkowski et al. 1992), the
  complement of `adf_test`: H0 stationary around a level or a trend, the Newey-West
  long-run variance with a truncation lag by Hobijn et al. (1998), Schwert's rule
  or fixed, and the p-value interpolated in the paper's table (with whether it is
  the table's bound). Matches statsmodels' `kpss` on every model and lag rule.
  WASM `kpss_test`, C ABI `uanalytics_kpss_test`, .NET `AnalyticsClient.KpssTest`.
- `acf` and `pacf` through every transport (WASM, C ABI `uanalytics_acf` /
  `uanalytics_pacf`, .NET `AnalyticsClient.Acf` / `Pacf`): lags up to `max_lag`
  (default statsmodels' `min(10 log10 n, n - 1)`, below `n / 2` for the partial
  one). `AcfResult` gains `bartlett_limits` -- the per-lag 95 % band by Bartlett's
  formula that an ACF plot draws -- beside the white-noise threshold, which now
  uses the exact z (1.95996) rather than 1.96. Both match statsmodels to 1e-12.
- `VERSION`: the crate's own version (`CARGO_PKG_VERSION`) as a constant at the
  crate root, so a consumer can report what it was built against without
  reading a lock file -- which names the wrong version once the crate is linked
  from another package.
- `goodness_of_fit(data, fit, replicates, seed)` -- whether a fitted family
  describes the data: the Anderson-Darling statistic A² against the fitted
  distribution and its parametric-bootstrap p-value (refit on `replicates`
  samples drawn from the fit, `(1 + count) / (B + 1)`), so the p-value accounts
  for the parameters having been estimated from the same data, for every family
  `fit_best` offers. Deterministic by `seed`. `anderson_darling_fit` gives the
  statistic alone. WASM `goodness_of_fit`, C ABI `uanalytics_goodness_of_fit`,
  .NET `AnalyticsClient.GoodnessOfFit`.
- `fit_best` entries carry `anderson_darling` (A² against each fit). AIC ranks
  the families against each other; it does not say the best one fits -- uniform
  data 1..10 000 fits Weibull best, with a median of 4400.
- `percentile_capability` returns `goodness_of_fit: { statistic, p_value,
  replicates }` for the family its quantiles come from, so a caller can refuse
  indices from a family the data does not follow. `fit_replicates` (default 199,
  0 = no p-value) and `seed` (default 0) set the bootstrap.

### Changed

- **Breaking** (Rust): `PercentileCapabilityResult::parameters` is replaced by
  `fit: FitResult` (its `parameters` are the same list), which is what
  `goodness_of_fit` takes. **Breaking** (.NET): `DistributionFit` and
  `PercentileCapabilityResult` gain a positional member (`AndersonDarling`,
  `GoodnessOfFit`).
- `percentile_capability` costs the bootstrap: about 0.8 s at 10 000 values with
  the default 199 replicates (native, Weibull or Gamma). Pass `fit_replicates: 0`
  where the test is not wanted.

## [0.27.2] - 2026-10-20

Depends on u-numflow 0.15.

### Fixed

- `condition_number` reported infinity for any data whose covariance eigenvalues
  were below 1e-15 -- a well-conditioned matrix in a unit a billion times smaller
  looked singular. Singular is now judged against the matrix's own scale (the
  smallest eigenvalue at most `p * f64::EPSILON` times the largest, the tolerance
  NumPy's `matrix_rank` uses).
- `multiple_linear_regression` (and so `vif`, which regresses each predictor on
  the others) refused a fit when a predictor was in a small unit: the intercept
  column of ones and a column of 1e-9 made `X'X` span eighteen orders of
  magnitude and the Cholesky factorisation failed, so `vif` returned `NaN`. The
  normal equations are now solved on the design with each column scaled to unit
  length and mapped back, so coefficients, standard errors and p-values no longer
  depend on the unit.

## [0.27.1] - 2026-10-20

Depends on u-numflow 0.15.

### Fixed

- The spectral residual scores (`SpectralResidual::analyze`) extend the series
  as the published method does: the estimated next point is the value `m`
  places before it plus `m` times the average gradient (Ren et al. 2019,
  equation 9), `x[n-m]` in zero-based indexing. The base was taken one place
  too far back, so the appended points sat near the last value instead of one
  step on, which moved the saliency, and with it the scores, near both ends of
  a series (the extension is circular). Saliency and scores now agree with a
  NumPy implementation of the equations to a relative 1e-8; the flags in the
  body of a series are unchanged in the cases checked, those within five
  places of an end can differ.
- `Pelt::detect` and `detect_multi` give the same changepoints for a series
  at any level. Their segment costs came from cumulative sums about zero, and
  a series far from zero (a Unix timestamp in seconds, near 1.7e9, with a
  mean shift of 5) lost its variation to rounding and was split at 20
  points instead of 3; the sums are now taken about the series' mean.
- P-values far in the upper tail keep their digits: the t, F and chi-squared
  tests, the regression and correlation tests and the Gage R&R ANOVA took
  `1 - cdf`, which has nothing left below about 1e-16 (an ANOVA with F =
  1,422 on 4 and 34 degrees of freedom reported a p-value of 0 or rounding
  noise where it is 2.6e-37). They now use the survival functions of
  u-numflow (`chi_squared_sf`, `f_distribution_sf`, `t_distribution_sf`) and
  agree with SciPy's to a relative 1e-9 down to 1e-41. Values above about
  1e-10 are unchanged to that precision. Needs u-numflow with those
  functions (the next minor).

## [0.27.0] - 2026-10-16

Depends on u-numflow 0.14. The .NET client is `UAnalytics` 0.22.0.

### Changed

- **Breaking** `adf_test`'s `max_lags` bounds the AIC search for the lag
  count, as its name says — it was the exact count. `lags` fixes the count
  (not with `max_lags`: `invalid_option`). Rust: `adf_test(data, model,
  AdfLags)` with `AdfLags::Aic { max }` (the default) and
  `AdfLags::Fixed(p)`; .NET: `AdfTest(data, model, maxLags, lags)`.

### Fixed

- `adf_test` compares the AIC of every candidate lag count on the same
  observations (those the largest count leaves) and refits the chosen count
  on all the observations it leaves; each candidate used to be fitted on its
  own sample, so the AICs compared different data. The regression also kept
  one observation fewer than the lags need to drop. The statistic, lag count
  and `n_obs` now agree with statsmodels' `adfuller(autolag="AIC")`.

## [0.26.0] - 2026-10-16

Depends on u-numflow 0.13. The .NET client is `UAnalytics` 0.21.0.

### Added

- **Confidence intervals for reliability and B-lives**: `weibull_mle` returns
  `covariance` (the inverse observed Fisher information of shape and scale),
  and `weibull_reliability` takes it — with `confidence` (default 0.95) — to
  return `intervals: { confidence, reliability, b_life }` aligned with `times`
  and `fractions_failed`: the delta method on `ln(−ln R)` and `ln t_p`, so the
  limits stay in (0, 1) and above 0 (Meeker & Escobar §8.4). `confidence`
  without a covariance, or a covariance that is not symmetric positive
  definite, is refused (`invalid_option`). .NET: `WeibullMleResult.Covariance`,
  `WeibullReliability(..., covariance, confidence)` and
  `WeibullReliability(WeibullMleResult fit, ...)` → `WeibullReliabilityResult.Intervals`.
  Rust: `ReliabilityAnalysis::with_covariance`, `b_life_interval`,
  `reliability_interval`; `from_mle` carries the fit's covariance.
- **Likelihood-ratio intervals**: `weibull_mle` takes `method:
  "likelihood_ratio"` (default `"wald"`, echoed as `intervals.method`) for the
  profile-likelihood intervals of shape and scale — every value whose profile
  log-likelihood is within χ²₁/2 of the maximum, suspensions included. With
  few failures they cover markedly nearer their level than the Wald intervals
  (eight failures, 90 % B10: 0.86 against 0.81 by simulation). Rust:
  `weibull_likelihood_interval` with `WeibullQuantity::{Shape, Scale, BLife}`.
  .NET: `WeibullMle(..., method: WeibullIntervalMethod.LikelihoodRatio)`,
  `WeibullIntervals.Method`.
- `weibull_mle` takes `fractions_failed` and returns `b_life` with
  `intervals.b_life`, by the chosen `method` — the likelihood-ratio B-life
  interval needs the data, so this is where it is given. .NET:
  `WeibullMle(..., fractionsFailed)` → `WeibullMleResult.BLife`,
  `WeibullIntervals.BLife`.
- **Median-rank regression with suspensions**: `weibull_mrr` takes
  `suspension_times`, which move the ranks of the failures after them
  (Johnson's adjusted ranks, then Benard's median rank) — dropping survivors
  pulled the scale and every B-life low. Without suspensions the fit is
  unchanged, bit for bit. C ABI `suspension_times`, .NET
  `WeibullMrr(failureTimes, suspensionTimes)`, Rust `weibull_mrr_censored`.

### Changed

- **Breaking (Rust):** `u_analytics::wasm::weibull_mrr` takes a second
  argument, `suspension_times: Option<JsValue>`. JavaScript callers are
  unaffected — the argument is optional there.

### Fixed

- A result the package fails to hand back to JavaScript is refused as
  `internal`, not as `malformed_input` with `parameter: "result"` — the fault
  is the package's, not the caller's input. `internal` joins the refusal codes
  (`codes()`, the README table).
- A panic inside a C entry point answers with `"code": "internal"` (status −4);
  its body said `invalid_input`.

## [0.25.0] - 2026-10-16

Depends on u-numflow 0.13. The .NET client is `UAnalytics` 0.20.0.

### Added

- **Increments of a cumulative counter**, each classified rather than assumed:
  `counter_increments(times, values, options)` gives each pair of neighbouring
  readings `{ start, end, increase, kind }` -- `normal` (did not fall),
  `declared` (a reset or replacement the caller declares, counted from the new
  start value, plus the old register's last advance when its final value is
  given), `wrap` (fell, explained by the register's `modulus`; with `max_rate`
  only when the counter could advance that much in the time) or `unexplained`
  (fell, nothing explains it -- `increase` is `null`). `counter_totals` sums them
  over intervals with the number of unexplained pairs in each. WebAssembly, C
  ABI (`uanalytics_counter_increments`, `uanalytics_counter_totals`), .NET
  (`CounterIncrements` / `CounterTotals` → `CounterIncrement` / `CounterTotal`
  with `IncrementKind`, discontinuities as `CounterDiscontinuity`) and Rust
  (`counter` module).
- `codes()` (WebAssembly): every refusal `code` the package throws, with the
  fields that can come with it -- `{ refusals: [{ code, fields }], violations:
  [] }`, the shape every engine package shares -- built from the table the
  refusals are built from, so a caller that translates codes can check its list
  against the package's. The same catalog over the C ABI (`uanalytics_codes()`)
  and in .NET (`AnalyticsClient.GetCodes()` → `Codes(Refusals, Violations)`).

### Fixed

- The README lists `invalid_input`, which the package throws; a test keeps the
  table and `codes()` equal.
- A refusal of one row of a row-shaped argument (`data[1]`) keeps the values
  behind it -- `min`, `max`, `got`, `expected` -- where it used to carry only
  its `parameter` and `index`.

## [0.24.0] - 2026-10-15

### Added

- **Confidence intervals for the capability indices**: `process_capability`
  returns `intervals` — two-sided `{ lower, upper }` for Cp, Cpk, Pp and Ppk at
  `confidence` (default 0.95; a one-sided 95 % lower bound is the `lower` at
  0.90). Cp/Pp from the chi-square distribution of the variance, Cpk/Ppk by
  Bissell's (1990) approximation; Pp/Ppk with `n − 1` degrees of freedom, Cp/Cpk
  with `sigma_within_df` — the within sigma's degrees of freedom depend on how
  it was estimated, so without them those two intervals are `null`. WebAssembly,
  C ABI and .NET (`CapabilityResult.Intervals`, `sigmaWithinDf`, `confidence`);
  Rust `CapabilityIndices::intervals` and `CapabilityIndices::n`.
- `sigma_hat_df` on the X̄-R, X̄-S and I-MR chart results (Rust `sigma_hat_df()`,
  .NET `SigmaHatDf`): the degrees of freedom of `sigma_hat`, which
  `process_capability` takes as `sigma_within_df` — so a chart's sigma composes
  into Cp/Cpk intervals without the caller tabulating them. David's (1951)
  approximation for R̄/d2 and S̄/c4, Wheeler's `0.62 (n − 1)` for the moving range.

- **Right-censored Weibull MLE**: `weibull_mle` takes `suspension_times` — units
  still running, or removed unfailed, at that time — which enter the likelihood
  through their survival term (WebAssembly second argument, C ABI
  `suspension_times`, .NET `WeibullMle(failureTimes, suspensionTimes)`, Rust
  `weibull_mle_censored`). Field life data almost always has survivors; fitting
  the failures alone biases the scale, and every B-life and MTBF from it, low.
- **Weibull MLE confidence intervals**: `weibull_mle` returns `intervals` —
  two-sided shape and scale limits at `confidence` (default 0.95), normal on the
  log scale from the observed Fisher information, censored units included
  (WebAssembly third argument `{ confidence }`, C ABI `confidence`, .NET
  `WeibullMle(…, confidence)` / `WeibullMleResult.Intervals`). Rust:
  `WeibullMleResult::covariance`, `shape_interval`, `scale_interval` and
  `b_life_interval` (delta method).

### Changed

- Rust: `CapabilityIndices` gains the field `n`, and `WeibullMleResult` gains
  `covariance`; code that builds these structs with a literal adds the
  fields. The WebAssembly `weibull_mle` takes two optional arguments after the
  failure times.

### Fixed

- The README declared the charts' `sigma_hat` as `number | null`; it is always a
  number (0.22.0).

## [0.23.0] - 2026-10-15

### Added

- **Run-test sets by name**: `rules` takes the name of a set as well as the tests
  spelt out — `"shewhart"` (the 3-sigma test alone), `"western_electric"`,
  `"nelson"` — on `xbar_r_chart`, `xbar_s_chart`, `imr_chart` and `run_rules`
  (WebAssembly `RuleSetName`, C ABI, .NET `RunRuleSet` overloads); an unknown name
  is `unknown_option` with the three names as `expected`. Rust: `RuleSet::shewhart`,
  `RuleSet::named` and `RuleSet::NAMES`.
- `EightOneSide` (`ViolationType::EightOneSide`, .NET `RunRule.EightOneSide`):
  eight points in a row on one side of the centre line — the Western Electric run
  rule. `ViolationType::ALL`, `name` and `from_name` give the wire vocabulary.

### Changed

- **Breaking:** a chart applies the 3-sigma test alone unless asked for more
  (`rules` omitted or `null`, Rust `RuleSet::default()`); it applied all eight of
  Nelson's tests. Each added test raises the false alarm rate of a process that is
  in control, and in routine monitoring the supplementary tests are a choice, not
  a default (ISO 7870-2:2023, 8.2.7). Migrate: to keep the previous behaviour pass
  `{ rules: "nelson" }` (.NET `RunRuleSet.Nelson`, Rust `with_rules(RuleSet::nelson())`).

### Fixed

- The Western Electric set applied Nelson's run of **nine** points on one side;
  the Western Electric handbook's rule is **eight** (NIST/SEMATECH e-Handbook
  6.3.2). `RuleSet::western_electric()` and `WesternElectricRules` now apply
  `EightOneSide` in its place, so a run of exactly eight is signalled. The .NET
  `RunRule` documentation said the first four tests were Western Electric's; they
  are Nelson's 1–4, and Western Electric's are Nelson's 1, 5 and 6 with the
  eight-point run.

## [0.22.0] - 2026-10-14

### Changed

- **Breaking:** a subgroup whose size differs from the first is refused as
  `dimension_mismatch` — the same code as every other pair of lengths that must
  agree — with `parameter` `"subgroups"`, its `index`, and the sizes as `expected`
  and `got` (was `subgroup_length_mismatch`, with the sizes only in the message).
  WebAssembly, C ABI and .NET alike.
- **Breaking:** `sigma_hat` on the X̄-R, X̄-S and I-MR chart results is a number,
  never `null` — a chart that returns limits always has it. The TypeScript
  declaration is `number`; .NET `SigmaHat` is `double`.
- **Breaking (.NET `UAnalytics`):** `CapabilityDistribution` is renamed
  `DistributionFamily`, and `DistributionFit.Distribution` is that enum instead of a
  string, so a family `FitBest` ranks first goes back into `PercentileCapability`
  as is. The WebAssembly `fit_best` result declares `distribution` as the six
  family names instead of `string`.
- **Breaking (.NET `UAnalytics`):** `AnalyticsException` names its members the way the other
  .NET bindings' exceptions do — `Status` is the native status (was `Code`),
  `ErrorCode` the error body's `code` (was `Reason`), and `Parameter` / `Index`
  are read from the body as before. Migrate: `ex.Code` → `ex.Status`, `ex.Reason` → `ex.ErrorCode`.

## [0.21.0] - 2026-10-13

### Added

- `src/ffi/request_keys.json` lists the keys and option names each C entry point
  reads, nested objects, arrays and the variants of `observation` included. The
  crate's tests measure it from the entry points themselves -- a request with a key
  no request has, and a value with a name no option has, at every level -- and fail
  when the file and the entry points differ, or when an exported entry point is not
  in it.
- .NET: every request the client writes is tested against that list in both
  directions -- each key and name it writes is one the entry point reads, and each one
  the entry point reads can be written -- and a request with every setting given is
  run against the native library.

### Changed

- **Breaking:** `percentile_capability` takes its quantiles from a
  distribution fitted to the data, not from the data's own order statistics.
  With fewer than about 740 values the sample's 0.135 % and 99.865 % points
  are its minimum and maximum, so the spread was the sample range and Cp\*
  came out high, the more so the smaller the sample: on normal data with a
  true Cp of 1.0 it averaged 1.37 at n = 50 and 1.68 at n = 20. The family is
  the new `model` argument (`CapabilityModel::Auto` fits what `fit_best` ranks
  first); the result carries the family and its parameters, and `median` is
  the fitted distribution's. Refusals are `PercentileCapabilityError` rather
  than a string. WASM and the C interface take an optional `distribution`
  (`fit_best`'s names) and return `distribution` and `parameters`; a family on
  (0, ∞) given data at or below 0 is `non_positive_data` naming the first such
  value, and an unknown name is `unknown_option`. C#:
  `PercentileCapability(…, CapabilityDistribution? distribution)`, and the
  result's `Distribution` and `Parameters`.

- **Breaking:** `uanalytics_p_chart` and `uanalytics_u_chart` refuse `phi` as an
  unknown key when the request is read (status -2, `malformed_input`), like any other
  key a chart does not take; it was read and then refused (status -3). Each chart's
  request has exactly the keys that chart reads; the Laney charts take `phi` as
  before.
- An unknown `observation.truncation` name is refused with `got` and `expected`
  beside `code: "unknown_option"`, as every other unknown option is, over both the
  WebAssembly and the C interfaces.

## [0.20.0] - 2026-10-13

Depends on u-numflow 0.11. The .NET client is `UAnalytics` 0.15.0.

### Changed

- **Breaking:** the two range reasons that had codes of their own are
  `parameter_out_of_range`, with the domain and `got` like every other value outside
  its domain. A Phase I standard outside its domain (`standard_out_of_range` before)
  names it in `parameter` and carries `p_bar` `exclusive_min: 0, exclusive_max: 1`,
  `u_bar` `exclusive_min: 0`, `phi` `min: 0`; a subgroup size the factor tables do
  not cover (`subgroup_size_out_of_range` before) carries `parameter: "subgroups"`,
  `min: 2`, `max: 25` and the size as `got`. A program that branched on either old
  code reads `code` and `parameter` together.
- **Breaking:** `ControlChartError::InvalidStandard` carries the value given and the
  domain — `requirement`, `got`, `min`, `exclusive_min`, `max`, `exclusive_max`, the
  shape of `SpectralResidualError::OptionOutOfRange` — and its message states that
  domain for the parameter refused rather than for all three. `ControlChartError` and
  `ChartInputError` no longer implement `Eq` (they hold an `f64`); `PartialEq` stays.

- **Breaking:** `parameter_out_of_range` refusals (WebAssembly `Error` properties and
  the C error body) report open bounds as `exclusive_min` / `exclusive_max`. `min` and
  `max` now carry only inclusive bounds and stay present, `null` on an open or
  unbounded side; the `exclusive_*` keys appear only on an open side. A value that
  must be `> 0` (CUSUM/EWMA `sigma`, `h`, `l_factor`, `sigma_within`, a PELT
  `penalty`, Weibull `shape`/`scale`, Box-Cox `usl`/`lsl`) reports
  `min: null, exclusive_min: 0` (previously `min: 0`); EWMA `lambda` reports
  `exclusive_min: 0, max: 1`; `fractions_failed` and `ppm` report both ends
  exclusive; `usl` not above `lsl` reports `exclusive_min: <lsl>`. Ranges with
  inclusive bounds only keep their shape.
- Range refusals that carried no bounds now carry them with `got`: an array element
  outside its domain (T chart `times`, G chart `gaps`, chi-squared `observed` /
  `expected` / `table`, adjusted `p_values`), point-process event times and the end
  of observation (`exclusive_min: 0`), Shapiro-Wilk over 5000 values (`min: 3,
  max: 5000`), and spectral residual options (`threshold`, `sensitivity`, `min_zscore`,
  `batch_size`, the window sizes).
- **Breaking:** `SpectralResidualError::OptionOutOfRange` carries the value given and
  its domain: `got`, `min`, `exclusive_min`, `max`, `exclusive_max`. The enum no
  longer implements `Eq` (it holds `f64`s); `PartialEq` remains.
- **Breaking:** count options are read as whole numbers of either sign and checked
  against their range, so a negative count is `parameter_out_of_range` with `min`,
  `max` and `got`, the same refusal a too-small positive one gets — previously
  `malformed_input`. This covers ADF `max_lags` (`min: 0, max: <room>`), PELT and
  multi-signal PELT `min_segment_len` (`min: 2`) and spectral residual
  `averaging_window` / `judgement_window` (`min: 1`) and `batch_size` (`min: 12`). A
  count with a fraction (`2.5`) stays `malformed_input`, now with `parameter` naming
  it ("expected a whole number"); `2.0` is read as `2`.
- The C ABI's `-2` (malformed request) body names where a value of the wrong type
  sat: `parameter` is its path (`max_lags`, `signals[1]`) and `index` its position in
  an array, as the WebAssembly binding reports them. Both stay `null` for text that
  is not JSON and for a missing field.

## [0.19.1] - 2026-10-07

Depends on u-numflow 0.10. The .NET client is `UAnalytics` 0.14.0.

### Added

- `UAnalytics` carries the native library for `linux-arm64` (glibc 2.39 or later).

### Changed

- Follows u-numflow's `TransformError`, whose input variants now carry fields;
  `NonNormalCapabilityError` reads them as before.
- **Breaking (`UAnalytics`):** every `AnalyticsClient` method returns a typed record
  instead of a `JsonElement` — `XbarRChartResult`, `CapabilityResult`,
  `TrendTestResult`, `TestResult`, … — with the engine's fields as properties
  (`p_value` → `PValue`). Values a result may lack are nullable properties. Closed
  vocabularies are enums: `RunRule` for the `rules` argument and for each point's
  `Violations`, `TrendDirection`, `SigmaSource` and `GageStatus` in results, and
  `AdfModel`, `PeltCost` and `CorrelationMethod` for the options that were strings.
  `BonferroniCorrection` and `BenjaminiHochberg` return `IReadOnlyList<double>`.
- `UAnalytics` no longer uses reflection: requests are built as JSON nodes and
  results are read through source-generated serialization, so the client works in
  trimmed and NativeAOT applications (it threw `InvalidOperationException` there).
  The package is marked `IsAotCompatible`. A response missing a field, or carrying
  a null where the record has none, now fails the call instead of reading as zero.

### Fixed

- The `UAnalytics` README listed arm64 Linux, which the package does not carry; it now
  lists the runtimes it ships and the glibc floor. Its usage example read a field
  (`ucl`) that the X̄-R chart does not return.

## [0.19.0] - 2026-10-07

The .NET client is `UAnalytics` 0.13.0.

### Added

- C ABI `uanalytics_cusum`, `uanalytics_ewma`, `uanalytics_detect_changepoints_multi`
  and `uanalytics_anderson_darling_test`, taking and returning the WebAssembly
  functions' JSON; `UAnalytics` `Cusum`, `Ewma`, `DetectChangepointsMulti` and
  `AndersonDarlingTest`.
- `adf_test` (augmented Dickey-Fuller) over WebAssembly and the C ABI
  (`uanalytics_adf_test`, `UAnalytics.AdfTest`): `model` names the deterministic
  terms, `max_lags` is refused above what the series leaves room for
  (`parameter_out_of_range` with `max`), and the result lists `level`,
  `critical_value` and `rejected` for 1 %, 5 % and 10 %.
- `correlation_matrix`, `simple_regression` and `fit_best` over WebAssembly (they
  were C ABI only). `correlation_matrix` takes `method`: `pearson` (default),
  `spearman` or `kendall`. `simple_regression` also returns the t and p values,
  `residual_se`, the F test, `residuals` and `fitted`.
- `distribution::fit_weibull`; `fit_best` also tries Weibull, and Beta when the
  data lie in (0, 1).

### Changed

- **Breaking:** refusals that named no parameter now name one. Process and
  percentile capability: neither limit is the new `no_specification` (with
  `expected`), `usl` not above `lsl` is `parameter_out_of_range` on `usl`, too few
  values is `insufficient_data` on `data` with `min` and `got`, a bad `sigma_within`
  is `parameter_out_of_range`. Gage R&R: too few parts, operators or trials is
  `insufficient_data` on `measurements`, `measurements[0]` or `measurements[0][0]`;
  a part or cell of another size is `dimension_mismatch` at it; sizes the X̄-R
  tables do not cover are `parameter_out_of_range`. X̄-R / X̄-S with no subgroup and
  I-MR with one value are `insufficient_data`; `run_rules` limits out of order are
  `parameter_out_of_range` on `limits.ucl` or `limits.lcl`, a non-finite value is
  `value_not_finite` at its `index`; `estimate_period` and `spectral_residual` with
  too few values are `insufficient_data` on `data`; a Laney standard given in half
  is `invalid_option` naming the missing part; an option a chart does not take
  names it. All were `invalid_input` (or a bare message) with no `parameter`.
- **Breaking:** `fit_best` no longer ranks Poisson. Its likelihood is a probability
  mass and the others' a density; AIC cannot compare the two, and the ranking
  moved with the unit of measurement (the same counts in thousandths put Poisson
  last instead of fourth). `fit_poisson` is still there for count data, and now
  refuses a value that is not a non-negative integer.
- **Breaking:** C ABI `uanalytics_correlation_matrix` returns `{ matrix }`, an
  array of rows, instead of `{ rows, cols, data }` row-major; `uanalytics_fit_best`
  returns `parameters` as an object (`{ "mu": …, "sigma": … }`) instead of
  `[name, value]` pairs. All three former C-only entry points refuse with a code
  and the place (`dimension_mismatch` at the variable, a constant variable or `x`
  as `invalid_input`, too few values as `insufficient_data`) instead of
  "computation failed", and `uanalytics_fit_best` no longer returns an empty list
  for data it cannot fit.
- **Breaking:** the two Anderson-Darling normality tests were one computation
  (the same A², A²* and p-value approximation) under two names with different
  minimum sizes. `testing::anderson_darling_normality` and `AdNormalityResult` are
  removed; use `testing::anderson_darling_test`. The WebAssembly export
  `anderson_darling_normality` is now `anderson_darling_test` (same result fields)
  and needs 8 values instead of 3: below 8 the sample-size correction is not
  tabulated, and the p-values it returned there were extrapolated.
- **Breaking:** `cusum` and `ewma` name the parameter they refuse. Empty `data` is
  `empty_input`; a `sigma`, `k`, `h`, `lambda` or `l_factor` outside its domain is
  `parameter_out_of_range` with `parameter`, `min`, `max` and `got` (all were
  `invalid_input` with the four parameters restated in one message).
- **Breaking:** `detect_changepoints_multi` refuses signals with no values as
  `empty_input`, as `detect_changepoints` already did for empty `data` (it returned
  one segment).

### Fixed

- WebAssembly: a value of the wrong type inside an argument -- a `null` or a
  string where a number belongs (`signals[1]`, `data`), or a missing field -- is refused as
  `malformed_input` with `parameter` naming the field and `index` its position in
  its array. It named only the argument ("invalid type: null, expected f64"),
  so a caller could not say which row was wrong.
- The count and rate rows of the attribute charts and Fisher's exact test name
  their argument (`parameter`: `samples`, `defects`, `table`) alongside the row
  `index`; a JSON string passed instead of a value is `malformed_input` with
  `parameter` (it was `invalid_input` with none).
- `adf_test` reported an exact fit as a decisive rejection. When the lagged
  differences explain the differences exactly (a deterministic series -- a
  sinusoid with a trend, or differences that repeat with a period the lags
  span) the residual variance is rounding noise and the t-ratio came out in
  the millions; the lag search also preferred such fits, since their AIC
  goes to minus infinity. Such a fit is now `None` and is not chosen.

## [0.18.0] - 2026-10-07

Depends on u-numflow 0.9. The .NET client is `UAnalytics` 0.12.0.

### Changed

- **Breaking:** refusals use the shared reason codes and carry the values
  behind them. An unknown run-rule name, PELT `cost` or named `penalty` was
  `invalid_input` and is now `unknown_option` with `parameter`, `got` and
  `expected` (the names it knows). A PELT `penalty` that is not a finite
  number > 0 or a `min_segment_len` below 2 was `invalid_input` and is now
  `parameter_out_of_range` with `parameter`, `min`, `max` and `got`. Empty PELT
  `data` / `signals` is `empty_input`; multi-signal PELT signals of different
  lengths are `dimension_mismatch` at the first that differs, with `expected`
  and `got`. Every `insufficient_data` now carries `min` and `got`. The values
  are properties of the WebAssembly `Error` and keys of the C error body.
- **Breaking:** `sigma_to_ppm` with a non-finite sigma is `value_not_finite`
  and `ppm_to_sigma` outside (0, 1 000 000) is `parameter_out_of_range` with
  `min`, `max`, `got` (both were `invalid_input`). `boxcox_capability` names
  its refusal: `non_positive_data` / `value_not_finite` at the data `index`,
  `insufficient_data` with `min` 4 and `got`, a non-positive `usl`/`lsl`
  `parameter_out_of_range`, a `lambda_range` with `min >= max`
  `invalid_option`.
- C ABI `uanalytics_weibull_mle` also returns `log_likelihood` and
  `iterations`, and refuses with the place (`non_positive_data` /
  `value_not_finite` at `index`, `insufficient_data` with `min` and `got`)
  instead of "Weibull MLE estimation failed".

### Fixed

- `UAnalytics`: a NaN or infinity in a request raised `System.Text.Json`'s
  `ArgumentException` (JSON has no such numbers). It is now refused before the
  call as `AnalyticsException` with `Reason` `value_not_finite`, the argument's
  path as `Parameter` and the element's `Index` — what the WebAssembly binding
  reports for the same input.

### Added

- WebAssembly `weibull_mle`, `weibull_mrr` and `weibull_reliability` (MTBF,
  R(t) and h(t) at given times, B-lives at given fractions failed, in one call);
  the C ABI gains `uanalytics_weibull_mrr`, `uanalytics_weibull_reliability`,
  `uanalytics_boxcox_capability`, `uanalytics_sigma_to_ppm` and
  `uanalytics_ppm_to_sigma` — both transports build them from one shared
  implementation.
- The C ABI carries the hypothesis tests the WebAssembly binding has —
  t (one-sample, Welch, paired), Mann-Whitney, Wilcoxon, Jarque-Bera,
  Shapiro-Wilk, Mann-Kendall, one-way ANOVA, Kruskal-Wallis, Levene, Bartlett,
  χ² goodness of fit and independence, Fisher's exact, Bonferroni and
  Benjamini-Hochberg — from the same implementation, with the same codes.
  `UAnalytics` gains a method for each (`TwoSampleTTest`, `OneWayAnova`,
  `BenjaminiHochberg`, …).
- `UAnalytics`: `WeibullMrr`, `WeibullReliability`, `BoxCoxCapability`,
  `SigmaToPpm`, `PpmToSigma`; `AnalyticsException` gains `Parameter` and
  `Details` (the whole error body, with the values behind the reason).
- `point_process`: the trend of one unit's event times against a constant
  rate — `laplace_trend_test`, `mil_hdbk_189_test`, and the power-law process
  (Crow-AMSAA) fit `power_law_process_fit` (MLE `β̂`, `λ̂`, the unbiased `β̄`,
  the intensity at the end of observation). Observation ends at a chosen time
  (`Truncation::Time`) or at the last event (`Truncation::Failure`, which drops
  that event from the statistics). Times that are not finite, not `> 0`, out of
  order or after the end are refused as `PointProcessError` with their
  position; so are fewer events than each method needs. Checked against
  Minitab's published example (χ² 9.59 on 12 df, p 0.697; Laplace 0.12,
  p 0.906; shape 1.25093).
- The same three over WebAssembly (`observation` is
  `{ truncation: "time", end }` or `{ truncation: "failure" }`), the C ABI
  (`uanalytics_laplace_trend_test`, `uanalytics_mil_hdbk_189_test`,
  `uanalytics_power_law_process_fit`) and `UAnalytics` (`LaplaceTrendTest`,
  `MilHdbk189Test`, `PowerLawProcessFit`). An unknown `truncation` is
  `unknown_option`; an unordered or late event is `events_unordered` /
  `event_after_end` at its `index`.

## [0.17.0] - 2026-10-04

Depends on u-numflow 0.8. The .NET client is `UAnalytics` 0.11.0.

### Added

- WebAssembly hypothesis tests from `testing`: `one_sample_t_test`,
  `two_sample_t_test` (Welch), `paired_t_test`, `mann_whitney_u_test`,
  `wilcoxon_signed_rank_test`, `jarque_bera_test`, `shapiro_wilk_test`,
  `mann_kendall_test`, `one_way_anova`, `kruskal_wallis_test`, `levene_test`,
  `bartlett_test`, `chi_squared_goodness_of_fit`, `chi_squared_independence`,
  `fisher_exact_test`. Each refuses with a `code` and the argument (and row for
  `number[][]` input): too few values is `insufficient_data`, a sample with no
  variation `invalid_input`, unequal pairs `dimension_mismatch`.
- WebAssembly `bonferroni_correction` and `benjamini_hochberg`: adjusted
  p-values in input order; a value outside `[0, 1]` is
  `parameter_out_of_range` at its `index`.

- C FFI (and the `UAnalytics` .NET client) for the attributes and rare-event
  charts the WebAssembly binding already had: `uanalytics_np_chart`,
  `uanalytics_c_chart`, `uanalytics_u_chart` (Phase II `u_bar`, per-point
  `z`), `uanalytics_laney_u_chart` (`u_bar` + `phi`), `uanalytics_g_chart`,
  `uanalytics_t_chart` — `NpChart`, `CChart`, `UChart`, `LaneyUChart`,
  `GChart`, `TChart` in C#. Both transports call one core per chart, so a row
  is refused with the same `code` and `index` over either.

### Changed

- **Breaking:** `anderson_darling_normality`, `g_chart` and `t_chart` in the
  WebAssembly binding read their number array as sent. Before, the generated
  glue copied a plain array into a typed array, so `null` became `0` and a
  string `NaN`. An element that is not a number now throws `malformed_input`
  and a NaN or ±Infinity `value_not_finite`, both with `parameter` and
  `index`. The argument is declared `number[] | Float64Array`.
- `xbar_r_chart`, `xbar_s_chart` (`data: number[][]`), `imr_chart` and
  `run_rules` (`values`) read their arrays the same way: a `null` or a string
  is refused where it sits (`parameter` the path to its array, e.g.
  `data[1]`, and `index` its position) instead of by the JSON parser with no
  position. `values` is declared `number[] | Float64Array`.

### Fixed

- `bonferroni_correction` and `benjamini_hochberg` return `None` for a value
  that is not a probability in `[0, 1]`; they adjusted 1.5 or -0.1 as if it
  were one.
- The same three refusals said why: fewer than 3 values is
  `insufficient_data` (the messages claimed 2 were enough, which the charts
  never accepted), a gap below 0 or a time not above 0 is
  `parameter_out_of_range` at its `index`, and constant data for the
  normality test is `invalid_input` naming `data`. All three used to throw
  `invalid_input` with one message for every cause.

## [0.16.1] - 2026-10-03

### Fixed

- WASM: a NaN or ±Infinity anywhere in an argument is refused with
  `value_not_finite`, with `parameter` the path to it and `index` its position
  in that array. JSON has no such numbers, so it used to reach the wire schema
  as `null` and be refused as `malformed_input` ("invalid type: null, expected
  f64") — the wrong reason, and the library's own non-finite checks behind the
  binding could not be reached.

## [0.16.0] - 2026-09-30

### Changed

- C# `UAnalytics` NuGet 0.9.0 → **0.10.0**: bundles this release, so
  `AnalyticsException.Reason` carries the renamed codes.
- Depends on u-numflow 0.7.

- **Breaking:** two refusal codes are renamed to the names the sibling
  packages use for the same reasons, so one consumer handles them once:
  `too_few_samples` is now `insufficient_data`, and `option_out_of_range` is
  now `parameter_out_of_range`. The WebAssembly `Error`, the C error body and
  `AnalyticsException.Reason` all carry the new names; fields are unchanged.

- The publishing workflow runs the README's JavaScript examples against the
  built package before it publishes, so an example that throws is caught
  before a reader copies it.
- The README says a browser without a bundler is not supported (the package
  loads its `.wasm` through an ES module import, which browsers refuse), instead
  of listing only the environments that work.

## [0.15.0] - 2026-09-29

### Changed

- **Every exported WASM function declares its parameter types.** Inputs were
  typed `any`, so a misspelt run rule, a field an input does not have, or a
  standard another chart reads compiled and failed only at run time. Input
  objects are declared from the structs the binding deserialises
  (`CapabilityInputDto`, `PeltInputDto`, `SpectralResidualInputDto`, ...;
  fields with a default are optional, and an optional number accepts `null`),
  data arguments are `number[]`, `number[][]` or `[number, number][]`, and the
  option arguments are `RuleOptions` (with `RunRule`, the eight rule names) for
  the variables charts and `run_rules`, and `PChartOptions`,
  `LaneyPChartOptions`, `UChartOptions` or `LaneyUChartOptions` -- each with
  only the standard that chart accepts -- for the attributes charts. A PELT
  `cost` is `"l2" | "normal"` and a `penalty` is `"bic"` or a number.
  **TypeScript code that passed a wrong shape now fails to compile**; the
  runtime path is unchanged, and every input is still validated at the
  boundary.
- The publishing workflow now also fails if an exported function takes a
  parameter typed `any` (`check-typed-dts.sh`).

## [0.14.1] - 2026-09-25

C# `UAnalytics` NuGet 0.8.0 → **0.9.0** -- the binding is rebuilt on this
release. 0.8.0 shipped the 0.12.0 native library, so none of the C FFI changes
made since reached .NET. The C# surface is unchanged; what changes for a C#
caller is what the native library returns:

- `PChart` / `LaneyPChart`: every wrong sample size -- zero, negative,
  fractional -- is refused with `AnalyticsException.Reason` =
  `sample_size_not_whole`, which replaces `sample_size_not_positive` (0.13.0).
  Code matching the old reason must match the new one.
- `GageRRXbarR`: the result also carries the range and average chart limits
  (0.13.0).
- `EstimatePeriod`: the period is estimated on the bias-corrected
  autocorrelation, which no longer pulls it toward shorter periods on a
  series that is not a whole number of cycles (0.14.0).
- `SpectralResidual`: a refused option is named in `Reason`, and points a
  batch boundary reaches are marked `near_edge` (0.14.0).

### Fixed

- **`mann_whitney_u_test` and `wilcoxon_signed_rank_test` understated p for
  small samples.** Both used the normal approximation without continuity
  correction, which is always too small there and declares significance the
  data cannot support: three observations per group, completely separated,
  gave p = 0.0495 where the smallest achievable p is 0.100; five paired
  differences all of one sign gave 0.043 where the exact p is 0.0625. With no
  ties and samples of at most 50 both now use the exact null distribution;
  otherwise the normal approximation with continuity correction. **p-values
  rise for small samples.**

## [0.14.0] - 2026-09-20

### Added

- **Every exported WASM function declares its return type.** They were typed
  `(...) => any`, with the output's field *names* in the doc comment and the
  element types only in the README -- so a consumer's wrong assumption about a
  result's shape compiled and shipped. `as` is the only thing that can be
  written against `any`, and it is exactly the construct that silences this.

  The declarations are derived from the structs the binding already
  serialises, so there is no second copy to drift: `tsify` emits the interface
  and `unchecked_return_type` names it in the signature. The runtime path is
  unchanged -- same serializer, same bytes. An optional field is declared
  `T | null`, which is what this crate's serializer sends.

  A publish-path check (`scripts/check-typed-dts.sh`) fails the release if any
  exported function returns `any`, or if a declaration names a type the file
  does not declare. It runs before publishing rather than beside it in CI,
  because the two run on the same push.

  Inputs remain `any`; they are validated at the boundary.

- **A point says whether it sits near a batch boundary (`near_edge`).** The
  method appends five points along the trailing slope before transforming, and
  the transform is circular, so that block is adjacent to the first points as
  well as the last. Measured on a noisy sawtooth of 200 points -- replacing the
  predicted extension with the series' real continuation, everything else held
  fixed -- the saliency of the five points at *either* end moves about eight
  times as much as the middle, and the two ends by the same amount. A consumer
  seeing a lone flag four places from the end had no way to tell that from a
  detection in the body of the series.

  It marks a position, not a verdict: a real anomaly near an end is still
  reported as one.

### Changed

- **A candidate's `acf` is the bias-corrected value it was judged on.** It was
  the biased one, while `acf_threshold` was compared against the corrected --
  so a consumer checking a candidate against the bound it ships beside could
  reach a different verdict than the crate had.

- **Documented: at a step, the flag can fall on the point before the
  transition as well.** Saliency measures local spectral irregularity rather
  than locating an edge, so the irregularity a level change creates is spread
  over the points around it and which of them clear the threshold depends on
  the noise. This is the method as published; a consumer matching detections
  against known transitions should allow a place on either side.

- **A refused `spectral_residual` names the one option that was wrong.**
  `SpectralResidual::analyze` returned `Option`, so it threw away *which*
  condition had failed; every transport then restated the whole rulebook --
  "need at least 12 finite observations; averaging_window >= 1,
  judgement_window >= 1, threshold > 0, min_zscore >= 0, 0 < sensitivity < 100,
  batch_size 0 or >= 12" -- for a caller to match its own settings against.
  Consumers therefore re-validated the options themselves, writing the crate's
  rules a second time in a place that can drift from them.

  It now returns `Result<Vec<SrPoint>, SpectralResidualError>`, naming the
  option and what it has to satisfy, the shortfall in observations, or the
  position of the first non-finite value.

- **A wire error carries `parameter` beside `index`.** `index` says where in
  the data a refusal is; `parameter` says which option it is about. Without it
  the option's name lived only in `message`, the one field documented as free
  to change, so pointing a user at the setting to fix meant parsing prose.
  It is `null` where it does not apply, on every transport, and
  `standard_out_of_range` now fills it with the `p_bar`/`u_bar`/`phi` the
  domain error already named.

  New code `option_out_of_range`.

### Fixed

- **`estimate_period` landed below the true period when the series was not a
  whole number of cycles long.** A consumer reported a period of 63 over 300
  observations -- 4.76 cycles -- coming back as 60.

  The autocorrelation hill was selected on the biased estimator, whose
  `(n - lag)/n` shrinkage is monotone in the lag: on a hill spanning several
  lags it tilts every comparison toward the shorter one. Undoing the bias is
  exactly what removes that tilt, so the corrected value now decides which lag
  in the band, whether it is a hill top, and whether it clears the bound -- it
  previously decided only the last of the three. On the reported series the
  corrected autocorrelation peaks at 63 where the biased one peaks at 60.

  A whole number of cycles was never affected, which is why the sweep over
  periods 2..20 did not see this: its sine case builds `n = period * cycles`.

## [0.13.0] - 2026-09-16

### Added

- **`gage_rr_xbar_r` returns the two charts its method plots** --
  `range_chart` (R̄, `D4·R̄`, `D3·R̄`) and `average_chart` (X̿ ± `A2·R̄`), both
  computed from the same R̄ the variance components are built from. They are how
  a study reads whether operators are consistent and whether the parts vary
  enough to be told apart, and the result carried neither, so a consumer drawing
  them re-derived R̄ from the raw measurements and copied the D3/D4/A2 tables out
  of a manual -- two chances for its numbers to disagree with the ones beside
  them.

- **`spc::range_chart_factors(n)`** (Rust) -- the `(A2, D3, D4)` a subgroup of
  `n` takes. The crate held these and kept them to itself. A size outside the
  tables is `subgroup_size_out_of_range`, not an approximation: falling back to
  another size's factors draws limits that look right and are not.
- C# `UAnalytics` **0.8.0** (binding only; the crate is unchanged):
  `AnalyticsClient.PChart(samples, pBar)` and
  `LaneyPChart(samples, pBar, phi)` send the Phase II standard the C FFI has
  accepted since 0.12.0, which 0.7.0's client had no way to pass.

### Changed (breaking)

- **A rejected sample size has its own code.** `sample_size_not_positive` is
  replaced by **`sample_size_not_whole`**, and it now covers every way a sample
  size can be wrong -- zero, negative, fractional, or not a number -- across the
  WASM bindings, the C FFI error body and `AnalyticsException.Reason`.

  On a `[defectives, sample_size]` row the two members share a shape but not a
  domain, and both refusals used to arrive as `count_not_whole`: which member
  failed was readable only in `message`, which is written for people and may
  change between releases. A size of `0` had a code of its own while `-3` and
  `10.5` did not, so one field answered to two codes and one code answered for
  two fields.

  ```js
  p_chart([[1, 10], [1.5, 10]])  // count_not_whole,       index 1  (the defectives)
  p_chart([[1, 10], [1, 10.5]])  // sample_size_not_whole, index 1  (the size)
  np_chart([1, 2], 10.5)         // sample_size_not_whole, index null
  ```

  `count_not_whole` now means a defect or defective count only. Code matching
  `sample_size_not_positive` should match `sample_size_not_whole` instead; code
  that only displays `message` is unaffected.

### Fixed

- **`jarque_bera_test` computes the statistic its own citation defines.** It
  used the bias-adjusted `G₁`/`G₂` (Excel's `SKEW()`/`KURT()`) where Jarque &
  Bera (1987) — and SciPy, R and statsmodels — use the moment ratios
  `g₁`/`g₂`. The two forms disagree by tens of percent at the sample sizes this
  test is used at: on a 20-point sample the old form returned 7.498 where the
  defined statistic is 5.564.

- **The Jarque-Bera p-value keeps its digits in the tail.** A χ² with two
  degrees of freedom is an exponential, so the p-value is `exp(−JB/2)` exactly.
  It was computed as `1 − cdf`, which reaches 0 once `JB` passes about 74 — a
  sample whose true p-value is `7e-21` was reported as `0`.

- **`boxcox_capability` inherits a corrected λ estimate** (`u-numflow`
  `estimate_lambda`): on a sample whose values sit in a narrow band the
  likelihood is monotone across the range, and the estimate now lands on the
  end of the range with `lambda_at_bound: true` instead of stopping just inside
  it and reporting `false`. Requires `u-numflow` 0.6.1. No API change here.

## [0.12.0] - 2026-09-15

Requires `u-numflow` 0.6. `UAnalytics` NuGet 0.6.0 → **0.7.0** (`AnalyticsException.Reason` / `Index`).

### Changed (breaking)

- **WASM responses carry `null` for an absent value**, as documented and as the
  C FFI's JSON does. serde-wasm-bindgen omitted the key instead, so a field
  documented `number | null` arrived as `undefined` and the two transports
  disagreed on every optional field. Code testing `=== undefined` must test
  `=== null` (or `== null`).

- **`boxcox_capability` no longer clamps λ to `[-2, 2]` without saying so.** It
  takes the search range as a fourth argument — `DEFAULT_LAMBDA_RANGE` is
  `(-5, 5)`, the range Minitab searches — and the result carries
  `lambda_at_bound: bool`, `true` when the likelihood was still rising at an end
  of the range (λ is then that limit exactly). Previously a maximum beyond ±2 came
  back as `±1.9999996` with the transformed-scale indices computed at that λ and
  nothing to tell it from an interior estimate.
- **Specification limits are optional.** With neither, λ is still estimated and
  `NonNormalCapabilityResult::indices` is `None`; `indices` is now
  `Option<CapabilityIndices>`. `NonNormalCapabilityError::NoSpecLimits` is removed;
  `InvalidLambdaRange` is added.
- WASM `boxcox_capability` accepts `lambda_range?: [min, max]`, returns
  `lambda_at_bound`, and no longer requires `usl`/`lsl` (all indices `null`
  without them).
- **Refusals carry a stable code and the offending position.** A consumer could
  not tell its user which row to fix: the reason was free text, and a count
  that was fractional or negative failed in deserialization with no row at all.
  - WASM: every export throws an `Error` with `code` and `index`
    (previously a bare string). `err.message` keeps the text.
  - C FFI: error bodies are `{"error", "code", "index"}` (`error` unchanged).
  - C# `UAnalytics`: `AnalyticsException.Message` is the `error` text (was the
    raw JSON body), with `Reason` and `Index`.
  - Attribute-chart counts (`p_chart`, `laney_p_chart`, `np_chart`, `c_chart`,
    `u_chart`, `laney_u_chart`) are read as JSON numbers and refused as
    `count_not_whole` with their row; a whole number written as `3.0` is
    accepted.
- **Phase II for charts whose limits vary with n.** `PChart::with_center(p_bar)`,
  `UChart::with_center(u_bar)`, and a second argument
  `Option<LaneyStandard { center, phi }>` on `spc::laney_p_chart` /
  `spc::laney_u_chart`: every limit uses the Phase I values with each sample's
  own size, where re-estimating from Phase I and II together would let a shift
  pull the centre toward itself and widen its own limits. A standard outside its
  domain is `ControlChartError::InvalidStandard` (Laney:
  `ChartInputError::Standard`); with a standard, one sample is enough. WASM
  `p_chart(samples, { p_bar })`, `laney_p_chart(samples, { p_bar, phi })`,
  `u_chart(samples, { u_bar })`, `laney_u_chart(samples, { u_bar, phi })`; FFI
  `p_bar`/`phi` request fields.
- **`spc::laney_p_chart` / `spc::laney_u_chart` return
  `Result<_, ChartInputError>`** instead of `Option`: `TooFewSamples { got, min }`
  or `Sample { index, error: ControlChartError }` naming the first sample that
  cannot be charted.

### Added

- **`z` on every attributes-chart point** (`AttributeChartPoint::z`,
  `LaneyAttributePoint::z`, and in WASM/FFI output): the point in its own
  standard errors from the centre line. When sample sizes vary, zone-based run
  rules have no single set of zones on the original scale; on this one every
  limit is ±3 — pass `z` to `run_rules` with limits `(3, 0, −3)`.

### Fixed

- **`sigma_to_ppm` / `ppm_to_sigma` lost the tail to subtraction.** PPM was
  `1e6 · (1 − Φ(σ − 1.5))` over a CDF with an absolute error bound, so its
  relative error grew from 5e-5 (4.5σ) to 6.5e-3 (8.5σ), and `ppm_to_sigma`
  round-tripped only to ~3e-4. Both now use the directly evaluated normal tail
  (`u_numflow::special::standard_normal_sf` / `inverse_normal_sf`): about 15
  significant digits in PPM and a round trip to 1e-12.
- The same subtraction in every normal tail probability: the two-sided
  p-values of Mann-Whitney, Wilcoxon signed-rank and Kendall's tau, the
  Mann-Kendall trend test, the Shapiro-Wilk p-value, and both Anderson-Darling
  statistics, which clamped `Φ` to `[1e-15, 1 − 1e-15]` to keep `ln(1 − Φ)`
  finite. Both tails are now evaluated directly and only floored at the
  smallest positive `f64`, so a far outlier (|z| beyond ~7.9) contributes its
  actual log tail probability instead of the clamp's `ln(1e-15)`.

## [0.11.0] - 2026-09-13

### Added

- `seasonality` module -- `periodogram` (linearly detrended, zero-padded to a
  power of two >= 4n, `|X_k|^2 / n`) and `estimate_period`, the dominant
  period of a univariate series by AutoPeriod (Vlachos, Yu & Castelli 2005):
  periodogram peaks above a permutation threshold (99th percentile of the
  largest ordinate over 100 seeded shuffles, so the estimate is a
  deterministic function of the series) are refined on the autocorrelation
  function to the integer lag that is a local maximum above the `1.96/sqrt(n)`
  bound, with the biased estimator's `(n - lag)/n` shrinkage corrected before
  the comparison. The result says explicitly when there is no period
  (`period: None`) and lists every validated candidate. Recovers every period
  from 2 to 20 from sines and sawtooths of 4, 7 and 13 cycles, including the
  40-row `i % 7` sawtooth a well-known library answers with "none". Exposed on
  every transport: WASM `estimate_period`, C FFI `uanalytics_estimate_period`,
  C# `EstimatePeriod`. Requires `u-numflow` 0.5 (its new `fourier` module).
- `detection::SpectralResidual` -- one-shot anomaly scoring by spectral
  residual saliency (Ren et al. 2019): the series is extended along its
  final slope, its log amplitude spectrum has a moving average subtracted,
  and the residual is transformed back with the original phase; each point's
  score is its saliency relative to the judgement window before it, and it is
  an anomaly above the threshold when it also stands `min_zscore` standard
  deviations from the level of that window. Each point carries an expected
  value (the low-frequency reconstruction of the series with anomalies
  replaced by their neighbours) and a band of `sensitivity` percent coverage
  around it. Defaults are the paper's; `batch_size` scores a long series in
  consecutive batches. Exposed on every transport: WASM `spectral_residual`,
  C FFI `uanalytics_spectral_residual`, C# `SpectralResidual`. `UAnalytics` NuGet
  0.5.0 → **0.6.0** (two new client methods, `EstimatePeriod` and `SpectralResidual`).

## [0.10.0] - 2026-09-12

### Changed

- **The C FFI and the WASM binding now share one JSON contract** (`src/wire.rs`).
  Both transports carry the same analyses, but their shapes had drifted apart.
  Every entry point the two have in common -- the three SPC charts, both
  capability analyses, both Gage R&R methods and changepoint detection -- now
  parses the same request type and serialises the same response type.
  **Breaking for C FFI callers** (`UAnalytics` NuGet 0.4.0 → 0.5.0):
  - `uanalytics_xbar_r_chart` answers `xbar_cl`/`xbar_ucl`/`xbar_lcl` (was
    `x_bar_*`), and carries the per-point `xbar_points`/`r_points` (each with
    `index`, `value`, `violations`) and `in_control` that only the WASM side
    reported before. The request accepts an optional `rules` array, exactly as
    the WASM binding's options do.
  - `uanalytics_p_chart` and `uanalytics_laney_p_chart` take `[defectives,
    sample_size]` pairs -- the crate's own order, and the WASM binding's. They
    used to take the pair **reversed**, so a caller reading the two transports'
    docs against each other got a plausible chart from the wrong numbers.
    Responses now carry per-point `points` (`index`, `value`, `ucl`, `cl`,
    `lcl`, `out_of_control`) and `in_control` instead of parallel
    `proportions`/`ucls`/`lcls` arrays.
  - `uanalytics_process_capability` no longer estimates a within sigma from
    the moving range when `sigma_within` is omitted. That estimate is right
    for individual observations and wrong for data flattened out of
    subgroups, and the entry point could not tell which it had; the WASM
    binding never guessed. Without `sigma_within` the short-term indices are
    `null` and `sigma_source` is `"overall"`. A caller with individual
    observations gets the former number by running `imr_chart` first and
    passing its `sigma_hat` -- the assumption becomes the caller's, and
    visible.
  - `uanalytics_detect_changepoints` defaults to the `l2` cost (was `normal`
    -- same input, different changepoints across the two transports), takes
    a numeric `penalty` as a JSON number rather than a numeric string, accepts
    an optional `cost` of `"l2"`/`"normal"`, and reports `n_segments`.
  - `uanalytics_percentile_capability` reports `percentile_lower` and
    `percentile_upper`; the Gage R&R `status` uses the same spelling as WASM.
  - **Unknown request fields are rejected** over the FFI as they always were
    over WASM -- on every entry point, including the four the WASM binding
    does not carry (`weibull_mle`, `correlation_matrix`, `simple_regression`,
    `fit_best`). A misspelt `sigmaWithin` used to be ignored silently, yielding
    a long-term-only answer with no hint that the caller's sigma never
    arrived; it is now a parse error naming the field.
  - A test asserts, for all eight shared entry points, that the FFI body is
    the `serde_json` rendering of the wire value the WASM binding emits, so
    the two cannot drift silently again.
- The README documents the C FFI: the calling convention and status codes,
  the entry-point-to-WASM-export table (the two transports share one JSON
  contract, so the JavaScript schemas are the FFI schemas), and the four
  FFI-only entry points. The WASM section now covers every export.
- The C# client exposes `LaneyPChart` (the native entry point already existed),
  an optional `rules` argument on `XbarRChart`, and takes the changepoint
  `penalty` as `double?` plus a `cost` argument.
- **Three C FFI entry points that only WASM had**: `uanalytics_xbar_s_chart`,
  `uanalytics_imr_chart` and `uanalytics_run_rules`, with `XbarSChart`,
  `ImrChart` and `RunRules` on the C# client. `imr_chart` is what makes the
  `process_capability` change above whole for individual data: it returns the
  moving-range `sigma_hat` that the capability entry point used to compute on
  its own, and a test pins that feeding it back yields the same number.

- **`ProcessCapability::compute_overall` reports the long-term indices
  only**, and `CapabilityIndices::std_dev_within` is now `Option<f64>`. The
  method computed the short-term quartet from the overall sigma and returned
  it under the short-term names -- `cp == pp` for every input, by design and
  as documented -- which is the same shape as the `boxcox_capability` fix
  below and the `process_capability` binding change above, now closed at the
  crate: `cp`, `cpk`, `cpu`, `cpl` and `std_dev_within` are `None` when no
  within sigma was supplied, and `boxcox_capability` and both bindings get
  that behaviour from the crate instead of clearing the fields themselves.
  **Breaking** for Rust callers reading `std_dev_within` as `f64` or the
  short-term indices from `compute_overall`; the numbers they were reading
  were long-term ones.

### Fixed

- The `rules: unknown rule …` error message carried a run of literal spaces in
  the middle of a sentence (a line-continuation lost at some point).

- **`boxcox_capability` no longer reports short-term capability indices.** It
  computed `cp`/`cpk`/`cpu`/`cpl` from the overall sigma of the transformed
  data, which made `cp` equal `pp` and `cpk` equal `ppk` for every input — a
  long-term number under a short-term name. A Box-Cox analysis starts from a
  flat vector, so there is no rational subgrouping and no within-subgroup sigma
  to estimate; the four are now always `None` (`NaN` across the C FFI, `null`
  in WASM), the same choice `process_capability` already makes when
  `sigma_within` is omitted. **Breaking** for callers reading those four
  fields; the values they were reading were not short-term indices.
  A crate test that asserted `cp.is_some()` had been pinning the old behaviour.

### Added

- **WASM bindings for `boxcox_capability`, `sigma_to_ppm` and `ppm_to_sigma`**.
  `#[wasm_bindgen]` exports go from 21 to 24.
  - `boxcox_capability({ data, usl?, lsl? })` → `{ lambda, pp, ppk, ppu, ppl, cpm, … }`
  - `sigma_to_ppm(sigma)` / `ppm_to_sigma(ppm)` — scalar in, scalar out.
  - Both sigma-level functions use the Motorola convention **including the
    1.5-sigma shift**, which the docs now name explicitly rather than leaving to
    be inferred from a table: six sigma is ~3.4 PPM, not ~0.002.
  - `sigma_to_ppm` rejects a non-finite input instead of returning `NaN`;
    `ppm_to_sigma` rejects both ends of `(0, 1_000_000)`, which the sigma scale
    does not reach.
- **WASM bindings for `cusum` and `ewma`**. The crate has
  had both charts since before the bindings existed; only the exposure was
  missing, so JS/TS consumers reimplemented sequential shift detection that the
  crate already performs. `#[wasm_bindgen]` exports go from 19 to 21.
  - `cusum({ data, target, sigma, k?, h? })` → `{ h, points, signal_indices, in_control }`
  - `ewma({ data, target, sigma, lambda?, l_factor? })` → `{ points, signal_indices, in_control }`
  - Defaults follow the sources rather than the binding's convenience: `k = 0.5` /
    `h = 5.0` (Page 1954), `lambda = 0.2` / `l_factor = 3.0` (Roberts 1959).
  - `h` is echoed on the CUSUM result because its decision interval is constant,
    while EWMA's limits widen with the index and are therefore per point.
  - Both reject an empty `data` and out-of-domain parameters with a message
    naming the offending parameter, instead of returning an empty or silently
    degraded series.


## [0.9.0] - 2026-09-12

### Changed

- **Breaking:** variables control charts accept subgroup sizes up to 25, not 10.
  The factor tables (A2, A3, D3, D4, B3, B4, d2, c4) stopped at n=10, which is
  the range a published table conventionally prints -- not a limit of the
  method. A study running larger subgroups could not use the chart at all.

  The whole range is now computed from the definitions rather than transcribed,
  because no single published table covers n=25 in every factor:

  ```
  d2(n) = E[W],  d3(n) = sd[W]   for W the range of n iid standard normals
  c4(n) = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2)
  A2 = 3/(d2*sqrt(n))                  A3 = 3/(c4*sqrt(n))
  D3 = max(0, 1 - 3*d3/d2)             D4 = 1 + 3*d3/d2
  B3 = max(0, 1 - 3*sqrt(1-c4^2)/c4)   B4 = 1 + 3*sqrt(1-c4^2)/c4
  ```

  The computation reproduces all 72 ASTM E2587 published values over n=2..=10
  across the eight tables, and a test pins that agreement so a later edit to the
  tables cannot quietly diverge from the standard.
- **Breaking:** `XBarRChart::new` and `XBarSChart::new` return
  `Result<Self, ControlChartError>` instead of panicking on an unsupported
  subgroup size. The size usually comes from the measurements a caller was
  handed, so rejecting it is an ordinary outcome rather than a contract
  violation -- and a boundary that cannot unwind, such as the WebAssembly
  entry points, needs it as a value.
- **Breaking:** `NPChart::new` returns `Result<Self, ControlChartError>`
  instead of panicking on a sample size of zero, for the same reason as the
  subgroup charts: the size comes from data. `ControlChartError` gains
  `ZeroSampleSize` and is now `#[non_exhaustive]`, so a later variant is not a
  breaking change.
- **Breaking:** `add_sample` on the X-bar-R, X-bar-S, Individual-MR, P, NP and
  U charts returns `Result<(), ControlChartError>` and rejects a sample it
  cannot use -- the wrong length, a non-finite value, a sample size of zero,
  more defectives than items, units that are not positive -- instead of
  dropping it. A dropped sample left every later point one position off the
  input it came from, and nothing told the caller. `ControlChartError` gains
  `SampleLengthMismatch`, `NonFiniteValue`, `DefectivesExceedSampleSize` and
  `NonPositiveUnits`. `CChart::add_sample` accepts any count and still returns
  nothing.
- The WebAssembly `xbar_r_chart` binding no longer states the supported
  subgroup range itself. It carried a second copy of the same literal bound, so
  widening the tables would have left the binding rejecting sizes the crate had
  just learned to handle -- a disagreement neither side's tests could see,
  because each was right about its own copy. It now reports whatever the
  constructor rejects.

### Added

- `RuleSet` selects which of the eight run tests a chart applies, and
  `XBarRChart`, `XBarSChart` and `IndividualMRChart` take one through
  `with_rules`. `RuleSet::nelson()` -- all eight -- stays the default, so a
  chart built without it behaves as before. A process that trips a test for a
  benign reason previously had to have that signal filtered out downstream,
  after it had already been counted as out of control.

  A rule is named by the `ViolationType` it reports rather than by a parallel
  enum, because the two are one-to-one and a second list would have to be kept
  in step with the first.
- The WebAssembly `xbar_r_chart` binding takes an optional second argument,
  `{ rules?: string[] }`, naming the tests to apply. Omitted, `undefined`,
  `null`, or an object without `rules` all mean all eight, so existing calls
  are unchanged; `{ rules: [] }` leaves control limits only.

- `ControlChartError`, `MIN_SUBGROUP_SIZE` and `MAX_SUBGROUP_SIZE` are public,
  so a caller can validate a subgroup size before building a chart and can match
  on the rejection rather than parsing a message.
- `Debug` and `Clone` on `XBarRChart`, `XBarSChart` and `IndividualMRChart`.
- `IndividualMRChart::sigma_hat` -- `MR-bar / d2(2)`, the within sigma for
  individual observations. The subgroup charts already had theirs.
- WebAssembly `xbar_s_chart` and `imr_chart`, with the same `{ rules? }` option
  and `sigma_hat` as `xbar_r_chart`. Both charts existed in the crate and could
  not be reached from JavaScript.
- WebAssembly `run_rules(values, limits, options?)` -- the run-test engine on
  its own, against caller-supplied limits. Given a chart's points and limits it
  reports exactly what the chart reported.
- WebAssembly `np_chart`, `c_chart`, `u_chart` and `laney_u_chart`.
- C FFI `uanalytics_xbar_r_chart` returns `sigma_hat`, and
  `uanalytics_process_capability` accepts `sigma_within` and reports
  `sigma_source` (`"within"` or `"moving_range"`).

### Fixed

- **Breaking:** Cpm is computed against a declared target only, and from the
  spread of the data about that target. It was derived from Cp, so it inherited
  Cp's within-subgroup sigma, and without a target it was measured against the
  specification midpoint. Chan, Cheng & Spiring (1988) define it through
  `sqrt(sum((x_i - T)^2) / (n - 1))`, and Minitab reports it only when a target
  is given. Now:
  - `cpm` is `None` without `with_target`, when the target lies outside the
    limits, or when every observation equals the target;
  - the numerator is `min(T - LSL, USL - T) / 3`, which is `(USL - LSL) / 6`
    when the target is the midpoint;
  - `compute` and `compute_overall` give the same `cpm`, and the WebAssembly
    `process_capability` returns it whether or not `sigma_within` is supplied.

  For `[9.8, 10.1, 10.3, 9.9, 10.2, 10.4]` with limits 8 and 12 and a within
  sigma of 0.2, 0.8.0 reported 2.8793 with no target; it now reports none, and
  2.5198 against a declared target of 10.
- **Breaking (C FFI):** a rejected request now returns its failure status
  (`-2` malformed JSON, `-3` rejected input). It returned `0` with an
  `{"error": ...}` body, so a caller that branches on the status -- the C#
  client does -- received the error as a successful result.
- The C FFI X-bar-R, P and capability entry points carried their own
  arithmetic instead of calling the crate. They now delegate:
  - `uanalytics_xbar_r_chart` accepted only n <= 10 with three-decimal
    constants after the crate reached n = 25. It now rejects ragged or
    non-finite subgroups rather than letting the chart skip them, since its
    response arrays carry no index and a skipped subgroup would shift every
    later value onto the wrong row.
  - `uanalytics_p_chart` rejects a sample with nothing inspected or more
    defectives than inspected; it used to report a proportion above 1 or NaN.
  - `uanalytics_process_capability` still estimates the within sigma from the
    moving range when none is given, but through the crate's I-MR chart rather
    than its own `d2` literal, and it now says so in `sigma_source`.
- C FFI `uanalytics_laney_p_chart` passed its `[inspected, defective]` pairs to
  a function that takes `(defective, sample_size)`, so every request was
  computed in reverse.
- C FFI `uanalytics_detect_changepoints` documented `"AIC"` and `"MBIC"`
  penalties and computed `BIC` for both, as it did for any unrecognised string.
  It now accepts `"BIC"` or a number and rejects anything else.
- The README's X-bar-R example had stopped compiling when `XBarRChart::new`
  began returning `Result`. The README's Rust examples now run with the
  doc-tests.
- `laney_p_chart` returns `None` for a sample with nothing inspected or more
  defectives than inspected. It checked only the total, so one such sample made
  phi and every limit NaN -- and with NaN limits no point compares as out of
  control, so the chart read as in control. Its documentation also said a
  degenerate `p_bar` of 0 or 1 returns `None`; it returns a zero-width chart,
  and now says so.
- The WebAssembly `p_chart` and `laney_p_chart` reject a sample with nothing
  inspected or more defectives than inspected, naming its index. `p_chart`
  dropped such a sample, which shifted the index of every point after it.

## [0.8.0] - 2026-09-10

### Changed

- **Breaking:** the WebAssembly `process_capability` binding takes an object
  instead of three positional arguments:
  `{ data, usl?, lsl?, sigma_within?, target? }`. The old signature
  (`data, usl, lsl`) could not express three things the crate already supports.
  - **`sigma_within` is now reachable.** The binding always called
    `ProcessCapability::compute_overall`, which uses the long-term sigma for
    both index families — so `cp === pp` and `cpk === ppk` held for every
    input, and the returned `std_dev_within` field carried the *overall*
    standard deviation. Short-term sigma is estimated from a control chart and
    cannot be derived from a flat measurement vector, so no caller could
    recover it. It is now an input, and the response carries `sigma_source`
    (`"within"` | `"overall"`) saying which family was actually computed. When
    it is omitted, `std_dev_within`, `cp`, `cpk`, `cpu`, `cpl` and `cpm` come
    back `null` rather than repeating the long-term numbers under short-term
    names.
  - **One-sided specifications are now expressible.** `usl` and `lsl` are each
    optional (at least one required), matching `ProcessCapability::new`. The
    previous signature took two bare numbers, so "no lower limit" could not be
    stated — while the doc comment already promised `null` for inapplicable
    one-sided indices.
  - **`target` is now reachable**, so Cpm is computed against a declared target
    instead of always against the specification midpoint. Against the wrong
    target Cpm is not a less precise index; it is a different quantity.
- `xbar_r_chart` additionally returns `sigma_hat` (`R-bar / d2`). Feeding it
  back as `process_capability`'s `sigma_within` is what makes the two bindings
  compose instead of each being independently incomplete; without it a
  JavaScript caller has to reimplement the d2 table.

### Added

- `spc::XBarRChart::sigma_hat` and `spc::XBarSChart::sigma_hat` — the
  within-subgroup sigma implied by the chart (`R-bar / d2`, `S-bar / c4`). The
  charts already held every input; the estimate was simply not exposed.


## [0.7.0] - 2026-09-07

### Fixed

- **`spc` module now re-exports `AttributeChartPoint`.** `PChart::points()`,
  `NPChart::points()`, `CChart::points()`, and `UChart::points()` all already
  returned `&[AttributeChartPoint]` publicly, but the type itself wasn't
  re-exported — a consumer could get a slice of this type back but had no
  way to name it (e.g. to write a function taking `&[AttributeChartPoint]`
  as a parameter). Purely additive; no behavior change.

### Changed

- **`rand` is now 0.10** and **`getrandom` 0.4** on WebAssembly targets. This
  crate does not name `rand` types in its public signatures, so the change is
  internal and the API is unaffected. The
  `RUSTFLAGS --cfg getrandom_backend="wasm_js"` that `getrandom` 0.3 required is
  no longer needed.
- **`u-numflow` is now required at 0.4** (previously 0.3), following that crate's
  own `rand` 0.10 break.
- **The minimum supported Rust version is now declared as 1.85** and is verified
  by building on that exact toolchain; 1.84 and below fail. The crate previously
  declared no `rust-version` at all.

## [0.6.3] - 2026-07-15

### Fixed

- **`gage_rr_anova` — pooled repeatability consistency.** When the operator×part
  interaction is pooled into error (AIAG p > 0.25), the repeatability variance
  component now uses the pooled error MS like the operator/part components,
  instead of leaking the un-pooled raw `MS_error`. Previously this internal
  inconsistency inflated `GRR` / `%GRR` and could tip the AIAG acceptability grade
  near threshold. The returned `anova_table` is now consistent with the pooled
  model too: it reports the pooled error row (so the Part/Operator `f_value` is
  reproducible from the table's own MS values) and drops the folded-in interaction
  row, and the row degrees of freedom sum to the total.
- **`gage_rr_anova` — degenerate F-denominator.** A mean-square denominator that
  collapses to floating-point noise (e.g. every trial within each cell identical)
  now yields `f_value`/`p_value` = `None` via a sign-independent *relative*
  degeneracy floor, instead of a spurious ~1e12 finite F (rendered as "very
  significant") or a result that flipped between a huge value and `None` depending
  on the sign of the rounding noise.
- **`anderson_darling_test` / `anderson_darling_normality` — large-n p-value
  overflow.** For clearly non-normal data at large n the p-value no longer
  overflows to exactly `1.0` ("perfectly normal") while the A² statistic is large
  and still growing. The upper-tail approximation's evaluation point is now clamped
  to its polynomial vertex, keeping the p-value monotonically non-increasing in A².

## [0.6.2] - 2026-07-05

### Fixed

- npm: expose the `./package.json` subpath in the `exports` map so tools
  that `require('<pkg>/package.json')` (license scanners, version
  reporters) keep working alongside the conditional exports introduced in
  the previous release (`ERR_PACKAGE_PATH_NOT_EXPORTED`).

## [0.6.1] - 2026-07-05

### Fixed

- **npm packaging — Node-compatible entry.** The npm package previously
  shipped only the wasm-bindgen *bundler*-target output, whose static
  `.wasm` import fails on Node's CJS path (`tsx`/`ts-node` in non-ESM
  packages) with an opaque `SyntaxError: Invalid or unexpected token`.
  The package now additionally ships the *nodejs*-target CJS glue under
  `node/` and routes Node consumers to it via a conditional `exports`
  map (`node` → CJS with filesystem wasm loading, `default` → bundler
  ESM). `require()`, native ESM `import`, and CJS TS runners all work
  without loader hooks. A pre-publish smoke test (CJS `require` + ESM
  `import`) now guards this path in CI. Rust API unchanged.

### Changed

- `u-numflow` dependency `^0.2` → `^0.3` (compatible; 0.3.0 publishes the
  previously-unreleased `wasm` feature and input-validation hardening —
  no API used by this crate changed).

## [0.6.0] - 2026-06-12

### Changed — BREAKING (WASM)

- WASM input objects (`detect_changepoints`, `detect_changepoints_multi`,
  `gage_rr_xbar_r`, `gage_rr_anova`, `percentile_capability`) now **reject
  unknown keys** with an explicit `unknown field` error instead of silently
  ignoring them (`serde(deny_unknown_fields)`, enforced through a
  `serde_json::Value` round-trip at the JS boundary). Typos and unsupported
  options previously failed silently; remove any extra keys when upgrading.

## [0.5.0] - 2026-06-11

### Added

- `distribution::BinMethod::Fixed(usize)` — caller-specified histogram bin
  count. `histogram_bins` honors the given `k` exactly (the automatic rules'
  minimum-2 floor does not apply); `Fixed(0)` returns `None` like other
  invalid inputs. Input guards (< 2 points, zero range) are shared with the
  automatic rules.

### Changed — BREAKING

- Adding a variant to the public `BinMethod` enum breaks exhaustive `match`
  expressions. Add a `Fixed(k)` arm (or a wildcard arm) when upgrading.

## [0.4.1] - 2026-06-10

### Changed

- WASM: dropped legacy `*_json` parameter-name suffixes from 8 exported
  functions (`xbar_r_chart`, `p_chart`, `laney_p_chart`, `detect_changepoints`,
  `detect_changepoints_multi`, `gage_rr_xbar_r`, `gage_rr_anova`,
  `percentile_capability`) — they take native JS objects/arrays, and JSON-string
  arguments are now rejected early with a descriptive error.

## Earlier releases

- 0.4.0 — 2026-04-28
- 0.3.0 — 2026-04-02
- 0.2.0 — 2026-03-18
- 0.1.0 — 2026-02-09
