using System.Text.Json.Serialization;

namespace UAnalytics;

// The engine's results, one record per shape. Property names map to the engine's
// snake_case keys; a key the engine does not send fails the call rather than
// reading as zero, and a null where the record has no `?` fails it too.

// ── Run rules ──

/// <summary>
/// A run test: the vocabulary <see cref="ChartPoint.Violations"/> reports and the
/// <c>rules</c> argument of the charts and <see cref="AnalyticsClient.RunRules(double[], double, double, double, IReadOnlyList{RunRule}?)"/>
/// takes. The first eight are Nelson's tests 1–8 in his numbering; <see cref="EightOneSide"/>
/// is the Western Electric run rule, which asks for eight points on one side where Nelson's
/// test 2 asks for nine. The named sets are <see cref="RunRuleSet"/>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<RunRule>))]
public enum RunRule
{
    /// <summary>One point beyond a control limit (Nelson 1).</summary>
    BeyondLimits,
    /// <summary>Nine points in a row on one side of the centre line (Nelson 2).</summary>
    NineOneSide,
    /// <summary>Six points in a row steadily increasing or decreasing (Nelson 3).</summary>
    SixTrend,
    /// <summary>Fourteen points in a row alternating up and down (Nelson 4).</summary>
    FourteenAlternating,
    /// <summary>Two of three points beyond 2σ on one side (Nelson 5).</summary>
    TwoOfThreeBeyond2Sigma,
    /// <summary>Four of five points beyond 1σ on one side (Nelson 6).</summary>
    FourOfFiveBeyond1Sigma,
    /// <summary>Fifteen points in a row within 1σ (Nelson 7).</summary>
    FifteenWithin1Sigma,
    /// <summary>Eight points in a row beyond 1σ on either side (Nelson 8).</summary>
    EightBeyond1Sigma,
    /// <summary>Eight points in a row on one side of the centre line (Western Electric 4).</summary>
    EightOneSide,
}

/// <summary>
/// A named set of run tests, as the engine defines it. Each added test raises the false alarm
/// rate of a process that is in control, so a chart applies <see cref="Shewhart"/> unless told
/// otherwise; the supplementary sets are for bringing a process into control (ISO 7870-2:2023, 8.2.7).
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<RunRuleSet>))]
public enum RunRuleSet
{
    /// <summary>The 3-sigma test alone (<see cref="RunRule.BeyondLimits"/>) — the default.</summary>
    [JsonStringEnumMemberName("shewhart")] Shewhart,
    /// <summary>Western Electric's four: Nelson 1, 5 and 6, and <see cref="RunRule.EightOneSide"/>.</summary>
    [JsonStringEnumMemberName("western_electric")] WesternElectric,
    /// <summary>Nelson's eight tests.</summary>
    [JsonStringEnumMemberName("nelson")] Nelson,
}

// ── Variables charts ──

/// <summary>A point on a variables chart and the run tests it fails.</summary>
public sealed record ChartPoint(int Index, double Value, IReadOnlyList<RunRule> Violations);

/// <summary>
/// X̄-R chart. <see cref="SigmaHat"/> is R̄ / d2; <see cref="SigmaHatDf"/> its degrees of freedom
/// (David's approximation) — pass both to <see cref="AnalyticsClient.ProcessCapability"/> for Cp/Cpk intervals.
/// A chart given its sigma (<c>sigma</c> argument) reports that value as <see cref="SigmaHat"/> and <c>null</c> degrees
/// of freedom: they belong to the study that produced it.
/// </summary>
public sealed record XbarRChartResult(
    double XbarCl, double XbarUcl, double XbarLcl,
    double RCl, double RUcl, double RLcl,
    double SigmaHat,
    double? SigmaHatDf,
    IReadOnlyList<ChartPoint> XbarPoints,
    IReadOnlyList<ChartPoint> RPoints,
    bool InControl);

/// <summary>X̄-S chart. <see cref="SigmaHat"/> is S̄ / c4; <see cref="SigmaHatDf"/> its degrees of freedom.</summary>
public sealed record XbarSChartResult(
    double XbarCl, double XbarUcl, double XbarLcl,
    double SCl, double SUcl, double SLcl,
    double SigmaHat,
    double? SigmaHatDf,
    IReadOnlyList<ChartPoint> XbarPoints,
    IReadOnlyList<ChartPoint> SPoints,
    bool InControl);

/// <summary>Individual / moving-range chart. <see cref="SigmaHat"/> is MR̄ / d2(2); <see cref="SigmaHatDf"/> is 0.62 (n − 1).</summary>
public sealed record ImrChartResult(
    double ICl, double IUcl, double ILcl,
    double MrCl, double MrUcl, double MrLcl,
    double SigmaHat,
    double? SigmaHatDf,
    IReadOnlyList<ChartPoint> IPoints,
    IReadOnlyList<ChartPoint> MrPoints,
    bool InControl);

/// <summary>The scale a short-run variables chart plots.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<ShortRunScale>))]
public enum ShortRunScale
{
    /// <summary><c>x − target</c>, in the units of the measurement.</summary>
    [JsonStringEnumMemberName("deviation")] Deviation,
    /// <summary><c>(x − target) / spread</c>, a pure number: the individuals limits are ±3.</summary>
    [JsonStringEnumMemberName("standardized")] Standardized,
}

/// <summary>
/// Short-run variables chart: an individuals and moving-range chart of the transformed values,
/// centred at 0. <see cref="Groups"/> holds the group of each observation; a point's group is
/// <c>Groups[point.Index]</c>. <see cref="SigmaHat"/> is 1 on the standardized scale.
/// <see cref="GroupSpreads"/> is the spread used for each group (<c>null</c> for a group no
/// observation names), <see cref="GroupEstimated"/> whether it was estimated from these observations; both are empty on the
/// deviation scale. The moving-range points start at index 1.
/// </summary>
public sealed record ShortRunChartResult(
    ShortRunScale Scale,
    IReadOnlyList<int> Groups,
    double ICl, double IUcl, double ILcl,
    double MrCl, double MrUcl, double MrLcl,
    double SigmaHat,
    IReadOnlyList<double?> GroupSpreads,
    IReadOnlyList<bool> GroupEstimated,
    IReadOnlyList<ChartPoint> IPoints,
    IReadOnlyList<ChartPoint> MrPoints,
    bool InControl);

// ── Multivariate charts ──

/// <summary>
/// What a Hotelling T² Phase II chart monitors against: the mean of each variable, the sample
/// covariance matrix (denominator <c>M − 1</c>, <c>p</c> rows of <c>p</c>) and the number
/// <see cref="M"/> of observations they were estimated from, which sets the limit. It is the
/// <see cref="HotellingChartResult.Estimates"/> of a Phase I chart.
/// </summary>
public sealed record HotellingEstimates(
    IReadOnlyList<double> Mean,
    IReadOnlyList<IReadOnlyList<double>> Covariance,
    int M);

/// <summary>
/// A Hotelling T² chart for individual observations: <c>T²</c> of each observation (in the order
/// given) against one upper limit <see cref="Ucl"/> (the lower limit is 0), the positions that
/// exceed it, and the <see cref="Estimates"/> the statistics are measured against.
/// </summary>
public sealed record HotellingChartResult(
    IReadOnlyList<double> T2,
    double Ucl,
    IReadOnlyList<int> OutOfControl,
    bool InControl,
    HotellingEstimates Estimates);

/// <summary>
/// What a Hotelling T² Phase II chart of subgroups monitors against: the mean of each variable,
/// the covariance pooled within the subgroups (the average of their sample covariances,
/// <c>p</c> rows of <c>p</c>), the number <see cref="M"/> of subgroups and their size
/// <see cref="N"/>. It is the <see cref="HotellingSubgroupChartResult.Estimates"/> of a subgroup
/// Phase I chart.
/// </summary>
public sealed record HotellingSubgroupEstimates(
    IReadOnlyList<double> Mean,
    IReadOnlyList<IReadOnlyList<double>> Covariance,
    int M,
    int N);

/// <summary>
/// A Hotelling T² chart of subgroups: <c>T² = n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)</c> of each subgroup mean
/// (in the order given) against one upper limit <see cref="Ucl"/> (the lower limit is 0), the
/// positions that exceed it, and the <see cref="Estimates"/> the statistics are measured against.
/// </summary>
public sealed record HotellingSubgroupChartResult(
    IReadOnlyList<double> T2,
    double Ucl,
    IReadOnlyList<int> OutOfControl,
    bool InControl,
    HotellingSubgroupEstimates Estimates);

/// <summary>
/// Which variable moved after a Hotelling T² signal: what each variable contributes to the
/// <c>T²</c> of one observation (<see cref="T2"/>), one entry per variable in the order of the
/// observation. A ranking to read, <b>not a test</b>: the entries do not add up to <see cref="T2"/>
/// and have no limit, and with strongly correlated variables one that did not move still gets a
/// large <see cref="DropOne"/> (the others predict it) — read it next to <see cref="Unconditional"/>.
/// </summary>
/// <param name="T2">The <c>T²</c> of the observation (<c>n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)</c> for a subgroup mean).</param>
/// <param name="DropOne"><c>T²</c> minus the <c>T²</c> of the other variables: the squared deviation of the
/// variable from what the others predict, <c>Z²</c>. Not shares of <see cref="T2"/>.</param>
/// <param name="Z">That deviation in standard deviations of the variable given the others, signed: positive when
/// the variable is above what the others predict.</param>
/// <param name="Unconditional">The variable on its own: its squared standardised distance from its mean,
/// whatever the others did.</param>
public sealed record HotellingContributionsResult(
    double T2,
    IReadOnlyList<double> DropOne,
    IReadOnlyList<double> Z,
    IReadOnlyList<double> Unconditional);

// ── Attributes charts ──

/// <summary>
/// A point on an attributes chart with its own limits. <see cref="Z"/> is the point in its
/// own standard errors (every limit is ±3 on that scale); <c>null</c> on charts whose limits
/// do not vary.
/// </summary>
public sealed record AttributeChartPoint(
    int Index, double Value, double Ucl, double Cl, double Lcl, bool OutOfControl, double? Z);

/// <summary>P chart. <see cref="PBar"/> is the centre line used.</summary>
public sealed record PChartResult(double PBar, IReadOnlyList<AttributeChartPoint> Points, bool InControl);

/// <summary>
/// Short-run attributes chart (standardized P or U): each point against the centre of its own
/// group. <see cref="Groups"/> holds the group of each sample; <see cref="GroupCenters"/> the centre
/// line used for each group (<c>null</c> for a group no sample names); <see cref="GroupEstimated"/> whether it was
/// estimated from these samples; <see cref="Phi"/> the factor
/// every standard error is scaled by (1 without a correction). Every point carries its
/// own group's <c>Cl</c> and limits, and <c>Z</c> on the scale where every limit is ±3.
/// </summary>
public sealed record ShortRunAttributeChartResult(
    IReadOnlyList<int> Groups,
    IReadOnlyList<double?> GroupCenters,
    IReadOnlyList<bool> GroupEstimated,
    double Phi,
    IReadOnlyList<AttributeChartPoint> Points,
    bool InControl);

/// <summary>Laney P′ chart. <see cref="PBar"/> and <see cref="Phi"/> are the values used.</summary>
public sealed record LaneyPChartResult(double PBar, double Phi, IReadOnlyList<AttributeChartPoint> Points);

/// <summary>
/// The Laney P′ standard of a fixed set of items: <see cref="PBar"/> and <see cref="Phi"/> are the
/// <c>pBar</c> and <c>phi</c> of <see cref="AnalyticsClient.LaneyPChart"/> for later rounds of the set.
/// </summary>
public sealed record LaneyPStandardResult(double PBar, double Phi);

/// <summary>A chart with one set of limits for every point: NP and C charts.</summary>
public sealed record FixedLimitChartResult(
    double Cl, double Ucl, double Lcl, IReadOnlyList<AttributeChartPoint> Points, bool InControl);

/// <summary>U chart. <see cref="UBar"/> is the centre line used.</summary>
public sealed record UChartResult(double UBar, IReadOnlyList<AttributeChartPoint> Points, bool InControl);

/// <summary>Laney U′ chart. <see cref="UBar"/> and <see cref="Phi"/> are the values used.</summary>
public sealed record LaneyUChartResult(double UBar, double Phi, IReadOnlyList<AttributeChartPoint> Points);

/// <summary>A point on a rare-event (G or T) chart.</summary>
public sealed record RareEventChartPoint(
    int Index, double Value, double Ucl, double Cl, double Lcl, bool OutOfControl);

/// <summary>G chart: conforming counts between events.</summary>
public sealed record GChartResult(double GBar, IReadOnlyList<RareEventChartPoint> Points);

/// <summary>T chart: times between events.</summary>
public sealed record TChartResult(double TBar, IReadOnlyList<RareEventChartPoint> Points);

// ── Capability ──

/// <summary>Which sigma the short-term indices were computed from.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<SigmaSource>))]
public enum SigmaSource
{
    /// <summary>The <c>sigmaWithin</c> the caller supplied; short-term indices are present.</summary>
    [JsonStringEnumMemberName("within")] Within,
    /// <summary>No within-subgroup sigma was supplied; short-term indices are <c>null</c>.</summary>
    [JsonStringEnumMemberName("overall")] Overall,
}

/// <summary>
/// Capability indices. Short-term indices (<see cref="Cp"/>, <see cref="Cpk"/>, <see cref="Cpu"/>,
/// <see cref="Cpl"/>) use the within-subgroup sigma and are <c>null</c> without one; an index
/// the given limits do not define is <c>null</c>.
/// </summary>
public sealed record CapabilityResult(
    double Mean,
    SigmaSource SigmaSource,
    double? StdDevWithin,
    double StdDevOverall,
    double? Cp, double? Cpk, double? Cpu, double? Cpl,
    double? Pp, double? Ppk, double? Ppu, double? Ppl,
    double? Cpm,
    CapabilityIntervals Intervals);

/// <summary>A two-sided confidence interval.</summary>
public sealed record ConfidenceInterval(double Lower, double Upper);

/// <summary>
/// Confidence intervals of the capability indices at <see cref="Confidence"/>: Cp/Pp from the
/// chi-square distribution of the variance, Cpk/Ppk by Bissell's approximation. <c>null</c> where
/// the index is, and for <see cref="Cp"/>/<see cref="Cpk"/> unless the within sigma's degrees of
/// freedom were given. A one-sided 95 % lower bound is the <c>Lower</c> at confidence 0.90.
/// </summary>
public sealed record CapabilityIntervals(
    double Confidence,
    ConfidenceInterval? Cp, ConfidenceInterval? Cpk,
    ConfidenceInterval? Pp, ConfidenceInterval? Ppk);

/// <summary>Percentile (ISO 22514-2) capability for non-normal data.</summary>
public sealed record PercentileCapabilityResult(
    double? CpStar, double? CpkStar, double? CpuStar, double? CplStar,
    double Median, double PercentileLower, double PercentileUpper,
    DistributionFamily Distribution, IReadOnlyDictionary<string, double> Parameters,
    GoodnessOfFit GoodnessOfFit);

/// <summary>
/// Whether a fitted family describes the data: the Anderson-Darling statistic A² against the
/// fit, and its parametric-bootstrap p-value from <see cref="Replicates"/> samples drawn from the
/// fit and refitted (<c>null</c> when no replicates were asked for). A small p-value says the
/// family does not describe the data — and then neither do quantiles read from it.
/// </summary>
public sealed record GoodnessOfFit(double Statistic, double? PValue, int Replicates);

/// <summary>
/// <see cref="AnalyticsClient.GoodnessOfFit"/>: the family fitted, its parameters, and the
/// Anderson-Darling test of the fit (statistic A², parametric-bootstrap p-value).
/// </summary>
public sealed record GoodnessOfFitResult(
    DistributionFamily Distribution, IReadOnlyDictionary<string, double> Parameters,
    double Statistic, double PValue, int Replicates);

/// <summary>
/// A continuous distribution family, by the names the engine uses: the families
/// <see cref="AnalyticsClient.FitBest"/> fits and a percentile capability's quantiles come from.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<DistributionFamily>))]
public enum DistributionFamily
{
    /// <summary>Normal (<c>mu</c>, <c>sigma</c>).</summary>
    [JsonStringEnumMemberName("Normal")] Normal,
    /// <summary>Log-normal (<c>mu</c>, <c>sigma</c> of the log); positive data.</summary>
    [JsonStringEnumMemberName("LogNormal")] LogNormal,
    /// <summary>Two-parameter Weibull (<c>shape</c>, <c>scale</c>); positive data.</summary>
    [JsonStringEnumMemberName("Weibull")] Weibull,
    /// <summary>Gamma (<c>alpha</c>, rate <c>beta</c>); positive data.</summary>
    [JsonStringEnumMemberName("Gamma")] Gamma,
    /// <summary>Exponential (<c>lambda</c>); positive data.</summary>
    [JsonStringEnumMemberName("Exponential")] Exponential,
    /// <summary>Beta (<c>alpha</c>, <c>beta</c>); data within (0, 1).</summary>
    [JsonStringEnumMemberName("Beta")] Beta,
}

/// <summary>
/// Capability on the Box-Cox transformed scale. <see cref="LambdaAtBound"/> says the
/// likelihood's best λ lies at the edge of the searched range.
/// </summary>
public sealed record BoxCoxCapabilityResult(
    double Lambda, bool LambdaAtBound,
    double? Cp, double? Cpk, double? Cpu, double? Cpl,
    double? Pp, double? Ppk, double? Ppu, double? Ppl,
    double? Cpm);

// ── MSA ──

/// <summary>AIAG verdict on a measurement system's %GRR.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<GageStatus>))]
public enum GageStatus
{
    /// <summary>%GRR ≤ 10 %.</summary>
    Acceptable,
    /// <summary>10 % &lt; %GRR ≤ 30 %.</summary>
    Marginal,
    /// <summary>%GRR &gt; 30 %.</summary>
    Unacceptable,
}

/// <summary>Centre line and limits of one of the Average &amp; Range method's charts.</summary>
public sealed record GageChartLimits(double Center, double Ucl, double Lcl);

/// <summary>Gage R&amp;R by the Average &amp; Range method, with the range and average charts it reads.</summary>
public sealed record GageRRResult(
    GageChartLimits RangeChart,
    GageChartLimits AverageChart,
    double Ev, double Av, double Grr, double Pv, double Tv,
    double PercentEv, double PercentAv, double PercentGrr, double PercentPv,
    double? PercentTolerance,
    int Ndc,
    GageStatus Status);

/// <summary>One row of a Gage R&amp;R ANOVA table. F and p are <c>null</c> on the rows that have none.</summary>
public sealed record AnovaTableRow(string Source, double Df, double Ss, double Ms, double? FValue, double? PValue);

/// <summary>Variance components of a Gage R&amp;R ANOVA.</summary>
public sealed record VarianceComponents(
    double Part, double Operator, double Interaction,
    double Repeatability, double Reproducibility, double Total);

/// <summary>Gage R&amp;R by the ANOVA method.</summary>
public sealed record GageRRAnovaResult(
    IReadOnlyList<AnovaTableRow> AnovaTable,
    VarianceComponents VarianceComponents,
    double Ev, double Av, double Grr, double Pv, double Tv,
    double PercentGrr,
    double? PercentTolerance,
    int Ndc,
    GageStatus Status,
    bool InteractionSignificant,
    bool InteractionPooled);

// ── Reliability ──

/// <summary>Weibull maximum-likelihood fit.</summary>
/// <param name="Shape">Shape β.</param>
/// <param name="Scale">Scale η (characteristic life).</param>
/// <param name="LogLikelihood">Log-likelihood at the fit.</param>
/// <param name="Iterations">Newton-Raphson iterations.</param>
/// <param name="BLife">The B-life at each requested fraction failed.</param>
/// <param name="Intervals">Shape, scale and B-life intervals.</param>
/// <param name="Covariance">Asymptotic covariance of (shape, scale) — rows and columns shape,
/// scale; the inverse observed Fisher information. Reliability intervals are made from it.</param>
public sealed record WeibullMleResult(double Shape, double Scale, double LogLikelihood, int Iterations,
    IReadOnlyList<double> BLife, WeibullIntervals Intervals, IReadOnlyList<IReadOnlyList<double>> Covariance);

/// <summary>How the intervals of a Weibull MLE are made.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<WeibullIntervalMethod>))]
public enum WeibullIntervalMethod
{
    /// <summary>Normal on the log scale from the observed Fisher information.</summary>
    [JsonStringEnumMemberName("wald")] Wald,
    /// <summary>The profile-likelihood interval: every value within χ²₁/2 of the maximum.</summary>
    [JsonStringEnumMemberName("likelihood_ratio")] LikelihoodRatio,
}

/// <summary>
/// Two-sided intervals of a Weibull MLE at <see cref="Confidence"/>, made by <see cref="Method"/>.
/// </summary>
public sealed record WeibullIntervals(double Confidence, WeibullIntervalMethod Method, ConfidenceInterval Shape,
    ConfidenceInterval Scale, IReadOnlyList<ConfidenceInterval> BLife);

/// <summary>Weibull median-rank-regression fit.</summary>
public sealed record WeibullMrrResult(double Shape, double Scale, double RSquared);

/// <summary>The Kaplan-Meier survival curve of right-censored times.</summary>
/// <param name="Failures">How many units failed.</param>
/// <param name="Suspensions">How many units were suspended.</param>
/// <param name="Confidence">The level of every interval.</param>
/// <param name="Points">The steps of the curve, one per distinct failure time: 1 before the
/// first, constant between two. Empty when nothing failed.</param>
/// <param name="Median">The first time the curve is at or below one half; <c>null</c> when it
/// stays above.</param>
/// <param name="MedianInterval">Limits of the median (Brookmeyer-Crowley).</param>
/// <param name="RestrictedMean">The mean of the times cut at an end.</param>
public sealed record KaplanMeierResult(int Failures, int Suspensions, double Confidence,
    IReadOnlyList<SurvivalPoint> Points, double? Median, MedianInterval MedianInterval, RestrictedMean RestrictedMean);

/// <summary>A step of a survival curve: one distinct failure time.</summary>
/// <param name="Time">The failure time.</param>
/// <param name="AtRisk">Units still watched just before it.</param>
/// <param name="Failures">Units that failed at it.</param>
/// <param name="Survival">Estimated share of units that last longer.</param>
/// <param name="StdError">Greenwood's standard error; <c>null</c> where the curve has reached 0.</param>
/// <param name="Interval">Pointwise limits of the curve; <c>null</c> where it has reached 0.</param>
public sealed record SurvivalPoint(double Time, int AtRisk, int Failures, double Survival, double? StdError,
    ConfidenceInterval? Interval);

/// <summary>The cumulative incidence of causes that exclude one another.</summary>
/// <param name="Suspensions">Units no cause had taken when their watch ended.</param>
/// <param name="Confidence">The level of every interval.</param>
/// <param name="LongestTime">The longest time watched: the curves are known up to here.</param>
/// <param name="Causes">Every cause that took a unit, sorted by name.</param>
public sealed record CumulativeIncidenceResult(int Suspensions, double Confidence, double LongestTime,
    IReadOnlyList<CauseIncidence> Causes);

/// <summary>The cumulative incidence of one cause.</summary>
/// <param name="Cause">Its name.</param>
/// <param name="Events">How many units it took.</param>
/// <param name="Points">Its steps, one per distinct time of its events: 0 before the first,
/// constant between two.</param>
public sealed record CauseIncidence(string Cause, int Events, IReadOnlyList<IncidencePoint> Points);

/// <summary>A step of a cause's cumulative incidence.</summary>
/// <param name="Time">The time.</param>
/// <param name="AtRisk">Units still watched just before it.</param>
/// <param name="Events">Units the cause took at it.</param>
/// <param name="Incidence">Estimated share of all units that the cause has taken by then.</param>
/// <param name="StdError">Its standard error; <c>null</c> once the cause has taken every unit.</param>
/// <param name="Interval">Pointwise limits; <c>null</c> as <paramref name="StdError"/>.</param>
public sealed record IncidencePoint(double Time, int AtRisk, int Events, double Incidence, double? StdError,
    ConfidenceInterval? Interval);

/// <summary>Limits of a median survival time; <c>null</c> where that limit of the curve does not
/// get down to one half — no <see cref="Upper"/>: the data puts no bound on it.</summary>
public sealed record MedianInterval(double? Lower, double? Upper);

/// <summary>The mean of the times cut at <see cref="Until"/>: the area under the curve up to there.
/// <see cref="StdError"/> and <see cref="Interval"/> are <c>null</c> when nothing failed by then.</summary>
public sealed record RestrictedMean(double Until, double Mean, double? StdError, ConfidenceInterval? Interval);

/// <summary>
/// Reliability metrics of a Weibull. <see cref="Reliability"/> and <see cref="HazardRate"/> are
/// aligned with the requested times, <see cref="BLife"/> with the requested fractions failed.
/// </summary>
public sealed record WeibullReliabilityResult(
    double Mtbf, IReadOnlyList<double> Reliability, IReadOnlyList<double> HazardRate, IReadOnlyList<double> BLife,
    WeibullReliabilityIntervals? Intervals);

/// <summary>
/// Two-sided intervals at <see cref="Confidence"/>, aligned with
/// <see cref="WeibullReliabilityResult.Reliability"/> and <see cref="WeibullReliabilityResult.BLife"/>:
/// the delta method on ln(−ln R) and ln tₚ, so the limits stay inside (0, 1) and above 0.
/// </summary>
public sealed record WeibullReliabilityIntervals(
    double Confidence, IReadOnlyList<ConfidenceInterval> Reliability, IReadOnlyList<ConfidenceInterval> BLife);

// ── Event-time trend ──

/// <summary>Which way an event rate is moving.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<TrendDirection>))]
public enum TrendDirection
{
    /// <summary>Events are coming more often.</summary>
    [JsonStringEnumMemberName("increasing")] Increasing,
    /// <summary>Events are coming less often.</summary>
    [JsonStringEnumMemberName("decreasing")] Decreasing,
    /// <summary>No direction in the statistic.</summary>
    [JsonStringEnumMemberName("flat")] Flat,
}

/// <summary>
/// A trend test of event times. <see cref="PValue"/> is two-sided; <see cref="EventsUsed"/> is
/// how many events entered the statistic; <see cref="Df"/> is the χ² degrees of freedom where
/// the test has them (MIL-HDBK-189), <c>null</c> otherwise (Laplace).
/// </summary>
public sealed record TrendTestResult(
    double Statistic, double PValue, TrendDirection Direction, int EventsUsed, double? Df);

/// <summary>
/// Power-law process (Crow-AMSAA) fit: expected events by t are λ·t^β, so β &lt; 1 means a
/// decreasing rate and β &gt; 1 an increasing one.
/// </summary>
public sealed record PowerLawFitResult(
    double Beta, double BetaUnbiased, double Lambda, double IntensityAtEnd, double End, int Events);

// ── Cumulative counters ──

/// <summary>What explains an increment of a cumulative counter.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<IncrementKind>))]
public enum IncrementKind
{
    /// <summary>The value did not fall.</summary>
    [JsonStringEnumMemberName("normal")] Normal,
    /// <summary>A declared reset or replacement lies between the readings.</summary>
    [JsonStringEnumMemberName("declared")] Declared,
    /// <summary>The value fell and the register's modulus explains it.</summary>
    [JsonStringEnumMemberName("wrap")] Wrap,
    /// <summary>The value fell and nothing given explains it; the increase is unknown.</summary>
    [JsonStringEnumMemberName("unexplained")] Unexplained,
}

/// <summary>
/// How much a cumulative counter advanced between two neighbouring readings, at
/// <c>Start</c> and <c>End</c>. <c>Increase</c> is <c>null</c> when <c>Kind</c> is
/// <see cref="IncrementKind.Unexplained"/>.
/// </summary>
public sealed record CounterIncrement(double Start, double End, double? Increase, IncrementKind Kind);

/// <summary>
/// The increments that end in one interval [<c>Start</c>, <c>End</c>): the sum of the known
/// increases, the number of pairs, and how many of them are unexplained.
/// </summary>
public sealed record CounterTotal(double Start, double End, double Increase, int Pairs, int Unexplained);

/// <summary>
/// A stretch in which a counter that usually advances did not, and the step after it.
/// <c>First</c> is the position of the first pair without an increase, <c>Pairs</c> how many in a
/// row had none, <c>Start</c> and <c>End</c> the times it stood still between. <c>Missing</c> is what
/// the counter usually advances in that time, <c>Excess</c> how much more than usual it advanced in
/// the next pair (<c>null</c> without one, or when its increase is unknown), <c>Spread</c> how much
/// an advance over that time usually varies, and <c>Score</c> the smaller of <c>Missing</c> and
/// <c>Excess</c> in units of <c>Spread</c> (<c>null</c> without an <c>Excess</c> or with a
/// <c>Spread</c> of 0).
/// </summary>
public sealed record CounterStall(int First, int Pairs, double Start, double End,
    double Missing, double? Excess, double Spread, double? Score);

/// <summary>
/// A ratio and its interval. <c>Estimate</c> is <c>null</c> when it divides by 0; <c>Lower</c> is 0
/// and <c>Upper</c> is <c>null</c> where the data put no bound on that side.
/// </summary>
public sealed record RatioEstimate(double? Estimate, double Lower, double? Upper);

/// <summary>A difference of two proportions and its interval.</summary>
public sealed record DifferenceEstimate(double Estimate, double Lower, double Upper);

/// <summary>
/// How much the proportion of the first column of <c>[[a, b], [c, d]]</c> differs between the rows:
/// <c>Risk1</c> is <c>a / (a + b)</c>, <c>Risk2</c> <c>c / (c + d)</c>, <c>RelativeRisk</c> their
/// ratio, <c>OddsRatio</c> <c>(a d) / (b c)</c> and <c>RiskDifference</c> <c>Risk1 - Risk2</c>.
/// </summary>
public sealed record TwoByTwoEffectsResult(double Risk1, double Risk2, RatioEstimate RelativeRisk,
    RatioEstimate OddsRatio, DifferenceEstimate RiskDifference);

/// <summary>
/// A reset or replacement of a counter, declared by the caller: when it happened, the
/// register's value right after it (<c>Start</c>), and the old register's last value when it
/// was read (<c>Last</c>) — without it, what the counter advanced before the change is not
/// counted.
/// </summary>
public sealed record CounterDiscontinuity(double Time, double Start, double? Last = null);

// ── Hypothesis tests ──

/// <summary>A test statistic, its degrees of freedom (0 where the test has none) and its p value.</summary>
public sealed record TestResult(double Statistic, double Df, double PValue);

/// <summary>
/// A two one-sided tests (TOST) equivalence test: the observed difference and its standard
/// error, the statistic and p value of each one-sided test (<c>Lower</c> against a difference
/// of at most the lower margin, <c>Upper</c> against one of at least the upper margin), the
/// p value of the procedure (the larger of the two), the 1 − 2α confidence interval of the
/// difference and whether equivalence is declared at α.
/// </summary>
public sealed record EquivalenceResult(
    double Estimate,
    double StdError,
    double Df,
    double TLower,
    double TUpper,
    double PLower,
    double PUpper,
    double PValue,
    double CiLower,
    double CiUpper,
    bool Equivalent);

/// <summary>Whether a tolerance interval has two ends or one.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<Sided>))]
public enum Sided
{
    /// <summary>The symmetric interval <c>mean ± k·s</c> that holds at least the coverage of the population.</summary>
    [JsonStringEnumMemberName("two_sided")] TwoSided,
    /// <summary>One bound: at least the coverage of the population lies above <c>Lower</c>, or below
    /// <c>Upper</c>. A statement uses one of them, not the pair.</summary>
    [JsonStringEnumMemberName("one_sided")] OneSided,
}

/// <summary>
/// A normal tolerance interval <c>Mean ± K·StdDev</c>: the sample mean and standard deviation
/// (divisor <c>n − 1</c>), the number of observations, the tolerance factor <c>K</c> of that
/// size, coverage, confidence and sidedness, and both bounds. A one-sided statement uses one of
/// <c>Lower</c> and <c>Upper</c>.
/// </summary>
public sealed record ToleranceIntervalResult(double Mean, double StdDev, int N, double K, double Lower, double Upper);

/// <summary>
/// A Type 1 gage study: the mean, standard deviation and <c>Bias</c> (<c>mean − reference</c>) of
/// repeated measurements of one reference part, the <c>StudyVariation</c> (<c>sigma_multiple · s</c>),
/// the capability indices <c>Cg</c> (repeatability against the tolerance band) and <c>Cgk</c> (the
/// same with the bias; zero or negative when the bias alone fills the band), the two percentages
/// of the tolerance, and the one-sample t test of <c>bias = 0</c> (signed <c>TStatistic</c>,
/// <c>Df</c>, two-sided <c>PValue</c>). <c>PercentVarRepeatabilityAndBias</c> is <c>null</c> when
/// <c>Cgk</c> is not positive.
/// </summary>
public sealed record Type1GageResult(
    int N,
    double Mean,
    double StdDev,
    double Bias,
    double StudyVariation,
    double Cg,
    double Cgk,
    double PercentVarRepeatability,
    double? PercentVarRepeatabilityAndBias,
    double TStatistic,
    double Df,
    double PValue);

/// <summary>Shapiro-Wilk W and its p value.</summary>
public sealed record ShapiroWilkResult(double W, double PValue);

/// <summary>Anderson-Darling A², the small-sample A²* the p value uses, and the p value.</summary>
public sealed record AndersonDarlingResult(double Statistic, double StatisticModified, double PValue);

/// <summary>One significance level of an ADF test.</summary>
public sealed record AdfLevel(double Level, double CriticalValue, bool Rejected);

/// <summary>Augmented Dickey-Fuller test.</summary>
public sealed record AdfResult(double Statistic, int NLags, int NObs, IReadOnlyList<AdfLevel> Levels);

/// <summary>A kernel density estimate: the density at each evaluation point, and the bandwidth used.</summary>
public sealed record KdeResult(IReadOnlyList<double> X, IReadOnlyList<double> Density, double Bandwidth);

/// <summary>The rule a kernel density estimate picks its bandwidth by.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<BandwidthRule>))]
public enum BandwidthRule
{
    /// <summary>Silverman's rule of thumb, 0.9 · min(σ, IQR / 1.34) · n^−1/5 — robust to outliers.</summary>
    [JsonStringEnumMemberName("silverman")] Silverman,
    /// <summary>Scott's rule, 1.06 · σ · n^−1/5 — for roughly normal data.</summary>
    [JsonStringEnumMemberName("scott")] Scott,
}

/// <summary>Deterministic terms of an ADF regression.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<AdfModel>))]
public enum AdfModel
{
    /// <summary>An intercept (the usual choice).</summary>
    [JsonStringEnumMemberName("constant")] Constant,
    /// <summary>No deterministic terms.</summary>
    [JsonStringEnumMemberName("none")] None,
    /// <summary>An intercept and a linear trend.</summary>
    [JsonStringEnumMemberName("constant_trend")] ConstantTrend,
}

/// <summary>One significance level of a KPSS test: <see cref="Rejected"/> = stationarity rejected.</summary>
public sealed record KpssLevel(double Level, double CriticalValue, bool Rejected);

/// <summary>
/// KPSS stationarity test: the statistic, the truncation lag, the p-value interpolated in the
/// table of critical values (<see cref="PValueBound"/> says when it is the table's bound
/// instead), and the 1 %, 2.5 %, 5 % and 10 % levels.
/// </summary>
public sealed record KpssResult(
    double Statistic, int NLags, double PValue, KpssPValueBound PValueBound, IReadOnlyList<KpssLevel> Levels);

/// <summary>Where a KPSS p-value stands relative to its table.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<KpssPValueBound>))]
public enum KpssPValueBound
{
    /// <summary>Interpolated between 0.01 and 0.10.</summary>
    [JsonStringEnumMemberName("interpolated")] Interpolated,
    /// <summary>Beyond the 1 % critical value: the p-value is at most 0.01.</summary>
    [JsonStringEnumMemberName("at_most")] AtMost,
    /// <summary>Below the 10 % critical value: the p-value is at least 0.10.</summary>
    [JsonStringEnumMemberName("at_least")] AtLeast,
}

/// <summary>What the KPSS null says the series is stationary around.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<KpssModel>))]
public enum KpssModel
{
    /// <summary>A constant level.</summary>
    [JsonStringEnumMemberName("level")] Level,
    /// <summary>A linear trend.</summary>
    [JsonStringEnumMemberName("trend")] Trend,
}

/// <summary>How the KPSS long-run variance's truncation lag is chosen.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<KpssLagRule>))]
public enum KpssLagRule
{
    /// <summary>Hobijn, Franses &amp; Ooms (1998), from the residuals' autocovariances.</summary>
    [JsonStringEnumMemberName("hobijn")] Hobijn,
    /// <summary>Schwert (1989): ⌈12·(n/100)^¼⌉.</summary>
    [JsonStringEnumMemberName("schwert")] Schwert,
}

/// <summary>Mann-Kendall trend test with Kendall's τ and Sen's slope.</summary>
public sealed record MannKendallResult(
    long SStatistic, double Variance, double ZStatistic, double PValue, double KendallTau, double SenSlope);

/// <summary>One-way ANOVA.</summary>
public sealed record AnovaResult(
    double FStatistic, int DfBetween, int DfWithin, double PValue, double SsBetween, double SsWithin);

// ── Detection ──

/// <summary>Cost a PELT segment is scored by.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<PeltCost>))]
public enum PeltCost
{
    /// <summary>Squared error: a change in the mean.</summary>
    [JsonStringEnumMemberName("l2")] L2,
    /// <summary>Gaussian likelihood: a change in the mean or the variance.</summary>
    [JsonStringEnumMemberName("normal")] Normal,
}

/// <summary>PELT changepoints (the first index of each new segment).</summary>
public sealed record ChangepointResult(IReadOnlyList<int> Changepoints, int NSegments);

/// <summary>A side of the target: the one a CUSUM or EWMA chart watches, or the one it signalled on.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<ShiftSide>))]
public enum ShiftSide
{
    /// <summary>Either way. On a signal: both CUSUM sums are past the limit, after a large excursion each way.</summary>
    [JsonStringEnumMemberName("both")] Both,
    /// <summary>Above the target.</summary>
    [JsonStringEnumMemberName("upper")] Upper,
    /// <summary>Below the target.</summary>
    [JsonStringEnumMemberName("lower")] Lower,
}

/// <summary>What a CUSUM or EWMA chart does after a signal.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<AfterSignal>))]
public enum AfterSignal
{
    /// <summary>The statistic carries on: every point past the limit signals, which can outlast the shift.</summary>
    [JsonStringEnumMemberName("continue")] Continue,
    /// <summary>The chart starts over: each signal is one alarm, and a shift that persists signals again later.</summary>
    [JsonStringEnumMemberName("restart")] Restart,
}

/// <summary>A CUSUM point, on the standardized scale. <see cref="SignalSide"/> is <c>null</c> without a signal.</summary>
public sealed record CusumPoint(int Index, double SUpper, double SLower, bool Signal, ShiftSide? SignalSide);

/// <summary>CUSUM chart. <see cref="H"/> is the decision interval used, in sigmas.</summary>
public sealed record CusumResult(
    double H, IReadOnlyList<CusumPoint> Points, IReadOnlyList<int> SignalIndices, bool InControl);

/// <summary>An EWMA point with its exact limits. <see cref="SignalSide"/> is <c>null</c> without a signal.</summary>
public sealed record EwmaPoint(int Index, double Ewma, double Ucl, double Lcl, bool Signal, ShiftSide? SignalSide);

/// <summary>EWMA chart.</summary>
public sealed record EwmaResult(IReadOnlyList<EwmaPoint> Points, IReadOnlyList<int> SignalIndices, bool InControl);

/// <summary>A period that passed the periodogram threshold and the ACF check.</summary>
public sealed record PeriodCandidate(int Period, double Acf, int Bin, double Power, double PowerShare);

/// <summary>
/// Sample autocorrelation for lags 0 to the largest asked (<see cref="Acf"/>[0] is 1), the 95 %
/// white-noise threshold z / √n, and the 95 % Bartlett limits for lags 1 onward
/// (<see cref="BartlettLimits"/>[k − 1] for lag k: zero autocorrelation beyond lag k − 1).
/// </summary>
public sealed record AcfResult(
    IReadOnlyList<double> Acf, double ConfidenceThreshold, IReadOnlyList<double> BartlettLimits);

/// <summary>Sample partial autocorrelation for lags 1 to the largest asked, and the 95 %
/// threshold z / √n.</summary>
public sealed record PacfResult(IReadOnlyList<double> Pacf, double ConfidenceThreshold);

/// <summary>Dominant period of a series; <see cref="Period"/> is <c>null</c> when none is found, and
/// <see cref="PowerThreshold"/> is <c>null</c> when nothing is left after linear detrending (a straight line).</summary>
public sealed record PeriodResult(
    int? Period, IReadOnlyList<PeriodCandidate> Candidates, int N, double AcfThreshold, double? PowerThreshold);

/// <summary>A point scored by spectral residual, with its expected value and band.</summary>
public sealed record SpectralResidualPoint(
    int Index, double Value, double Saliency, double Score, double Expected,
    double Lower, double Upper, bool IsAnomaly, bool NearEdge);

/// <summary>Spectral residual scores; <see cref="Anomalies"/> lists the flagged indices.</summary>
public sealed record SpectralResidualResult(IReadOnlyList<SpectralResidualPoint> Points, IReadOnlyList<int> Anomalies);

/// <summary>
/// STL decomposition: <c>data[i] = Trend[i] + Seasonal[i] + Residual[i]</c>; <see cref="Weights"/>
/// are the last pass's robustness weights (all 1 without the outer loop, near 0 for an outlier);
/// the strengths are <c>max(0, 1 − Var(R)/Var(C + R))</c> of trend and seasonality; and the
/// spans are those used.
/// </summary>
public sealed record StlResult(
    IReadOnlyList<double> Trend, IReadOnlyList<double> Seasonal, IReadOnlyList<double> Residual,
    IReadOnlyList<double> Weights, double TrendStrength, double SeasonalStrength,
    int Period, int SeasonalSpan, int TrendSpan, int LowPassSpan);

// ── Correlation, regression, distributions ──

/// <summary>Exponential smoothing method.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<SmoothingMethod>))]
public enum SmoothingMethod
{
    /// <summary>Level only (simple exponential smoothing).</summary>
    [JsonStringEnumMemberName("simple")] Simple,
    /// <summary>Level and trend (Holt's linear method).</summary>
    [JsonStringEnumMemberName("holt")] Holt,
    /// <summary>Level, trend and season (Holt-Winters).</summary>
    [JsonStringEnumMemberName("holt_winters")] HoltWinters,
    /// <summary>The form that suits the data, chosen by AICc, its initial states estimated with its constants.</summary>
    [JsonStringEnumMemberName("ets")] Ets,
}

/// <summary>The trend of an <see cref="SmoothingMethod.Ets"/> form.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<SmoothingTrend>))]
public enum SmoothingTrend
{
    /// <summary>The level wanders, with no direction.</summary>
    [JsonStringEnumMemberName("none")] None,
    /// <summary>The forecasts go on by the last slope.</summary>
    [JsonStringEnumMemberName("additive")] Additive,
    /// <summary>The slope fades, and the forecasts level off.</summary>
    [JsonStringEnumMemberName("damped")] Damped,
}

/// <summary>
/// The form <see cref="SmoothingMethod.Ets"/> chose: its trend, whether it has a season of the period
/// given, and its small-sample Akaike criterion, the smallest of the forms weighed.
/// </summary>
public sealed record SmoothingForm(SmoothingTrend Trend, bool Seasonal, double Aicc);

/// <summary>What a <see cref="Crossing"/> follows to its level.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<PassageOf>))]
public enum PassageOf
{
    /// <summary>The series itself: when a reading first is at the level.</summary>
    [JsonStringEnumMemberName("value")] Value,
    /// <summary>The total from now on: when the steps add up to the level.</summary>
    [JsonStringEnumMemberName("total")] Total,
}

/// <summary>How a Holt-Winters season combines with level and trend.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<Seasonality>))]
public enum Seasonality
{
    /// <summary>Added to level and trend.</summary>
    [JsonStringEnumMemberName("additive")] Additive,
    /// <summary>Multiplies level and trend (positive data).</summary>
    [JsonStringEnumMemberName("multiplicative")] Multiplicative,
}

/// <summary>
/// Smoothed components, one value per observation; <see cref="Trend"/> is <c>null</c> for
/// <see cref="SmoothingMethod.Simple"/>, <see cref="Seasonal"/> unless
/// <see cref="SmoothingMethod.HoltWinters"/>, and each for an <see cref="SmoothingMethod.Ets"/> form without it.
/// </summary>
public sealed record SmoothingComponents(
    IReadOnlyList<double> Level, IReadOnlyList<double>? Trend, IReadOnlyList<double>? Seasonal);

/// <summary>
/// A forecast <see cref="Step"/> periods after the last observation, with its prediction
/// interval — <c>null</c> for multiplicative seasonality, which has no closed form — and the
/// forecast of the total over steps 1 to <see cref="Step"/>.
/// </summary>
public sealed record SmoothingForecast(int Step, double Mean, ConfidenceInterval? Prediction, CumulativeForecast Cumulative);

/// <summary>
/// The forecast of a total over the first steps, with its interval at the same level — from the
/// covariances of the step errors, not the sum of the steps' intervals (<c>null</c> when the step's
/// <see cref="SmoothingForecast.Prediction"/> is).
/// </summary>
public sealed record CumulativeForecast(double Mean, ConfidenceInterval? Prediction);

/// <summary>
/// When the series or its total (<see cref="Of"/>) first reaches <see cref="Threshold"/>, over <see cref="Paths"/> simulated
/// futures of the fitted model: the share that reach it within the horizon and the quantiles of the time.
/// </summary>
public sealed record FirstPassage(PassageOf Of, double Threshold, double Probability, int Paths, IReadOnlyList<PassageQuantile> Quantiles);

/// <summary>
/// The time (steps after the last observation, interpolated within the step) by which a share
/// <see cref="Q"/> of the futures reach the level; <c>null</c> when fewer than that share do within the horizon.
/// </summary>
public sealed record PassageQuantile(double Q, double? Time);

/// <summary>
/// A level for <see cref="AnalyticsClient.ExponentialSmoothing"/> to follow the series itself or its total to
/// (<see cref="Of"/>): reached from the side the last observation is on, a total from 0 (so not 0); the quantiles of the time
/// (each in (0, 1]; <c>null</c> takes 0.1, 0.5, 0.9), the futures simulated (1 to 1 000 000;
/// <c>null</c> takes 10 000) and their seed (<c>null</c> takes 0).
/// </summary>
public sealed record Crossing(PassageOf Of, double Threshold, IReadOnlyList<double>? Quantiles = null, int? Paths = null, long? Seed = null);

/// <summary>
/// Exponential smoothing: the constants used (<c>null</c> where the method has none) and the
/// names of those <see cref="Estimated"/>, the components, one-step fitted values and residuals (<c>null</c>
/// where the fitted value is the initialisation), <see cref="Sigma"/> the root mean squared
/// one-step error, and the forecasts with prediction intervals at <see cref="Level"/>.
/// <see cref="Phi"/> is what a step keeps of a damped slope; <see cref="Form"/> is <c>null</c> unless
/// the method is <see cref="SmoothingMethod.Ets"/>.
/// </summary>
public sealed record ExponentialSmoothingResult(
    double Alpha, double? Beta, double? Gamma, double? Phi, IReadOnlyList<string> Estimated, SmoothingForm? Form,
    SmoothingComponents Components, IReadOnlyList<double> Fitted, IReadOnlyList<double?> Residuals,
    double Sigma, double Level, IReadOnlyList<SmoothingForecast> Forecasts, FirstPassage? FirstPassage);

/// <summary>Correlation coefficient.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<CorrelationMethod>))]
public enum CorrelationMethod
{
    /// <summary>Pearson's r.</summary>
    [JsonStringEnumMemberName("pearson")] Pearson,
    /// <summary>Spearman's ρ.</summary>
    [JsonStringEnumMemberName("spearman")] Spearman,
    /// <summary>Kendall's τ-b.</summary>
    [JsonStringEnumMemberName("kendall")] Kendall,
}

/// <summary>Correlation matrix: <c>Matrix[i][j]</c> is the correlation of variables i and j.</summary>
public sealed record CorrelationMatrixResult(IReadOnlyList<IReadOnlyList<double>> Matrix);

/// <summary>
/// A regression's prediction at a new point: the fitted mean <see cref="Fit"/>, its standard
/// error <see cref="SeFit"/>, the confidence interval of the mean response and the prediction
/// interval of a new observation (Student's t on the residual degrees of freedom).
/// </summary>
public sealed record RegressionPrediction(
    double Fit, double SeFit, ConfidenceInterval Confidence, ConfidenceInterval Prediction);

/// <summary>
/// Simple linear regression. A t or F with no finite value (an exact fit) is <c>null</c>.
/// <see cref="Predictions"/> has one entry per requested x, at <see cref="Level"/>.
/// </summary>
public sealed record RegressionResult(
    double Slope, double Intercept,
    double RSquared, double AdjustedRSquared,
    double SlopeSe, double InterceptSe,
    double? SlopeT, double? InterceptT,
    double SlopeP, double InterceptP,
    double ResidualSe,
    double? FStatistic,
    [property: JsonPropertyName("f_p_value")] double FPValue,
    IReadOnlyList<double> Residuals,
    IReadOnlyList<double> Fitted,
    double InterceptSlopeCovariance,
    double Level,
    IReadOnlyList<RegressionPrediction> Predictions);

/// <summary>
/// Multiple linear regression. <see cref="Coefficients"/> start with the intercept;
/// <c>Covariance[i][j]</c> is the covariance of coefficients i and j; a t or F with no finite
/// value (an exact fit) is <c>null</c>, as is the VIF of a predictor the others determine
/// exactly. <see cref="Predictions"/> has one entry per requested point, at
/// <see cref="Level"/>.
/// </summary>
public sealed record MultipleRegressionResult(
    IReadOnlyList<double> Coefficients,
    IReadOnlyList<double> StdErrors,
    IReadOnlyList<double?> TStatistics,
    IReadOnlyList<double> PValues,
    double RSquared, double AdjustedRSquared,
    double? FStatistic,
    [property: JsonPropertyName("f_p_value")] double FPValue,
    double ResidualSe,
    int DfResidual,
    IReadOnlyList<double> Residuals,
    IReadOnlyList<double> Fitted,
    IReadOnlyList<double?> Vif,
    IReadOnlyList<IReadOnlyList<double>> Covariance,
    double Level,
    IReadOnlyList<RegressionPrediction> Predictions);

/// <summary>
/// Error measures of predictions against observations (errors are observed − predicted):
/// means over n, <see cref="Rmse"/> and <see cref="Nmbe"/> over n − <see cref="Parameters"/>;
/// <see cref="CvRmse"/> and <see cref="Nmbe"/> are fractions of the observations' mean,
/// <c>null</c> when that mean is 0.
/// </summary>
public sealed record PredictionErrorsResult(
    int N, double MeanError, double MeanAbsoluteError, double Rmse,
    double? CvRmse, double? Nmbe, int Parameters);

/// <summary>
/// One fitted continuous family: which one, its parameters by name, its log-likelihood, AIC
/// and BIC, and the Anderson-Darling statistic A² against it (smaller is closer; whether the
/// family fits at all is <see cref="AnalyticsClient.GoodnessOfFit"/>'s p-value).
/// <see cref="Distribution"/> can be passed back to
/// <see cref="AnalyticsClient.PercentileCapability"/> as is.
/// </summary>
public sealed record DistributionFit(
    DistributionFamily Distribution, IReadOnlyDictionary<string, double> Parameters,
    double LogLikelihood, double Aic, double Bic, double AndersonDarling);

// ── Code catalog ──

/// <summary>A refusal reason: the <c>code</c> an exception's <c>ErrorCode</c> carries and the
/// error body fields that can stand beside it.</summary>
/// <param name="Code">The stable reason, e.g. <c>insufficient_data</c>.</param>
/// <param name="Fields">The error body's fields beside it (<c>parameter</c>, <c>min</c>, …).</param>
public sealed record RefusalCode(string Code, IReadOnlyList<string> Fields);

/// <summary>A violation a checker reports: its <c>code</c>, the fields beside it, and the
/// engine operations that report it.</summary>
/// <param name="Code">The stable reason.</param>
/// <param name="Fields">The violation's fields beside <c>code</c>, in wire names.</param>
/// <param name="Checkers">The engine operations reporting it, by their engine names.</param>
public sealed record ViolationCode(string Code, IReadOnlyList<string> Fields, IReadOnlyList<string> Checkers);

/// <summary>Every code the engine can answer with besides a result — the same catalog the
/// WebAssembly package's <c>codes()</c> returns.</summary>
/// <param name="Refusals">Each refusal reason.</param>
/// <param name="Violations">Each checker violation (none in this package).</param>
public sealed record Codes(IReadOnlyList<RefusalCode> Refusals, IReadOnlyList<ViolationCode> Violations);

// ── Bodies that carry one value ──

internal sealed record ValueBody(double Value);

internal sealed record ValuesBody(IReadOnlyList<double> Values);
