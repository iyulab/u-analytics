using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization.Metadata;
using UAnalytics.Interop;

namespace UAnalytics;

/// <summary>
/// Calls into the u-analytics native engine. Each call is one request in and one
/// result or <see cref="AnalyticsException"/> out; the instance holds no
/// state between calls and no native resources, so disposing it releases nothing;
/// it is <see cref="IDisposable"/> so it can sit in a <c>using</c> block.
/// </summary>
public sealed class AnalyticsClient : IDisposable
{
    private bool _disposed;

    /// <summary>Sees each raw response body before it is read — the contract tests compare
    /// the two.</summary>
    internal Action<string>? ResponseObserver { get; set; }

    /// <summary>
    /// Sees each request body as it is sent, with the entry point it goes to — the contract
    /// tests check every key and name in it against the ones the engine reads.
    /// </summary>
    internal Action<string, string>? RequestObserver { get; set; }

    /// <summary>
    /// The version of the native engine — the u-analytics Rust crate the package
    /// carries — not the UAnalytics package version.
    /// </summary>
    public string GetVersion()
    {
        var ptr = NativeInterop.uanalytics_version();
        var version = Marshal.PtrToStringUTF8(ptr) ?? "unknown";
        NativeInterop.uanalytics_free_string(ptr);
        return version;
    }

    /// <summary>
    /// Every refusal <see cref="AnalyticsException.ErrorCode"/> the engine and this client
    /// raise, with the fields beside each — built from the table the refusals are made from,
    /// so a caller that translates codes can check its list against the engine's. This package
    /// has no checker: <see cref="Codes.Violations"/> is empty.
    /// </summary>
    public Codes GetCodes()
    {
        var ptr = NativeInterop.uanalytics_codes();
        string body;
        try
        {
            body = Marshal.PtrToStringUTF8(ptr)
                ?? throw new InvalidOperationException("The native engine returned no code catalog.");
        }
        finally
        {
            NativeInterop.uanalytics_free_string(ptr);
        }
        ResponseObserver?.Invoke(body);
        return JsonSerializer.Deserialize(body, AnalyticsJson.Default.Codes)
            ?? throw new InvalidOperationException("The native engine returned no code catalog.");
    }

    // ── SPC ──

    /// <summary>
    /// X-bar/R chart. Returns the same JSON the WASM binding does:
    /// <c>xbar_cl</c>/<c>xbar_ucl</c>/<c>xbar_lcl</c>, <c>r_cl</c>/<c>r_ucl</c>/<c>r_lcl</c>,
    /// <c>sigma_hat</c>, per-point <c>xbar_points</c>/<c>r_points</c> (each with
    /// <c>index</c>, <c>value</c>, <c>violations</c>) and <c>in_control</c>.
    /// <paramref name="rules"/> names the run tests to apply, in the vocabulary
    /// <c>violations</c> reports; <c>null</c> applies <see cref="RunRuleSet.Shewhart"/> (the
    /// 3-sigma test alone), an empty array the control limits only. A named set is the
    /// <see cref="XbarRChart(double[][], RunRuleSet, double?)"/> overload.
    /// <paramref name="sigma"/> is the within sigma fixed by an earlier (Phase I) study (ISO 7870-2
    /// §7.5), greater than 0: the X̄ chart's centre line is still the grand mean of
    /// <paramref name="subgroups"/>, its limits are <c>CL ± 3σ/√n</c>, and the R chart is that of
    /// <paramref name="sigma"/> rather than of the subgroups' spread; <see cref="XbarRChartResult.SigmaHat"/>
    /// is then <paramref name="sigma"/> and <see cref="XbarRChartResult.SigmaHatDf"/> is <c>null</c>.
    /// <c>null</c>: estimated from the subgroups. <c>XbarSChart</c> and <c>ImrChart</c> take it the same way.
    /// </summary>
    public XbarRChartResult XbarRChart(double[][] subgroups, IReadOnlyList<RunRule>? rules = null, double? sigma = null)
        => Call(NativeInterop.uanalytics_xbar_r_chart, AnalyticsJson.Default.XbarRChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>X-bar/R chart applying a named set of run tests.</summary>
    public XbarRChartResult XbarRChart(double[][] subgroups, RunRuleSet rules, double? sigma = null)
        => Call(NativeInterop.uanalytics_xbar_r_chart, AnalyticsJson.Default.XbarRChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>
    /// P chart. Each sample is <c>[defectives, sampleSize]</c> -- the order the
    /// chart's own <c>add_sample</c> takes, and the order the WASM binding uses.
    /// Returns <c>p_bar</c> (the centre line used), per-point <c>points</c>
    /// (<c>index</c>, <c>value</c>, <c>ucl</c>, <c>cl</c>, <c>lcl</c>, <c>out_of_control</c>,
    /// and <c>z</c> -- the point in its own standard errors, on which every limit is ±3,
    /// so <see cref="RunRules"/> with limits (3, 0, −3) applies zone tests when sizes vary)
    /// and <c>in_control</c>. A sample with more defectives than its size, or a size of
    /// zero, is rejected by its row (<see cref="AnalyticsException.Index"/>) rather than dropped.
    /// </summary>
    /// <param name="samples"><c>[defectives, sampleSize]</c> pairs.</param>
    /// <param name="pBar">A known centre line from a Phase I study (Phase II): every limit
    /// uses it with each sample's own size instead of re-estimating p-bar from
    /// <paramref name="samples"/>. Strictly between 0 and 1.</param>
    public PChartResult PChart(ulong[][] samples, double? pBar = null)
        => Call(NativeInterop.uanalytics_p_chart, AnalyticsJson.Default.PChartResult,
            ("samples", Request.Counts(samples)), ("p_bar", Request.Num("p_bar", pBar)));

    /// <summary>
    /// Laney P' chart for over- or under-dispersed proportions. Same
    /// <c>[defectives, sampleSize]</c> samples as <see cref="PChart"/>; at least three
    /// when p-bar and phi are estimated, one when they are given.
    /// Returns <c>p_bar</c>, <c>phi</c> (the values used) and per-point <c>points</c>
    /// (with <c>z</c>, as for <see cref="PChart"/>).
    /// </summary>
    /// <param name="samples"><c>[defectives, sampleSize]</c> pairs.</param>
    /// <param name="pBar">Phase I p-bar; given together with <paramref name="phi"/> or not
    /// at all.</param>
    /// <param name="phi">Phase I sigma-inflation factor (≥ 0); given together with
    /// <paramref name="pBar"/>.</param>
    public LaneyPChartResult LaneyPChart(ulong[][] samples, double? pBar = null, double? phi = null)
        => Call(NativeInterop.uanalytics_laney_p_chart, AnalyticsJson.Default.LaneyPChartResult,
            ("samples", Request.Counts(samples)), ("p_bar", Request.Num("p_bar", pBar)),
            ("phi", Request.Num("phi", phi)));

    /// <summary>
    /// The Laney P' standard of a fixed set of items inspected again and again, to chart later rounds
    /// of the same set with <see cref="LaneyPChart"/>. The items do not vary between rounds, so a round's
    /// proportion varies less than a binomial one and <c>phi</c> is below 1. A cause that shakes a
    /// whole round together is not in it; the <c>phi</c> <see cref="LaneyPChart"/> estimates from the
    /// rounds is then the larger one, and the one to use.
    /// </summary>
    /// <param name="items"><c>[timesDefective, timesInspected]</c> of each item over the Phase I rounds,
    /// each inspected at least twice.</param>
    public LaneyPStandardResult LaneyPStandardFromItems(ulong[][] items)
        => Call(NativeInterop.uanalytics_laney_p_standard_from_items, AnalyticsJson.Default.LaneyPStandardResult,
            ("items", Request.Counts(items)));

    /// <summary>
    /// NP chart: defectives per subgroup when every subgroup has the same
    /// <paramref name="sampleSize"/>. Returns <c>cl</c>, <c>ucl</c>, <c>lcl</c>,
    /// per-point <c>points</c> and <c>in_control</c>.
    /// </summary>
    public FixedLimitChartResult NpChart(ulong[] defectives, ulong sampleSize)
        => Call(NativeInterop.uanalytics_np_chart, AnalyticsJson.Default.FixedLimitChartResult,
            ("defectives", Request.Counts(defectives)), ("sample_size", JsonValue.Create(sampleSize)));

    /// <summary>
    /// C chart: defects per inspection unit of one size. Returns <c>cl</c>, <c>ucl</c>,
    /// <c>lcl</c>, per-point <c>points</c> and <c>in_control</c>.
    /// </summary>
    public FixedLimitChartResult CChart(ulong[] defects)
        => Call(NativeInterop.uanalytics_c_chart, AnalyticsJson.Default.FixedLimitChartResult,
            ("defects", Request.Counts(defects)));

    /// <summary>
    /// U chart: defects per unit when the quantity inspected varies. Each sample is
    /// <c>[defects, units]</c> (<c>units</c> may be fractional, and must be positive).
    /// Returns <c>u_bar</c>, per-point <c>points</c> (with <c>z</c>) and <c>in_control</c>.
    /// </summary>
    /// <param name="samples"><c>[defects, units]</c> pairs.</param>
    /// <param name="uBar">A known centre line from a Phase I study (Phase II); positive.</param>
    public UChartResult UChart(double[][] samples, double? uBar = null)
        => Call(NativeInterop.uanalytics_u_chart, AnalyticsJson.Default.UChartResult,
            ("samples", Request.Rows("samples", samples)), ("u_bar", Request.Num("u_bar", uBar)));

    /// <summary>
    /// Laney U' chart for over- or under-dispersed rates. Same samples as
    /// <see cref="UChart"/>; at least three when u-bar and phi are estimated.
    /// Returns <c>u_bar</c>, <c>phi</c> and per-point <c>points</c> (with <c>z</c>).
    /// </summary>
    /// <param name="samples"><c>[defects, units]</c> pairs.</param>
    /// <param name="uBar">Phase I u-bar; given together with <paramref name="phi"/> or not
    /// at all.</param>
    /// <param name="phi">Phase I sigma-inflation factor (&#8805; 0); given together with
    /// <paramref name="uBar"/>.</param>
    public LaneyUChartResult LaneyUChart(double[][] samples, double? uBar = null, double? phi = null)
        => Call(NativeInterop.uanalytics_laney_u_chart, AnalyticsJson.Default.LaneyUChartResult,
            ("samples", Request.Rows("samples", samples)), ("u_bar", Request.Num("u_bar", uBar)),
            ("phi", Request.Num("phi", phi)));

    /// <summary>
    /// G chart for rare events: conforming counts between events (at least three,
    /// each &#8805; 0). Returns <c>g_bar</c> and per-point <c>points</c>.
    /// </summary>
    public GChartResult GChart(double[] gaps)
        => Call(NativeInterop.uanalytics_g_chart, AnalyticsJson.Default.GChartResult,
            ("gaps", Request.Nums("gaps", gaps)));

    /// <summary>
    /// T chart for rare events: times between events (at least three, each &gt; 0).
    /// Returns <c>t_bar</c> and per-point <c>points</c>.
    /// </summary>
    public TChartResult TChart(double[] times)
        => Call(NativeInterop.uanalytics_t_chart, AnalyticsJson.Default.TChartResult,
            ("times", Request.Nums("times", times)));

    /// <summary>
    /// X-bar/S chart. Same request and response shape as <see cref="XbarRChart"/> with
    /// <c>s_*</c> limits in place of <c>r_*</c>; the usual choice once subgroups exceed about
    /// ten values. Returns <c>sigma_hat</c> (<c>S-bar / c4</c>).
    /// </summary>
    public XbarSChartResult XbarSChart(double[][] subgroups, IReadOnlyList<RunRule>? rules = null, double? sigma = null)
        => Call(NativeInterop.uanalytics_xbar_s_chart, AnalyticsJson.Default.XbarSChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>X-bar/S chart applying a named set of run tests.</summary>
    public XbarSChartResult XbarSChart(double[][] subgroups, RunRuleSet rules, double? sigma = null)
        => Call(NativeInterop.uanalytics_xbar_s_chart, AnalyticsJson.Default.XbarSChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>
    /// Individual / Moving-Range chart for a series of single observations. Returns
    /// <c>sigma_hat</c> (<c>MR-bar / d2(2)</c>) -- pass it as <c>sigmaWithin</c> to
    /// <see cref="ProcessCapability"/> for individual data, which no longer estimates one itself.
    /// </summary>
    public ImrChartResult ImrChart(double[] values, IReadOnlyList<RunRule>? rules = null, double? sigma = null)
        => Call(NativeInterop.uanalytics_imr_chart, AnalyticsJson.Default.ImrChartResult,
            ("values", Request.Nums("values", values)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>Individual / Moving-Range chart applying a named set of run tests.</summary>
    public ImrChartResult ImrChart(double[] values, RunRuleSet rules, double? sigma = null)
        => Call(NativeInterop.uanalytics_imr_chart, AnalyticsJson.Default.ImrChartResult,
            ("values", Request.Nums("values", values)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    // ── SPC: short-run charts (a process that runs in groups) ──

    /// <summary>
    /// Variable-aim ("deviation from nominal") short-run chart. A process that runs in groups --
    /// a part number, a recipe -- has an aim of its own for each; every observation is put on a
    /// scale common to all of them, <c>x − target</c>, and the deviations are charted on one
    /// individuals and moving-range chart centred at 0. The groups are assumed to vary alike
    /// (use <see cref="ShortRunStandardizedChart(double[], int[], double[], IReadOnlyList{RunRule}?, double?[])"/>
    /// when they do not). <paramref name="values"/> and <paramref name="targets"/> must be in one
    /// unit: the engine cannot tell.
    /// </summary>
    /// <param name="values">Observations in time order (at least two).</param>
    /// <param name="groups">The group of each observation: an index into <paramref name="targets"/>.</param>
    /// <param name="targets">The aim of each group.</param>
    /// <param name="rules">The run tests to apply; <c>null</c>: <see cref="RunRuleSet.Shewhart"/>.</param>
    /// <param name="sigma">The sigma of the deviations fixed by an earlier study (greater than 0);
    /// <c>null</c>: estimated from their moving ranges.</param>
    public ShortRunChartResult ShortRunDeviationChart(double[] values, int[] groups, double[] targets,
        IReadOnlyList<RunRule>? rules = null, double? sigma = null)
        => Call(NativeInterop.uanalytics_short_run_deviation_chart, AnalyticsJson.Default.ShortRunChartResult,
            ("values", Request.Nums("values", values)), ("groups", Request.Whole(groups)),
            ("targets", Request.Nums("targets", targets)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>Variable-aim short-run chart applying a named set of run tests.</summary>
    public ShortRunChartResult ShortRunDeviationChart(double[] values, int[] groups, double[] targets,
        RunRuleSet rules, double? sigma = null)
        => Call(NativeInterop.uanalytics_short_run_deviation_chart, AnalyticsJson.Default.ShortRunChartResult,
            ("values", Request.Nums("values", values)), ("groups", Request.Whole(groups)),
            ("targets", Request.Nums("targets", targets)), ("rules", Request.Rules(rules)),
            ("sigma", Request.Num("sigma", sigma)));

    /// <summary>
    /// Standardized (Z-MR) short-run chart: <c>(x − target) / spread</c> of each observation, on one
    /// individuals and moving-range chart centred at 0 with sigma 1 (the limits are ±3). A group's
    /// spread is given in <paramref name="spreads"/> or estimated from the moving ranges of that
    /// group's own successive observations -- a range across two groups is never used -- which needs
    /// at least 3 observations in the group (<c>insufficient_data</c>, the group as
    /// <see cref="AnalyticsException.Index"/>) and a group whose values are not all equal
    /// (<c>degenerate_data</c>).
    /// </summary>
    /// <param name="values">Observations in time order (at least two).</param>
    /// <param name="groups">The group of each observation: an index into <paramref name="targets"/>.</param>
    /// <param name="targets">The aim of each group.</param>
    /// <param name="rules">The run tests to apply; <c>null</c>: <see cref="RunRuleSet.Shewhart"/>.</param>
    /// <param name="spreads">The known spread (greater than 0) of each group, indexed like
    /// <paramref name="targets"/>, <c>null</c> for a group to estimate; <c>null</c>: every group is estimated.</param>
    public ShortRunChartResult ShortRunStandardizedChart(double[] values, int[] groups, double[] targets,
        IReadOnlyList<RunRule>? rules = null, double?[]? spreads = null)
        => Call(NativeInterop.uanalytics_short_run_standardized_chart, AnalyticsJson.Default.ShortRunChartResult,
            ("values", Request.Nums("values", values)), ("groups", Request.Whole(groups)),
            ("targets", Request.Nums("targets", targets)), ("rules", Request.Rules(rules)),
            ("spreads", Request.OptionalNums("spreads", spreads)));

    /// <summary>Standardized short-run chart applying a named set of run tests.</summary>
    public ShortRunChartResult ShortRunStandardizedChart(double[] values, int[] groups, double[] targets,
        RunRuleSet rules, double?[]? spreads = null)
        => Call(NativeInterop.uanalytics_short_run_standardized_chart, AnalyticsJson.Default.ShortRunChartResult,
            ("values", Request.Nums("values", values)), ("groups", Request.Whole(groups)),
            ("targets", Request.Nums("targets", targets)), ("rules", Request.Rules(rules)),
            ("spreads", Request.OptionalNums("spreads", spreads)));

    /// <summary>
    /// Standardized P short-run chart: each sample's proportion against the proportion defective of
    /// its own group, <c>z = (p − p̄ᵍ) / √(p̄ᵍ(1 − p̄ᵍ)/n)</c>. A centre is given in
    /// <paramref name="centers"/> or estimated as the group's total defectives over its total
    /// inspected (at least 2 samples per group).
    /// </summary>
    /// <param name="samples"><c>[defectives, sampleSize]</c> pairs, as for <see cref="PChart"/>.</param>
    /// <param name="groups">The group of each sample, an index into <paramref name="centers"/> when given.</param>
    /// <param name="centers">The known proportion of each group, strictly between 0 and 1, indexed by
    /// group, <c>null</c> for a group to estimate; <c>null</c>: every group is estimated.</param>
    /// <param name="phi">The factor every standard error is scaled by: a number of at least 0 from an
    /// earlier study, or <see cref="DispersionFactor.Estimated"/> for large samples whose limits are narrower
    /// than the ordinary wander of the process; <c>null</c>: 1, no correction.</param>
    public ShortRunAttributeChartResult ShortRunPChart(ulong[][] samples, int[] groups, double?[]? centers = null,
        DispersionFactor? phi = null)
        => Call(NativeInterop.uanalytics_short_run_p_chart, AnalyticsJson.Default.ShortRunAttributeChartResult,
            ("samples", Request.Counts(samples)), ("groups", Request.Whole(groups)),
            ("centers", Request.OptionalNums("centers", centers)), ("phi", phi?.ToJson()));

    /// <summary>
    /// Standardized U short-run chart: each sample's defect rate against the rate of its own group,
    /// <c>z = (u − ūᵍ) / √(ūᵍ/units)</c>. A centre is given in <paramref name="centers"/> or
    /// estimated as the group's total defects over its total units (at least 2 samples per group).
    /// </summary>
    /// <param name="samples"><c>[defects, units]</c> pairs, as for <see cref="UChart"/>.</param>
    /// <param name="groups">The group of each sample, an index into <paramref name="centers"/> when given.</param>
    /// <param name="centers">The known rate of each group (greater than 0), indexed by group, <c>null</c>
    /// for a group to estimate; <c>null</c>: every group is estimated.</param>
    /// <param name="phi">The factor every standard error is scaled by: a number of at least 0 from an
    /// earlier study, or <see cref="DispersionFactor.Estimated"/> for large samples whose limits are narrower
    /// than the ordinary wander of the process; <c>null</c>: 1, no correction.</param>
    public ShortRunAttributeChartResult ShortRunUChart(double[][] samples, int[] groups, double?[]? centers = null,
        DispersionFactor? phi = null)
        => Call(NativeInterop.uanalytics_short_run_u_chart, AnalyticsJson.Default.ShortRunAttributeChartResult,
            ("samples", Request.Rows("samples", samples)), ("groups", Request.Whole(groups)),
            ("centers", Request.OptionalNums("centers", centers)), ("phi", phi?.ToJson()));

    /// <summary>
    /// Applies the run tests to a series against one set of limits -- the engine the charts
    /// use, callable on its own. One point per value, in order, each with its
    /// <c>violations</c>.
    /// </summary>
    public IReadOnlyList<ChartPoint> RunRules(double[] values, double ucl, double cl, double lcl,
        IReadOnlyList<RunRule>? rules = null)
        => Call(NativeInterop.uanalytics_run_rules, AnalyticsJson.Default.IReadOnlyListChartPoint,
            ("values", Request.Nums("values", values)),
            ("limits", Request.Body(
                ("ucl", Request.Num("limits.ucl", ucl)),
                ("cl", Request.Num("limits.cl", cl)),
                ("lcl", Request.Num("limits.lcl", lcl)))),
            ("rules", Request.Rules(rules)));

    /// <summary>Applies a named set of run tests to a series against one set of limits.</summary>
    public IReadOnlyList<ChartPoint> RunRules(double[] values, double ucl, double cl, double lcl, RunRuleSet rules)
        => Call(NativeInterop.uanalytics_run_rules, AnalyticsJson.Default.IReadOnlyListChartPoint,
            ("values", Request.Nums("values", values)),
            ("limits", Request.Body(
                ("ucl", Request.Num("limits.ucl", ucl)),
                ("cl", Request.Num("limits.cl", cl)),
                ("lcl", Request.Num("limits.lcl", lcl)))),
            ("rules", Request.Rules(rules)));

    // ── Capability ──

    /// <summary>
    /// Capability indices. <paramref name="sigmaWithin"/> is the short-term sigma from a
    /// control chart (the <c>sigma_hat</c> that <see cref="XbarRChart"/> returns). Without it
    /// the short-term indices (<c>cp</c>, <c>cpk</c>, <c>cpu</c>, <c>cpl</c>) are <c>null</c> and
    /// <c>sigma_source</c> is <c>"overall"</c> -- a flat vector carries no subgroup structure to
    /// estimate one from, and this client no longer guesses one from the moving range.
    /// <see cref="CapabilityResult.Intervals"/> are two-sided at <paramref name="confidence"/>
    /// (default 0.95); the Cp/Cpk intervals need <paramref name="sigmaWithinDf"/>, the degrees of
    /// freedom of <paramref name="sigmaWithin"/>, which depend on how it was estimated.
    /// Same JSON as the WASM binding.
    /// </summary>
    public CapabilityResult ProcessCapability(double[] data, double? usl, double? lsl, double? target = null,
        double? sigmaWithin = null, double? sigmaWithinDf = null, double? confidence = null)
        => Call(NativeInterop.uanalytics_process_capability, AnalyticsJson.Default.CapabilityResult,
            ("data", Request.Nums("data", data)), ("usl", Request.Num("usl", usl)),
            ("lsl", Request.Num("lsl", lsl)), ("target", Request.Num("target", target)),
            ("sigma_within", Request.Num("sigma_within", sigmaWithin)),
            ("sigma_within_df", Request.Num("sigma_within_df", sigmaWithinDf)),
            ("confidence", Request.Num("confidence", confidence)));

    /// <summary>
    /// Percentile capability (ISO 22514-2) for non-normal data: the 0.135 % and 99.865 %
    /// quantiles and the median of a distribution fitted to <paramref name="data"/> (at least
    /// 20 values) stand in for μ ± 3σ and μ. The family is <paramref name="distribution"/>, or
    /// when it is null the one <see cref="FitBest"/> ranks first; the result names the family
    /// and its parameters, and carries the Anderson-Darling test of that family against the data
    /// (<see cref="GoodnessOfFit"/>, <paramref name="fitReplicates"/> bootstrap replicates,
    /// default 199, 0 for no p-value; drawn from <paramref name="seed"/>, default 0).
    /// </summary>
    public PercentileCapabilityResult PercentileCapability(double[] data, double? usl, double? lsl,
        DistributionFamily? distribution = null, int? fitReplicates = null, long? seed = null)
        => Call(NativeInterop.uanalytics_percentile_capability, AnalyticsJson.Default.PercentileCapabilityResult,
            ("data", Request.Nums("data", data)), ("usl", Request.Num("usl", usl)),
            ("lsl", Request.Num("lsl", lsl)),
            ("distribution", distribution is { } d
                ? Request.Option(d, AnalyticsJson.Default.DistributionFamily) : null),
            ("fit_replicates", fitReplicates is { } r ? JsonValue.Create(r) : null),
            ("seed", seed is { } s ? JsonValue.Create(s) : null));

    // ── MSA ──

    /// <summary>
    /// Gage R&amp;R by the Average &amp; Range method. <paramref name="measurements"/> is
    /// <c>[part][operator][trial]</c>; <paramref name="tolerance"/> (USL − LSL) adds
    /// <see cref="GageRRResult.PercentTolerance"/>.
    /// </summary>
    public GageRRResult GageRRXbarR(double[][][] measurements, double? tolerance = null)
        => Call(NativeInterop.uanalytics_gage_rr_xbar_r, AnalyticsJson.Default.GageRRResult,
            ("measurements", Request.Rows("measurements", measurements)),
            ("tolerance", Request.Num("tolerance", tolerance)));

    /// <summary>Gage R&amp;R by the ANOVA method; same input as <see
    /// cref="GageRRXbarR"/>.</summary>
    public GageRRAnovaResult GageRRAnova(double[][][] measurements, double? tolerance = null)
        => Call(NativeInterop.uanalytics_gage_rr_anova, AnalyticsJson.Default.GageRRAnovaResult,
            ("measurements", Request.Rows("measurements", measurements)),
            ("tolerance", Request.Num("tolerance", tolerance)));

    // ── Weibull ──

    /// <summary>
    /// Weibull maximum-likelihood fit of <paramref name="failureTimes"/> (each finite and &gt; 0,
    /// at least 2). <paramref name="suspensionTimes"/> are right-censored units — still running,
    /// or removed unfailed, at that time; leaving them out biases the scale low. Returns
    /// <c>shape</c>, <c>scale</c>, <c>log_likelihood</c>, <c>iterations</c> and the shape and
    /// scale <see cref="WeibullMleResult.Intervals"/> at <paramref name="confidence"/> (default 0.95)
    /// by <paramref name="method"/>: <see cref="WeibullIntervalMethod.Wald"/>, or
    /// <see cref="WeibullIntervalMethod.LikelihoodRatio"/> — the profile-likelihood interval,
    /// nearer its level with few failures. <paramref name="fractionsFailed"/> (each in (0, 1);
    /// 0.1 is B10) adds <see cref="WeibullMleResult.BLife"/> and their intervals by the same method.
    /// </summary>
    public WeibullMleResult WeibullMle(double[] failureTimes, double[]? suspensionTimes = null, double? confidence = null,
        WeibullIntervalMethod method = WeibullIntervalMethod.Wald, double[]? fractionsFailed = null)
        => Call(NativeInterop.uanalytics_weibull_mle, AnalyticsJson.Default.WeibullMleResult,
            ("failure_times", Request.Nums("failure_times", failureTimes)),
            ("suspension_times", suspensionTimes is null ? null : Request.Nums("suspension_times", suspensionTimes)),
            ("confidence", Request.Num("confidence", confidence)),
            ("method", Request.Option(method, AnalyticsJson.Default.WeibullIntervalMethod)),
            ("fractions_failed", fractionsFailed is null ? null : Request.Nums("fractions_failed", fractionsFailed)));

    /// <summary>
    /// Weibull median-rank-regression fit (Bernard's ranks). <paramref name="suspensionTimes"/>
    /// are right-censored units: they move the ranks of the failures after them (Johnson's
    /// adjusted ranks). Returns <c>shape</c>, <c>scale</c>, <c>r_squared</c>.
    /// </summary>
    public WeibullMrrResult WeibullMrr(double[] failureTimes, double[]? suspensionTimes = null)
        => Call(NativeInterop.uanalytics_weibull_mrr, AnalyticsJson.Default.WeibullMrrResult,
            ("failure_times", Request.Nums("failure_times", failureTimes)),
            ("suspension_times", suspensionTimes is null ? null : Request.Nums("suspension_times", suspensionTimes)));

    /// <summary>
    /// The Kaplan-Meier survival curve: the share of units that last longer than each time, no
    /// distribution assumed. <paramref name="suspensionTimes"/> are right-censored units — still
    /// running, or removed unfailed, at that time; all times are finite and &gt;= 0, and one list
    /// may be empty. A failure and a suspension at the same time: the failure is counted first.
    /// Every interval is at <paramref name="confidence"/> (default 0.95).
    /// <paramref name="until"/> is the end of <see cref="KaplanMeierResult.RestrictedMean"/>
    /// (default: the longest time given); past the longest time it is refused unless every unit
    /// had failed by then. To compare groups, give them the same <paramref name="until"/>.
    /// </summary>
    public KaplanMeierResult KaplanMeier(double[] failureTimes, double[]? suspensionTimes = null, double? confidence = null,
        double? until = null)
        => Call(NativeInterop.uanalytics_kaplan_meier, AnalyticsJson.Default.KaplanMeierResult,
            ("failure_times", Request.Nums("failure_times", failureTimes)),
            ("suspension_times", suspensionTimes is null ? null : Request.Nums("suspension_times", suspensionTimes)),
            ("confidence", Request.Num("confidence", confidence)),
            ("until", Request.Num("until", until)));

    /// <summary>
    /// The share of all units that each of several causes has taken by each time, where the first
    /// to come rules out the others (competing risks; Aalen-Johansen).
    /// <paramref name="causes"/>[i] is what unit i left by at <paramref name="times"/>[i] (finite,
    /// &gt;= 0), <c>null</c> when it was still there. At any time the shares add up to the share
    /// that has left at all; giving <see cref="KaplanMeier"/> the units another cause took as
    /// suspensions overstates the share instead. Every interval is at
    /// <paramref name="confidence"/> (default 0.95).
    /// </summary>
    public CumulativeIncidenceResult CumulativeIncidence(double[] times, IReadOnlyList<string?> causes, double? confidence = null)
        => Call(NativeInterop.uanalytics_cumulative_incidence, AnalyticsJson.Default.CumulativeIncidenceResult,
            ("times", Request.Nums("times", times)),
            ("causes", Request.Names(causes)),
            ("confidence", Request.Num("confidence", confidence)));

    /// <summary>
    /// Reliability metrics of a Weibull: <c>mtbf</c>, and arrays aligned with the inputs —
    /// <c>reliability</c> and <c>hazard_rate</c> at each of <paramref name="times"/>,
    /// <c>b_life</c> at each of <paramref name="fractionsFailed"/> (0.1 is B10; the time to
    /// reliability p is the B-life at 1 − p). With the <paramref name="covariance"/> of an
    /// estimated shape and scale (<see cref="WeibullMleResult.Covariance"/>) the result carries
    /// <see cref="WeibullReliabilityResult.Intervals"/> at <paramref name="confidence"/>
    /// (default 0.95); <paramref name="confidence"/> without a covariance is refused.
    /// </summary>
    public WeibullReliabilityResult WeibullReliability(double shape, double scale, double[]? times = null,
        double[]? fractionsFailed = null, double[][]? covariance = null, double? confidence = null)
        => Call(NativeInterop.uanalytics_weibull_reliability, AnalyticsJson.Default.WeibullReliabilityResult,
            ("shape", Request.Num("shape", shape)), ("scale", Request.Num("scale", scale)),
            ("times", Request.Nums("times", times ?? [])),
            ("fractions_failed", Request.Nums("fractions_failed", fractionsFailed ?? [])),
            ("covariance", covariance is null ? null : Request.Rows("covariance", covariance)),
            ("confidence", Request.Num("confidence", confidence)));

    /// <summary>
    /// Reliability metrics of a Weibull MLE <paramref name="fit"/>, with intervals from its
    /// covariance at <paramref name="confidence"/> (default 0.95) — the same as passing the
    /// fit's shape, scale and <see cref="WeibullMleResult.Covariance"/>.
    /// </summary>
    public WeibullReliabilityResult WeibullReliability(WeibullMleResult fit, double[]? times = null,
        double[]? fractionsFailed = null, double? confidence = null)
        => WeibullReliability(fit.Shape, fit.Scale, times, fractionsFailed,
            [.. fit.Covariance.Select(row => row.ToArray())], confidence);

    // ── Non-normal capability and sigma level ──

    /// <summary>
    /// Process capability for non-normal data via a Box-Cox transformation of
    /// <paramref name="data"/> (each &gt; 0, at least 4). <paramref name="lambdaRange"/> bounds
    /// the λ search (default [-5, 5]). Returns <c>lambda</c>, <c>lambda_at_bound</c> and the
    /// indices on the transformed scale (<c>null</c> where the limits do not define them).
    /// </summary>
    public BoxCoxCapabilityResult BoxCoxCapability(double[] data, double? usl = null, double? lsl = null,
        (double Min, double Max)? lambdaRange = null)
        => Call(NativeInterop.uanalytics_boxcox_capability, AnalyticsJson.Default.BoxCoxCapabilityResult,
            ("data", Request.Nums("data", data)), ("usl", Request.Num("usl", usl)),
            ("lsl", Request.Num("lsl", lsl)),
            ("lambda_range", lambdaRange is { } r ? Request.Nums("lambda_range", [r.Min, r.Max]) : null));

    /// <summary>Defect rate in PPM at a sigma level, with the conventional 1.5σ shift (6σ →
    /// 3.4 PPM).</summary>
    public double SigmaToPpm(double sigma)
        => Call(NativeInterop.uanalytics_sigma_to_ppm, AnalyticsJson.Default.ValueBody,
            ("sigma", Request.Num("sigma", sigma))).Value;

    /// <summary>Sigma level at a defect rate in PPM strictly inside (0, 1 000 000) — the
    /// inverse of <see cref="SigmaToPpm"/>.</summary>
    public double PpmToSigma(double ppm)
        => Call(NativeInterop.uanalytics_ppm_to_sigma, AnalyticsJson.Default.ValueBody,
            ("ppm", Request.Num("ppm", ppm))).Value;

    // ── Hypothesis tests (same results as the WASM binding) ──

    /// <summary>One-sample t test of <paramref name="data"/> against <paramref
    /// name="mu0"/>: <c>statistic</c>, <c>df</c>, <c>p_value</c>.</summary>
    public TestResult OneSampleTTest(double[] data, double mu0)
        => Call(NativeInterop.uanalytics_one_sample_t_test, AnalyticsJson.Default.TestResult,
            ("data", Request.Nums("data", data)), ("mu0", Request.Num("mu0", mu0)));

    /// <summary>Welch two-sample t test: <c>statistic</c>, <c>df</c>, <c>p_value</c>.</summary>
    public TestResult TwoSampleTTest(double[] a, double[] b)
        => Call(NativeInterop.uanalytics_two_sample_t_test, AnalyticsJson.Default.TestResult,
            ("a", Request.Nums("a", a)), ("b", Request.Nums("b", b)));

    /// <summary>Paired t test (same length): <c>statistic</c>, <c>df</c>, <c>p_value</c>.</summary>
    public TestResult PairedTTest(double[] x, double[] y)
        => Call(NativeInterop.uanalytics_paired_t_test, AnalyticsJson.Default.TestResult,
            ("x", Request.Nums("x", x)), ("y", Request.Nums("y", y)));

    /// <summary>Mann-Whitney U test: <c>statistic</c>, <c>df</c>, <c>p_value</c>.</summary>
    public TestResult MannWhitneyUTest(double[] a, double[] b)
        => Call(NativeInterop.uanalytics_mann_whitney_u_test, AnalyticsJson.Default.TestResult,
            ("a", Request.Nums("a", a)), ("b", Request.Nums("b", b)));

    /// <summary>Wilcoxon signed-rank test (pairs with x = y dropped): <c>statistic</c>,
    /// <c>df</c>, <c>p_value</c>.</summary>
    public TestResult WilcoxonSignedRankTest(double[] x, double[] y)
        => Call(NativeInterop.uanalytics_wilcoxon_signed_rank_test, AnalyticsJson.Default.TestResult,
            ("x", Request.Nums("x", x)), ("y", Request.Nums("y", y)));

    /// <summary>
    /// Equivalence of the mean of <paramref name="data"/> to <paramref name="target"/> by two
    /// one-sided tests (TOST, Schuirmann 1987): is the mean minus the target inside
    /// (<paramref name="low"/>, <paramref name="high"/>)? Equivalence is declared when both
    /// one-sided tests reject, that is when <c>PValue</c> — the larger of the two — is below
    /// <paramref name="alpha"/>, the same as the 1 − 2α interval lying inside the margins. At
    /// least 2 values, not all equal; <paramref name="low"/> &lt; <paramref name="high"/>;
    /// <paramref name="alpha"/> in (0, 0.5), <c>null</c>: 0.05.
    /// </summary>
    public EquivalenceResult TostOneSample(double[] data, double target, double low, double high, double? alpha = null)
        => Call(NativeInterop.uanalytics_tost_one_sample, AnalyticsJson.Default.EquivalenceResult,
            ("data", Request.Nums("data", data)), ("target", Request.Num("target", target)),
            ("low", Request.Num("low", low)), ("high", Request.Num("high", high)),
            ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Equivalence of paired data by TOST: is the mean of <c>x − y</c> inside
    /// (<paramref name="low"/>, <paramref name="high"/>)? The direction is <c>x − y</c>;
    /// <see cref="PairedTTest"/> works on <c>y − x</c>. Same length, at least 2 pairs whose
    /// differences are not all equal.
    /// </summary>
    public EquivalenceResult TostPaired(double[] x, double[] y, double low, double high, double? alpha = null)
        => Call(NativeInterop.uanalytics_tost_paired, AnalyticsJson.Default.EquivalenceResult,
            ("x", Request.Nums("x", x)), ("y", Request.Nums("y", y)),
            ("low", Request.Num("low", low)), ("high", Request.Num("high", high)),
            ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Equivalence of two independent means by TOST: is <c>mean(a) − mean(b)</c> inside
    /// (<paramref name="low"/>, <paramref name="high"/>)? Welch's standard error and degrees
    /// of freedom, or the pooled ones with <paramref name="equalVariance"/>. At least 2 values
    /// each, not all equal across both samples.
    /// </summary>
    public EquivalenceResult TostTwoSample(double[] a, double[] b, double low, double high, double? alpha = null,
        bool equalVariance = false)
        => Call(NativeInterop.uanalytics_tost_two_sample, AnalyticsJson.Default.EquivalenceResult,
            ("a", Request.Nums("a", a)), ("b", Request.Nums("b", b)),
            ("low", Request.Num("low", low)), ("high", Request.Num("high", high)),
            ("alpha", Request.Num("alpha", alpha)), ("equal_variance", JsonValue.Create(equalVariance)));

    /// <summary>
    /// The factor <c>k</c> of a normal tolerance interval <c>mean ± k·s</c>: the number of sample
    /// standard deviations either side of the mean that holds at least <paramref name="coverage"/>
    /// of the population with probability <paramref name="confidence"/>, for <paramref name="n"/>
    /// values. It is the root of the exact confidence equation, not an approximation, so it differs
    /// in the third or fourth digit from tables that print the Wald–Wolfowitz or Howe formula.
    /// <paramref name="n"/> is at least 2; <paramref name="coverage"/> and
    /// <paramref name="confidence"/> are in (0, 1), open at both ends.
    /// </summary>
    public double ToleranceFactor(int n, double coverage, double confidence, Sided sided)
        => Call(NativeInterop.uanalytics_tolerance_factor, AnalyticsJson.Default.ValueBody,
            ("n", JsonValue.Create(n)), ("coverage", Request.Num("coverage", coverage)),
            ("confidence", Request.Num("confidence", confidence)),
            ("sided", Request.Option(sided, AnalyticsJson.Default.Sided))).Value;

    /// <summary>
    /// The normal tolerance interval of <paramref name="data"/>: <c>mean ± k·s</c> with the factor of
    /// <see cref="ToleranceFactor"/> for the sample size — at least <paramref name="coverage"/> of the
    /// population lies inside, with probability <paramref name="confidence"/>. It speaks about
    /// individual values, where a confidence interval speaks about the mean, and it assumes the
    /// population is normal. A one-sided statement uses <b>one</b> of <c>Lower</c> and <c>Upper</c>.
    /// At least 2 values, not all equal.
    /// </summary>
    public ToleranceIntervalResult ToleranceInterval(double[] data, double coverage, double confidence, Sided sided)
        => Call(NativeInterop.uanalytics_tolerance_interval, AnalyticsJson.Default.ToleranceIntervalResult,
            ("data", Request.Nums("data", data)), ("coverage", Request.Num("coverage", coverage)),
            ("confidence", Request.Num("confidence", confidence)),
            ("sided", Request.Option(sided, AnalyticsJson.Default.Sided)));

    /// <summary>
    /// Hotelling T² chart for individual observations of correlated variables, Phase I: <c>T²</c> of
    /// every row of <paramref name="data"/> (one row per observation, <c>p</c> columns) against its
    /// own mean and covariance, with the exact upper control limit
    /// <c>(m − 1)²/m · B⁻¹(1 − α; p/2, (m − p − 1)/2)</c> (Tracy, Young and Mason 1992 — the estimates
    /// come from the same <c>m</c> rows, so the limit is a scaled Beta quantile, valid for small
    /// samples). A row that signals is a candidate for removal: remove the ones with a known cause and
    /// run it again, then take <see cref="HotellingChartResult.Estimates"/> to
    /// <see cref="HotellingPhaseII"/>. At least <c>p + 2</c> rows; <paramref name="alpha"/> is the
    /// false-alarm probability per point in (0, 1), <c>null</c>: 0.0027 (the 3-sigma rate). Assumes
    /// independent, multivariate normal observations.
    /// </summary>
    public HotellingChartResult HotellingPhaseI(double[][] data, double? alpha = null)
        => Call(NativeInterop.uanalytics_hotelling_phase_i, AnalyticsJson.Default.HotellingChartResult,
            ("data", Request.Rows("data", data)), ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Hotelling T² chart, Phase II: <c>T²</c> of new <paramref name="observations"/> against the mean
    /// and covariance of the in-control process (<paramref name="reference"/> — the
    /// <see cref="HotellingChartResult.Estimates"/> of a Phase I chart after the signals with a known
    /// cause were removed) with the exact upper control limit
    /// <c>p(m + 1)(m − 1)/(m(m − p)) · F⁻¹(1 − α; p, m − p)</c>. <c>reference.M</c> is at least
    /// <c>p + 1</c>. The observations may be empty: the limit alone.
    /// </summary>
    public HotellingChartResult HotellingPhaseII(double[][] observations, HotellingEstimates reference,
        double? alpha = null)
        => Call(NativeInterop.uanalytics_hotelling_phase_ii, AnalyticsJson.Default.HotellingChartResult,
            ("observations", Request.Rows("observations", observations)),
            ("reference", new JsonObject
            {
                ["mean"] = Request.Nums("reference.mean", reference.Mean),
                ["covariance"] = Request.Rows("reference.covariance", reference.Covariance),
                ["m"] = JsonValue.Create(reference.M),
            }),
            ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Hotelling T² chart for subgroups, Phase I: <c>T² = n (x̄ − x̿)ᵀ S⁻¹ (x̄ − x̿)</c> of every
    /// subgroup mean, with <c>S</c> the average of the within-subgroup covariance matrices — so
    /// variation between subgroups is not part of it and a drifting mean signals — against
    /// <c>p(m − 1)(n − 1)/(mn − m − p + 1) · F⁻¹(1 − α; p, mn − m − p + 1)</c> (Alt 1985).
    /// <paramref name="subgroups"/> are <c>m</c> subgroups of <c>n ≥ 2</c> rows of <c>p</c> variables,
    /// every subgroup the same size, at least <c>m + p</c> rows in all. Take
    /// <see cref="HotellingSubgroupChartResult.Estimates"/> to <see cref="HotellingSubgroupPhaseII"/>
    /// after removing the signals with a known cause. <paramref name="alpha"/>: <c>null</c> is 0.0027.
    /// </summary>
    public HotellingSubgroupChartResult HotellingSubgroupPhaseI(double[][][] subgroups, double? alpha = null)
        => Call(NativeInterop.uanalytics_hotelling_subgroup_phase_i, AnalyticsJson.Default.HotellingSubgroupChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)), ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Hotelling T² chart for subgroups, Phase II: new <paramref name="subgroups"/> of
    /// <c>reference.N</c> rows against <paramref name="reference"/> (the
    /// <see cref="HotellingSubgroupChartResult.Estimates"/> of a Phase I chart) with the limit
    /// <c>p(m + 1)(n − 1)/(mn − m − p + 1) · F⁻¹(1 − α; p, mn − m − p + 1)</c>. May be empty: the limit alone.
    /// </summary>
    public HotellingSubgroupChartResult HotellingSubgroupPhaseII(double[][][] subgroups,
        HotellingSubgroupEstimates reference, double? alpha = null)
        => Call(NativeInterop.uanalytics_hotelling_subgroup_phase_ii, AnalyticsJson.Default.HotellingSubgroupChartResult,
            ("subgroups", Request.Rows("subgroups", subgroups)),
            ("reference", new JsonObject
            {
                ["mean"] = Request.Nums("reference.mean", reference.Mean),
                ["covariance"] = Request.Rows("reference.covariance", reference.Covariance),
                ["m"] = JsonValue.Create(reference.M),
                ["n"] = JsonValue.Create(reference.N),
            }),
            ("alpha", Request.Num("alpha", alpha)));

    /// <summary>
    /// Which variable moved after a Hotelling T² signal: what each variable contributes to the
    /// <c>T²</c> of one <paramref name="observation"/> (one number per variable — the row of a chart
    /// that signalled) against <paramref name="reference"/> (the
    /// <see cref="HotellingChartResult.Estimates"/> of a Phase I chart). Per variable:
    /// <c>DropOne</c> (<c>T²</c> minus the <c>T²</c> of the other variables, the squared deviation of the
    /// variable from what the others predict), <c>Z</c> (that deviation, signed: positive when the variable
    /// is above what the others predict; <c>Z² = DropOne</c>) and <c>Unconditional</c> (the variable's own
    /// squared standardised distance). A ranking, <b>not a test</b>: the entries do not add up to
    /// <c>T²</c> and have no limit; with strongly correlated variables one that did not move still gets a
    /// large <c>DropOne</c> — read it next to <c>Unconditional</c>.
    /// </summary>
    public HotellingContributionsResult HotellingContributions(double[] observation, HotellingEstimates reference)
        => Call(NativeInterop.uanalytics_hotelling_contributions, AnalyticsJson.Default.HotellingContributionsResult,
            ("observation", Request.Nums("observation", observation)),
            ("reference", new JsonObject
            {
                ["mean"] = Request.Nums("reference.mean", reference.Mean),
                ["covariance"] = Request.Rows("reference.covariance", reference.Covariance),
                ["m"] = JsonValue.Create(reference.M),
            }));

    /// <summary>
    /// <see cref="HotellingContributions"/> for the mean of one subgroup of <c>reference.N</c> observations
    /// (<paramref name="subgroupMean"/>, one number per variable): the entries of
    /// <c>T² = n (x̄ − μ)ᵀ S⁻¹ (x̄ − μ)</c> — <c>DropOne</c> and <c>Unconditional</c> carry the factor
    /// <c>n</c>, <c>Z</c> its square root. <paramref name="reference"/> is the
    /// <see cref="HotellingSubgroupChartResult.Estimates"/> of a subgroup Phase I chart (<c>N ≥ 2</c>).
    /// </summary>
    public HotellingContributionsResult HotellingSubgroupContributions(double[] subgroupMean,
        HotellingSubgroupEstimates reference)
        => Call(NativeInterop.uanalytics_hotelling_subgroup_contributions, AnalyticsJson.Default.HotellingContributionsResult,
            ("subgroup_mean", Request.Nums("subgroup_mean", subgroupMean)),
            ("reference", new JsonObject
            {
                ["mean"] = Request.Nums("reference.mean", reference.Mean),
                ["covariance"] = Request.Rows("reference.covariance", reference.Covariance),
                ["m"] = JsonValue.Create(reference.M),
                ["n"] = JsonValue.Create(reference.N),
            }));

    /// <summary>
    /// Type 1 gage study: the capability of a measurement device from repeated
    /// <paramref name="measurements"/> of one reference part whose true value is
    /// <paramref name="reference"/>, against the specification limits <paramref name="lsl"/> and
    /// <paramref name="usl"/> (tolerance <c>T = usl − lsl</c>). With the mean <c>x̄</c> and standard
    /// deviation <c>s</c>: <c>Bias = x̄ − reference</c>, <c>Cg = K·T / (L·s)</c> and
    /// <c>Cgk = (K·T/2 − |Bias|) / (L·s/2)</c> for <c>K = </c><paramref name="toleranceFraction"/> and
    /// <c>L = </c><paramref name="sigmaMultiple"/>, with the one-sample t test of <c>Bias = 0</c>. The
    /// defaults — 20 % of the tolerance and 6 standard deviations — are Minitab's
    /// (<c>Cg = 0.2·T / 6s</c>, <c>Cgk = (0.1·T − |Bias|) / 3s</c>); other editions of the procedure
    /// quote other values, which are a setting here. 1.33 is the customary benchmark for both.
    /// At least 2 measurements, not all equal; <c>lsl &lt; usl</c>;
    /// <paramref name="toleranceFraction"/> in (0, 1], <c>null</c>: 0.2;
    /// <paramref name="sigmaMultiple"/> above 0, <c>null</c>: 6.
    /// </summary>
    public Type1GageResult Type1GageStudy(double[] measurements, double reference, double lsl, double usl,
        double? toleranceFraction = null, double? sigmaMultiple = null)
        => Call(NativeInterop.uanalytics_type1_gage_study, AnalyticsJson.Default.Type1GageResult,
            ("measurements", Request.Nums("measurements", measurements)),
            ("reference", Request.Num("reference", reference)),
            ("lsl", Request.Num("lsl", lsl)), ("usl", Request.Num("usl", usl)),
            ("tolerance_fraction", Request.Num("tolerance_fraction", toleranceFraction)),
            ("sigma_multiple", Request.Num("sigma_multiple", sigmaMultiple)));

    /// <summary>Jarque-Bera normality test: <c>statistic</c>, <c>df</c>, <c>p_value</c>.</summary>
    public TestResult JarqueBeraTest(double[] data)
        => Call(NativeInterop.uanalytics_jarque_bera_test, AnalyticsJson.Default.TestResult,
            ("data", Request.Nums("data", data)));

    /// <summary>Shapiro-Wilk normality test (Royston 1995): <c>w</c>, <c>p_value</c>.</summary>
    public ShapiroWilkResult ShapiroWilkTest(double[] data)
        => Call(NativeInterop.uanalytics_shapiro_wilk_test, AnalyticsJson.Default.ShapiroWilkResult,
            ("data", Request.Nums("data", data)));

    /// <summary>
    /// Anderson-Darling normality test: <c>statistic</c> (A²), <c>statistic_modified</c>
    /// (A²* = A²·(1 + 0.75/n + 2.25/n²), which the p-value uses) and <c>p_value</c>.
    /// At least 8 values, not all equal.
    /// </summary>
    public AndersonDarlingResult AndersonDarlingTest(double[] data)
        => Call(NativeInterop.uanalytics_anderson_darling_test, AnalyticsJson.Default.AndersonDarlingResult,
            ("data", Request.Nums("data", data)));

    /// <summary>
    /// Augmented Dickey-Fuller unit-root test (H₀: the series has a unit root). At least
    /// 10 values. <paramref name="model"/> is <c>"constant"</c> (default), <c>"none"</c> or
    /// <c>"constant_trend"</c>. The number of lagged differences is chosen by AIC up to
    /// <paramref name="maxLags"/> (<c>null</c>: Schwert's rule), or fixed by
    /// <paramref name="lags"/> — give at most one. Returns <c>statistic</c>, <c>n_lags</c>,
    /// <c>n_obs</c> and <c>levels</c> — <c>level</c>, <c>critical_value</c>, <c>rejected</c>
    /// for 1 %, 5 % and 10 %.
    /// </summary>
    public AdfResult AdfTest(double[] data, AdfModel model = AdfModel.Constant, int? maxLags = null, int? lags = null)
        => Call(NativeInterop.uanalytics_adf_test, AnalyticsJson.Default.AdfResult,
            ("data", Request.Nums("data", data)),
            ("model", Request.Option(model, AnalyticsJson.Default.AdfModel)),
            ("max_lags", maxLags is { } m ? JsonValue.Create(m) : null),
            ("lags", lags is { } l ? JsonValue.Create(l) : null));

    /// <summary>
    /// KPSS stationarity test (H₀: the series is stationary around a level, or a trend with
    /// <see cref="KpssModel.Trend"/>) — the complement of <see cref="AdfTest"/>. At least 10
    /// values. The truncation lag of the long-run variance is chosen by
    /// <paramref name="lagRule"/> (<c>null</c>: Hobijn et al.) or fixed by
    /// <paramref name="lags"/> — give at most one. As statsmodels' <c>kpss</c>.
    /// </summary>
    public KpssResult KpssTest(double[] data, KpssModel model = KpssModel.Level,
        KpssLagRule? lagRule = null, int? lags = null)
        => Call(NativeInterop.uanalytics_kpss_test, AnalyticsJson.Default.KpssResult,
            ("data", Request.Nums("data", data)),
            ("model", Request.Option(model, AnalyticsJson.Default.KpssModel)),
            ("lag_rule", lagRule is { } r ? Request.Option(r, AnalyticsJson.Default.KpssLagRule) : null),
            ("lags", lags is { } l ? JsonValue.Create(l) : null));

    /// <summary>Mann-Kendall trend test with Kendall's tau and Sen's slope.</summary>
    public MannKendallResult MannKendallTest(double[] data)
        => Call(NativeInterop.uanalytics_mann_kendall_test, AnalyticsJson.Default.MannKendallResult,
            ("data", Request.Nums("data", data)));

    /// <summary>One-way ANOVA across <paramref name="groups"/>.</summary>
    public AnovaResult OneWayAnova(double[][] groups)
        => Call(NativeInterop.uanalytics_one_way_anova, AnalyticsJson.Default.AnovaResult,
            ("groups", Request.Rows("groups", groups)));

    /// <summary>Kruskal-Wallis test across <paramref name="groups"/>.</summary>
    public TestResult KruskalWallisTest(double[][] groups)
        => Call(NativeInterop.uanalytics_kruskal_wallis_test, AnalyticsJson.Default.TestResult,
            ("groups", Request.Rows("groups", groups)));

    /// <summary>Levene test of equal variances across <paramref name="groups"/>.</summary>
    public TestResult LeveneTest(double[][] groups)
        => Call(NativeInterop.uanalytics_levene_test, AnalyticsJson.Default.TestResult,
            ("groups", Request.Rows("groups", groups)));

    /// <summary>Bartlett test of equal variances across <paramref name="groups"/>.</summary>
    public TestResult BartlettTest(double[][] groups)
        => Call(NativeInterop.uanalytics_bartlett_test, AnalyticsJson.Default.TestResult,
            ("groups", Request.Rows("groups", groups)));

    /// <summary>Chi-squared goodness of fit of <paramref name="observed"/> counts against
    /// <paramref name="expected"/>.</summary>
    public TestResult ChiSquaredGoodnessOfFit(double[] observed, double[] expected)
        => Call(NativeInterop.uanalytics_chi_squared_goodness_of_fit, AnalyticsJson.Default.TestResult,
            ("observed", Request.Nums("observed", observed)), ("expected", Request.Nums("expected", expected)));

    /// <summary>Chi-squared test of independence on a contingency <paramref
    /// name="table"/>.</summary>
    public TestResult ChiSquaredIndependence(double[][] table)
        => Call(NativeInterop.uanalytics_chi_squared_independence, AnalyticsJson.Default.TestResult,
            ("table", Request.Rows("table", table)));

    /// <summary>Fisher's exact test on a 2×2 <paramref name="table"/> of whole counts.</summary>
    public TestResult FisherExactTest(long[][] table)
        => Call(NativeInterop.uanalytics_fisher_exact_test, AnalyticsJson.Default.TestResult,
            ("table", Request.Counts(table)));

    /// <summary>
    /// How much the proportion of the first column differs between the rows of a 2×2
    /// <paramref name="table"/> of whole counts <c>[[a, b], [c, d]]</c>: the relative risk, the odds
    /// ratio and the risk difference, each with its score interval (Miettinen-Nurminen) at
    /// <paramref name="confidence"/> (in (0, 1), default 0.95). Cells of 0 are used as they are: a
    /// ratio that divides by 0 has no estimate, and an interval the data leave open has a
    /// <c>Lower</c> of 0 or no <c>Upper</c>. A row may not be empty.
    /// </summary>
    public TwoByTwoEffectsResult TwoByTwoEffects(long[][] table, double? confidence = null)
        => Call(NativeInterop.uanalytics_two_by_two_effects, AnalyticsJson.Default.TwoByTwoEffectsResult,
            ("table", Request.Counts(table)), ("confidence", Request.Num("confidence", confidence)));

    /// <summary>Bonferroni-adjusted p-values, in input order.</summary>
    public IReadOnlyList<double> BonferroniCorrection(double[] pValues)
        => Call(NativeInterop.uanalytics_bonferroni_correction, AnalyticsJson.Default.ValuesBody,
            ("p_values", Request.Nums("p_values", pValues))).Values;

    /// <summary>Benjamini-Hochberg (false discovery rate) adjusted p-values, in input
    /// order.</summary>
    public IReadOnlyList<double> BenjaminiHochberg(double[] pValues)
        => Call(NativeInterop.uanalytics_benjamini_hochberg, AnalyticsJson.Default.ValuesBody,
            ("p_values", Request.Nums("p_values", pValues))).Values;

    // ── Cumulative counters (a meter's register, an hour meter, a production counter) ──

    /// <summary>
    /// How much a cumulative counter advanced between each pair of neighbouring readings
    /// (<paramref name="times"/> strictly ascending), each classified rather than assumed:
    /// <see cref="IncrementKind.Normal"/> (did not fall), <see cref="IncrementKind.Declared"/>
    /// (one of <paramref name="discontinuities"/> lies between them),
    /// <see cref="IncrementKind.Wrap"/> (fell, explained by <paramref name="modulus"/> — the value
    /// at which the register returns to 0; with <paramref name="maxRate"/>, only if the counter
    /// could advance that much in the time) or <see cref="IncrementKind.Unexplained"/> (fell,
    /// nothing explains it — the increase is <c>null</c>).
    /// </summary>
    public IReadOnlyList<CounterIncrement> CounterIncrements(double[] times, double[] values,
        double? modulus = null, double? maxRate = null, IReadOnlyList<CounterDiscontinuity>? discontinuities = null)
        => Call(NativeInterop.uanalytics_counter_increments, AnalyticsJson.Default.IReadOnlyListCounterIncrement,
            ("times", Request.Nums("times", times)),
            ("values", Request.Nums("values", values)),
            ("modulus", Request.Num("modulus", modulus)),
            ("max_rate", Request.Num("max_rate", maxRate)),
            ("discontinuities", Discontinuities(discontinuities)));

    /// <summary>
    /// The increments of <see cref="CounterIncrements"/> summed over the intervals
    /// [<paramref name="edges"/>[j], <paramref name="edges"/>[j+1]). A pair counts in the interval
    /// its later reading falls in; <c>Unexplained</c> is how many of an interval's pairs have no
    /// known increase.
    /// </summary>
    public IReadOnlyList<CounterTotal> CounterTotals(double[] times, double[] values, double[] edges,
        double? modulus = null, double? maxRate = null, IReadOnlyList<CounterDiscontinuity>? discontinuities = null)
        => Call(NativeInterop.uanalytics_counter_totals, AnalyticsJson.Default.IReadOnlyListCounterTotal,
            ("times", Request.Nums("times", times)),
            ("values", Request.Nums("values", values)),
            ("edges", Request.Nums("edges", edges)),
            ("modulus", Request.Num("modulus", modulus)),
            ("max_rate", Request.Num("max_rate", maxRate)),
            ("discontinuities", Discontinuities(discontinuities)));

    /// <summary>
    /// The stretches in which a counter stood still though it usually advances, in time order, and
    /// whether the next step made up for it. <c>Missing</c> is what it usually advances in that time
    /// and <c>Excess</c> how much more than usual it advanced in the pair after: alike, it ran on and
    /// its readings were late; an <c>Excess</c> near 0 means it had stopped.
    /// <paramref name="window"/> is how many comparable pairs are taken on each side (≥ 2, default
    /// 7), <paramref name="cycle"/> the number of pairs after which the counter's habits repeat (≥ 2;
    /// 7 for daily readings with a weekly rhythm), so that a day on which it always rests is no stall.
    /// The other settings are those of <see cref="CounterIncrements"/>.
    /// </summary>
    public IReadOnlyList<CounterStall> CounterStalls(double[] times, double[] values,
        int? window = null, int? cycle = null,
        double? modulus = null, double? maxRate = null, IReadOnlyList<CounterDiscontinuity>? discontinuities = null)
        => Call(NativeInterop.uanalytics_counter_stalls, AnalyticsJson.Default.IReadOnlyListCounterStall,
            ("times", Request.Nums("times", times)),
            ("values", Request.Nums("values", values)),
            ("window", window is { } w ? JsonValue.Create(w) : null),
            ("cycle", cycle is { } n ? JsonValue.Create(n) : null),
            ("modulus", Request.Num("modulus", modulus)),
            ("max_rate", Request.Num("max_rate", maxRate)),
            ("discontinuities", Discontinuities(discontinuities)));

    private static JsonArray? Discontinuities(IReadOnlyList<CounterDiscontinuity>? discontinuities)
    {
        if (discontinuities is null)
            return null;
        var array = new JsonArray();
        for (var i = 0; i < discontinuities.Count; i++)
        {
            var d = discontinuities[i];
            var item = new JsonObject
            {
                ["time"] = Request.Num("discontinuities.time", d.Time, i),
                ["start"] = Request.Num("discontinuities.start", d.Start, i),
            };
            if (d.Last is { } last)
                item["last"] = Request.Num("discontinuities.last", last, i);
            array.Add((JsonNode)item);
        }
        return array;
    }

    // ── Event-time trend (one unit's events: failures of a repairable system, incidents, ...) ──

    /// <summary>
    /// Laplace trend test of <paramref name="times"/> (ascending, &gt; 0) against a constant
    /// event rate. <paramref name="end"/> is when observation ended (at or after the last
    /// event); <c>null</c> means it stopped at the last event, which is then not used.
    /// Returns <c>statistic</c>, two-sided <c>p_value</c>, <c>direction</c>
    /// (<c>increasing</c> / <c>decreasing</c> / <c>flat</c>), <c>events_used</c>, <c>df</c> (null).
    /// </summary>
    public TrendTestResult LaplaceTrendTest(double[] times, double? end)
        => Call(NativeInterop.uanalytics_laplace_trend_test, AnalyticsJson.Default.TrendTestResult,
            PointProcessRequest(times, end));

    /// <summary>
    /// MIL-HDBK-189 trend test (χ² = 2·Σ ln(T/tᵢ), df = 2m) — <paramref name="end"/> as for
    /// <see cref="LaplaceTrendTest"/>. A small statistic means the rate is increasing.
    /// </summary>
    public TrendTestResult MilHdbk189Test(double[] times, double? end)
        => Call(NativeInterop.uanalytics_mil_hdbk_189_test, AnalyticsJson.Default.TrendTestResult,
            PointProcessRequest(times, end));

    /// <summary>
    /// Power-law process (Crow-AMSAA) fit — <paramref name="end"/> as for
    /// <see cref="LaplaceTrendTest"/>. Returns <c>beta</c> (&lt; 1 rate decreasing, &gt; 1
    /// increasing), <c>beta_unbiased</c>, <c>lambda</c> (expected events by t = λ·t^β),
    /// <c>intensity_at_end</c>, <c>end</c>, <c>events</c>.
    /// </summary>
    public PowerLawFitResult PowerLawProcessFit(double[] times, double? end)
        => Call(NativeInterop.uanalytics_power_law_process_fit, AnalyticsJson.Default.PowerLawFitResult,
            PointProcessRequest(times, end));

    private static (string, JsonNode?)[] PointProcessRequest(double[] times, double? end)
        =>
        [
            ("times", Request.Nums("times", times)),
            ("observation", end is { } t
                ? Request.Body(("truncation", JsonValue.Create("time")), ("end", Request.Num("observation.end", t)))
                : Request.Body(("truncation", JsonValue.Create("failure")))),
        ];

    // ── Detection ──

    /// <summary>
    /// PELT changepoint detection. <paramref name="penalty"/> is a positive number, or
    /// <c>null</c> for BIC. <paramref name="cost"/> is <c>"l2"</c> (mean change, the default)
    /// or <c>"normal"</c> (mean and variance). Returns <c>changepoints</c> and
    /// <c>n_segments</c>. Same JSON as the WASM binding; the penalty was formerly a string.
    /// </summary>
    public ChangepointResult DetectChangepoints(double[] data, double? penalty = null, int? minSegmentLen = null,
        PeltCost cost = PeltCost.L2)
        => Call(NativeInterop.uanalytics_detect_changepoints, AnalyticsJson.Default.ChangepointResult,
            ("data", Request.Nums("data", data)),
            ("cost", Request.Option(cost, AnalyticsJson.Default.PeltCost)),
            ("penalty", Request.Num("penalty", penalty)),
            ("min_segment_len", minSegmentLen is { } m ? JsonValue.Create(m) : null));

    /// <summary>
    /// PELT over several aligned <paramref name="signals"/> (each the same length): one set
    /// of <c>changepoints</c> for all of them, and <c>n_segments</c>. Options as for
    /// <see cref="DetectChangepoints"/>. A signal whose length differs from the first is
    /// refused as <c>dimension_mismatch</c> at its <see cref="AnalyticsException.Index"/>.
    /// </summary>
    public ChangepointResult DetectChangepointsMulti(double[][] signals, double? penalty = null,
        int? minSegmentLen = null, PeltCost cost = PeltCost.L2)
        => Call(NativeInterop.uanalytics_detect_changepoints_multi, AnalyticsJson.Default.ChangepointResult,
            ("signals", Request.Rows("signals", signals)),
            ("cost", Request.Option(cost, AnalyticsJson.Default.PeltCost)),
            ("penalty", Request.Num("penalty", penalty)),
            ("min_segment_len", minSegmentLen is { } m ? JsonValue.Create(m) : null));

    /// <summary>
    /// CUSUM chart (Page 1954) for small sustained shifts of the mean away from
    /// <paramref name="target"/>, with known process <paramref name="sigma"/> (&gt; 0).
    /// <paramref name="k"/> is the allowance (≥ 0, default 0.5) and <paramref name="h"/> the
    /// decision interval (&gt; 0, default 5), both in sigmas. Returns <c>h</c>, per-point
    /// <c>points</c> (<c>index</c>, <c>s_upper</c>, <c>s_lower</c>, <c>signal</c>,
    /// <c>signal_side</c>) on the standardized scale, <c>signal_indices</c> and <c>in_control</c>.
    /// <paramref name="side"/> picks the shifts that signal (default both) and
    /// <paramref name="afterSignal"/> whether the chart carries on after a signal (default) or
    /// starts over, so that each signal is one alarm.
    /// With the defaults a false signal comes every 465 points or so for normal data. Counts
    /// standardized by <c>(x - E) / sqrt(E)</c> signal falsely more often the fewer are expected:
    /// use <see cref="PoissonCusum"/>.
    /// </summary>
    public CusumResult Cusum(double[] data, double target, double sigma, double? k = null, double? h = null,
        ShiftSide? side = null, AfterSignal? afterSignal = null)
        => Call(NativeInterop.uanalytics_cusum, AnalyticsJson.Default.CusumResult,
            ("data", Request.Nums("data", data)), ("target", Request.Num("target", target)),
            ("sigma", Request.Num("sigma", sigma)), ("k", Request.Num("k", k)), ("h", Request.Num("h", h)),
            ("side", side is { } s ? Request.Option(s, AnalyticsJson.Default.ShiftSide) : null),
            ("after_signal", afterSignal is { } a ? Request.Option(a, AnalyticsJson.Default.AfterSignal) : null));

    /// <summary>
    /// CUSUM chart of event <paramref name="counts"/>, each against its own
    /// <paramref name="expected"/> count (Poisson; 0 only where the count is 0). It looks for a rate
    /// <paramref name="ratio"/> (&gt; 1) times the expected one and, on the lower side, for the
    /// expected one divided by it. <paramref name="h"/> is the decision interval on the
    /// log-likelihood scale (&gt; 0, default 5): the average number of points to a false signal is at
    /// least <c>e^h</c> on one side and <c>e^h / 2</c> on both, whatever the expected counts are.
    /// <paramref name="side"/>, <paramref name="afterSignal"/> and the result are those of
    /// <see cref="Cusum"/>.
    /// </summary>
    public CusumResult PoissonCusum(ulong[] counts, double[] expected, double ratio, double? h = null,
        ShiftSide? side = null, AfterSignal? afterSignal = null)
        => Call(NativeInterop.uanalytics_poisson_cusum, AnalyticsJson.Default.CusumResult,
            ("counts", Request.Counts(counts)), ("expected", Request.Nums("expected", expected)),
            ("ratio", Request.Num("ratio", ratio)), ("h", Request.Num("h", h)),
            ("side", side is { } s ? Request.Option(s, AnalyticsJson.Default.ShiftSide) : null),
            ("after_signal", afterSignal is { } a ? Request.Option(a, AnalyticsJson.Default.AfterSignal) : null));

    /// <summary>
    /// EWMA chart (Roberts 1959) about <paramref name="target"/> with known process
    /// <paramref name="sigma"/> (&gt; 0). <paramref name="lambda"/> is the smoothing constant
    /// in (0, 1] (default 0.2) and <paramref name="lFactor"/> the limit width in sigmas
    /// (&gt; 0, default 3). Returns per-point <c>points</c> (<c>index</c>, <c>ewma</c>,
    /// <c>ucl</c>, <c>lcl</c>, <c>signal</c>, <c>signal_side</c>) -- the limits are exact, so they
    /// widen with the index -- plus <c>signal_indices</c> and <c>in_control</c>.
    /// <paramref name="side"/> picks the shifts that signal (default both) and
    /// <paramref name="afterSignal"/> whether the chart carries on after a signal (default) or
    /// starts over, so that each signal is one alarm.
    /// </summary>
    public EwmaResult Ewma(double[] data, double target, double sigma, double? lambda = null,
        double? lFactor = null, ShiftSide? side = null, AfterSignal? afterSignal = null)
        => Call(NativeInterop.uanalytics_ewma, AnalyticsJson.Default.EwmaResult,
            ("data", Request.Nums("data", data)), ("target", Request.Num("target", target)),
            ("sigma", Request.Num("sigma", sigma)), ("lambda", Request.Num("lambda", lambda)),
            ("l_factor", Request.Num("l_factor", lFactor)),
            ("side", side is { } s ? Request.Option(s, AnalyticsJson.Default.ShiftSide) : null),
            ("after_signal", afterSignal is { } a ? Request.Option(a, AnalyticsJson.Default.AfterSignal) : null));

    // ── Kernel density ──

    /// <summary>
    /// Gaussian kernel density estimate of <paramref name="data"/> (at least 2 values) on
    /// <paramref name="points"/> evenly spaced points (at least 2) from 3 bandwidths below the
    /// smallest value to 3 above the largest. The bandwidth is <paramref name="bandwidth"/> when
    /// given (&gt; 0), else <paramref name="rule"/>'s: Silverman's 0.9 · min(σ, IQR / 1.34) · n^−1/5
    /// or Scott's 1.06 · σ · n^−1/5. Data whose values are all the same gives a rule nothing to
    /// pick from (<c>degenerate_data</c>); a bandwidth of your own still works.
    /// </summary>
    public KdeResult Kde(double[] data, BandwidthRule? rule = null, double? bandwidth = null, int? points = null)
        => Call(NativeInterop.uanalytics_kde, AnalyticsJson.Default.KdeResult,
            ("data", Request.Nums("data", data)),
            ("rule", rule is { } r ? Request.Option(r, AnalyticsJson.Default.BandwidthRule) : null),
            ("bandwidth", bandwidth is { } h ? Request.Num("bandwidth", h) : null),
            ("n_points", points is { } k ? JsonValue.Create(k) : null));

    // ── Autocorrelation ──

    /// <summary>
    /// Sample autocorrelation of <paramref name="data"/> (at least 2 values) for lags 0 to
    /// <paramref name="maxLag"/> (<c>null</c>: min(⌊10·log₁₀ n⌋, n − 1)), with the 95 %
    /// white-noise threshold and Bartlett's 95 % limits per lag — what an ACF plot draws.
    /// Biased estimator (denominator n), as statsmodels' <c>acf</c>.
    /// </summary>
    public AcfResult Acf(double[] data, int? maxLag = null)
        => Call(NativeInterop.uanalytics_acf, AnalyticsJson.Default.AcfResult,
            ("data", Request.Nums("data", data)),
            ("max_lag", maxLag is { } k ? JsonValue.Create(k) : null));

    /// <summary>
    /// Sample partial autocorrelation of <paramref name="data"/> (at least 4 values) for lags 1
    /// to <paramref name="maxLag"/> (below n / 2; <c>null</c>: min(⌊10·log₁₀ n⌋, ⌊n/2⌋ − 1)),
    /// by Durbin-Levinson on the biased ACF (statsmodels' <c>pacf(method="ldb")</c>).
    /// </summary>
    public PacfResult Pacf(double[] data, int? maxLag = null)
        => Call(NativeInterop.uanalytics_pacf, AnalyticsJson.Default.PacfResult,
            ("data", Request.Nums("data", data)),
            ("max_lag", maxLag is { } k ? JsonValue.Create(k) : null));

    // ── Seasonality ──

    /// <summary>
    /// Estimates the dominant period of a univariate series (AutoPeriod:
    /// permutation-thresholded periodogram peaks refined on the ACF). The
    /// response's <c>period</c> is <c>null</c>, not an error, when no
    /// periodicity is found; <c>candidates</c> lists every validated period.
    /// </summary>
    public PeriodResult EstimatePeriod(double[] data)
        => Call(NativeInterop.uanalytics_estimate_period, AnalyticsJson.Default.PeriodResult,
            ("data", Request.Nums("data", data)));

    /// <summary>
    /// Scores every point for anomalies by spectral residual saliency (Ren et
    /// al. 2019). Optional arguments left <c>null</c> take the paper's
    /// defaults (q = 3, z = 40, τ = 3, z-score gate 1.5, 70% band, no
    /// batching). The response's <c>anomalies</c> lists the flagged indices.
    /// </summary>
    public SpectralResidualResult SpectralResidual(double[] data, int? averagingWindow = null, int? judgementWindow = null,
        double? threshold = null, double? minZscore = null, double? sensitivity = null, int? batchSize = null)
        => Call(NativeInterop.uanalytics_spectral_residual, AnalyticsJson.Default.SpectralResidualResult,
            ("data", Request.Nums("data", data)),
            ("averaging_window", averagingWindow is { } a ? JsonValue.Create(a) : null),
            ("judgement_window", judgementWindow is { } j ? JsonValue.Create(j) : null),
            ("threshold", Request.Num("threshold", threshold)),
            ("min_zscore", Request.Num("min_zscore", minZscore)),
            ("sensitivity", Request.Num("sensitivity", sensitivity)),
            ("batch_size", batchSize is { } b ? JsonValue.Create(b) : null));

    /// <summary>
    /// Seasonal-trend decomposition by Loess (STL; Cleveland et al. 1990) of a series with a
    /// known <paramref name="period"/> (at least 2, with at least two full cycles of data):
    /// <c>data = trend + seasonal + residual</c>. Spans are odd — <paramref name="seasonal"/>
    /// at least 3, <paramref name="trend"/> and <paramref name="lowPass"/> above the period —
    /// and degrees 0 or 1; arguments left <c>null</c> take statsmodels' <c>STL</c> defaults.
    /// <paramref name="robust"/> adds the outer loop that down-weights outliers.
    /// </summary>
    public StlResult Stl(double[] data, int period, int? seasonal = null, int? trend = null,
        int? lowPass = null, int? seasonalDegree = null, int? trendDegree = null, int? lowPassDegree = null,
        bool robust = false, int? innerIterations = null, int? outerIterations = null)
        => Call(NativeInterop.uanalytics_stl, AnalyticsJson.Default.StlResult,
            ("data", Request.Nums("data", data)),
            ("period", JsonValue.Create(period)),
            ("seasonal", seasonal is { } s ? JsonValue.Create(s) : null),
            ("trend", trend is { } t ? JsonValue.Create(t) : null),
            ("low_pass", lowPass is { } l ? JsonValue.Create(l) : null),
            ("seasonal_degree", seasonalDegree is { } sd ? JsonValue.Create(sd) : null),
            ("trend_degree", trendDegree is { } td ? JsonValue.Create(td) : null),
            ("low_pass_degree", lowPassDegree is { } ld ? JsonValue.Create(ld) : null),
            ("robust", JsonValue.Create(robust)),
            ("inner_iterations", innerIterations is { } i ? JsonValue.Create(i) : null),
            ("outer_iterations", outerIterations is { } o ? JsonValue.Create(o) : null));

    /// <summary>
    /// Exponential smoothing of <paramref name="data"/>: <see cref="SmoothingMethod.Simple"/>
    /// (<paramref name="alpha"/>; at least 2 values), <see cref="SmoothingMethod.Holt"/>
    /// (<paramref name="alpha"/>, <paramref name="beta"/>; at least 3) or
    /// <see cref="SmoothingMethod.HoltWinters"/> (<paramref name="alpha"/>,
    /// <paramref name="beta"/>, <paramref name="gamma"/>, and <paramref name="period"/> ≥ 2;
    /// at least two cycles; multiplicative <paramref name="seasonality"/> needs positive data).
    /// A constant given (in (0, 1)) is used; one left <c>null</c> is estimated by least squares
    /// of the one-step errors and listed in <see cref="ExponentialSmoothingResult.Estimated"/>.
    /// A setting the method does not read, or Holt-Winters without a period, is refused as
    /// <c>invalid_option</c>.
    /// <see cref="SmoothingMethod.Ets"/> (at least 5 values) chooses the form itself: no trend, a trend or a
    /// damped one (or the <paramref name="trend"/> given), without a season and, given a
    /// <paramref name="period"/>, with one; it estimates its constants and reads none.
    /// Forecasts <paramref name="horizon"/> steps (0 to 100 000) with the prediction intervals
    /// of the additive-error state-space model at <paramref name="level"/> (in (0, 1);
    /// <c>null</c> takes 0.95) — none for multiplicative seasonality. Each forecast also carries the
    /// forecast of the total up to it (<see cref="SmoothingForecast.Cumulative"/>). With
    /// <paramref name="crossing"/>, <see cref="ExponentialSmoothingResult.FirstPassage"/> is when the
    /// series or its total reaches a level (needs <paramref name="horizon"/> ≥ 1 and additive errors).
    /// </summary>
    public ExponentialSmoothingResult ExponentialSmoothing(double[] data, SmoothingMethod method,
        double? alpha = null, double? beta = null, double? gamma = null, int? period = null,
        Seasonality? seasonality = null, int horizon = 0, double? level = null, Crossing? crossing = null,
        SmoothingTrend? trend = null)
        => Call(NativeInterop.uanalytics_exponential_smoothing, AnalyticsJson.Default.ExponentialSmoothingResult,
            ("data", Request.Nums("data", data)),
            ("method", Request.Option(method, AnalyticsJson.Default.SmoothingMethod)),
            ("alpha", Request.Num("alpha", alpha)),
            ("beta", Request.Num("beta", beta)),
            ("gamma", Request.Num("gamma", gamma)),
            ("period", period is { } p ? JsonValue.Create(p) : null),
            ("seasonality", seasonality is { } s ? Request.Option(s, AnalyticsJson.Default.Seasonality) : null),
            ("trend", trend is { } t ? Request.Option(t, AnalyticsJson.Default.SmoothingTrend) : null),
            ("horizon", JsonValue.Create(horizon)),
            ("level", Request.Num("level", level)),
            ("crossing", crossing is { } c ? new JsonObject
            {
                ["of"] = Request.Option(c.Of, AnalyticsJson.Default.PassageOf),
                ["threshold"] = Request.Num("crossing.threshold", c.Threshold),
                ["quantiles"] = c.Quantiles is { } q ? Request.Nums("crossing.quantiles", q) : null,
                ["paths"] = c.Paths is { } n ? JsonValue.Create(n) : null,
                ["seed"] = c.Seed is { } sd ? JsonValue.Create(sd) : null,
            } : null));

    // ── Correlation ──

    /// <summary>
    /// Correlation matrix of <paramref name="variables"/> (at least 2, each with the same
    /// number of values, at least 3). <paramref name="method"/> is <c>"pearson"</c> (default),
    /// <c>"spearman"</c> or <c>"kendall"</c> (tau-b). Returns <c>matrix</c>, an array of rows:
    /// <c>matrix[i][j]</c> is the correlation of variables i and j. A constant variable is
    /// refused at its <see cref="AnalyticsException.Index"/>.
    /// </summary>
    public CorrelationMatrixResult CorrelationMatrix(double[][] variables, CorrelationMethod method = CorrelationMethod.Pearson)
        => Call(NativeInterop.uanalytics_correlation_matrix, AnalyticsJson.Default.CorrelationMatrixResult,
            ("variables", Request.Rows("variables", variables)),
            ("method", Request.Option(method, AnalyticsJson.Default.CorrelationMethod)));

    // ── Regression ──

    /// <summary>
    /// Simple linear regression of <paramref name="y"/> on <paramref name="x"/> (same length,
    /// at least 3, <paramref name="x"/> not constant). Returns <c>slope</c>, <c>intercept</c>,
    /// <c>r_squared</c>, <c>adjusted_r_squared</c>, their standard errors, <c>slope_t</c> /
    /// <c>intercept_t</c> and p values, <c>residual_se</c>, <c>f_statistic</c> /
    /// <c>f_p_value</c>, <c>residuals</c>, <c>fitted</c> and the intercept-slope covariance. A
    /// t or F with no finite value (an exact fit) is <c>null</c>. At each <paramref name="predict"/>
    /// value, <see cref="RegressionResult.Predictions"/> gives the fit, its standard error, the
    /// confidence interval of the mean and the prediction interval of a new observation at
    /// <paramref name="level"/> (in (0, 1); <c>null</c> takes 0.95).
    /// </summary>
    public RegressionResult SimpleRegression(double[] x, double[] y, double[]? predict = null,
        double? level = null)
        => Call(NativeInterop.uanalytics_simple_regression, AnalyticsJson.Default.RegressionResult,
            ("x", Request.Nums("x", x)), ("y", Request.Nums("y", y)),
            ("predict", predict is null ? null : Request.Nums("predict", predict)),
            ("level", Request.Num("level", level)));

    /// <summary>
    /// Multiple linear regression of <paramref name="y"/> on <paramref name="predictors"/> (one
    /// array per predictor, each as long as <paramref name="y"/>; at least p + 2 observations).
    /// Returns the coefficients (intercept first), their standard errors, t and p values, R²,
    /// the F test, residuals, fitted values, VIF and the coefficients' covariance. At each point
    /// of <paramref name="predict"/> — laid out as <paramref name="predictors"/>, one array per
    /// predictor — <see cref="MultipleRegressionResult.Predictions"/> gives the fit, its
    /// standard error, the confidence interval of the mean and the prediction interval of a
    /// new observation at <paramref name="level"/> (in (0, 1); <c>null</c> takes 0.95). A
    /// constant predictor, or one the others determine exactly, is refused as
    /// <c>degenerate_data</c>.
    /// </summary>
    public MultipleRegressionResult MultipleRegression(double[][] predictors, double[] y,
        double[][]? predict = null, double? level = null)
        => Call(NativeInterop.uanalytics_multiple_regression, AnalyticsJson.Default.MultipleRegressionResult,
            ("predictors", Request.Rows("predictors", predictors)), ("y", Request.Nums("y", y)),
            ("predict", predict is null ? null : Request.Rows("predict", predict)),
            ("level", Request.Num("level", level)));

    /// <summary>
    /// Error measures of <paramref name="predicted"/> against <paramref name="observed"/> (the
    /// same length): mean error, mean absolute error, RMSE, CV(RMSE) and NMBE.
    /// <paramref name="parameters"/> (0 to n − 1) is the number of parameters the model
    /// estimated from these observations — the RMSE and NMBE divide by n − p, as ASHRAE
    /// Guideline 14 defines them for a regression with p coefficients.
    /// </summary>
    public PredictionErrorsResult PredictionErrors(double[] observed, double[] predicted, int parameters = 0)
        => Call(NativeInterop.uanalytics_prediction_errors, AnalyticsJson.Default.PredictionErrorsResult,
            ("observed", Request.Nums("observed", observed)),
            ("predicted", Request.Nums("predicted", predicted)),
            ("parameters", JsonValue.Create(parameters)));

    // ── Distribution ──

    /// <summary>
    /// Every continuous family that fits <paramref name="data"/> (at least 2 values, not all
    /// equal), best AIC first: each with <c>distribution</c>, <c>parameters</c> (an object of
    /// name → value), <c>log_likelihood</c>, <c>aic</c>, <c>bic</c>, <c>anderson_darling</c>. Normal always;
    /// Exponential, Gamma, LogNormal and Weibull for positive data; Beta for data in (0, 1).
    /// </summary>
    public IReadOnlyList<DistributionFit> FitBest(double[] data)
        => Call(NativeInterop.uanalytics_fit_best, AnalyticsJson.Default.IReadOnlyListDistributionFit,
            ("data", Request.Nums("data", data)));

    /// <summary>
    /// Whether <paramref name="distribution"/> describes <paramref name="data"/> (at least 8
    /// values, not all equal): fits the family by maximum likelihood and returns the
    /// Anderson-Darling statistic A² against the fit with its parametric-bootstrap p-value —
    /// <paramref name="replicates"/> samples (1–9999, default 199) drawn from the fit with
    /// <paramref name="seed"/> (default 0) and refitted, so the p-value accounts for the
    /// parameters having been estimated from the same data. <see cref="FitBest"/> ranks families
    /// against each other; this says whether the chosen one fits at all.
    /// </summary>
    public GoodnessOfFitResult GoodnessOfFit(double[] data, DistributionFamily distribution,
        int? replicates = null, long? seed = null)
        => Call(NativeInterop.uanalytics_goodness_of_fit, AnalyticsJson.Default.GoodnessOfFitResult,
            ("data", Request.Nums("data", data)),
            ("distribution", Request.Option(distribution, AnalyticsJson.Default.DistributionFamily)),
            ("replicates", replicates is { } r ? JsonValue.Create(r) : null),
            ("seed", seed is { } s ? JsonValue.Create(s) : null));

    // ── Internal ──

    private delegate int NativeFunc(string json, out IntPtr result);

    private T Call<T>(NativeFunc func, JsonTypeInfo<T> result, params (string Key, JsonNode? Value)[] members)
    {
        var request = Request.Body(members).ToJsonString();
        RequestObserver?.Invoke(func.Method.Name, request);
        var body = Invoke(func, request);
        ResponseObserver?.Invoke(body);
        return JsonSerializer.Deserialize(body, result)
               ?? throw new AnalyticsException(-4, "The engine returned null.");
    }

    private static string Invoke(NativeFunc func, string requestJson)
    {
        var code = func(requestJson, out var resultPtr);

        try
        {
            if (resultPtr == IntPtr.Zero)
                throw new AnalyticsException(code, "Null result from engine");

            var resultJson = Marshal.PtrToStringUTF8(resultPtr);
            if (string.IsNullOrEmpty(resultJson))
                throw new AnalyticsException(code, "Empty result from engine");

            if (code != 0)
                throw AnalyticsException.FromErrorBody(code, resultJson);

            return resultJson;
        }
        finally
        {
            if (resultPtr != IntPtr.Zero)
                NativeInterop.uanalytics_free_string(resultPtr);
        }
    }

    /// <summary>Marks the client disposed; it holds no native resources to release.</summary>
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            GC.SuppressFinalize(this);
        }
    }
}

/// <summary>
/// A call the engine refused. <see cref="Exception.Message"/> is readable text; <see
/// cref="ErrorCode"/>,
/// <see cref="Parameter"/>, <see cref="Index"/> and <see cref="Details"/> are for programs —
/// the same members, with the same meaning, on every sibling package's exception.
/// </summary>
public class AnalyticsException : Exception
{
    /// <summary>Native status: -1 null pointer, -2 malformed request, -3 refused input, -4
    /// internal panic.</summary>
    public int Status { get; }

    /// <summary>
    /// Stable, machine-readable reason: the <c>code</c> of the engine's error body, the same
    /// name the WebAssembly binding puts on its <c>Error</c> — <c>insufficient_data</c>,
    /// <c>empty_input</c>, <c>parameter_out_of_range</c>, <c>dimension_mismatch</c>,
    /// <c>value_not_finite</c>, <c>unknown_option</c>, <c>malformed_input</c>,
    /// <c>defectives_exceed_sample</c>, <c>no_specification</c>, ….
    /// <c>null</c> when the engine returned no readable body.
    /// </summary>
    public string? ErrorCode { get; }

    /// <summary>
    /// The argument or option the refusal is about, as a path into the request
    /// (<c>penalty</c>, <c>subgroups[1]</c>, …) — the body's <c>parameter</c>. <c>null</c>
    /// when the refusal is not
    /// about one value.
    /// </summary>
    public string? Parameter { get; }

    /// <summary>
    /// Zero-based position of the offending element in the array <see cref="Parameter"/>
    /// names — the body's <c>index</c>. <c>null</c> when the value is not an array element.
    /// </summary>
    public int? Index { get; }

    /// <summary>
    /// The whole error body: <c>error</c>, <c>code</c> and the values behind the reason
    /// (<c>parameter</c>, <c>index</c>, <c>got</c>, <c>min</c>, <c>max</c>,
    /// <c>exclusive_min</c>, <c>exclusive_max</c>, <c>expected</c>). For
    /// <c>parameter_out_of_range</c>, <c>min</c> / <c>max</c> are the closed
    /// (included) bounds — <c>null</c> on a side that is open or unbounded — and
    /// <c>exclusive_min</c> / <c>exclusive_max</c> the open (excluded) ones, present only on
    /// an open side. <c>null</c> when there is no body.
    /// </summary>
    public JsonElement? Details { get; }

    /// <summary>A refusal with no readable body.</summary>
    /// <param name="status">Native status, see <see cref="Status"/>.</param>
    /// <param name="message">What went wrong, in words.</param>
    public AnalyticsException(int status, string message) : base(message)
    {
        Status = status;
    }

    /// <summary>
    /// A refusal with the engine's reason and the values behind it; <see cref="Parameter"/>
    /// and <see cref="Index"/> are read from <paramref name="details"/>.
    /// </summary>
    /// <param name="status">Native status, see <see cref="Status"/>.</param>
    /// <param name="message">What went wrong, in words.</param>
    /// <param name="errorCode">The body's <c>code</c>.</param>
    /// <param name="details">The error body.</param>
    public AnalyticsException(int status, string message, string? errorCode, JsonElement? details) : base(message)
    {
        Status = status;
        ErrorCode = errorCode;
        Details = details;
        Parameter = ParameterIn(details);
        Index = IndexIn(details);
    }

    /// <summary>Reads the engine's <c>{"error", "code", ...}</c> error body.</summary>
    internal static AnalyticsException FromErrorBody(int status, string body)
    {
        try
        {
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            var message = root.TryGetProperty("error", out var e) && e.ValueKind == JsonValueKind.String
                ? e.GetString()!
                : body;
            string? errorCode = root.TryGetProperty("code", out var c) && c.ValueKind == JsonValueKind.String
                ? c.GetString()
                : null;
            return new AnalyticsException(status, message, errorCode, root.Clone());
        }
        catch (JsonException)
        {
            return new AnalyticsException(status, body);
        }
    }

    /// <summary>The body's <c>parameter</c>, when it is a string.</summary>
    private static string? ParameterIn(JsonElement? details) =>
        details is { ValueKind: JsonValueKind.Object } d
        && d.TryGetProperty("parameter", out var p) && p.ValueKind == JsonValueKind.String
            ? p.GetString()
            : null;

    /// <summary>The body's <c>index</c>, when it is a whole number.</summary>
    private static int? IndexIn(JsonElement? details) =>
        details is { ValueKind: JsonValueKind.Object } d
        && d.TryGetProperty("index", out var i) && i.ValueKind == JsonValueKind.Number
        && i.TryGetInt32(out var n)
            ? n
            : null;
}
