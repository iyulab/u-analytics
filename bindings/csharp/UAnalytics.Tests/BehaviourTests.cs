using System.Text.Json;
using Xunit;

namespace UAnalytics.Tests;

public class BehaviourTests
{
    private readonly AnalyticsClient _client = new();

    [Fact]
    public void A_non_finite_value_is_refused_where_it_sits()
    {
        var e = Assert.Throws<AnalyticsException>(() => _client.XbarRChart([[1, 2], [3, double.NaN]]));
        Assert.Equal("value_not_finite", e.ErrorCode);
        Assert.Equal("subgroups[1]", e.Parameter);
        Assert.Equal(1, e.Index);

        var limit = Assert.Throws<AnalyticsException>(() => _client.RunRules([1, 2, 3], double.PositiveInfinity, 0, -3));
        Assert.Equal("limits.ucl", limit.Parameter);
        Assert.Null(limit.Index);

        var end = Assert.Throws<AnalyticsException>(() => _client.LaplaceTrendTest([1, 2, 3], double.NaN));
        Assert.Equal("observation.end", end.Parameter);

        var gage = Assert.Throws<AnalyticsException>(() => _client.GageRRAnova([[[1, double.NegativeInfinity]]]));
        Assert.Equal("measurements[0][0]", gage.Parameter);
        Assert.Equal(1, gage.Index);
    }

    [Fact]
    public void A_ragged_subgroup_is_a_dimension_mismatch_at_its_row()
    {
        var e = Assert.Throws<AnalyticsException>(() => _client.XbarRChart([[1, 2, 3], [4, 5], [6, 7, 8]]));
        Assert.Equal("dimension_mismatch", e.ErrorCode);
        Assert.Equal("subgroups", e.Parameter);
        Assert.Equal(1, e.Index);
        Assert.Equal(3.0, e.Details!.Value.GetProperty("expected").GetDouble());
        Assert.Equal(2.0, e.Details!.Value.GetProperty("got").GetDouble());
    }

    [Fact]
    public void A_fitted_family_goes_back_into_percentile_capability_as_is()
    {
        double[] data = [.. Enumerable.Range(1, 40).Select(i => 10 + Math.Log(i))];
        var best = _client.FitBest(data)[0];
        var capability = _client.PercentileCapability(data, usl: 20, lsl: 5, distribution: best.Distribution);
        Assert.Equal(best.Distribution, capability.Distribution);
    }

    [Fact]
    public void Percentile_capability_says_when_its_family_does_not_fit()
    {
        double[] uniform = [.. Enumerable.Range(1, 1000).Select(i => (double)i)];
        var capability = _client.PercentileCapability(uniform, usl: 1100, lsl: 0);
        Assert.Equal(199, capability.GoodnessOfFit.Replicates);
        Assert.Equal(1.0 / 200, capability.GoodnessOfFit.PValue);
        var same = _client.GoodnessOfFit(uniform, capability.Distribution);
        Assert.Equal(capability.GoodnessOfFit.Statistic, same.Statistic, 12);
        Assert.Null(_client.PercentileCapability(uniform, usl: 1100, lsl: 0, fitReplicates: 0).GoodnessOfFit.PValue);
    }

    [Fact]
    public void The_engine_still_names_what_it_refuses()
    {
        var e = Assert.Throws<AnalyticsException>(() => _client.TChart([1.0, -2.0, 3.0]));
        Assert.Equal(-3, e.Status);
        Assert.NotNull(e.ErrorCode);
        Assert.Equal(1, e.Index);
    }

    [Fact]
    public void Run_rules_round_trip_through_the_engine_vocabulary()
    {
        // A point beyond the limit and nothing else: only BeyondLimits can fire.
        var points = _client.RunRules([0, 0.5, 4, 0.2], 3, 0, -3, [RunRule.BeyondLimits]);
        Assert.Equal([RunRule.BeyondLimits], points[2].Violations);
        Assert.All(points.Where(p => p.Index != 2), p => Assert.Empty(p.Violations));

        // An empty rule set applies the limits only... and no rule at all fires.
        Assert.All(_client.RunRules([0, 0.5, 4, 0.2], 3, 0, -3, []), p => Assert.Empty(p.Violations));
    }

    [Fact]
    public void Kaplan_meier_answers_with_units_still_running()
    {
        var r = _client.KaplanMeier([1, 2], [2, 4], until: 3);
        Assert.Equal([0.75, 0.5], r.Points.Select(p => p.Survival));
        Assert.Equal(3, r.Points[1].AtRisk);
        Assert.Equal(2, r.Median);
        Assert.Null(r.MedianInterval.Upper);
        Assert.Equal(2.25, r.RestrictedMean.Mean);
        Assert.Null(_client.KaplanMeier([], [4]).Median);
        var e = Assert.Throws<AnalyticsException>(() => _client.KaplanMeier([1], [4], until: 5));
        Assert.Equal(("parameter_out_of_range", "until"), (e.ErrorCode, e.Parameter));
    }

    [Fact]
    public void A_cause_takes_its_share_of_all_units()
    {
        var r = _client.CumulativeIncidence([1, 2, 3, 4], ["seal", "motor", "seal", null]);
        Assert.Equal(["motor", "seal"], r.Causes.Select(c => c.Cause));
        Assert.Equal([0.25, 0.5], r.Causes[1].Points.Select(p => p.Incidence));
        Assert.Equal((1, 4.0), (r.Suspensions, r.LongestTime));
        Assert.Null(_client.CumulativeIncidence([1], ["seal"]).Causes[0].Points[0].Interval);
        var e = Assert.Throws<AnalyticsException>(() => _client.CumulativeIncidence([1, 2], ["seal"]));
        Assert.Equal(("dimension_mismatch", "causes"), (e.ErrorCode, e.Parameter));
    }

    [Fact]
    public void Survivors_lengthen_the_weibull_scale()
    {
        double[] failures = [55, 187, 216, 240, 244, 335];
        var alone = _client.WeibullMle(failures);
        var withSurvivors = _client.WeibullMle(failures, [361, 373, 375, 386]);
        Assert.True(withSurvivors.Scale > alone.Scale);
        Assert.InRange(withSurvivors.Shape, withSurvivors.Intervals.Shape.Lower, withSurvivors.Intervals.Shape.Upper);
        Assert.Equal(0.95, withSurvivors.Intervals.Confidence);
        var e = Assert.Throws<AnalyticsException>(() => _client.WeibullMle(failures, [10, -1]));
        Assert.Equal("suspension_times", e.Parameter);
        Assert.Equal(1, e.Index);
    }

    [Fact]
    public void Capability_intervals_bracket_the_indices()
    {
        double[] data = [9.8, 10.1, 10.0, 9.9, 10.2, 10.3, 9.7, 10.0, 10.1, 9.9, 10.4, 9.6, 10.0, 10.2, 9.8];
        var overall = _client.ProcessCapability(data, 11, 9);
        Assert.Equal(0.95, overall.Intervals.Confidence);
        Assert.InRange(overall.Ppk!.Value, overall.Intervals.Ppk!.Lower, overall.Intervals.Ppk.Upper);
        Assert.Null(overall.Intervals.Cpk);

        var within = _client.ProcessCapability(data, 11, 9, sigmaWithin: 0.2, sigmaWithinDf: 12, confidence: 0.90);
        Assert.Equal(0.90, within.Intervals.Confidence);
        Assert.InRange(within.Cpk!.Value, within.Intervals.Cpk!.Lower, within.Intervals.Cpk.Upper);

        double[][] groups = [[9.8, 10.1, 10.0, 9.9, 10.2], [10.3, 9.7, 10.0, 10.1, 9.9], [10.4, 9.6, 10.0, 10.2, 9.8]];
        var chart = _client.XbarRChart(groups);
        Assert.InRange(chart.SigmaHatDf!.Value, 0.1, 3 * 4);
        var composed = _client.ProcessCapability([.. groups.SelectMany(g => g)], 11, 9,
            sigmaWithin: chart.SigmaHat, sigmaWithinDf: chart.SigmaHatDf);
        Assert.NotNull(composed.Intervals.Cp);

        var e = Assert.Throws<AnalyticsException>(() => _client.ProcessCapability(data, 11, 9, sigmaWithinDf: 12));
        Assert.Equal("invalid_option", e.ErrorCode);
        Assert.Equal("sigma_within_df", e.Parameter);
    }

    [Fact]
    public void Named_sets_are_the_engines_and_the_default_is_the_three_sigma_test()
    {
        // Eight points above the centre line: Western Electric's run (eight) fires at the
        // eighth, Nelson's (nine) does not, and the default -- the 3-sigma test -- sees nothing.
        double[] eight = [1, 1, 1, 1, 1, 1, 1, 1];
        var we = _client.RunRules(eight, 3, 0, -3, RunRuleSet.WesternElectric);
        Assert.Equal([RunRule.EightOneSide], we[7].Violations);
        Assert.All(_client.RunRules(eight, 3, 0, -3, RunRuleSet.Nelson), p => Assert.Empty(p.Violations));
        Assert.All(_client.RunRules(eight, 3, 0, -3), p => Assert.Empty(p.Violations));
        Assert.Equal(
            _client.RunRules(eight, 3, 0, -3, RunRuleSet.Shewhart).Select(p => p.Violations.Count),
            _client.RunRules(eight, 3, 0, -3).Select(p => p.Violations.Count));
    }

    [Fact]
    public void Options_reach_the_engine()
    {
        double[][] variables = [[1, 2, 3, 4, 5, 6], [1, 3, 2, 5, 4, 6]];
        var pearson = _client.CorrelationMatrix(variables).Matrix[0][1];
        var kendall = _client.CorrelationMatrix(variables, CorrelationMethod.Kendall).Matrix[0][1];
        Assert.Equal(11.0 / 15.0, kendall, 12); // (C − D) / (n(n−1)/2) = (13 − 2) / 15
        Assert.NotEqual(pearson, kendall);

        var series = Enumerable.Range(0, 40).Select(i => Math.Sin(i * 0.7) + ((i * 37) % 11 - 5) / 4.0).ToArray();
        Assert.NotEqual(
            _client.AdfTest(series, AdfModel.None, 1).Statistic,
            _client.AdfTest(series, AdfModel.ConstantTrend, 1).Statistic);
    }

    [Fact]
    public void A_counter_classifies_each_increment_rather_than_assuming()
    {
        // A six-digit register passing 999 999, then a fall nothing explains.
        var steps = _client.CounterIncrements([0, 1, 2, 3], [999_995, 999_998, 4, 1], modulus: 1_000_000, maxRate: 100);
        Assert.Equal([IncrementKind.Normal, IncrementKind.Wrap, IncrementKind.Unexplained], steps.Select(s => s.Kind));
        Assert.Equal(6, steps[1].Increase);
        Assert.Null(steps[2].Increase);

        // A replacement between the readings: counted from the new register's start.
        var replaced = _client.CounterIncrements([0, 1, 2], [100, 120, 7],
            discontinuities: [new CounterDiscontinuity(1.5, 0, Last: 126)]);
        Assert.Equal(IncrementKind.Declared, replaced[1].Kind);
        Assert.Equal(13, replaced[1].Increase);

        var days = _client.CounterTotals([0, 6, 12, 24, 30], [0, 1, 3, 4, 2], [0, 24, 48]);
        Assert.Equal((3.0, 2, 0), (days[0].Increase, days[0].Pairs, days[0].Unexplained));
        Assert.Equal((1.0, 2, 1), (days[1].Increase, days[1].Pairs, days[1].Unexplained));

        var outside = Assert.Throws<AnalyticsException>(() => _client.CounterIncrements([0, 1], [1, 2],
            discontinuities: [new CounterDiscontinuity(5, 0)]));
        Assert.Equal("parameter_out_of_range", outside.ErrorCode);
        Assert.Equal("discontinuities.time", outside.Parameter);
        Assert.Equal(0, outside.Index);
    }

    [Fact]
    public void A_late_reading_is_told_from_a_counter_that_stopped()
    {
        double[] times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        var late = Assert.Single(_client.CounterStalls(times, [0, 10, 19, 30, 40, 40, 61, 70, 81, 91]));
        Assert.Equal((4, 4.0, 5.0), (late.First, late.Start, late.End));
        Assert.Equal((10.0, 11.0), (late.Missing, late.Excess));
        var stopped = Assert.Single(_client.CounterStalls(times, [0, 10, 19, 30, 40, 40, 50, 59, 70, 80]));
        Assert.Equal(0, stopped.Excess);

        var narrow = Assert.Throws<AnalyticsException>(() => _client.CounterStalls(times, times, window: 1));
        Assert.Equal(("parameter_out_of_range", "window"), (narrow.ErrorCode, narrow.Parameter));
    }

    [Fact]
    public void A_ratio_the_data_leave_open_has_no_upper_end()
    {
        var e = _client.TwoByTwoEffects([[30, 970], [15, 985]]);
        Assert.Equal(2.0, e.RelativeRisk.Estimate!.Value, 12);
        Assert.InRange(e.RelativeRisk.Lower, 1.09, 1.10);
        var open = _client.TwoByTwoEffects([[30, 970], [0, 1000]]);
        Assert.Null(open.RelativeRisk.Estimate);
        Assert.Null(open.RelativeRisk.Upper);
        Assert.True(open.RelativeRisk.Lower > 7 && open.RiskDifference.Lower > 0);

        var empty = Assert.Throws<AnalyticsException>(() => _client.TwoByTwoEffects([[1, 2], [0, 0]]));
        Assert.Equal(("degenerate_data", "table", 1), (empty.ErrorCode, empty.Parameter, empty.Index));
    }

    [Fact]
    public void Counts_are_charted_against_their_own_expectation()
    {
        var chart = _client.PoissonCusum([2, 3, 1, 2, 5, 8, 5, 6], [2, 2.5, 1.5, 2, 2, 3, 2, 2.5], 2);
        Assert.Equal([6, 7], chart.SignalIndices);
        Assert.Equal(ShiftSide.Upper, chart.Points[7].SignalSide);

        var impossible = Assert.Throws<AnalyticsException>(() => _client.PoissonCusum([0, 1], [0, 0], 2));
        Assert.Equal(("parameter_out_of_range", "expected", 1), (impossible.ErrorCode, impossible.Parameter, impossible.Index));
    }

    [Fact]
    public void Trend_direction_is_typed()
    {
        // Gaps shrinking: events coming more often.
        double[] times = [10, 19, 27, 34, 40, 45, 49, 52, 54, 55];
        var laplace = _client.LaplaceTrendTest(times, 56);
        Assert.Equal(TrendDirection.Increasing, laplace.Direction);
        Assert.Null(laplace.Df);
        Assert.Equal(times.Length, laplace.EventsUsed);

        var mil = _client.MilHdbk189Test(times, null);
        Assert.Equal(TrendDirection.Increasing, mil.Direction);
        Assert.Equal(2.0 * (times.Length - 1), mil.Df);
    }

    [Fact]
    public void Capability_without_a_within_sigma_says_so()
    {
        var result = _client.ProcessCapability([9.8, 10.1, 10.0, 10.3, 9.9, 10.2], 11, 9);
        Assert.Equal(SigmaSource.Overall, result.SigmaSource);
        Assert.Null(result.Cp);
        Assert.NotNull(result.Pp);
    }

    [Fact]
    public void An_equivalence_test_reads_its_margins_and_level_and_refuses_with_the_engines_codes()
    {
        double[] fill = [99.8, 100.1, 100.3, 99.9, 100.0, 100.2, 99.7, 100.1, 100.0, 99.9];
        var result = _client.TostOneSample(fill, 100, -0.5, 0.5);
        Assert.True(result.Equivalent);
        Assert.Equal(Math.Max(result.PLower, result.PUpper), result.PValue);
        Assert.Equal(9, result.Df);
        // A larger alpha is a narrower 1 - 2 alpha interval.
        var tight = _client.TostOneSample(fill, 100, -0.5, 0.5, 0.2);
        Assert.True(tight.CiUpper - tight.CiLower < result.CiUpper - result.CiLower);
        // Pooled variance is the pooled degrees of freedom.
        double[] other = [100.4, 99.6, 100.2, 100.0, 99.9, 100.3, 99.8, 100.1, 100.0];
        Assert.Equal(17, _client.TostTwoSample(fill, other, -0.5, 0.5, equalVariance: true).Df);
        Assert.NotEqual(17, _client.TostTwoSample(fill, other, -0.5, 0.5).Df);

        var margins = Assert.Throws<AnalyticsException>(() => _client.TostOneSample(fill, 100, 0.5, -0.5));
        Assert.Equal(("invalid_option", "high"), (margins.ErrorCode, margins.Parameter));
        var level = Assert.Throws<AnalyticsException>(() => _client.TostPaired(fill, fill[..10], -0.5, 0.5, 0.5));
        Assert.Equal(("parameter_out_of_range", "alpha"), (level.ErrorCode, level.Parameter));
        Assert.Equal(0.0, level.Details!.Value.GetProperty("exclusive_min").GetDouble());
        Assert.Equal(0.5, level.Details!.Value.GetProperty("exclusive_max").GetDouble());
        var flat = Assert.Throws<AnalyticsException>(() => _client.TostOneSample([2, 2, 2], 2, -1, 1));
        Assert.Equal(("degenerate_data", "data"), (flat.ErrorCode, flat.Parameter));
        var nan = Assert.Throws<AnalyticsException>(() => _client.TostTwoSample(fill, other, double.NaN, 0.5));
        Assert.Equal(("value_not_finite", "low"), (nan.ErrorCode, nan.Parameter));
    }

    [Fact]
    public void A_tolerance_interval_is_the_exact_factor_times_the_spread_and_refuses_with_the_engines_codes()
    {
        // 95 % of the population, 95 % confidence, n = 10: the exact factors, not the tabulated approximations.
        Assert.Equal(3.393429478712608, _client.ToleranceFactor(10, 0.95, 0.95, Sided.TwoSided), 9);
        Assert.Equal(2.9109634130781664, _client.ToleranceFactor(10, 0.95, 0.95, Sided.OneSided), 9);

        double[] diameters = [10.02, 9.98, 10.01, 10.00, 9.99, 10.03, 9.97, 10.01, 10.00, 9.99];
        foreach (var sided in Enum.GetValues<Sided>())
        {
            var t = _client.ToleranceInterval(diameters, 0.95, 0.95, sided);
            Assert.Equal(10, t.N);
            Assert.Equal(_client.ToleranceFactor(10, 0.95, 0.95, sided), t.K);
            Assert.Equal(t.Mean - t.K * t.StdDev, t.Lower, 12);
            Assert.Equal(t.Mean + t.K * t.StdDev, t.Upper, 12);
        }

        var count = Assert.Throws<AnalyticsException>(() => _client.ToleranceFactor(1, 0.95, 0.95, Sided.TwoSided));
        Assert.Equal(("parameter_out_of_range", "n"), (count.ErrorCode, count.Parameter));
        Assert.Equal(2.0, count.Details!.Value.GetProperty("min").GetDouble());
        Assert.Equal(1.0, count.Details!.Value.GetProperty("got").GetDouble());
        var negative = Assert.Throws<AnalyticsException>(() => _client.ToleranceFactor(-3, 0.95, 0.95, Sided.TwoSided));
        Assert.Equal(("parameter_out_of_range", "n"), (negative.ErrorCode, negative.Parameter));
        var level = Assert.Throws<AnalyticsException>(() => _client.ToleranceFactor(10, 1, 0.95, Sided.OneSided));
        Assert.Equal(("parameter_out_of_range", "coverage"), (level.ErrorCode, level.Parameter));
        Assert.Equal(0.0, level.Details!.Value.GetProperty("exclusive_min").GetDouble());
        Assert.Equal(1.0, level.Details!.Value.GetProperty("exclusive_max").GetDouble());
        var nan = Assert.Throws<AnalyticsException>(() => _client.ToleranceInterval(diameters, 0.95, double.NaN, Sided.TwoSided));
        Assert.Equal(("value_not_finite", "confidence"), (nan.ErrorCode, nan.Parameter));
        var flat = Assert.Throws<AnalyticsException>(() => _client.ToleranceInterval([2, 2, 2], 0.95, 0.95, Sided.TwoSided));
        Assert.Equal(("degenerate_data", "data"), (flat.ErrorCode, flat.Parameter));
        var few = Assert.Throws<AnalyticsException>(() => _client.ToleranceInterval([2], 0.95, 0.95, Sided.TwoSided));
        Assert.Equal(("insufficient_data", "data"), (few.ErrorCode, few.Parameter));
    }

    [Fact]
    public void Hotelling_contributions_rank_the_variables_after_a_signal_and_refuse_with_the_engines_codes()
    {
        // Correlation 0.9: one variable up while the other falls — T² = 20, each entry 19 (not shares).
        var reference = new HotellingEstimates([0.0, 0.0], [[1.0, 0.9], [0.9, 1.0]], 50);
        var c = _client.HotellingContributions([1.0, -1.0], reference);
        Assert.Equal(20.0, c.T2, 9);
        Assert.All(c.DropOne, v => Assert.Equal(19.0, v, 9));
        Assert.True(c.Z[0] > 0 && c.Z[1] < 0);
        Assert.Equal(c.DropOne[0], c.Z[0] * c.Z[0], 9);
        Assert.Equal(1.0, c.Unconditional[0], 9);
        Assert.True(c.DropOne.Sum() > c.T2);

        // A subgroup of 4 carries its size: T² and the entries are 4 times, Z is 2 times.
        var sub = new HotellingSubgroupEstimates([0.0, 0.0], [[1.0, 0.9], [0.9, 1.0]], 20, 4);
        var s = _client.HotellingSubgroupContributions([1.0, -1.0], sub);
        Assert.Equal(80.0, s.T2, 9);
        Assert.Equal(2 * c.Z[0], s.Z[0], 9);

        var wrongLength = Assert.Throws<AnalyticsException>(() => _client.HotellingContributions([1.0], reference));
        Assert.Equal(("dimension_mismatch", "observation"), (wrongLength.ErrorCode, wrongLength.Parameter));
        var nan = Assert.Throws<AnalyticsException>(() => _client.HotellingContributions([1.0, double.NaN], reference));
        Assert.Equal(("value_not_finite", "observation"), (nan.ErrorCode, nan.Parameter));
        var singular = Assert.Throws<AnalyticsException>(() =>
            _client.HotellingContributions([1.0, 2.0], reference with { Covariance = [[1.0, 1.0], [1.0, 1.0]] }));
        Assert.Equal(("degenerate_data", "observation"), (singular.ErrorCode, singular.Parameter));
        var oneEach = Assert.Throws<AnalyticsException>(() =>
            _client.HotellingSubgroupContributions([1.0, 2.0], sub with { N = 1 }));
        Assert.Equal(("insufficient_data", "reference.n"), (oneEach.ErrorCode, oneEach.Parameter));
        var shortMean = Assert.Throws<AnalyticsException>(() => _client.HotellingSubgroupContributions([1.0], sub));
        Assert.Equal(("dimension_mismatch", "subgroup_mean"), (shortMean.ErrorCode, shortMean.Parameter));
    }

    [Fact]
    public void A_subgroup_hotelling_chart_sees_a_drift_between_subgroups_and_refuses_with_the_engines_codes()
    {
        double[][][] groups =
        [
            [[1.0, 1.1], [1.2, 1.0], [0.9, 1.3]], [[2.0, 2.2], [2.1, 1.9], [1.8, 2.1]],
            [[3.1, 3.0], [2.9, 3.3], [3.0, 3.1]], [[4.0, 4.2], [4.2, 3.9], [3.8, 4.1]],
            [[5.0, 5.2], [5.1, 4.9], [4.9, 5.1]],
        ];
        var one = _client.HotellingSubgroupPhaseI(groups);
        Assert.Equal(5, one.T2.Count);
        Assert.Equal((5, 3), (one.Estimates.M, one.Estimates.N));
        // The estimates are the reference of Phase II, whose limit (for new subgroups) is the larger.
        var two = _client.HotellingSubgroupPhaseII(groups[..2], one.Estimates);
        Assert.Equal(one.T2.Take(2), two.T2);
        Assert.True(two.Ucl > one.Ucl);
        Assert.Empty(_client.HotellingSubgroupPhaseII([], one.Estimates).T2);

        var alpha = Assert.Throws<AnalyticsException>(() => _client.HotellingSubgroupPhaseI(groups, 1));
        Assert.Equal(("parameter_out_of_range", "alpha"), (alpha.ErrorCode, alpha.Parameter));
        double[][][] odd = [groups[0], groups[1][..2], groups[2], groups[3], groups[4]];
        var size = Assert.Throws<AnalyticsException>(() => _client.HotellingSubgroupPhaseI(odd));
        Assert.Equal(("dimension_mismatch", "subgroups", 1), (size.ErrorCode, size.Parameter, size.Index));
        var small = Assert.Throws<AnalyticsException>(() =>
            _client.HotellingSubgroupPhaseII(groups[..1], one.Estimates with { N = 4 }));
        Assert.Equal(("dimension_mismatch", "subgroups"), (small.ErrorCode, small.Parameter));
    }

    [Fact]
    public void A_hotelling_chart_flags_the_point_that_breaks_the_correlation_and_refuses_with_the_engines_codes()
    {
        double[][] rows =
        [
            [1.0, 1.1], [2.0, 1.9], [3.0, 3.2], [4.0, 3.9], [5.0, 5.1],
            [6.0, 5.8], [7.0, 7.2], [8.0, 7.9], [4.5, 1.5],
        ];
        var one = _client.HotellingPhaseI(rows);
        // Neither variable leaves its range, the pair leaves the correlation: the last row.
        Assert.Equal([8], one.OutOfControl);
        Assert.False(one.InControl);
        Assert.Equal(9, one.T2.Count);
        Assert.Equal(9, one.Estimates.M);
        Assert.Equal(2, one.Estimates.Mean.Count);
        // The estimates are the reference of Phase II, whose limit (an F quantile) is the larger.
        var two = _client.HotellingPhaseII(rows[..2], one.Estimates);
        Assert.Equal(one.T2.Take(2), two.T2);
        Assert.True(two.Ucl > one.Ucl);
        Assert.Empty(_client.HotellingPhaseII([], one.Estimates).T2);

        var alpha = Assert.Throws<AnalyticsException>(() => _client.HotellingPhaseI(rows, 0));
        Assert.Equal(("parameter_out_of_range", "alpha"), (alpha.ErrorCode, alpha.Parameter));
        Assert.Equal(0.0, alpha.Details!.Value.GetProperty("exclusive_min").GetDouble());
        Assert.Equal(1.0, alpha.Details!.Value.GetProperty("exclusive_max").GetDouble());
        var few = Assert.Throws<AnalyticsException>(() => _client.HotellingPhaseI(rows[..3]));
        Assert.Equal(("insufficient_data", "data"), (few.ErrorCode, few.Parameter));
        var ragged = Assert.Throws<AnalyticsException>(() => _client.HotellingPhaseI([[1, 2], [3, 4], [5], [7, 8], [9, 10]]));
        Assert.Equal(("dimension_mismatch", "data", 2), (ragged.ErrorCode, ragged.Parameter, ragged.Index));
        var flat = Assert.Throws<AnalyticsException>(() => _client.HotellingPhaseI([[1, 5], [2, 5], [3, 5], [4, 5], [5, 5]]));
        Assert.Equal(("degenerate_data", "data"), (flat.ErrorCode, flat.Parameter));
        var nan = Assert.Throws<AnalyticsException>(() => _client.HotellingPhaseI([[1, 2], [3, double.NaN], [5, 6], [7, 9]]));
        Assert.Equal("value_not_finite", nan.ErrorCode);
        var small = Assert.Throws<AnalyticsException>(() =>
            _client.HotellingPhaseII(rows[..2], one.Estimates with { M = 2 }));
        Assert.Equal(("insufficient_data", "reference.m"), (small.ErrorCode, small.Parameter));
        var wide = Assert.Throws<AnalyticsException>(() =>
            _client.HotellingPhaseII([[1, 2, 3]], one.Estimates));
        Assert.Equal(("dimension_mismatch", "observations"), (wide.ErrorCode, wide.Parameter));
    }

    [Fact]
    public void A_type1_gage_study_reads_its_settings_and_refuses_with_the_engines_codes()
    {
        double[] readings = [10.02, 9.98, 10.05, 10.01, 9.97, 10.03, 10.0, 10.04];
        var r = _client.Type1GageStudy(readings, 10, 9, 11);
        Assert.Equal(8, r.N);
        Assert.Equal(7, r.Df);
        // The defaults: Cg = 0.2 T / 6 s, Cgk = (0.1 T - |bias|) / 3 s.
        Assert.Equal(0.4 / (6 * r.StdDev), r.Cg, 12);
        Assert.Equal((0.2 - Math.Abs(r.Bias)) / (3 * r.StdDev), r.Cgk, 12);
        Assert.True(r.Cgk < r.Cg);
        Assert.Equal(20 / r.Cgk, r.PercentVarRepeatabilityAndBias!.Value, 9);
        // Another edition is a setting; null is the default.
        var other = _client.Type1GageStudy(readings, 10, 9, 11, 0.15, 4);
        Assert.Equal(r.Cg * 0.75 * 1.5, other.Cg, 12);
        Assert.Equal(r.Cg, _client.Type1GageStudy(readings, 10, 9, 11, null, null).Cg);
        // A bias that fills the band: a negative Cgk and no percentage.
        var filled = _client.Type1GageStudy(readings, 9.5, 9, 11);
        Assert.True(filled.Cgk < 0);
        Assert.Null(filled.PercentVarRepeatabilityAndBias);

        var limits = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy(readings, 10, 11, 9));
        Assert.Equal(("invalid_option", "usl"), (limits.ErrorCode, limits.Parameter));
        var fraction = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy(readings, 10, 9, 11, 0));
        Assert.Equal(("parameter_out_of_range", "tolerance_fraction"), (fraction.ErrorCode, fraction.Parameter));
        Assert.Equal(0.0, fraction.Details!.Value.GetProperty("exclusive_min").GetDouble());
        Assert.Equal(1.0, fraction.Details!.Value.GetProperty("max").GetDouble());
        var multiple = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy(readings, 10, 9, 11, null, -6));
        Assert.Equal(("parameter_out_of_range", "sigma_multiple"), (multiple.ErrorCode, multiple.Parameter));
        var flat = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy([2, 2, 2], 2, 0, 4));
        Assert.Equal(("degenerate_data", "measurements"), (flat.ErrorCode, flat.Parameter));
        var few = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy([2], 2, 0, 4));
        Assert.Equal(("insufficient_data", "measurements"), (few.ErrorCode, few.Parameter));
        var nan = Assert.Throws<AnalyticsException>(() => _client.Type1GageStudy(readings, double.NaN, 9, 11));
        Assert.Equal(("value_not_finite", "reference"), (nan.ErrorCode, nan.Parameter));
    }

    [Fact]
    public void A_missing_key_fails_rather_than_reading_as_zero()
    {
        Assert.ThrowsAny<JsonException>(() =>
            JsonSerializer.Deserialize("""{"statistic": 1.5, "df": 2}""", AnalyticsJson.Default.TestResult));
        Assert.ThrowsAny<JsonException>(() =>
            JsonSerializer.Deserialize("""{"statistic": 1.5, "df": null, "p_value": 0.2}""", AnalyticsJson.Default.TestResult));
        Assert.ThrowsAny<JsonException>(() =>
            JsonSerializer.Deserialize("""{"statistic": 1, "p_value": 0.2, "direction": "sideways", "events_used": 3, "df": null}""",
                AnalyticsJson.Default.TrendTestResult));
    }

    [Fact]
    public void A_forecast_total_and_when_it_reaches_a_level()
    {
        // About 760 a day, 4 820 in stock: the total crosses it in the 7th day.
        double[] use = [.. Enumerable.Range(0, 30).Select(i => 760.0 + 15 * Math.Sin(i))];
        var r = _client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 20,
            crossing: new Crossing(PassageOf.Total, 4820, [0.1, 0.5, 0.9], Paths: 2000, Seed: 7));

        var day7 = r.Forecasts[6];
        Assert.Equal(r.Forecasts.Take(7).Sum(f => f.Mean), day7.Cumulative.Mean, 9);
        var p = day7.Cumulative.Prediction!;
        Assert.True(p.Lower < day7.Cumulative.Mean && day7.Cumulative.Mean < p.Upper);

        var fp = r.FirstPassage!;
        Assert.Equal(4820, fp.Threshold);
        Assert.Equal(2000, fp.Paths);
        Assert.Equal(1.0, fp.Probability);
        var times = fp.Quantiles.Select(q => q.Time!.Value).ToArray();
        Assert.True(times[0] < times[1] && times[1] < times[2]);
        Assert.InRange(times[1], 6.0, 7.0);

        // The same seed, the same times; without crossing, no first passage.
        var again = _client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 20,
            crossing: new Crossing(PassageOf.Total, 4820, [0.1, 0.5, 0.9], Paths: 2000, Seed: 7));
        Assert.Equal(times, again.FirstPassage!.Quantiles.Select(q => q.Time!.Value).ToArray());
        Assert.Null(_client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 3).FirstPassage);
    }

    [Fact]
    public void A_crossing_of_the_value_is_not_the_one_of_the_total()
    {
        // Falling by about half a unit a day from 85: 60 is weeks off, while the
        // total of the coming days is past 60 on the first.
        double[] flow = [.. Enumerable.Range(0, 30).Select(i => 99.5 - 0.5 * i + 0.1 * Math.Sin(i))];
        ExponentialSmoothingResult Follow(PassageOf of) => _client.ExponentialSmoothing(flow, SmoothingMethod.Holt, horizon: 100,
            crossing: new Crossing(of, 60, [0.5], Paths: 2000, Seed: 7));

        // Half the futures are there about when the forecast itself is.
        var value = Follow(PassageOf.Value);
        Assert.Equal(PassageOf.Value, value.FirstPassage!.Of);
        var step = value.Forecasts.TakeWhile(f => f.Mean > 60).Count() + 1;
        Assert.InRange(step, 30, 60);
        Assert.InRange(value.FirstPassage.Quantiles[0].Time!.Value, step - 2, step + 1);

        var total = Follow(PassageOf.Total);
        Assert.Equal(PassageOf.Total, total.FirstPassage!.Of);
        Assert.InRange(total.FirstPassage.Quantiles[0].Time!.Value, 0, 1);

        // Zero is a level a value can fall to.
        var zero = _client.ExponentialSmoothing(flow, SmoothingMethod.Holt, horizon: 5, crossing: new Crossing(PassageOf.Value, 0));
        Assert.Equal(0.0, zero.FirstPassage!.Probability);
    }

    [Fact]
    public void The_form_is_chosen_from_the_data_unless_the_trend_is_given()
    {
        double[] season = [6, -3, -4, 1];
        double[] x = [.. Enumerable.Range(0, 32).Select(i => 100 + 1.5 * i + season[i % 4] + 0.3 * (i * 7 % 5))];
        var chosen = _client.ExponentialSmoothing(x, SmoothingMethod.Ets, period: 4, horizon: 8);
        Assert.Equal((SmoothingTrend.Additive, true), (chosen.Form!.Trend, chosen.Form.Seasonal));
        Assert.Equal(["alpha", "beta", "gamma"], chosen.Estimated);
        Assert.InRange(chosen.Forecasts[7].Mean, 100 + 1.5 * 39 + 1 - 1, 100 + 1.5 * 39 + 1 + 2);
        Assert.All(chosen.Residuals, e => Assert.NotNull(e));

        var damped = _client.ExponentialSmoothing(x, SmoothingMethod.Ets, trend: SmoothingTrend.Damped);
        Assert.Equal((SmoothingTrend.Damped, false), (damped.Form!.Trend, damped.Form.Seasonal));
        Assert.InRange(damped.Phi!.Value, 0.8, 0.98);
        Assert.Null(_client.ExponentialSmoothing(x, SmoothingMethod.Holt).Form);

        var given = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(x, SmoothingMethod.Ets, alpha: 0.3));
        Assert.Equal(("invalid_option", "alpha"), (given.ErrorCode, given.Parameter));
        var unread = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(x, SmoothingMethod.Holt, trend: SmoothingTrend.None));
        Assert.Equal(("invalid_option", "trend"), (unread.ErrorCode, unread.Parameter));
    }

    [Fact]
    public void A_crossing_the_model_cannot_follow_is_refused()
    {
        double[] use = [.. Enumerable.Range(0, 30).Select(i => 760.0 + 15 * Math.Sin(i))];
        var zero = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 5, crossing: new Crossing(PassageOf.Total, 0)));
        Assert.Equal("invalid_option", zero.ErrorCode);
        Assert.Equal("crossing.threshold", zero.Parameter);

        var noHorizon = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(use, SmoothingMethod.Simple, crossing: new Crossing(PassageOf.Total, 100)));
        Assert.Equal("parameter_out_of_range", noHorizon.ErrorCode);
        Assert.Equal("horizon", noHorizon.Parameter);

        var q = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 5, crossing: new Crossing(PassageOf.Total, 100, [0.5, 1.5])));
        Assert.Equal("parameter_out_of_range", q.ErrorCode);
        Assert.Equal("crossing.quantiles", q.Parameter);
        Assert.Equal(1, q.Index);

        var mult = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(use, SmoothingMethod.HoltWinters, period: 4,
            seasonality: Seasonality.Multiplicative, horizon: 5, crossing: new Crossing(PassageOf.Total, 100)));
        Assert.Equal("crossing", mult.Parameter);

        // At most 1e9 simulated steps: 100 000 steps take at most 10 000 futures.
        var many = Assert.Throws<AnalyticsException>(() => _client.ExponentialSmoothing(use, SmoothingMethod.Simple, horizon: 100_000, crossing: new Crossing(PassageOf.Total, 100, Paths: 20_000)));
        Assert.Equal("crossing.paths", many.Parameter);
        Assert.Equal(10_000, many.Details!.Value.GetProperty("max").GetDouble());
    }

    [Fact]
    public void A_variables_chart_given_its_sigma_builds_its_limits_on_it()
    {
        double[][] groups = [[9.8, 10.1, 10.0, 9.9, 10.2], [10.3, 9.7, 10.0, 10.1, 9.9], [10.4, 9.6, 10.0, 10.2, 9.8]];
        var free = _client.XbarRChart(groups);
        var fixedSigma = _client.XbarRChart(groups, sigma: 0.2);

        // The centre line is still the grand mean; the half-width is 3 sigma / sqrt(n).
        Assert.Equal(free.XbarCl, fixedSigma.XbarCl, 12);
        Assert.Equal(3 * 0.2 / Math.Sqrt(5), fixedSigma.XbarUcl - fixedSigma.XbarCl, 12);
        Assert.Equal(0.2, fixedSigma.SigmaHat);
        Assert.Null(fixedSigma.SigmaHatDf);
        Assert.NotNull(free.SigmaHatDf);

        var s = _client.XbarSChart(groups, sigma: 0.2);
        Assert.Equal(0.2, s.SigmaHat);
        var i = _client.ImrChart([1.0, 1.4, 0.9, 1.2], sigma: 0.2);
        Assert.Equal(3 * 0.2, i.IUcl - i.ICl, 12);

        var e = Assert.Throws<AnalyticsException>(() => _client.ImrChart([1.0, 1.4], sigma: 0.0));
        Assert.Equal("parameter_out_of_range", e.ErrorCode);
        Assert.Equal("sigma", e.Parameter);
    }
    [Fact]
    public void Short_run_charts_put_every_group_on_one_scale()
    {
        // Part 0 is aimed at 10 and varies by about 0.2, part 1 at 20 and by about 0.1.
        double[] values = [10.2, 20.1, 10.0, 19.9, 10.1, 20.1];
        int[] groups = [0, 1, 0, 1, 0, 1];
        var z = _client.ShortRunStandardizedChart(values, groups, [10, 20], spreads: [0.2, 0.1]);
        Assert.Equal(ShortRunScale.Standardized, z.Scale);
        Assert.Equal(3.0, z.IUcl);
        Assert.Equal(0.0, z.ICl);
        Assert.Equal(1.0, z.SigmaHat);
        Assert.Equal(1.0, z.IPoints[0].Value, 12);
        Assert.Equal(groups, z.Groups);
        Assert.Equal([0.2, 0.1], z.GroupSpreads);

        var d = _client.ShortRunDeviationChart(values, groups, [10, 20]);
        Assert.Equal(ShortRunScale.Deviation, d.Scale);
        Assert.Empty(d.GroupSpreads);
        Assert.Equal(0.0, d.ICl);

        var p = _client.ShortRunPChart([[10, 100], [25, 50], [20, 100]], [0, 1, 0], [0.1, 0.5]);
        Assert.Equal(0.0, p.Points[0].Z);
        Assert.True(p.Points[2].OutOfControl);
        Assert.False(p.InControl);
        Assert.Equal([0.1, 0.5], p.GroupCenters);

        // A centre for one group, the other estimated.
        var some = _client.ShortRunPChart([[3, 50], [25, 50], [5, 50]], [0, 1, 0], [null, 0.5]);
        Assert.Equal([0.08, 0.5], some.GroupCenters);
        Assert.Equal([true, false], some.GroupEstimated);
    }

    [Fact]
    public void Short_run_refusals_carry_the_vocabulary()
    {
        double[] values = [1.0, 2.0, 3.0];
        var beyond = Assert.Throws<AnalyticsException>(
            () => _client.ShortRunDeviationChart(values, [0, 1, 2], [0, 1]));
        Assert.Equal("parameter_out_of_range", beyond.ErrorCode);
        Assert.Equal("groups", beyond.Parameter);
        Assert.Equal(2, beyond.Index);

        var few = Assert.Throws<AnalyticsException>(
            () => _client.ShortRunStandardizedChart(values, [0, 1, 1], [0, 1]));
        Assert.Equal("insufficient_data", few.ErrorCode);
        Assert.Equal(0, few.Index);

        var negative = Assert.Throws<AnalyticsException>(
            () => _client.ShortRunDeviationChart(values, [0, -1, 0], [0, 1]));
        Assert.Equal("count_not_whole", negative.ErrorCode);
    }
}
