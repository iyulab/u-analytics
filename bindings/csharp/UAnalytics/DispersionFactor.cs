using System.Text.Json.Nodes;

namespace UAnalytics;

/// <summary>
/// The factor φ an attributes short-run chart scales every standard error by, one for all groups:
/// a number (converted implicitly; the φ of an earlier study) or <see cref="Estimated"/>.
/// </summary>
public readonly record struct DispersionFactor
{
    private readonly double? _value;

    private DispersionFactor(double? value) => _value = value;

    /// <summary>
    /// Estimated from the samples being charted: the mean moving range of the standardized values
    /// over d₂, between successive samples of the same group (at least two such ranges).
    /// </summary>
    public static DispersionFactor Estimated => default;

    /// <summary>A known φ, at least 0; 1 is no correction.</summary>
    public static DispersionFactor Known(double phi) => new(phi);

    /// <summary>A known φ.</summary>
    public static implicit operator DispersionFactor(double phi) => Known(phi);

    internal JsonNode? ToJson()
        => _value is { } phi ? Request.Num("phi", phi) : JsonValue.Create("estimate");
}
