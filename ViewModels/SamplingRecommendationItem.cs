using System;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>One set of recommended sampling settings in the tune sheet's Sampling section.</summary>
public sealed class SamplingRecommendationItem : ObservableObject
{
    public SamplingRecommendationItem(SamplingRecommendation rec, Action<SamplingRecommendationItem> apply, Action<string> open)
    {
        Recommendation = rec;
        ApplyCommand = new RelayCommand(_ => apply(this));
        OpenSourceCommand = new RelayCommand(_ => { if (rec.Url is not null) open(rec.Url); }, _ => rec.Url is not null);
    }

    public SamplingRecommendation Recommendation { get; }

    /// <summary>"Thinking · Qwen/Qwen3-8B model card".</summary>
    public string Title => Recommendation.Label == "General"
        ? Recommendation.Source
        : $"{Recommendation.Label} · {Recommendation.Source}";

    public string ValuesText => Recommendation.Values.Describe();

    /// <summary>What the source leaves out and what Apply does with it, or why the repeat penalty isn't applied.</summary>
    public string NoteText
    {
        get
        {
            var v = Recommendation.Values;
            var parts = new System.Collections.Generic.List<string>();
            var missing = v.Missing();
            if (missing.Length > 0) parts.Add($"Not given: {missing} (Apply turns those off).");
            if (v.RepeatPenalty is { } rp && Math.Abs(rp - 1) > 1e-9)
                parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"Also recommends a repeat penalty of {rp}: add --repeat-penalty {rp} to Extra arguments if you want it."));
            if (Recommendation.Kind == SamplingSourceKind.ModelCard)
                parts.Add("Read from the card's text; check it against the line below.");
            return string.Join(" ", parts);
        }
    }

    public bool HasNote => NoteText.Length > 0;

    public string Evidence => Recommendation.Evidence;

    public RelayCommand ApplyCommand { get; }
    public RelayCommand OpenSourceCommand { get; }

    public bool HasUrl => Recommendation.Url is not null;
}
