using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LlamaLauncher.Models;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// Recommended sampling settings for the selected model: the values the model's authors embedded in the .gguf
/// (<c>general.sampling.*</c>, shown straight away), and on request the ones in its Hugging Face repos
/// (<c>generation_config.json</c> and the model card). New models start from the embedded values when the file
/// has them, instead of LlamaLauncher's fixed defaults.
/// </summary>
public sealed partial class MainViewModel
{
    private const string RecommendedIdleText =
        "Finds the sampling settings the model's authors recommend: in this file, then on Hugging Face.";

    internal const string GgufSourceText = "this file's GGUF metadata";

    private readonly HuggingFace _huggingFace = new();
    private CancellationTokenSource? _recommendedCancel;
    /// <summary>Profile key the shown recommendations belong to.</summary>
    private string? _recommendedKey;

    public ObservableCollection<SamplingRecommendationItem> SamplingRecommendations { get; } = new();

    public RelayCommand FindRecommendedCommand { get; private set; } = null!;

    private void InitializeRecommended()
    {
        FindRecommendedCommand = new RelayCommand(_ => FindRecommended(), _ => Editor is not null && !_isFindingRecommended);
    }

    private bool _isFindingRecommended;
    public bool IsFindingRecommended
    {
        get => _isFindingRecommended;
        private set
        {
            if (!SetProperty(ref _isFindingRecommended, value)) return;
            OnPropertyChanged(nameof(FindRecommendedButtonText));
            FindRecommendedCommand.RaiseCanExecuteChanged();
        }
    }

    public string FindRecommendedButtonText => _isFindingRecommended ? "Searching..." : "Find on Hugging Face";

    private string _recommendedStatus = RecommendedIdleText;
    public string RecommendedStatus { get => _recommendedStatus; private set => SetProperty(ref _recommendedStatus, value); }

    public bool HasSamplingRecommendations => SamplingRecommendations.Count > 0;

    // ---- Keeping the list in step with the selected profile -------------------------------------------

    /// <summary>Called from <see cref="OnEditorChanged"/>: a different profile gets its own list.</summary>
    private void UpdateRecommendedForEditor()
    {
        if (string.Equals(_recommendedKey, _editorKey, StringComparison.Ordinal)) return;

        _recommendedCancel?.Cancel();
        if (_isFindingRecommended) IsFindingRecommended = false;
        _recommendedKey = _editorKey;
        SetRecommendations(Array.Empty<SamplingRecommendation>());
        RecommendedStatus = RecommendedIdleText;

        if (Editor is null) return;
        if (EmbeddedRecommendation(Editor.FileName) is { } embedded)
        {
            SetRecommendations(new[] { embedded });
            RecommendedStatus = "This file carries its authors' sampling settings. Hugging Face may list more (e.g. per mode).";
        }
        FindRecommendedCommand?.RaiseCanExecuteChanged();
    }

    /// <summary>The <c>general.sampling.*</c> values in <paramref name="fileName"/>'s header, if it was read and has them.</summary>
    private SamplingRecommendation? EmbeddedRecommendation(string fileName)
    {
        var info = CachedInfo(fileName);
        if (GgufSampling.FromMetadata(info?.General) is not { } values) return null;
        var evidence = string.Join(", ", info!.General!
            .Where(kv => kv.Key.StartsWith("general.sampling.", StringComparison.Ordinal))
            .Select(kv => $"{kv.Key} = {kv.Value}"));
        return new SamplingRecommendation("General", values, SamplingSourceKind.Gguf, GgufSourceText, evidence, null);
    }

    private void SetRecommendations(IEnumerable<SamplingRecommendation> recs)
    {
        SamplingRecommendations.Clear();
        foreach (var r in recs) SamplingRecommendations.Add(new SamplingRecommendationItem(r, ApplySamplingRecommendation, OpenUrl));
        OnPropertyChanged(nameof(HasSamplingRecommendations));
    }

    // ---- Looking it up --------------------------------------------------------------------------------

    private async void FindRecommended()
    {
        if (Editor is null || _isFindingRecommended) return;

        var key = _editorKey;
        var fileName = Editor.FileName;
        var userRepo = Editor.HfRepo.Trim();
        var info = CachedInfo(fileName) ?? await Task.Run(() => GgufInfoReader.Get(ModelPath(fileName)));
        if (!string.Equals(key, _editorKey, StringComparison.Ordinal)) return;

        var repos = new List<string>();
        if (userRepo.Length > 0)
        {
            if (HuggingFace.RepoId(userRepo) is { } id) repos.Add(id);
            else
            {
                RecommendedStatus = $"\"{userRepo}\" isn't a Hugging Face model repo. Use owner/name or the repo's URL.";
                return;
            }
        }
        repos.AddRange(GgufSampling.Repos(info?.General).Where(r => !repos.Contains(r, StringComparer.OrdinalIgnoreCase)));
        var term = GgufSampling.SearchTerm(info?.General, fileName);

        _recommendedCancel?.Cancel();
        var cts = new CancellationTokenSource();
        _recommendedCancel = cts;
        IsFindingRecommended = true;
        RecommendedStatus = repos.Count > 0 ? "Reading " + repos[0] + " on Hugging Face..." : $"Searching Hugging Face for \"{term}\"...";
        try
        {
            var result = await _huggingFace.LookupAsync(repos, term, cts.Token);
            if (cts.IsCancellationRequested || !string.Equals(key, _editorKey, StringComparison.Ordinal)) return;

            var all = new List<SamplingRecommendation>();
            if (EmbeddedRecommendation(fileName) is { } embedded) all.Add(embedded);
            all.AddRange(result.Recommendations.Where(r => !all.Any(a => a.Label == r.Label && a.Values == r.Values)));
            SetRecommendations(all);

            var found = result.Recommendations.Count;
            var head = found > 0
                ? $"Found {found} set{(found == 1 ? string.Empty : "s")} in {string.Join(", ", result.ReposChecked)}."
                : string.Empty;
            RecommendedStatus = string.Join(" ", new[] { head }.Concat(result.Notes).Where(s => s.Length > 0));
            AppendLog($"Recommended settings for \"{Editor?.ProfileName}\": " + RecommendedStatus);
        }
        catch (OperationCanceledException)
        {
            // Another profile was selected.
        }
        catch (Exception ex)
        {
            // async void: an escaping exception would end the process.
            RecommendedStatus = "The lookup failed: " + ex.Message;
        }
        finally
        {
            if (ReferenceEquals(cts, _recommendedCancel)) IsFindingRecommended = false;
        }
    }

    private void ApplySamplingRecommendation(SamplingRecommendationItem item)
    {
        if (Editor is null) return;
        var rec = item.Recommendation;
        Editor.ApplySampling(rec.Values, rec.SourceText);
        AppendLog($"Sampling for \"{Editor.ProfileName}\" set from {rec.SourceText}: {rec.Values.Describe()}. Save to keep it.");
    }

    // ---- New models -----------------------------------------------------------------------------------

    /// <summary>
    /// Gives models just found in the models folder (not set up, sampling never set from a source) the sampling
    /// values embedded in their .gguf, so they start from their authors' settings rather than LlamaLauncher's
    /// fixed ones. Runs after the headers have been read; offline. Returns true when a profile changed.
    /// </summary>
    private bool ApplyEmbeddedSamplingToNewModels()
    {
        var changed = false;
        foreach (var cfg in _config.Models.Values.ToList())
        {
            if (!_onDisk.Contains(cfg.FileName) || _drafts.ContainsKey(cfg.ProfileName)) continue;
            if (string.Equals(_editorKey, cfg.ProfileName, StringComparison.Ordinal) && Editor is { IsDirty: true }) continue;
            if (!ApplyEmbeddedSampling(cfg, CachedInfo(cfg.FileName))) continue;

            changed = true;
            if (string.Equals(_editorKey, cfg.ProfileName, StringComparison.Ordinal) && Editor is not null) Editor.LoadFrom(cfg.Clone());
            AppendLog($"New model \"{cfg.ProfileName}\": sampling set from {GgufSourceText} " +
                      $"(temp {cfg.Temperature.ToString(System.Globalization.CultureInfo.InvariantCulture)}, " +
                      $"top-p {cfg.TopP.ToString(System.Globalization.CultureInfo.InvariantCulture)}, top-k {cfg.TopK}, " +
                      $"min-p {cfg.MinP.ToString(System.Globalization.CultureInfo.InvariantCulture)}).");
        }
        return changed;
    }

    private static void CopySampling(ModelConfig from, ModelConfig to)
    {
        to.SamplingEnabled = from.SamplingEnabled;
        to.Temperature = from.Temperature;
        to.TopP = from.TopP;
        to.TopK = from.TopK;
        to.MinP = from.MinP;
        to.PresencePenalty = from.PresencePenalty;
        to.SamplingSource = from.SamplingSource;
    }

    /// <summary>
    /// Sets a new (not yet set up) profile's sampling from the values embedded in <paramref name="info"/>'s header.
    /// False when the profile is set up, already has a sampling source, or the file has no embedded values.
    /// </summary>
    internal static bool ApplyEmbeddedSampling(ModelConfig cfg, GgufInfo? info)
    {
        if (cfg.IsConfigured || cfg.SamplingSource.Length > 0) return false;
        if (GgufSampling.FromMetadata(info?.General) is not { } values) return false;
        values.ApplyTo(cfg);
        cfg.SamplingSource = GgufSourceText;
        return true;
    }
}
