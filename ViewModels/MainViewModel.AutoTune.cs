using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LlamaLauncher.Models;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// Auto-tune: works out the best settings for the selected model on this PC (<see cref="AutoTuner"/>), checks
/// them with llama.cpp's own <c>llama-fit-params</c>, and shows them as cards in Quick tune. New models found in
/// the models folder are tuned the same way before the user first opens them. After each load, llama.cpp's
/// memory breakdown is stored so later estimates for that model file are corrected.
/// </summary>
public sealed partial class MainViewModel
{
    private const string AutoTuneIdleText = "Finds the best context, KV cache and GPU layout for this model on this PC.";

    private readonly LlamaMemoryLog _memoryLog = new();
    /// <summary>The profile whose output <see cref="_memoryLog"/> is reading (set before the server starts).</summary>
    private ModelConfig? _memoryLogProfile;
    private readonly Dictionary<string, double> _computeScales = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _newModelTuneTried = new(StringComparer.Ordinal);
    private CancellationTokenSource? _tuneCancel;
    private bool _tuningNewModels;
    /// <summary>Profile key the shown recommendations belong to.</summary>
    private string? _tunedProfileKey;

    public ObservableCollection<TuneRecommendation> TuneRecommendations { get; } = new();

    public RelayCommand AutoTuneCommand { get; private set; } = null!;

    private void InitializeAutoTune()
    {
        AutoTuneCommand = new RelayCommand(_ => RunAutoTune(), _ => Editor is not null && !_isAutoTuning && !_isBenchmarking);
        _memoryLog.Reported += OnMemoryReported;
    }

    private bool _isAutoTuning;
    public bool IsAutoTuning
    {
        get => _isAutoTuning;
        private set
        {
            if (!SetProperty(ref _isAutoTuning, value)) return;
            OnPropertyChanged(nameof(AutoTuneButtonText));
            AutoTuneCommand.RaiseCanExecuteChanged();
            BenchmarkCommand?.RaiseCanExecuteChanged();
        }
    }

    public string AutoTuneButtonText => _isAutoTuning ? "Tuning..." : TuneRecommendations.Count > 0 ? "Tune again" : "Auto-tune";

    public bool HasTuneRecommendations => TuneRecommendations.Count > 0;

    private string _autoTuneStatus = AutoTuneIdleText;
    public string AutoTuneStatus { get => _autoTuneStatus; private set => SetProperty(ref _autoTuneStatus, value); }

    private string _retuneNotice = string.Empty;
    /// <summary>Shown when the selected profile was tuned for other hardware.</summary>
    public string RetuneNotice
    {
        get => _retuneNotice;
        private set
        {
            if (SetProperty(ref _retuneNotice, value)) OnPropertyChanged(nameof(HasRetuneNotice));
        }
    }

    public bool HasRetuneNotice => _retuneNotice.Length > 0;

    // ---- Running auto-tune ------------------------------------------------------------------------

    private async void RunAutoTune()
    {
        if (Editor is null || _isAutoTuning) return;

        var key = _editorKey;
        var cfg = Editor.ToModel();
        var locks = Editor.Locks;
        var path = ModelPath(cfg.FileName);
        var rig = CurrentRig();
        var reserveKnown = ReserveKnownFor(rig);
        var serverPath = ServerPath;

        _tuneCancel?.Cancel();
        var cts = new CancellationTokenSource();
        _tuneCancel = cts;
        var token = cts.Token;
        bool Stale() => token.IsCancellationRequested || !string.Equals(key, _editorKey, StringComparison.Ordinal);

        IsAutoTuning = true;
        ClearRecommendations();
        AutoTuneStatus = "Reading the model and this PC...";
        try
        {
            var (info, hw) = await Task.Run(() => (GgufInfoReader.Get(path), HardwareProbe.Detect(rig, reserveKnown, serverPath)), token);
            if (Stale()) return;
            if (info is null)
            {
                AutoTuneStatus = "The model's header couldn't be read, so auto-tune can't size it. Is the file in the models folder?";
                return;
            }

            var scale = ComputeScaleFor(cfg.FileName);
            var request = new AutoTuneRequest(cfg, info, FileBytes(path), hw, locks, scale);
            var result = await Task.Run(() => AutoTuner.Tune(request), token);
            if (Stale()) return;

            ShowRecommendations(result, key, scale);
            if (result.Candidates.Count > 0)
            {
                AppendLog($"Auto-tune for \"{cfg.ProfileName}\" on {result.HardwareText}:");
                foreach (var c in result.Candidates) AppendLog($"  {c.Title}: {c.Headline} ({c.Detail})");
                await VerifyRecommendationsAsync(request, key, token, retried: false);
            }
        }
        catch (OperationCanceledException)
        {
            // A newer run or another profile took over.
        }
        catch (Exception ex)
        {
            // async void: an escaping exception would end the process.
            AutoTuneStatus = "Auto-tune failed: " + ex.Message;
            AppendLog("Auto-tune failed: " + ex.Message);
        }
        finally
        {
            // A run that was replaced by a newer one leaves the busy flag to that run.
            if (ReferenceEquals(cts, _tuneCancel)) IsAutoTuning = false;
        }
    }

    private void ShowRecommendations(AutoTuneResult result, string? key, double computeScale)
    {
        ClearRecommendations();
        BenchmarkStatus = string.Empty; // new cards haven't been measured
        _tunedProfileKey = key;
        if (result.Problem is not null)
        {
            AutoTuneStatus = result.Problem;
            return;
        }

        foreach (var c in result.Candidates)
            TuneRecommendations.Add(NewRecommendation(c));

        var corrected = Math.Abs(computeScale - 1) > 0.02
            ? string.Format(CultureInfo.InvariantCulture, " Compute buffer corrected x{0:0.00} from your last run of this model.", computeScale)
            : string.Empty;
        AutoTuneStatus = "For " + result.HardwareText + "." + corrected;
        OnPropertyChanged(nameof(HasTuneRecommendations));
        OnPropertyChanged(nameof(AutoTuneButtonText));
    }

    /// <summary>A recommendation card whose Apply and Save as new buttons act on this view model.</summary>
    internal TuneRecommendation NewRecommendation(TuneCandidate candidate)
        => new(candidate, ApplyRecommendation, SaveRecommendationAsNew);

    private void ClearRecommendations()
    {
        if (TuneRecommendations.Count == 0) return;
        TuneRecommendations.Clear();
        OnPropertyChanged(nameof(HasTuneRecommendations));
        OnPropertyChanged(nameof(AutoTuneButtonText));
    }

    /// <summary>
    /// Asks llama.cpp (llama-fit-params) how much memory each recommendation really needs. When any comes out
    /// too tight, tunes once more keeping that much extra free, and checks again.
    /// </summary>
    private async Task VerifyRecommendationsAsync(AutoTuneRequest request, string? key, CancellationToken token, bool retried)
    {
        var tool = FitParamsProbe.FindTool(ServerPath);
        if (tool is null)
        {
            AutoTuneStatus += " Not checked with llama.cpp: this build has no llama-fit-params next to llama-server " +
                              "(the first load shows llama.cpp's own numbers in the server output).";
            return;
        }
        if (_launcher.IsRunning)
        {
            AutoTuneStatus += " Stop the running model and tune again to check these with llama.cpp (it measures free GPU memory).";
            return;
        }

        var rig = LaunchRig();
        var folder = ModelsFolder;
        double shortfallMiB = 0;
        foreach (var rec in TuneRecommendations.ToList())
        {
            rec.SetChecking();
            var check = await FitParamsProbe.RunAsync(tool, rec.Candidate.Config, folder, rig, token);
            if (token.IsCancellationRequested || !string.Equals(key, _editorKey, StringComparison.Ordinal)) return;
            rec.SetCheck(check);
            if (check.Ran && !check.Fits) shortfallMiB = Math.Max(shortfallMiB, FitCheck.MinSpareMiB - check.SpareMiB);
        }

        if (shortfallMiB <= 0 || retried) return;

        AppendLog(string.Format(CultureInfo.InvariantCulture,
            "Auto-tune: llama.cpp needs about {0:0} MiB more than estimated; tuning again with that much kept free.", shortfallMiB));
        var again = request with { ExtraReserveGb = (shortfallMiB + 128) / 1024 };
        var result = await Task.Run(() => AutoTuner.Tune(again), token);
        if (token.IsCancellationRequested || !string.Equals(key, _editorKey, StringComparison.Ordinal)) return;
        ShowRecommendations(result, key, request.ComputeScale);
        AutoTuneStatus += " Re-tuned with llama.cpp's numbers.";
        if (result.Candidates.Count > 0) await VerifyRecommendationsAsync(again, key, token, retried: true);
    }

    /// <summary>
    /// Puts the recommendation into the selected profile and saves it straight away, so there is no
    /// separate Save to press afterwards. Any other unsaved edits in the profile are saved with it.
    /// </summary>
    private void ApplyRecommendation(TuneRecommendation rec)
    {
        if (Editor is null || _selectedModel is null) return;
        var name = Editor.ProfileName;
        var running = _runningProfile is not null && string.Equals(_runningProfile, _selectedModel.ProfileName, StringComparison.Ordinal);
        Editor.ApplyTuned(rec.EffectiveConfig, includeBatch: rec.Measured is { Ok: true });
        Save();
        AppendLog($"Auto-tune: applied {rec.Candidate.Title} to \"{name}\" and saved it ({rec.Headline})." +
                  (running ? " Load it again to run with these settings." : string.Empty));
    }

    private void SaveRecommendationAsNew(TuneRecommendation rec)
    {
        var cfg = rec.EffectiveConfig.Clone();
        var stem = Path.GetFileNameWithoutExtension(cfg.FileName);
        var goal = rec.Candidate.Goal switch
        {
            TuneGoal.Fastest => "fastest",
            TuneGoal.Balanced => "balanced",
            _ => "longest"
        };
        cfg.ProfileName = MakeUniqueKey($"{stem} ({ModelNaming.ContextLabel(cfg.ContextSize)} {goal} auto)");
        cfg.IsConfigured = true;
        _config.Models[cfg.ProfileName] = cfg;
        SaveConfig();
        RebuildList(selectProfile: cfg.ProfileName);
        AppendLog($"Auto-tune: saved {rec.Candidate.Title} as a new profile \"{cfg.ProfileName}\".");
        RaiseCommands();
    }

    /// <summary>True when the memory other programs use on every GPU in <paramref name="rig"/> was read from nvidia-smi.</summary>
    private bool ReserveKnownFor(IReadOnlyList<RigGpu> rig)
    {
        var detected = Telemetry.DetectedGpus;
        return Telemetry.ReserveKnown && rig.Count > 0
               && rig.All(g => detected.Any(d => d.Index == g.Index && Math.Abs(d.MemoryGb - g.MemoryGb) < SameCardToleranceGb));
    }

    // ---- Keeping the panel in step with the selected profile ----------------------------------------

    /// <summary>Called from <see cref="OnEditorChanged"/>.</summary>
    private void UpdateAutoTuneForEditor()
    {
        if (!string.Equals(_tunedProfileKey, _editorKey, StringComparison.Ordinal))
        {
            _tuneCancel?.Cancel();
            if (_isAutoTuning) IsAutoTuning = false;
            ClearRecommendations();
            _tunedProfileKey = null;
            AutoTuneStatus = AutoTuneIdleText;
        }

        var rig = CurrentRig();
        var signature = rig.Count == 0 ? string.Empty : new HardwareProfile(rig, 0, 0, 0).Signature;
        RetuneNotice = Editor is { TunedFor.Length: > 0 } e && signature.Length > 0
                                                         && !string.Equals(e.TunedFor, signature, StringComparison.Ordinal)
            ? $"Tuned for {e.TunedFor}, but this PC has {signature}. Press Auto-tune to tune it for this PC."
            : string.Empty;
        AutoTuneCommand?.RaiseCanExecuteChanged();
    }

    // ---- New models ---------------------------------------------------------------------------------

    /// <summary>
    /// Tunes models that were just found in the models folder (not set up, never tuned) with the Balanced
    /// layout, so they start from settings that fit this PC instead of fixed defaults. They stay marked
    /// "not set up yet" until the user saves or loads them. Runs when GGUF headers have been read and when
    /// the machine's GPUs change.
    /// </summary>
    private void AutoTuneNewModels()
    {
        if (_tuningNewModels) return;
        var rig = CurrentRig();
        if (rig.Count == 0) return;
        var signature = new HardwareProfile(rig, 0, 0, 0).Signature;

        var pending = _config.Models.Values
            .Where(m => !m.IsConfigured && string.IsNullOrEmpty(m.TunedFor) && _onDisk.Contains(m.FileName)
                        && !_newModelTuneTried.Contains(m.ProfileName + "|" + signature))
            .Select(m => (Cfg: m.Clone(), Info: CachedInfo(m.FileName), Bytes: FileBytes(ModelPath(m.FileName))))
            .Where(p => p.Info is not null)
            .ToList();
        if (pending.Count == 0) return;
        foreach (var p in pending) _newModelTuneTried.Add(p.Cfg.ProfileName + "|" + signature);

        _tuningNewModels = true;
        var reserveKnown = ReserveKnownFor(rig);
        var serverPath = ServerPath;
        Task.Run(() =>
        {
            var hw = HardwareProbe.Detect(rig, reserveKnown, serverPath);
            var tuned = new List<(string Key, TuneCandidate Pick)>();
            foreach (var (cfg, info, bytes) in pending)
            {
                var result = AutoTuner.Tune(new AutoTuneRequest(cfg, info!, bytes, hw, ModelConfigViewModel.ParseLocks(cfg.AutoTuneLocks)));
                var pick = result.Candidates.FirstOrDefault(c => c.Goal == TuneGoal.Balanced) ?? result.Candidates.FirstOrDefault();
                if (pick is not null) tuned.Add((cfg.ProfileName, pick));
            }
            return (hw, tuned);
        }).ContinueWith(t => Dispatch(() =>
        {
            _tuningNewModels = false;
            if (t.IsFaulted)
            {
                AppendLog("Auto-tune of new models failed: " + t.Exception?.GetBaseException().Message);
                return;
            }

            var (hw, tuned) = t.Result;
            var changed = false;
            foreach (var (key, pick) in tuned)
            {
                // Leave anything the user has touched in the meantime alone.
                if (!_config.Models.TryGetValue(key, out var current) || current.IsConfigured || current.TunedFor.Length > 0) continue;
                if (_drafts.ContainsKey(key)) continue;
                if (string.Equals(_editorKey, key, StringComparison.Ordinal) && Editor is { IsDirty: true }) continue;

                var cfg = pick.Config.Clone();
                cfg.ProfileName = key;
                cfg.IsConfigured = false;
                // Sampling set from the file's metadata after this tune started is kept.
                if (current.SamplingSource.Length > 0) CopySampling(current, cfg);
                _config.Models[key] = cfg;
                changed = true;
                if (string.Equals(_editorKey, key, StringComparison.Ordinal) && Editor is not null) Editor.LoadFrom(cfg);
                AppendLog($"Auto-tuned new model \"{key}\" for {hw.Signature}: {pick.Headline} ({pick.Detail}). " +
                          "Quick tune's Auto-tune shows the other options.");
            }

            if (!changed) return;
            SaveConfig();
            RefreshGarage();
            OnEditorChanged();
        }), TaskScheduler.Default);
    }

    // ---- Learning from llama.cpp's own numbers ----------------------------------------------------

    /// <summary>Starts reading a new server's output for its memory report (call before starting it).</summary>
    private void BeginMemoryLog(ModelConfig cfg)
    {
        _memoryLog.Reset();
        _memoryLogProfile = cfg.Clone();
        Telemetry.OnServerStarting();
    }

    private void OnMemoryReported(LlamaMemoryReport report)
    {
        var cfg = _memoryLogProfile;
        if (cfg is null || _history is null || !report.HasBreakdown) return;

        var plan = GpuPlanner.Plan(CurrentRig(), cfg);
        var stats = _history.GetOrAdd(cfg.ProfileName);
        stats.ModelMiB = report.ModelMiB;
        stats.ContextMiB = report.ContextMiB;
        stats.ComputeMiB = report.ComputeMiB;
        stats.BreakdownSignature = RunHistoryService.SignatureFor(cfg, plan.ActiveCount);
        stats.UpdatedUtc = DateTime.UtcNow;
        _history.Save();
        _computeScales.Remove(cfg.FileName);

        var info = CachedInfo(cfg.FileName);
        if (info is not null)
        {
            var est = VramEstimator.Estimate(cfg, info, FileBytes(ModelPath(cfg.FileName)), plan.ActiveCount);
            AppendLog(string.Format(CultureInfo.InvariantCulture,
                "llama.cpp memory on the GPU: weights {0:0} + KV cache {1:0} + compute {2:0} MiB. " +
                "LlamaLauncher's estimate was {3:0} + {4:0} + {5:0} MiB; later estimates for this model use llama.cpp's figures.",
                report.ModelMiB, report.ContextMiB, report.ComputeMiB,
                est.WeightsGb * 1024, est.KvGb * 1024, est.ComputeGb * 1024));
        }
        RefreshGarage();
    }

    /// <summary>
    /// How far llama.cpp's compute buffer for <paramref name="fileName"/> was from the estimate on the most
    /// recent run that printed a memory breakdown (with settings that haven't changed since), as a factor for
    /// <see cref="VramEstimator.Estimate"/>. 1 when there is nothing to learn from.
    /// </summary>
    private double ComputeScaleFor(string fileName)
    {
        if (_computeScales.TryGetValue(fileName, out var cached)) return cached;
        var info = CachedInfo(fileName);
        if (info is null || _history is null) return 1;

        var scale = 1d;
        var rig = CurrentRig();
        var runs = _config.Models.Values
            .Where(m => string.Equals(m.FileName, fileName, StringComparison.OrdinalIgnoreCase))
            .Select(m => (Cfg: m, Stats: _history.Get(m.ProfileName)))
            .Where(x => x.Stats is { ComputeMiB: > 0 })
            .OrderByDescending(x => x.Stats!.UpdatedUtc);
        foreach (var (cfg, stats) in runs)
        {
            var plan = GpuPlanner.Plan(rig, cfg);
            if (stats!.BreakdownSignature != RunHistoryService.SignatureFor(cfg, plan.ActiveCount)) continue;
            var est = VramEstimator.Estimate(cfg, info, FileBytes(ModelPath(fileName)), plan.ActiveCount);
            var estimated = (est.ComputeGb - est.OpOffloadGb) * 1024;
            var measured = stats.ComputeMiB - est.OpOffloadGb * 1024;
            if (estimated <= 1 || measured <= 0) continue;
            scale = Math.Clamp(measured / estimated, 0.5, 3);
            break;
        }

        _computeScales[fileName] = scale;
        return scale;
    }
}
