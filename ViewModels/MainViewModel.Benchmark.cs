using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// Benchmark: loads each auto-tune card with llama-server for real, measures prompt and generation speed with
/// llama-server's own timings, and tries larger u-batch sizes while they fit and help (<see cref="BenchmarkRunner"/>).
/// Apply and Save as new then use the best u-batch found. Auto-tune's speed figures are estimates; these are
/// measurements on this PC.
/// </summary>
public sealed partial class MainViewModel
{
    private CancellationTokenSource? _benchCancel;
    /// <summary>Profile key the running benchmark belongs to.</summary>
    private string? _benchKey;

    public RelayCommand BenchmarkCommand { get; private set; } = null!;
    public RelayCommand CancelBenchmarkCommand { get; private set; } = null!;

    private void InitializeBenchmark()
    {
        BenchmarkCommand = new RelayCommand(_ => RunBenchmark(),
            _ => Editor is not null && TuneRecommendations.Count > 0 && !_isAutoTuning && !_isBenchmarking && !_starting && !_stopping);
        CancelBenchmarkCommand = new RelayCommand(_ => _benchCancel?.Cancel(), _ => _isBenchmarking);
        TuneRecommendations.CollectionChanged += (_, _) => BenchmarkCommand.RaiseCanExecuteChanged();
    }

    private bool _isBenchmarking;
    public bool IsBenchmarking
    {
        get => _isBenchmarking;
        private set
        {
            if (!SetProperty(ref _isBenchmarking, value)) return;
            BenchmarkCommand.RaiseCanExecuteChanged();
            CancelBenchmarkCommand.RaiseCanExecuteChanged();
            AutoTuneCommand.RaiseCanExecuteChanged();
            RaiseCommands(); // Load waits for the benchmark
        }
    }

    private string _benchmarkStatus = string.Empty;
    public string BenchmarkStatus
    {
        get => _benchmarkStatus;
        private set
        {
            if (SetProperty(ref _benchmarkStatus, value)) OnPropertyChanged(nameof(HasBenchmarkStatus));
        }
    }

    public bool HasBenchmarkStatus => _benchmarkStatus.Length > 0;

    /// <summary>Called from <see cref="OnEditorChanged"/>: another profile stops the benchmark of this one.</summary>
    private void UpdateBenchmarkForEditor()
    {
        if (_benchKey is not null && !string.Equals(_benchKey, _editorKey, StringComparison.Ordinal))
            _benchCancel?.Cancel();
        if (!_isBenchmarking && TuneRecommendations.Count == 0) BenchmarkStatus = string.Empty;
        BenchmarkCommand?.RaiseCanExecuteChanged();
    }

    private async void RunBenchmark()
    {
        if (Editor is null || TuneRecommendations.Count == 0 || _isBenchmarking || _isAutoTuning) return;

        var serverPath = ServerPath;
        if (string.IsNullOrWhiteSpace(serverPath) || !File.Exists(serverPath))
        {
            BenchmarkStatus = "Set llama-server's path in Setup first: the benchmark runs it.";
            return;
        }
        if (_launcher.IsRunning)
        {
            BenchmarkStatus = "Stop the running model first: the benchmark loads each card itself and needs the GPU memory.";
            return;
        }

        var key = _editorKey;
        var fileName = Editor.FileName;
        var path = ModelPath(fileName);
        var rig = CurrentRig();
        var reserveKnown = ReserveKnownFor(rig);
        var scale = ComputeScaleFor(fileName);
        var settings = new BenchSettings(serverPath, ModelsFolder, LaunchRig());
        var recs = TuneRecommendations.ToList();
        var cards = recs.Select(r => new BenchCard(r.Candidate.Title, r.Candidate.Config.Clone())).ToList();

        _benchCancel?.Cancel();
        var cts = new CancellationTokenSource();
        _benchCancel = cts;
        _benchKey = key;
        IsBenchmarking = true;
        foreach (var r in recs) r.SetMeasuring("Waiting for the benchmark...");
        BenchmarkStatus = "Reading the model and this PC...";
        AppendLog($"Benchmark of \"{Editor.ProfileName}\": {cards.Count} card(s); each is loaded with llama-server and measured.");

        try
        {
            var (info, hw) = await Task.Run(() => (GgufInfoReader.Get(path), HardwareProbe.Detect(rig, reserveKnown, serverPath)), cts.Token);
            var bytes = FileBytes(path);
            var runner = new BenchmarkRunner(
                (cfg, token) => LlamaBench.MeasureAsync(settings, cfg, token),
                cfg => info is null || AutoTuner.Fits(cfg, info, bytes, hw, scale));

            var results = await Task.Run(() => runner.RunAsync(cards,
                p => Dispatch(() =>
                {
                    if (cts.IsCancellationRequested) return;
                    BenchmarkStatus = p.Text;
                    if (p.CardIndex < recs.Count) recs[p.CardIndex].SetMeasuring(p.Text.Split(": ", 2).Last());
                }),
                (i, result) => Dispatch(() =>
                {
                    if (cts.IsCancellationRequested || i >= recs.Count) return;
                    recs[i].SetMeasured(result);
                    AppendLog($"Benchmark {result.Title}: {result.Summary}");
                }),
                cts.Token), cts.Token);

            if (cts.IsCancellationRequested) return;
            ShowBenchmarkSummary(recs, results);
        }
        catch (OperationCanceledException)
        {
            foreach (var r in recs.Where(r => r.Measured is null)) r.ClearMeasured();
            if (string.Equals(key, _editorKey, StringComparison.Ordinal))
                BenchmarkStatus = "Benchmark stopped.";
            AppendLog("Benchmark stopped.");
        }
        catch (Exception ex)
        {
            // async void: an escaping exception would end the process.
            BenchmarkStatus = "Benchmark failed: " + ex.Message;
            AppendLog("Benchmark failed: " + ex.Message);
        }
        finally
        {
            if (ReferenceEquals(cts, _benchCancel))
            {
                _benchKey = null;
                IsBenchmarking = false;
            }
        }
    }

    private void ShowBenchmarkSummary(System.Collections.Generic.IReadOnlyList<TuneRecommendation> recs,
                                      System.Collections.Generic.IReadOnlyList<BenchCardResult> results)
    {
        var ok = results.Select((r, i) => (Result: r, Rec: i < recs.Count ? recs[i] : null))
            .Where(x => x.Result.Ok && x.Rec is not null).ToList();
        if (ok.Count == 0)
        {
            BenchmarkStatus = "No card ran. See each card and the server output for why.";
            return;
        }

        var fastest = ok.OrderByDescending(x => x.Result.Best!.GenTps).First();
        foreach (var x in ok) x.Rec!.IsFastestMeasured = ReferenceEquals(x.Rec, fastest.Rec) && ok.Count > 1;

        var ci = CultureInfo.InvariantCulture;
        var changed = ok.Count(x => x.Result.ChangedUBatch);
        BenchmarkStatus = string.Format(ci, "Measured on this PC. Fastest generation: {0} at {1:0.0} tok/s.", fastest.Result.Title, fastest.Result.Best!.GenTps)
                          + (changed > 0
                              ? $" A larger u-batch was faster for {changed} card{(changed == 1 ? string.Empty : "s")}; Apply uses it."
                              : string.Empty);
        AppendLog("Benchmark: " + BenchmarkStatus);
    }
}
