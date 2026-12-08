using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>What one benchmark run of a profile measured.</summary>
/// <param name="Ok">True when the model loaded and answered.</param>
/// <param name="PromptTps">Prompt reading speed, tokens per second (llama-server's own figure).</param>
/// <param name="GenTps">Generation speed, tokens per second (llama-server's own figure).</param>
/// <param name="PromptTokens">Prompt tokens read in the measured request.</param>
/// <param name="GenTokens">Tokens generated in the measured request.</param>
/// <param name="DraftAcceptance">Share of drafted tokens accepted (speculative decoding), or null.</param>
/// <param name="LoadSeconds">Time from start to llama-server reporting ready.</param>
/// <param name="Message">Why it failed, or an empty string.</param>
/// <param name="Memory">llama.cpp's memory report for the load, when it printed one.</param>
public sealed record BenchMeasurement(
    bool Ok,
    double PromptTps,
    double GenTps,
    int PromptTokens,
    int GenTokens,
    double? DraftAcceptance,
    double LoadSeconds,
    string Message,
    LlamaMemoryReport? Memory = null)
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    public static BenchMeasurement Fail(string message, double loadSeconds = 0, LlamaMemoryReport? memory = null)
        => new(false, 0, 0, 0, 0, null, loadSeconds, message, memory);

    /// <summary>"43.5 tok/s generating · 787 tok/s prompt" or the failure.</summary>
    public string Describe() => Ok
        ? string.Format(Ci, "{0:0.0} tok/s generating · {1:0} tok/s prompt", GenTps, PromptTps)
          + (DraftAcceptance is { } d ? string.Format(Ci, " · {0:0}% drafts accepted", d * 100) : string.Empty)
        : Message;
}

/// <summary>One auto-tune card to benchmark.</summary>
public sealed record BenchCard(string Title, ModelConfig Config);

/// <summary>One load of a card with a given u-batch.</summary>
/// <param name="Skipped">True when the u-batch wasn't run because the estimate says it wouldn't fit.</param>
public sealed record BenchTrial(int UBatch, BenchMeasurement Result, bool Skipped = false);

/// <summary>What the benchmark found for one card.</summary>
/// <param name="Title">The card's title.</param>
/// <param name="BestConfig">The card's settings with the best u-batch (the card's own when nothing beat it).</param>
/// <param name="Best">The best measurement, or null when no run succeeded.</param>
/// <param name="Trials">Every u-batch tried, in order.</param>
public sealed record BenchCardResult(string Title, ModelConfig BestConfig, BenchMeasurement? Best, IReadOnlyList<BenchTrial> Trials)
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    public bool Ok => Best is { Ok: true };

    /// <summary>True when a different u-batch beat the card's own.</summary>
    public bool ChangedUBatch => Trials.Count > 0 && Ok && BenchmarkPlanner.UBatchOf(BestConfig) != Trials[0].UBatch;

    /// <summary>"Measured: 43.5 tok/s generating · 787 tok/s prompt · u-batch 512 (256: 475 tok/s prompt)".</summary>
    public string Summary
    {
        get
        {
            if (Best is not { Ok: true } best)
                return "Benchmark failed: " + (Trials.LastOrDefault(t => !t.Skipped)?.Result.Message ?? "nothing ran.");
            var text = "Measured: " + best.Describe() + " · u-batch " + BenchmarkPlanner.UBatchOf(BestConfig).ToString(Ci);
            var others = Trials.Where(t => t.UBatch != BenchmarkPlanner.UBatchOf(BestConfig))
                .Select(t => t.UBatch.ToString(Ci) + ": " + (t.Skipped ? "wouldn't fit"
                    : t.Result.Ok ? string.Format(Ci, "{0:0.0} gen / {1:0} prompt", t.Result.GenTps, t.Result.PromptTps)
                    : t.Result.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase) ? "out of memory" : "failed"))
                .ToList();
            return others.Count == 0 ? text : text + " (" + string.Join("; ", others) + ")";
        }
    }
}

/// <summary>Progress of a benchmark: which card and u-batch is being measured.</summary>
public sealed record BenchProgress(int CardIndex, int CardCount, string Text);

/// <summary>
/// Which u-batch sizes the benchmark tries. The card's own comes first. If it runs, larger sizes are tried in
/// turn (at most <see cref="MaxExtraTrials"/>) while they fit and keep getting faster; a larger u-batch mostly
/// speeds up prompt reading at the cost of a bigger compute buffer. If the card's own doesn't run, the next
/// smaller size is tried once.
/// </summary>
public static class BenchmarkPlanner
{
    /// <summary>The u-batch sizes tried.</summary>
    public static readonly int[] Ladder = { 128, 256, 512, 1024, 2048 };

    /// <summary>llama.cpp's own default u-batch, used when a profile leaves it unset (0).</summary>
    public const int DefaultUBatch = 512;

    public const int MaxExtraTrials = 2;

    /// <summary>A run must read prompts this much faster to count as better...</summary>
    public const double PromptGain = 1.05;

    /// <summary>...without generating more than this much slower (and the other way round).</summary>
    public const double Tolerance = 0.97;

    public static int UBatchOf(ModelConfig cfg) => cfg.UBatchSize > 0 ? cfg.UBatchSize : DefaultUBatch;

    /// <summary>A copy of <paramref name="cfg"/> with u-batch <paramref name="ubatch"/> (and the batch raised to match, as llama.cpp needs b ≥ ub).</summary>
    public static ModelConfig WithUBatch(ModelConfig cfg, int ubatch)
    {
        var c = cfg.Clone();
        c.UBatchSize = ubatch;
        if (c.BatchSize > 0 && c.BatchSize < ubatch) c.BatchSize = ubatch;
        return c;
    }

    /// <summary>
    /// True when <paramref name="candidate"/> is clearly faster than <paramref name="current"/>: 5% faster prompts
    /// without generating more than 3% slower, or 3% faster generation without prompts more than 3% slower.
    /// </summary>
    public static bool IsBetter(BenchMeasurement candidate, BenchMeasurement current)
    {
        if (!candidate.Ok) return false;
        if (!current.Ok) return true;
        return (candidate.PromptTps >= current.PromptTps * PromptGain && candidate.GenTps >= current.GenTps * Tolerance)
               || (candidate.GenTps >= current.GenTps * (2 - Tolerance) && candidate.PromptTps >= current.PromptTps * Tolerance);
    }

    /// <summary>Larger sizes to try after <paramref name="ubatch"/>, smallest first.</summary>
    public static IEnumerable<int> Larger(int ubatch) => Ladder.Where(u => u > ubatch).Take(MaxExtraTrials);

    /// <summary>The next smaller size than <paramref name="ubatch"/>, or 0 when there is none.</summary>
    public static int Smaller(int ubatch) => Ladder.Where(u => u < ubatch).DefaultIfEmpty(0).Max();
}

/// <summary>
/// Runs the benchmark over a set of cards with a measuring function (the real one starts llama-server; tests
/// pass a fake) and a fit check for the larger u-batch sizes.
/// </summary>
public sealed class BenchmarkRunner
{
    private readonly Func<ModelConfig, CancellationToken, Task<BenchMeasurement>> _measure;
    private readonly Func<ModelConfig, bool> _fits;

    public BenchmarkRunner(Func<ModelConfig, CancellationToken, Task<BenchMeasurement>> measure, Func<ModelConfig, bool> fits)
    {
        _measure = measure;
        _fits = fits;
    }

    public async Task<IReadOnlyList<BenchCardResult>> RunAsync(
        IReadOnlyList<BenchCard> cards,
        Action<BenchProgress>? progress = null,
        Action<int, BenchCardResult>? cardDone = null,
        CancellationToken cancel = default)
    {
        var results = new List<BenchCardResult>();
        for (var i = 0; i < cards.Count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            var card = cards[i];
            var trials = new List<BenchTrial>();
            ModelConfig? bestCfg = null;
            BenchMeasurement? best = null;

            async Task<BenchMeasurement> Run(ModelConfig cfg)
            {
                var ub = BenchmarkPlanner.UBatchOf(cfg);
                progress?.Invoke(new BenchProgress(i, cards.Count,
                    $"Card {i + 1} of {cards.Count} ({card.Title}), u-batch {ub.ToString(CultureInfo.InvariantCulture)}: loading and measuring..."));
                var m = await _measure(cfg, cancel).ConfigureAwait(false);
                trials.Add(new BenchTrial(ub, m));
                return m;
            }

            var own = card.Config;
            var first = await Run(own).ConfigureAwait(false);
            if (first.Ok)
            {
                bestCfg = own;
                best = first;
                foreach (var ub in BenchmarkPlanner.Larger(BenchmarkPlanner.UBatchOf(own)))
                {
                    cancel.ThrowIfCancellationRequested();
                    var bigger = BenchmarkPlanner.WithUBatch(own, ub);
                    if (!_fits(bigger))
                    {
                        trials.Add(new BenchTrial(ub, BenchMeasurement.Fail("Wouldn't fit by the estimate."), Skipped: true));
                        break;
                    }
                    var m = await Run(bigger).ConfigureAwait(false);
                    if (!BenchmarkPlanner.IsBetter(m, best)) break;
                    bestCfg = bigger;
                    best = m;
                }
            }
            else if (BenchmarkPlanner.Smaller(BenchmarkPlanner.UBatchOf(own)) is > 0 and var smaller)
            {
                // The card's own didn't run (often out of memory while loading): a smaller compute buffer may.
                var cfg = BenchmarkPlanner.WithUBatch(own, smaller);
                var m = await Run(cfg).ConfigureAwait(false);
                if (m.Ok)
                {
                    bestCfg = cfg;
                    best = m;
                }
            }

            var result = new BenchCardResult(card.Title, bestCfg ?? own, best, trials);
            results.Add(result);
            cardDone?.Invoke(i, result);
        }
        return results;
    }
}

/// <summary>Where and how the real benchmark runs llama-server.</summary>
/// <param name="ServerPath">llama-server's path.</param>
/// <param name="ModelsFolder">The models folder.</param>
/// <param name="Rig">The GPUs llama-server will find, as for a normal load.</param>
/// <param name="PromptTokens">Tokens in the measured prompt (capped by the profile's context).</param>
/// <param name="GenerateTokens">Tokens generated in the measured request.</param>
/// <param name="LoadTimeout">How long a load may take.</param>
public sealed record BenchSettings(
    string ServerPath,
    string ModelsFolder,
    IReadOnlyList<RigGpu>? Rig,
    int PromptTokens = 4096,
    int GenerateTokens = 128,
    TimeSpan? LoadTimeout = null);

/// <summary>llama-server's own timings for a request (the <c>timings</c> object of <c>/completion</c>).</summary>
public sealed record ServerTimings(int PromptN, double PromptPerSecond, int PredictedN, double PredictedPerSecond, int DraftN, int DraftAccepted)
{
    public double? DraftAcceptance => DraftN > 0 ? DraftAccepted / (double)DraftN : null;
}

/// <summary>
/// The real measurement: starts llama-server with exactly the arguments a normal load uses (on a free local
/// port), waits until it is ready, sends one short warm-up request and one measured request (a prompt of about
/// <see cref="BenchSettings.PromptTokens"/> tokens, then <see cref="BenchSettings.GenerateTokens"/> generated
/// tokens with the end-of-text token ignored), reads llama-server's own timings, and stops it.
/// </summary>
public static class LlamaBench
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>Benchmark servers that are running, so <see cref="StopAll"/> can end them when the app closes.</summary>
    private static readonly HashSet<Process> Live = new();

    /// <summary>
    /// Ends every benchmark server still running, and waits briefly for each. Called when the app closes, when
    /// the cancelled benchmark's own clean-up may not get to run.
    /// </summary>
    public static void StopAll()
    {
        Process[] running;
        lock (Live) running = Live.ToArray();
        foreach (var p in running)
        {
            try
            {
                if (!p.HasExited)
                {
                    p.Kill(entireProcessTree: true);
                    p.WaitForExit(3000);
                }
            }
            catch (Exception)
            {
                // Already gone or disposed.
            }
        }
    }

    /// <summary>
    /// Options that would move the benchmark server off its private loopback port or change how it is reached.
    /// Each takes a value.
    /// </summary>
    private static readonly HashSet<string> ServerOnlyWithValue = new(StringComparer.Ordinal)
    {
        "--host", "--port", "--api-key", "--api-key-file", "--ssl-key-file", "--ssl-cert-file", "--path",
        "--api-prefix", "--models-preset", "--models-dir"
    };

    /// <summary>
    /// The profile as the benchmark runs it: listening on 127.0.0.1:<paramref name="port"/>, without options that
    /// would move it (port, host, API key, TLS) from the extra arguments. Everything that affects speed or memory
    /// is kept.
    /// </summary>
    public static ModelConfig ForBenchmark(ModelConfig profile, int port)
    {
        var cfg = profile.Clone();
        cfg.Host = "127.0.0.1";
        cfg.Port = port;
        cfg.ExtraArgs = WithoutServerOnlyArgs(cfg.ExtraArgs);
        return cfg;
    }

    internal static string WithoutServerOnlyArgs(string? extra)
    {
        var original = extra ?? string.Empty;
        var tokens = ExtraArgs.Tokenize(original);
        var kept = new List<string>();
        var removed = false;
        for (var i = 0; i < tokens.Count; i++)
        {
            var tok = tokens[i];
            var eq = tok.StartsWith("--", StringComparison.Ordinal) ? tok.IndexOf('=') : -1;
            var name = eq > 0 ? tok[..eq] : tok;
            if (ServerOnlyWithValue.Contains(name))
            {
                removed = true;
                if (eq < 0) i++; // its value
                continue;
            }
            kept.Add(tok);
        }
        return removed ? string.Join(" ", kept.Select(LlamaServerLauncher.QuoteArg)) : original;
    }

    /// <summary>Prompt tokens for a profile: the requested size, but no more than the context leaves room for.</summary>
    public static int PromptTarget(int contextSize, int requested, int generate)
    {
        if (contextSize <= 0) return requested;
        var room = contextSize - generate - 256;
        return Math.Max(64, Math.Min(requested, room));
    }

    /// <summary>
    /// A block of plain C# for the prompt. Its content doesn't change the speed; code is used so a drafting model
    /// (speculative decoding) sees the kind of text it is used for.
    /// </summary>
    internal static string Block(int n) => string.Create(Ci, $$"""
        // Section {{n}}
        public sealed class Order{{n}}Service
        {
            private readonly Dictionary<int, decimal> _totals = new();

            public decimal Add(int customerId, decimal amount)
            {
                if (amount < 0) throw new ArgumentOutOfRangeException(nameof(amount));
                _totals.TryGetValue(customerId, out var current);
                var total = current + amount * {{n % 7 + 1}};
                _totals[customerId] = total;
                return total;
            }

            public IReadOnlyList<int> TopCustomers(int count)
                => _totals.OrderByDescending(kv => kv.Value).Take(count).Select(kv => kv.Key).ToList();
        }

        """);

    /// <summary>About <paramref name="targetTokens"/> tokens of prompt, given that one block is <paramref name="tokensPerBlock"/> tokens.</summary>
    public static string BuildPrompt(int targetTokens, int tokensPerBlock)
    {
        var perBlock = Math.Max(1, tokensPerBlock);
        var blocks = Math.Max(1, targetTokens / perBlock);
        var sb = new StringBuilder();
        for (var i = 0; i < blocks; i++) sb.Append(Block(i));
        return sb.ToString();
    }

    /// <summary>Reads the <c>timings</c> object of a <c>/completion</c> answer; null when it has none.</summary>
    public static ServerTimings? ParseTimings(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (!doc.RootElement.TryGetProperty("timings", out var t) || t.ValueKind != JsonValueKind.Object) return null;
            double D(string name) => t.TryGetProperty(name, out var e) && e.ValueKind == JsonValueKind.Number ? e.GetDouble() : 0;
            int I(string name) => (int)Math.Clamp(D(name), 0, int.MaxValue);
            var timings = new ServerTimings(I("prompt_n"), D("prompt_per_second"), I("predicted_n"), D("predicted_per_second"),
                I("draft_n"), I("draft_n_accepted"));
            return timings.PredictedN > 0 || timings.PromptN > 0 ? timings : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>A free TCP port on the loopback interface.</summary>
    public static int FreePort()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        try
        {
            return ((IPEndPoint)listener.LocalEndpoint).Port;
        }
        finally
        {
            listener.Stop();
        }
    }

    /// <summary>The most telling line of the server's last output (an error, else the last line).</summary>
    internal static string ErrorLine(IReadOnlyList<string> tail)
    {
        var error = tail.LastOrDefault(l => l.Contains("out of memory", StringComparison.OrdinalIgnoreCase))
                    ?? tail.LastOrDefault(l => l.Contains("error", StringComparison.OrdinalIgnoreCase)
                                               || l.Contains("failed", StringComparison.OrdinalIgnoreCase));
        var line = (error ?? tail.LastOrDefault() ?? "no output").Trim();
        return line.Length <= 240 ? line : line[..237] + "...";
    }

    /// <summary>
    /// Measures <paramref name="profile"/>. Never throws except for cancellation; a server that can't start,
    /// runs out of memory or doesn't answer gives a failed <see cref="BenchMeasurement"/>. The server is always
    /// stopped before this returns.
    /// </summary>
    public static async Task<BenchMeasurement> MeasureAsync(BenchSettings settings, ModelConfig profile, CancellationToken cancel)
    {
        if (!File.Exists(settings.ServerPath)) return BenchMeasurement.Fail($"llama-server not found at {settings.ServerPath}.");
        if (!File.Exists(Path.Combine(settings.ModelsFolder, profile.FileName)))
            return BenchMeasurement.Fail($"Model file not found: {profile.FileName}.");

        var port = FreePort();
        var cfg = ForBenchmark(profile, port);
        var caps = ServerCapabilities.Detect(settings.ServerPath, out _);
        var serverDir = Path.GetDirectoryName(settings.ServerPath) ?? Environment.CurrentDirectory;
        var args = new LlamaServerLauncher().BuildArguments(cfg, settings.ModelsFolder, caps, serverDir, settings.Rig);

        var psi = new ProcessStartInfo
        {
            FileName = settings.ServerPath,
            Arguments = args,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = serverDir
        };
        foreach (var (key, value) in LlamaServerLauncher.BuildEnvironment(cfg, settings.Rig)) psi.Environment[key] = value;

        using var proc = new Process { StartInfo = psi };
        var gate = new object();
        var tail = new List<string>();
        var memory = new LlamaMemoryLog();
        void OnLine(string? line)
        {
            if (line is null) return;
            lock (gate)
            {
                memory.Feed(line);
                tail.Add(line);
                if (tail.Count > 60) tail.RemoveAt(0);
            }
        }
        string LastError()
        {
            // An exited process may still have output in flight; the parameterless wait drains it.
            try { if (proc.HasExited) proc.WaitForExit(); }
            catch (InvalidOperationException) { }
            lock (gate) return ErrorLine(tail.ToList());
        }
        LlamaMemoryReport? Memory() { lock (gate) return memory.Latest; }

        proc.OutputDataReceived += (_, e) => OnLine(e.Data);
        proc.ErrorDataReceived += (_, e) => OnLine(e.Data);

        var clock = Stopwatch.StartNew();
        double loadSeconds = 0;
        try
        {
            try
            {
                proc.Start();
            }
            catch (Exception ex)
            {
                return BenchMeasurement.Fail("llama-server could not be started: " + ex.Message);
            }
            lock (Live) Live.Add(proc);
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();

            using var handler = new SocketsHttpHandler { UseProxy = false };
            using var http = new HttpClient(handler) { BaseAddress = new Uri($"http://127.0.0.1:{port.ToString(Ci)}/"), Timeout = Timeout.InfiniteTimeSpan };

            // ---- Wait until loaded ----
            var loadTimeout = settings.LoadTimeout ?? TimeSpan.FromMinutes(10);
            while (true)
            {
                cancel.ThrowIfCancellationRequested();
                if (proc.HasExited)
                    return BenchMeasurement.Fail("llama-server stopped while loading: " + LastError(), clock.Elapsed.TotalSeconds, Memory());
                if (clock.Elapsed > loadTimeout)
                    return BenchMeasurement.Fail($"llama-server didn't finish loading within {loadTimeout.TotalMinutes:0} minutes.", clock.Elapsed.TotalSeconds, Memory());
                if (await IsReadyAsync(http, cancel).ConfigureAwait(false)) break;
                await Task.Delay(500, cancel).ConfigureAwait(false);
            }
            loadSeconds = clock.Elapsed.TotalSeconds;

            // ---- Build the prompt ----
            // Each of several slots gets its share of the context unless the cache is unified.
            var slotContext = cfg.Parallel > 1 && !cfg.KvUnified && cfg.ContextSize > 0 ? cfg.ContextSize / cfg.Parallel : cfg.ContextSize;
            var target = PromptTarget(slotContext, settings.PromptTokens, settings.GenerateTokens);
            var perBlock = await CountTokensAsync(http, Block(0), cancel).ConfigureAwait(false) ?? Block(0).Length / 3;
            var prompt = BuildPrompt(target, perBlock);

            // ---- Warm up, then measure ----
            using (var warm = CancellationTokenSource.CreateLinkedTokenSource(cancel))
            {
                warm.CancelAfter(TimeSpan.FromMinutes(2));
                await CompleteAsync(http, "public static int Add(int a, int b)", 8, warm.Token).ConfigureAwait(false);
            }

            string answer;
            using (var measured = CancellationTokenSource.CreateLinkedTokenSource(cancel))
            {
                measured.CancelAfter(TimeSpan.FromMinutes(20));
                answer = await CompleteAsync(http, prompt, settings.GenerateTokens, measured.Token).ConfigureAwait(false);
            }

            var timings = ParseTimings(answer);
            if (timings is null)
                return BenchMeasurement.Fail("llama-server answered without timings (is this an old build?).", loadSeconds, Memory());
            return new BenchMeasurement(true, timings.PromptPerSecond, timings.PredictedPerSecond, timings.PromptN, timings.PredictedN,
                timings.DraftAcceptance, loadSeconds, string.Empty, Memory());
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex) when (ex is HttpRequestException or OperationCanceledException or IOException or JsonException)
        {
            var why = proc.HasExited ? "llama-server stopped: " + LastError()
                : ex is OperationCanceledException ? "llama-server took too long to answer."
                : "llama-server didn't answer: " + ex.Message;
            return BenchMeasurement.Fail(why, loadSeconds, Memory());
        }
        finally
        {
            await StopAsync(proc).ConfigureAwait(false);
        }
    }

    private static async Task<bool> IsReadyAsync(HttpClient http, CancellationToken cancel)
    {
        using var probe = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        probe.CancelAfter(TimeSpan.FromSeconds(3));
        try
        {
            using var resp = await http.GetAsync("health", probe.Token).ConfigureAwait(false);
            return resp.StatusCode == HttpStatusCode.OK;
        }
        catch (HttpRequestException)
        {
            return false; // not listening yet
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            return false;
        }
    }

    private static async Task<int?> CountTokensAsync(HttpClient http, string text, CancellationToken cancel)
    {
        try
        {
            using var body = new StringContent(JsonSerializer.Serialize(new { content = text }), Encoding.UTF8, "application/json");
            using var resp = await http.PostAsync("tokenize", body, cancel).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(cancel).ConfigureAwait(false));
            return doc.RootElement.TryGetProperty("tokens", out var tokens) && tokens.ValueKind == JsonValueKind.Array
                ? Math.Max(1, tokens.GetArrayLength()) : null;
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException)
        {
            return null;
        }
    }

    private static async Task<string> CompleteAsync(HttpClient http, string prompt, int nPredict, CancellationToken cancel)
    {
        var payload = JsonSerializer.Serialize(new
        {
            prompt,
            n_predict = nPredict,
            cache_prompt = false,
            ignore_eos = true,
            stream = false,
            seed = 42
        });
        using var body = new StringContent(payload, Encoding.UTF8, "application/json");
        using var resp = await http.PostAsync("completion", body, cancel).ConfigureAwait(false);
        var text = await resp.Content.ReadAsStringAsync(cancel).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
            throw new HttpRequestException($"HTTP {(int)resp.StatusCode}: {(text.Length <= 200 ? text : text[..200])}");
        return text;
    }

    private static async Task StopAsync(Process proc)
    {
        lock (Live)
        {
            if (!Live.Remove(proc)) return; // never started, or StopAll already ended it
        }
        try
        {
            if (!proc.HasExited)
            {
                proc.Kill(entireProcessTree: true);
                using var wait = new CancellationTokenSource(TimeSpan.FromSeconds(10));
                await proc.WaitForExitAsync(wait.Token).ConfigureAwait(false);
            }
        }
        catch (Exception)
        {
            // Never started, already gone, or didn't exit in time; nothing more to do here.
        }
        // Give the driver a moment to hand the GPU memory back before the next load.
        await Task.Delay(1500).ConfigureAwait(false);
    }
}
