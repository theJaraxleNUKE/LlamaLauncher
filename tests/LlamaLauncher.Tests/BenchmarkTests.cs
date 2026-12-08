using LlamaLauncher.Models;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// The benchmark behind auto-tune's cards: the u-batch search (with a fake measurement), what it sends to
/// llama-server, reading llama-server's timings, and one real run against a fake llama-server.
/// </summary>
public class BenchmarkTests
{
    private static BenchMeasurement Ok(double prompt, double gen) => new(true, prompt, gen, 4000, 128, null, 10, string.Empty);

    private static ModelConfig Profile(int ubatch = 256, int batch = 256) => new()
    {
        ProfileName = "Inkling (128K)", FileName = "Inkling-2-Mini-IQ4_NL.gguf", UBatchSize = ubatch, BatchSize = batch,
        ContextSize = 131072, Host = "0.0.0.0", Port = 8080
    };

    /// <summary>A measurement function that answers from a table by u-batch and records what it was asked.</summary>
    private static Func<ModelConfig, CancellationToken, Task<BenchMeasurement>> Table(Dictionary<int, BenchMeasurement> byUb, List<ModelConfig> asked)
        => (cfg, _) =>
        {
            asked.Add(cfg);
            return Task.FromResult(byUb.TryGetValue(cfg.UBatchSize, out var m) ? m : BenchMeasurement.Fail("no entry"));
        };

    // ---- The u-batch search ----------------------------------------------------------------------

    [Fact]
    public async Task Search_KeepsALargerUBatchOnlyWhileItHelps()
    {
        // The RTX 5070 Inkling 128K measurements: -ub 512 read prompts 67% faster than 256 at the same speed.
        var asked = new List<ModelConfig>();
        var runner = new BenchmarkRunner(Table(new()
        {
            [256] = Ok(475, 44.6),
            [512] = Ok(792, 44.0),
            [1024] = Ok(800, 43.9) // 1% faster prompts: not worth a bigger compute buffer
        }, asked), _ => true);

        var result = Assert.Single(await runner.RunAsync(new[] { new BenchCard("Balanced", Profile()) }));

        Assert.Equal(new[] { 256, 512, 1024 }, asked.Select(c => c.UBatchSize));
        Assert.Equal(512, result.BestConfig.UBatchSize);
        Assert.Equal(512, result.BestConfig.BatchSize); // raised: llama.cpp needs b >= ub
        Assert.Equal(792, result.Best!.PromptTps);
        Assert.True(result.ChangedUBatch);
        Assert.Contains("u-batch 512", result.Summary);
        Assert.Contains("256: 44.6 gen / 475 prompt", result.Summary);
    }

    [Fact]
    public async Task Search_SkipsAUBatchThatWouldntFit()
    {
        var asked = new List<ModelConfig>();
        var runner = new BenchmarkRunner(Table(new() { [256] = Ok(475, 44.6), [512] = Ok(792, 44.0) }, asked),
            cfg => cfg.UBatchSize <= 256);

        var result = Assert.Single(await runner.RunAsync(new[] { new BenchCard("256K", Profile()) }));

        Assert.Single(asked);
        Assert.Equal(256, result.BestConfig.UBatchSize);
        Assert.False(result.ChangedUBatch);
        Assert.Contains(result.Trials, t => t.UBatch == 512 && t.Skipped);
        Assert.Contains("512: wouldn't fit", result.Summary);
    }

    [Fact]
    public async Task Search_TriesASmallerUBatchWhenTheCardsOwnDoesntLoad()
    {
        var asked = new List<ModelConfig>();
        var runner = new BenchmarkRunner(Table(new()
        {
            [512] = BenchMeasurement.Fail("llama-server stopped while loading: cudaMalloc failed: out of memory"),
            [256] = Ok(475, 44.6)
        }, asked), _ => true);

        var result = Assert.Single(await runner.RunAsync(new[] { new BenchCard("Fastest", Profile(512, 2048)) }));

        Assert.Equal(new[] { 512, 256 }, asked.Select(c => c.UBatchSize));
        Assert.True(result.Ok);
        Assert.Equal(256, result.BestConfig.UBatchSize);
        Assert.Equal(2048, result.BestConfig.BatchSize);
        Assert.Contains("512: out of memory", result.Summary);
    }

    [Fact]
    public async Task Search_ReportsACardThatNeverRan()
    {
        var runner = new BenchmarkRunner((_, _) => Task.FromResult(BenchMeasurement.Fail("llama-server stopped while loading: boom")), _ => true);

        var result = Assert.Single(await runner.RunAsync(new[] { new BenchCard("Longest", Profile(128)) }));

        Assert.False(result.Ok);
        Assert.Single(result.Trials); // nothing smaller than 128 to try
        Assert.Equal("Benchmark failed: llama-server stopped while loading: boom", result.Summary);
    }

    [Fact]
    public async Task Search_StopsWhenCancelled()
    {
        using var cts = new CancellationTokenSource();
        var runner = new BenchmarkRunner((_, token) =>
        {
            cts.Cancel();
            token.ThrowIfCancellationRequested();
            return Task.FromResult(Ok(1, 1));
        }, _ => true);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            runner.RunAsync(new[] { new BenchCard("a", Profile()), new BenchCard("b", Profile()) }, cancel: cts.Token));
    }

    [Fact]
    public async Task Search_ReportsProgressAndEachCard()
    {
        var progress = new List<BenchProgress>();
        var done = new List<int>();
        var runner = new BenchmarkRunner((_, _) => Task.FromResult(Ok(100, 10)), _ => true);

        await runner.RunAsync(new[] { new BenchCard("Fastest", Profile()), new BenchCard("Balanced", Profile()) },
            progress.Add, (i, _) => done.Add(i));

        Assert.Equal(new[] { 0, 1 }, done);
        Assert.Contains(progress, p => p.CardIndex == 1 && p.Text.StartsWith("Card 2 of 2 (Balanced), u-batch 256", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(500, 44, 475, 44.6, true)]   // 5% faster prompts, generation within 3%
    [InlineData(490, 44.6, 475, 44.6, false)] // 3% faster prompts isn't enough
    [InlineData(800, 40, 475, 44.6, false)]  // faster prompts but 10% slower generation
    [InlineData(470, 46.5, 475, 44.6, true)] // 4% faster generation, prompts within 3%
    public void IsBetter_NeedsAClearGain(double candPrompt, double candGen, double curPrompt, double curGen, bool expected)
        => Assert.Equal(expected, BenchmarkPlanner.IsBetter(Ok(candPrompt, candGen), Ok(curPrompt, curGen)));

    [Fact]
    public void UBatchLadder()
    {
        Assert.Equal(new[] { 512, 1024 }, BenchmarkPlanner.Larger(256));
        Assert.Empty(BenchmarkPlanner.Larger(2048));
        Assert.Equal(256, BenchmarkPlanner.Smaller(512));
        Assert.Equal(0, BenchmarkPlanner.Smaller(128));
        Assert.Equal(512, BenchmarkPlanner.UBatchOf(new ModelConfig { UBatchSize = 0 })); // llama.cpp's default
        Assert.Equal(0, BenchmarkPlanner.WithUBatch(new ModelConfig { BatchSize = 0 }, 1024).BatchSize); // 0 = llama.cpp's 2048
    }

    // ---- What the benchmark server gets ------------------------------------------------------------

    [Fact]
    public void BenchmarkProfile_ListensOnLoopbackAndDropsServerOnlyOptions()
    {
        var profile = Profile();
        profile.ExtraArgs = @"-ot blk\.(0|1)\.ffn_(up|down)_exps=CPU --port 9999 --host=0.0.0.0 --api-key secret --mmproj ""{models}/mm proj.gguf"" --cache-ram 4096";

        var cfg = LlamaBench.ForBenchmark(profile, 41234);

        Assert.Equal("127.0.0.1", cfg.Host);
        Assert.Equal(41234, cfg.Port);
        Assert.DoesNotContain("9999", cfg.ExtraArgs);
        Assert.DoesNotContain("secret", cfg.ExtraArgs);
        Assert.DoesNotContain("--host", cfg.ExtraArgs);
        Assert.Contains(@"-ot blk\.(0|1)\.ffn_(up|down)_exps=CPU", cfg.ExtraArgs);
        Assert.Contains(@"--mmproj ""{models}/mm proj.gguf""", cfg.ExtraArgs);
        Assert.Contains("--cache-ram 4096", cfg.ExtraArgs);
        Assert.Equal(8080, profile.Port); // the profile itself is untouched
    }

    [Fact]
    public void BenchmarkProfile_LeavesPlainExtraArgsAsTyped()
    {
        var profile = Profile();
        profile.ExtraArgs = "--cache-ram 4096   --no-mmproj-offload";
        Assert.Equal(profile.ExtraArgs, LlamaBench.ForBenchmark(profile, 1).ExtraArgs);
    }

    [Theory]
    [InlineData(131072, 4096, 4096)]
    [InlineData(4096, 4096, 3712)] // 4096 - 128 generated - 256 spare
    [InlineData(0, 4096, 4096)]    // context from the model
    [InlineData(256, 4096, 64)]
    public void PromptTarget_FitsTheContext(int context, int requested, int expected)
        => Assert.Equal(expected, LlamaBench.PromptTarget(context, requested, 128));

    [Fact]
    public void Prompt_IsAboutTheTargetSize()
    {
        var prompt = LlamaBench.BuildPrompt(4096, 200);
        Assert.Equal(20, prompt.Split("// Section ").Length - 1);
    }

    [Fact]
    public void Timings_AreReadFromTheCompletionAnswer()
    {
        var t = LlamaBench.ParseTimings("""
            {"content":"...","timings":{"prompt_n":18001,"prompt_ms":22870.1,"prompt_per_token_ms":1.27,"prompt_per_second":787.1,
             "predicted_n":128,"predicted_ms":2942.5,"predicted_per_token_ms":22.98,"predicted_per_second":43.5,
             "draft_n":96,"draft_n_accepted":72}}
            """);

        Assert.NotNull(t);
        Assert.Equal(18001, t!.PromptN);
        Assert.Equal(787.1, t.PromptPerSecond);
        Assert.Equal(43.5, t.PredictedPerSecond);
        Assert.Equal(0.75, t.DraftAcceptance);
        Assert.Null(LlamaBench.ParseTimings("""{"content":"no timings"}"""));
        Assert.Null(LlamaBench.ParseTimings("<html>"));
    }

    [Fact]
    public void ErrorLine_PrefersTheOutOfMemoryLine()
    {
        var tail = new[]
        {
            "load_tensors: loading model tensors",
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9999.00 MiB on device 0: cudaMalloc failed: out of memory",
            "llama_model_load: error loading model: unable to allocate CUDA0 buffer",
            "main: exiting due to model loading error"
        };
        Assert.Contains("out of memory", LlamaBench.ErrorLine(tail));
    }

    // ---- Cards ---------------------------------------------------------------------------------

    [Fact]
    public void Card_ApplyUsesTheMeasuredUBatch()
    {
        var info = AutoTuneTests.Inkling();
        var candidate = AutoTuner.Tune(new AutoTuneRequest(new ModelConfig
        {
            ProfileName = "i", FileName = "Inkling-2-Mini-IQ4_NL.gguf", UBatchSize = 256, BatchSize = 2048
        }, info, info.Tensors!.Sum(t => t.Bytes), AutoTuneTests.Rtx5070())).Candidates.First();
        var rec = new TuneRecommendation(candidate, _ => { }, _ => { });
        Assert.Same(candidate.Config, rec.EffectiveConfig);

        var faster = BenchmarkPlanner.WithUBatch(candidate.Config, 512);
        rec.SetMeasured(new BenchCardResult(candidate.Title, faster, Ok(792, 44),
            new[] { new BenchTrial(256, Ok(475, 44.6)), new BenchTrial(512, Ok(792, 44)) }));

        Assert.Equal(512, rec.EffectiveConfig.UBatchSize);
        Assert.True(rec.MeasuredOk);
        Assert.StartsWith("Measured: 44.0 tok/s generating · 792 tok/s prompt · u-batch 512", rec.MeasuredText);

        rec.IsFastestMeasured = true;
        Assert.EndsWith("· fastest measured", rec.Title);

        var vm = new ModelConfigViewModel(new ModelConfig { FileName = "Inkling-2-Mini-IQ4_NL.gguf", UBatchSize = 384 });
        vm.ApplyTuned(candidate.Config);
        Assert.Equal(384, vm.UBatchSize); // an unmeasured card keeps the profile's own u-batch
        vm.ApplyTuned(rec.EffectiveConfig, includeBatch: true);
        Assert.Equal(512, vm.UBatchSize);
    }

    [Fact]
    public void Fits_MatchesAutoTunesOwnCheck()
    {
        var info = AutoTuneTests.Inkling();
        var bytes = info.Tensors!.Sum(t => t.Bytes);
        var hw = AutoTuneTests.Rtx5070();
        var balanced = AutoTuner.Tune(new AutoTuneRequest(new ModelConfig
        {
            ProfileName = "i", FileName = "Inkling-2-Mini-IQ4_NL.gguf", UBatchSize = 256, BatchSize = 2048
        }, info, bytes, hw)).Candidates.Single(c => c.Goal == TuneGoal.Balanced);

        Assert.True(AutoTuner.Fits(balanced.Config, info, bytes, hw));
        var huge = balanced.Config.Clone();
        huge.ContextSize = 1048576;
        huge.CacheTypeK = huge.CacheTypeV = "f16";
        Assert.False(AutoTuner.Fits(huge, info, bytes, hw));
    }

    // ---- One real run, against a fake llama-server (Linux/macOS with Node) ----------------------------

    [Fact]
    public async Task RealRun_AgainstAFakeServer_FindsTheBestUBatch()
    {
        if (OperatingSystem.IsWindows() || !NodeOnPath()) return; // needs a #! script and node

        using var dir = new TempDir();
        var server = Path.Combine(dir.Path, "llama-server");
        File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "fake-llama-server.mjs"), server);
        File.SetUnixFileMode(server, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        var models = Directory.CreateDirectory(Path.Combine(dir.Path, "models")).FullName;
        File.WriteAllText(Path.Combine(models, "Inkling-2-Mini-IQ4_NL.gguf"), "not a real model");
        var argsFile = Path.Combine(dir.Path, "args.txt");

        var profile = Profile();
        profile.ExtraArgs = "--port 9999 --api-key secret --cache-ram 4096";
        var psiEnv = new Dictionary<string, string?> { ["FAKE_ARGS_FILE"] = argsFile, ["FAKE_BEST_UB"] = "512" };
        foreach (var (k, v) in psiEnv) Environment.SetEnvironmentVariable(k, v);
        try
        {
            var settings = new BenchSettings(server, models, null, PromptTokens: 1500, GenerateTokens: 16, LoadTimeout: TimeSpan.FromSeconds(30));
            var runner = new BenchmarkRunner((c, t) => LlamaBench.MeasureAsync(settings, c, t), _ => true);

            var result = Assert.Single(await runner.RunAsync(new[] { new BenchCard("Balanced", profile) }));

            Assert.True(result.Ok, result.Summary);
            Assert.Equal(512, result.BestConfig.UBatchSize);
            Assert.Equal(44.0, result.Best!.GenTps);
            Assert.Equal(0.75, result.Best.DraftAcceptance);
            Assert.InRange(result.Best.PromptTokens, 1000, 1500);

            var starts = File.ReadAllLines(argsFile);
            Assert.Equal(3, starts.Length); // 256, 512, then 1024 (slower) stops the search
            Assert.All(starts, a =>
            {
                Assert.Contains("--host 127.0.0.1", a);
                Assert.DoesNotContain("9999", a);
                Assert.DoesNotContain("secret", a);
                Assert.Contains("--cache-ram 4096", a);
            });
        }
        finally
        {
            foreach (var k in psiEnv.Keys) Environment.SetEnvironmentVariable(k, null);
        }
    }

    [Fact]
    public async Task RealRun_ServerThatRunsOutOfMemory_IsAFailedMeasurement()
    {
        if (OperatingSystem.IsWindows() || !NodeOnPath()) return;

        using var dir = new TempDir();
        var server = Path.Combine(dir.Path, "llama-server");
        File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "fake-llama-server.mjs"), server);
        File.SetUnixFileMode(server, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        var models = Directory.CreateDirectory(Path.Combine(dir.Path, "models")).FullName;
        File.WriteAllText(Path.Combine(models, "Inkling-2-Mini-IQ4_NL.gguf"), "x");
        Environment.SetEnvironmentVariable("FAKE_FAIL_UB", "256");
        try
        {
            var m = await LlamaBench.MeasureAsync(new BenchSettings(server, models, null, LoadTimeout: TimeSpan.FromSeconds(30)), Profile(), default);

            Assert.False(m.Ok);
            Assert.Contains("out of memory", m.Message);
        }
        finally
        {
            Environment.SetEnvironmentVariable("FAKE_FAIL_UB", null);
        }
    }

    [Fact]
    public async Task RealRun_MissingServer_IsAFailedMeasurement()
    {
        var m = await LlamaBench.MeasureAsync(new BenchSettings("/no/such/llama-server", "/no/models", null), Profile(), default);
        Assert.False(m.Ok);
        Assert.Contains("not found", m.Message);
    }

    private static bool NodeOnPath()
        => (Environment.GetEnvironmentVariable("PATH") ?? string.Empty)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Any(p => File.Exists(Path.Combine(p, "node")));
}
