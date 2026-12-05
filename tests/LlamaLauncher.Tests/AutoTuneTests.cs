using System.Text;
using LlamaLauncher.Models;
using LlamaLauncher.Services;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// Auto-tune and the estimator changes behind it, checked against real llama-server measurements of
/// Inkling 2 Mini IQ4_NL (build b12842) and the two hand-tuned RTX 5070 profiles built from them:
/// 128K with every looped layer on the GPU, and 256K with looped layers 15-17 in RAM plus --no-op-offload.
/// </summary>
public class AutoTuneTests
{
    private const double MiB = 1024d * 1024;
    private const double GiB = 1024d * 1024 * 1024;

    // ---- Fixtures --------------------------------------------------------------------------------

    /// <summary>
    /// Inkling 2 Mini as llama-server reported it: 24 physical layers, layers 6-17 run 3x per token,
    /// 128 experts (8 used), 547 MiB of experts per layer (1,033 MiB for the Q8_0 layers 20-23), 8 of the
    /// 48 layer passes keep the full context and 40 use a 1,024-token window, 2,048 K+V elements per pass.
    /// </summary>
    internal static GgufInfo Inkling(int mtpLayers = 0)
    {
        var tensors = new List<GgufTensor>
        {
            new("token_embd.weight", (long)(466 * MiB)),
            new("output.weight", (long)(300 * MiB))
        };
        for (var l = 0; l < 24; l++)
        {
            tensors.Add(new($"blk.{l}.attn_q.weight", (long)(40 * MiB)));
            var experts = l >= 20 ? 1033d : 547d;
            tensors.Add(new($"blk.{l}.ffn_up_exps.weight", (long)(experts / 3 * MiB)));
            tensors.Add(new($"blk.{l}.ffn_gate_exps.weight", (long)(experts / 3 * MiB)));
            tensors.Add(new($"blk.{l}.ffn_down_exps.weight", (long)(experts / 3 * MiB)));
        }

        // Full-attention layers 5, 11, 17, 23 (passes 1+3+3+1 = 8); the other 40 passes are sliding-window.
        return new GgufInfo("inkling2", 24,
            KeyElementsPerToken: 8 * 1024, ValueElementsPerToken: 8 * 1024,
            SwaKeyElementsPerToken: 40 * 1024, SwaValueElementsPerToken: 40 * 1024,
            SlidingWindow: 1024, ExpertCount: 128, Tensors: tensors, TrainedContext: 262144,
            LoopStart: 6, LoopEnd: 18, LoopCount: 3, MtpLayers: mtpLayers, ExpertUsedCount: 8,
            MaxLayerKvElements: 2048, HeadCount: 32);
    }

    private static long InklingFileBytes(GgufInfo info) => info.Tensors!.Sum(t => t.Bytes);

    /// <summary>An RTX 5070 with Windows and the desktop using 877 MiB, leaving 11,350 MiB.</summary>
    internal static HardwareProfile Rtx5070(int cores = 8)
        => new(new[] { new RigGpu(0, "RTX 5070", 12227 / 1024d, 877 / 1024d) }, cores, 20, 32);

    private static ModelConfig InklingBase() => new()
    {
        ProfileName = "Inkling-2-Mini-IQ4_NL", FileName = "Inkling-2-Mini-IQ4_NL.gguf", Alias = "Inkling-2-Mini-IQ4_NL",
        UBatchSize = 256, BatchSize = 2048, Threads = 12, ThreadsBatch = 12,
        SpeculativeEnabled = true, SpecType = "draft-mtp",
        ExtraArgs = "--cache-ram 4096"
    };

    private static AutoTuneResult TuneInkling(TuneLocks locks = TuneLocks.None, ModelConfig? baseCfg = null, int mtp = 0)
    {
        var info = Inkling(mtp);
        return AutoTuner.Tune(new AutoTuneRequest(baseCfg ?? InklingBase(), info, InklingFileBytes(info), Rtx5070(), locks));
    }

    private static TuneCandidate Goal(AutoTuneResult result, TuneGoal goal)
        => result.Candidates.Single(c => c.Goal == goal);

    private static IReadOnlyList<int> CpuExpertLayers(ModelConfig cfg)
    {
        var placement = TensorPlacement.For(cfg);
        return Enumerable.Range(0, 24).Where(placement.ExpertsOnCpu).ToList();
    }

    // ---- Estimator: compute buffer and op offload --------------------------------------------------

    [Theory]
    [InlineData(131072, 906)]
    [InlineData(458752, 2666)]
    [InlineData(524288, 3018)]
    public void ComputeBuffer_MatchesLlamaServerLogs(int context, double measuredMiB)
    {
        var mib = VramEstimator.ComputeBytes(Inkling(), context, 256, flashAttention: true, gpuShare: 1) / MiB;

        Assert.InRange(mib, measuredMiB * 0.98, measuredMiB * 1.02);
    }

    [Fact]
    public void LoopedLayersInRam_WithoutNoOpOffload_SaveNoVram()
    {
        // The measurement that shaped the 256K profile: at 512K, moving looped layers 15-17 to the CPU only
        // moves their bytes from the weights into the compute buffer (15,516 MiB either way).
        var info = Inkling();
        var allLooped = new ModelConfig
        {
            FileName = "m.gguf", ContextSize = 524288, UBatchSize = 256, GpuLayers = 99,
            ExtraArgs = "-ot " + AutoTuner.ExpertPattern(new[] { 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23 })
        };
        var three = allLooped.Clone();
        three.ExtraArgs = "-ot " + AutoTuner.ExpertPattern(new[] { 0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19, 20, 21, 22, 23 });
        var fixedCfg = three.Clone();
        fixedCfg.ExtraArgs += " --no-op-offload";

        var a = VramEstimator.Estimate(allLooped, info, InklingFileBytes(info));
        var b = VramEstimator.Estimate(three, info, InklingFileBytes(info));
        var c = VramEstimator.Estimate(fixedCfg, info, InklingFileBytes(info));

        Assert.InRange(a.WeightsGb * 1024, 7815, 7835);          // measured 7,825 MiB
        Assert.InRange(b.WeightsGb * 1024, 6175, 6195);          // measured 6,185 MiB
        Assert.InRange(b.ComputeGb * 1024, 4659 * 0.98, 4659 * 1.02); // measured 4,659 MiB
        Assert.Equal(a.TotalGb, b.TotalGb, 1);
        Assert.Equal(0, a.OpOffloadGb, 6);
        Assert.InRange(b.OpOffloadGb * 1024, 1630, 1650);         // 3 x 547 MiB
        Assert.Equal(0, c.OpOffloadGb, 6);
        Assert.True(c.TotalGb < b.TotalGb - 1.5);
    }

    [Fact]
    public void ComputeBuffer_IsCountedOnEveryGpu()
    {
        // A layer split gives each GPU its own compute buffer, and the context-dependent part repeats on each.
        var info = Inkling();
        var cfg = new ModelConfig { FileName = "m.gguf", ContextSize = 131072, UBatchSize = 256, GpuLayers = 99 };
        var one = VramEstimator.Estimate(cfg, info, InklingFileBytes(info), gpuCount: 1);
        var two = VramEstimator.Estimate(cfg, info, InklingFileBytes(info), gpuCount: 2);

        Assert.Equal(2 * one.ComputeGb, two.ComputeGb, 9);
        Assert.Equal(one.OverheadGb, two.OverheadPerGpuGb, 9);
        Assert.Equal(one.TotalGb + one.OverheadGb, two.TotalGb, 9);
    }

    [Fact]
    public void OpOffloadCopies_AreCountedOnce_OnMultipleGpus()
    {
        var info = Inkling();
        var cfg = new ModelConfig
        {
            FileName = "m.gguf", ContextSize = 131072, UBatchSize = 256, GpuLayers = 99,
            ExtraArgs = "-ot " + AutoTuner.ExpertPattern(new[] { 15, 16, 17 })
        };
        var one = VramEstimator.Estimate(cfg, info, InklingFileBytes(info), gpuCount: 1);
        var two = VramEstimator.Estimate(cfg, info, InklingFileBytes(info), gpuCount: 2);

        Assert.Equal(one.OpOffloadGb, two.OpOffloadGb, 9);
        Assert.Equal(2 * (one.ComputeGb - one.OpOffloadGb) + one.OpOffloadGb, two.ComputeGb, 9);
    }

    [Fact]
    public void FitCapacity_UsesFreeMemoryNotCardSize()
    {
        var rig = new[] { new RigGpu(0, "RTX 5070 Ti", 15.9, 1.2) };
        var plan = GpuPlanner.Plan(rig, new ModelConfig());

        Assert.Equal(14.7, plan.CapacityGb(0.5), 6);
        Assert.Equal(15.9, plan.MemoryGb, 6);
    }

    [Fact]
    public void DefaultSplit_FollowsFreeMemory()
    {
        var rig = new[] { new RigGpu(0, "A", 16, 4), new RigGpu(1, "B", 16, 0) };
        var plan = GpuPlanner.Plan(rig, new ModelConfig());

        Assert.Equal(12d / 28, plan.Shares[0], 6);
        Assert.Equal(16d / 28, plan.Shares[1], 6);
    }

    // ---- The tuner reproduces the hand-tuned RTX 5070 profiles ----------------------------------

    [Fact]
    public void Rtx5070_Balanced_Is128K_AllLoopedLayersOnGpu()
    {
        var result = TuneInkling();
        Assert.Null(result.Problem);
        var balanced = Goal(result, TuneGoal.Balanced);

        Assert.Equal(131072, balanced.Config.ContextSize);
        Assert.Equal("q4_0", balanced.Config.CacheTypeK);
        Assert.Equal("q4_0", balanced.Config.CacheTypeV);
        Assert.Equal(new[] { 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23 }, CpuExpertLayers(balanced.Config));
        Assert.DoesNotContain("--no-op-offload", balanced.Config.ExtraArgs);
        Assert.Contains("--cache-ram 4096", balanced.Config.ExtraArgs);
        Assert.Equal(25, balanced.Config.GpuLayers);
        Assert.InRange(balanced.SpareGb, 0.737, 1.2);
    }

    [Fact]
    public void Rtx5070_LongestContext_Is256K_WithLoopedLayers15To17InRam()
    {
        var longest = Goal(TuneInkling(), TuneGoal.LongestContext);

        Assert.Equal(262144, longest.Config.ContextSize);
        Assert.Equal("q4_0", longest.Config.CacheTypeK);
        Assert.Equal(new[] { 0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19, 20, 21, 22, 23 }, CpuExpertLayers(longest.Config));
        Assert.Contains("--no-op-offload", longest.Config.ExtraArgs);
        Assert.InRange(longest.Estimate.ComputeGb * 1024, 1610 * 0.98, 1610 * 1.02); // the profile doc's estimate
    }

    [Fact]
    public void Rtx5070_Fastest_KeepsTheTwoSmallSinglePassLayersToo_At64K()
    {
        var result = TuneInkling();
        var fastest = Goal(result, TuneGoal.Fastest);
        var balanced = Goal(result, TuneGoal.Balanced);

        Assert.Equal(65536, fastest.Config.ContextSize);
        Assert.Equal(new[] { 0, 1, 2, 3, 4, 5, 20, 21, 22, 23 }, CpuExpertLayers(fastest.Config));
        Assert.True(fastest.RelativeSpeed > balanced.RelativeSpeed);
        Assert.Equal(new[] { TuneGoal.Fastest, TuneGoal.Balanced, TuneGoal.LongestContext }, result.Candidates.Select(c => c.Goal));
    }

    [Fact]
    public void Candidates_ShowExactlyWhatTheGarageWillShow()
    {
        var info = Inkling();
        var hw = Rtx5070();
        foreach (var c in TuneInkling().Candidates)
        {
            var plan = GpuPlanner.Plan(hw.Gpus, c.Config);
            var garage = VramEstimator.Estimate(c.Config, info, InklingFileBytes(info), plan.ActiveCount);
            var capacity = plan.CapacityGb(garage.OverheadPerGpuGb);

            Assert.Equal(garage.TotalGb, c.Estimate.TotalGb, 9);
            Assert.True(garage.TotalGb <= capacity * 0.94, $"{c.Goal} would show as Tight ({garage.TotalGb:0.00} of {capacity:0.00} GB)");
        }
    }

    [Fact]
    public void MultiGpuCandidates_ShowExactlyWhatTheGarageWillShow()
    {
        foreach (var info in new[] { Dense(100), Dense(300, kvLayers: 8), Dense(300) })
        foreach (var c in TuneDense(info, Dual5060Ti).Candidates)
        {
            var plan = GpuPlanner.Plan(Dual5060Ti.Gpus, c.Config);
            var garage = VramEstimator.Estimate(c.Config, info, info.Tensors!.Sum(t => t.Bytes), plan.ActiveCount);
            var capacity = plan.CapacityGb(garage.OverheadPerGpuGb);

            Assert.Equal(garage.TotalGb, c.Estimate.TotalGb, 9);
            Assert.True(garage.TotalGb <= capacity * 0.94, $"{c.Goal} on {plan.ActiveCount} GPUs would show as Tight");
        }
    }

    [Fact]
    public void Tuning_SetsThreadsToPerformanceCores_AndTurnsOffMtpWithoutMtpLayers()
    {
        var balanced = Goal(TuneInkling(), TuneGoal.Balanced);

        Assert.Equal(8, balanced.Config.Threads);
        Assert.Equal(8, balanced.Config.ThreadsBatch);
        Assert.False(balanced.Config.SpeculativeEnabled);
        Assert.Equal("RTX 5070 12 GB", balanced.Config.TunedFor);
        Assert.Equal("Inkling-2-Mini-IQ4_NL", balanced.Config.Alias); // unmanaged settings are kept
        Assert.Equal(1.0, balanced.Config.Temperature, 6);
    }

    [Fact]
    public void ModelWithMtpLayers_GetsDraftMtp()
    {
        var balanced = Goal(TuneInkling(mtp: 1), TuneGoal.Balanced);

        Assert.True(balanced.Config.SpeculativeEnabled);
        Assert.Equal("draft-mtp", balanced.Config.SpecType);
    }

    [Fact]
    public void Locks_KeepContextAndThreads()
    {
        var baseCfg = InklingBase();
        baseCfg.ContextSize = 32768;
        var result = TuneInkling(TuneLocks.Context | TuneLocks.Threads, baseCfg);

        Assert.NotEmpty(result.Candidates);
        Assert.True(result.Candidates.All(c => c.Config.ContextSize == 32768));
        Assert.True(result.Candidates.All(c => c.Config.Threads == 12));
    }

    [Fact]
    public void PlacementLock_LeavesExtraArgsAlone()
    {
        var baseCfg = InklingBase();
        baseCfg.ExtraArgs = "-ot " + AutoTuner.ExpertPattern(Enumerable.Range(0, 24)) + " --cache-ram 4096";
        var result = TuneInkling(TuneLocks.Placement, baseCfg);

        Assert.NotEmpty(result.Candidates);
        Assert.True(result.Candidates.All(c => c.Config.ExtraArgs == baseCfg.ExtraArgs));
    }

    // ---- Other machines ------------------------------------------------------------------------

    /// <summary>
    /// A dense model: 64 layers of <paramref name="layerMiB"/>. <paramref name="kvLayers"/> of them keep a full KV
    /// cache of 8 heads x 128 (all 64 for a plain transformer, fewer for a hybrid with occasional attention layers).
    /// </summary>
    private static GgufInfo Dense(double layerMiB, int trained = 131072, int kvLayers = 64)
    {
        var tensors = new List<GgufTensor> { new("token_embd.weight", (long)(600 * MiB)), new("output.weight", (long)(600 * MiB)) };
        for (var l = 0; l < 64; l++) tensors.Add(new($"blk.{l}.ffn_down.weight", (long)(layerMiB * MiB)));
        return new GgufInfo("qwen3", 64, kvLayers * 1024, kvLayers * 1024, 0, 0, 0, 0, tensors, trained,
                            MaxLayerKvElements: 2048, HeadCount: 64);
    }

    private static readonly HardwareProfile Dual5060Ti =
        new(new[] { new RigGpu(0, "RTX 5060 Ti", 15.93, 1.2), new RigGpu(1, "RTX 5060 Ti", 15.93, 0.3) }, 8, 16, 64);

    private static readonly HardwareProfile Quad6000 = new(new[]
    {
        new RigGpu(0, "RTX PRO 6000 Blackwell", 95.6, 1.0), new RigGpu(1, "RTX PRO 6000 Blackwell", 95.6, 0.3),
        new RigGpu(2, "RTX PRO 6000 Blackwell", 95.6, 0.3), new RigGpu(3, "RTX PRO 6000 Blackwell", 95.6, 0.3)
    }, 32, 64, 512);

    private static AutoTuneResult TuneDense(GgufInfo info, HardwareProfile hw)
        => AutoTuner.Tune(new AutoTuneRequest(new ModelConfig { FileName = "d.gguf", UBatchSize = 512 }, info,
                                              info.Tensors!.Sum(t => t.Bytes), hw));

    [Fact]
    public void Dual5060Ti_SmallModel_StaysOnTheCardWithMoreFreeMemory()
    {
        var balanced = Goal(TuneDense(Dense(100, kvLayers: 8), Dual5060Ti), TuneGoal.Balanced); // ~7.6 GB, 4 GB of f16 cache

        Assert.Equal("1", balanced.Config.GpuDevices);
        Assert.Equal(65, balanced.Config.GpuLayers);
        Assert.Equal(131072, balanced.Config.ContextSize);
    }

    [Fact]
    public void Dual5060Ti_SecondCardBuysFullPrecisionCache_AtNoSpeedCost()
    {
        // 7.6 GB of weights plus 32 GB of f16 cache at 128K: q4_0 fits on one card, f16 doesn't fit on both,
        // q8_0 needs both. Splitting by layer costs almost no speed, so the better cache wins.
        var balanced = Goal(TuneDense(Dense(100), Dual5060Ti), TuneGoal.Balanced);

        Assert.Equal(1.0, balanced.RelativeSpeed, 6);
        Assert.Equal("q8_0", balanced.Config.CacheTypeK);
        Assert.Equal(string.Empty, balanced.Config.GpuDevices);
        Assert.Equal(2, balanced.Estimate.GpuCount);
    }

    [Fact]
    public void Dual5060Ti_LargeModel_SpreadsOverBothCards()
    {
        var balanced = Goal(TuneDense(Dense(300, kvLayers: 8), Dual5060Ti), TuneGoal.Balanced); // ~20 GB

        Assert.Equal(string.Empty, balanced.Config.GpuDevices);
        Assert.Equal(65, balanced.Config.GpuLayers);
        Assert.True(balanced.Estimate.GpuCount == 2);
    }

    [Fact]
    public void Quad6000_EverythingOnOneCard_AtTheTrainedContext_InFullPrecision()
    {
        var result = TuneDense(Dense(300, trained: 262144, kvLayers: 8), Quad6000);
        var c = Assert.Single(result.Candidates); // all three goals land on the same layout

        Assert.Equal(262144, c.Config.ContextSize);
        Assert.Equal("f16", c.Config.CacheTypeK);
        Assert.Equal("1", c.Config.GpuDevices);
        Assert.Equal(1.0, c.RelativeSpeed, 6);
    }

    [Fact]
    public void DenseModelTooBigForTheCard_MovesLayersToTheCpu()
    {
        var hw = new HardwareProfile(new[] { new RigGpu(0, "RTX 5070", 11.94, 0.86) }, 8, 20, 64);
        var balanced = Goal(TuneDense(Dense(300), hw), TuneGoal.Balanced);

        Assert.InRange(balanced.Config.GpuLayers, 1, 64);
        Assert.True(balanced.RelativeSpeed < 1);
        Assert.True(balanced.CpuWeightsGb > 5);
    }

    [Fact]
    public void NoGpu_ExplainsInsteadOfGuessing()
    {
        var hw = new HardwareProfile(Array.Empty<RigGpu>(), 8, 16, 32);
        var info = Inkling();
        var result = AutoTuner.Tune(new AutoTuneRequest(InklingBase(), info, InklingFileBytes(info), hw));

        Assert.Empty(result.Candidates);
        Assert.Contains("No GPU", result.Problem);
    }

    // ---- Extra arguments ------------------------------------------------------------------------

    [Fact]
    public void PlacementArgs_ReplaceOldOnes_KeepEverythingElse()
    {
        var extra = "-ot blk\\.(1)\\.ffn_up_exps=CPU --override-tensor=foo=CPU --n-cpu-moe 4 --cpu-moe --no-op-offload " +
                    "--cache-ram 4096 --chat-template-kwargs \"{\\\"reasoning_effort\\\":\\\"high\\\"}\"";
        var result = AutoTuner.WithPlacementArgs(extra, new[] { "-ot", "NEW=CPU" });
        var tokens = ExtraArgs.Tokenize(result);

        Assert.Equal(new[] { "--cache-ram", "4096", "--chat-template-kwargs", "{\"reasoning_effort\":\"high\"}", "-ot", "NEW=CPU" }, tokens);
    }

    [Fact]
    public void PlacementArgs_UntouchedWhenNothingToChange()
    {
        Assert.Equal("--cache-ram  4096", AutoTuner.WithPlacementArgs("--cache-ram  4096", Array.Empty<string>()));
        Assert.Equal("--cache-ram 4096 --no-op-offload", AutoTuner.WithPlacementArgs("--cache-ram 4096", new[] { "--no-op-offload" }));
        Assert.Equal("--no-op-offload", AutoTuner.WithPlacementArgs("", new[] { "--no-op-offload" }));
    }

    [Fact]
    public void ExpertPattern_MovesExactlyThoseLayers()
    {
        var cfg = new ModelConfig { ExtraArgs = "-ot " + AutoTuner.ExpertPattern(new[] { 18, 1, 2 }) };
        var placement = TensorPlacement.For(cfg);

        Assert.True(placement.ExpertsOnCpu(1));
        Assert.True(placement.ExpertsOnCpu(18));
        Assert.False(placement.ExpertsOnCpu(8));   // "1" must not match "18"'s prefix the other way round
        Assert.False(placement.ExpertsOnCpu(12));
        Assert.False(placement.IsOnCpu("blk.1.attn_q.weight"));
        Assert.Equal("0-5, 18-23", AutoTuner.RangeText(new[] { 0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23 }));
    }

    // ---- llama.cpp's own numbers --------------------------------------------------------------

    private const string FitOutput = """
        common_params_fit_impl: getting device memory data for initial parameters:
        common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
        common_memory_breakdown_print: |   - CUDA0 (NVIDIA GeForce RTX 5070) | 12227 = 11000 + ( 9950 =  7889 +    1152 +     909) +        -8722 |
        common_memory_breakdown_print: |   - Host                            |                   9440 =  8974 +       0 +     466                |
        common_params_fit_impl: projected to use 9950 MiB of device memory vs. 11000 MiB of free device memory
        common_params_fit_impl: will leave 1050 >= 1024 MiB of free device memory, no changes needed
        """;

    [Fact]
    public void MemoryLog_ReadsProjectionAndGpuRows()
    {
        var report = LlamaMemoryLog.Parse(FitOutput);

        Assert.NotNull(report);
        Assert.Equal(9950d, report!.ProjectedMiB);
        Assert.Equal(11000d, report.FreeMiB);
        var gpu = Assert.Single(report.Devices);
        Assert.Equal("CUDA0", gpu.Device);
        Assert.Equal(909d, gpu.ComputeMiB);
        Assert.Equal(7889d, gpu.ModelMiB);
    }

    [Fact]
    public void FitCheck_ReportsSpare()
    {
        var check = FitParamsProbe.Parse(FitOutput);

        Assert.True(check.Fits);
        Assert.Equal(1050d, check.SpareMiB);
        Assert.Contains("1050 MiB spare", check.Message);

        var tight = FitParamsProbe.Parse("projected to use 10800 MiB of device memory vs. 11000 MiB of free device memory");
        Assert.True(tight.Ran);
        Assert.False(tight.Fits);
        Assert.False(FitParamsProbe.Parse("error: invalid argument: --port").Ran);
    }

    [Fact]
    public void FitParamsArguments_OnlyMemoryOptions()
    {
        var cfg = Goal(TuneInkling(), TuneGoal.LongestContext).Config;
        var args = FitParamsProbe.BuildArguments(cfg, "/models");

        Assert.Contains("-ot", args);
        Assert.Contains("--no-op-offload", args);
        Assert.Contains("262144", args);
        Assert.Contains("-lv", args);
        Assert.DoesNotContain("--port", args);
        Assert.DoesNotContain("--cache-ram", args);
        Assert.DoesNotContain("--alias", args);
    }

    // ---- Hardware -----------------------------------------------------------------------------

    [Fact]
    public void CpuList_Parses()
    {
        Assert.Equal(new[] { 0, 1, 2, 3, 8, 10, 11 }, HardwareProbe.ParseCpuList("0-3,8,10-11\n"));
    }

    [Fact]
    public void LinuxHybridCpu_CountsPerformanceCoresOnly()
    {
        // An i7-12700K: 8 P-cores with hyper-threading (CPUs 0-15), 4 E-cores (CPUs 16-19).
        var root = Path.Combine(Path.GetTempPath(), "llt-cpu-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(Path.Combine(root, "cpu_core"));
            File.WriteAllText(Path.Combine(root, "cpu_core", "cpus"), "0-15\n");
            for (var cpu = 0; cpu < 20; cpu++)
            {
                var topo = Path.Combine(root, "system", "cpu", "cpu" + cpu, "topology");
                Directory.CreateDirectory(topo);
                var siblings = cpu < 16 ? $"{cpu / 2 * 2}-{cpu / 2 * 2 + 1}" : cpu.ToString();
                File.WriteAllText(Path.Combine(topo, "core_cpus_list"), siblings + "\n");
                File.WriteAllText(Path.Combine(topo, "physical_package_id"), "0\n");
            }

            Assert.Equal(8, HardwareProbe.LinuxPerformanceCores(root));

            File.Delete(Path.Combine(root, "cpu_core", "cpus"));
            Assert.Equal(12, HardwareProbe.LinuxPerformanceCores(root)); // not hybrid: every physical core
        }
        finally
        {
            try { Directory.Delete(root, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void BuildNumber_ParsesFromVersionOutput()
    {
        Assert.Equal("12842", HardwareProbe.ParseBuild("ggml_cuda_init: found 1 CUDA devices\nversion: 12842 (a1b2c3d)\nbuilt with MSVC"));
        Assert.Equal(string.Empty, HardwareProbe.ParseBuild("nothing here"));
    }

    [Fact]
    public void HardwareSignature_GroupsIdenticalCards()
    {
        Assert.Equal("2x RTX 5060 Ti 16 GB", Dual5060Ti.Signature);
        Assert.Equal("RTX 5070 12 GB", Rtx5070().Signature);
    }

    [Fact]
    public void MissingNvidiaSmi_AssumesTheDesktopsShare()
    {
        var hw = HardwareProbe.Detect(new[] { new RigGpu(0, "RTX 5070", 12) }, reserveKnown: false, serverPath: null);

        Assert.True(hw.ReserveAssumed);
        Assert.Equal(1.2, hw.Gpus[0].ReservedGb, 6);
    }

    // ---- The editor ------------------------------------------------------------------------------

    [Fact]
    public void Locks_RoundTripThroughTheEditorAndTheSavedProfile()
    {
        var vm = new LlamaLauncher.ViewModels.ModelConfigViewModel(new ModelConfig { FileName = "m.gguf", AutoTuneLocks = "Threads, bogus" });

        Assert.True(vm.LockThreads);
        Assert.False(vm.LockContext);
        vm.LockContext = true;
        vm.LockThreads = false;

        Assert.Equal("Context", vm.AutoTuneLocks);
        Assert.Equal(TuneLocks.Context, vm.Locks);
        Assert.True(vm.IsDirty);
        Assert.Equal("Context", vm.ToModel().AutoTuneLocks);
        Assert.Equal(TuneLocks.Context | TuneLocks.Gpus,
            LlamaLauncher.ViewModels.ModelConfigViewModel.ParseLocks(LlamaLauncher.ViewModels.ModelConfigViewModel.FormatLocks(TuneLocks.Context | TuneLocks.Gpus)));
    }

    [Fact]
    public void ApplyTuned_ChangesOnlyTheSettingsAutoTuneManages()
    {
        var original = InklingBase();
        original.ProfileName = "mine";
        original.Port = 8081;
        original.Temperature = 0.6;
        original.ChatTemplateKwargs = "{\"reasoning_effort\":\"high\"}";
        var vm = new LlamaLauncher.ViewModels.ModelConfigViewModel(original);
        var tuned = Goal(TuneInkling(), TuneGoal.LongestContext).Config;

        vm.ApplyTuned(tuned);
        var result = vm.ToModel();

        Assert.Equal(262144, result.ContextSize);
        Assert.Contains("--no-op-offload", result.ExtraArgs);
        Assert.Equal(8, result.Threads);
        Assert.Equal("RTX 5070 12 GB", result.TunedFor);
        Assert.Equal("mine", result.ProfileName);
        Assert.Equal(8081, result.Port);
        Assert.Equal(0.6, result.Temperature, 6);
        Assert.Equal(original.ChatTemplateKwargs, result.ChatTemplateKwargs);
        Assert.True(vm.IsDirty);
    }

    // ---- GGUF header ---------------------------------------------------------------------------

    [Fact]
    public void GgufHeader_ReadsLoopMtpAndExpertKeys()
    {
        var path = Path.Combine(Path.GetTempPath(), "llt-" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            File.WriteAllBytes(path, Header("inkling2", new (string, uint)[]
            {
                ("block_count", 24), ("context_length", 262144), ("embedding_length", 4096),
                ("attention.head_count", 32), ("attention.head_count_kv", 8), ("expert_count", 128),
                ("expert_used_count", 8), ("nextn_predict_layers", 1),
                ("loop.start", 6), ("loop.end", 18), ("loop.count", 3)
            }));
            var info = GgufInfoReader.Get(path);

            Assert.NotNull(info);
            Assert.Equal(6, info!.LoopStart);
            Assert.Equal(18, info.LoopEnd);
            Assert.Equal(3, info.LoopCount);
            Assert.Equal(3, info.Passes(10));
            Assert.Equal(1, info.Passes(18));
            Assert.Equal(1, info.MtpLayers);
            Assert.Equal(8, info.ExpertUsedCount);
            Assert.Equal(2048L, info.MaxLayerKvElements);
            Assert.Equal(32, info.HeadCount);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static byte[] Header(string arch, (string Key, uint Value)[] values)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms, Encoding.UTF8);
        void Str(string s) { var b = Encoding.UTF8.GetBytes(s); w.Write((ulong)b.Length); w.Write(b); }
        w.Write(0x46554747u);   // "GGUF"
        w.Write(3u);            // version
        w.Write(0ul);           // tensors
        w.Write((ulong)values.Length + 1);
        Str("general.architecture"); w.Write(8u); Str(arch);
        foreach (var (key, value) in values) { Str(arch + "." + key); w.Write(4u); w.Write(value); }
        w.Flush();
        return ms.ToArray();
    }
}
