using LlamaLauncher.Models;
using LlamaLauncher.Services;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// Multi-GPU launches (2× RTX 5060 Ti 16 GB, 4× RTX PRO 6000 96 GB): the command line, the
/// environment and the preset agree with the fit estimate's <see cref="GpuPlanner.Plan"/>, and a
/// profile that names a GPU the machine doesn't have is never handed to CUDA as is.
/// </summary>
public class MultiGpuLaunchTests
{
    private static readonly RigGpu[] Dual5060Ti =
    {
        new(0, "RTX 5060 Ti", 15.93), new(1, "RTX 5060 Ti", 15.93)
    };

    private static readonly RigGpu[] Quad6000 =
    {
        new(0, "RTX PRO 6000 Blackwell", 95.6), new(1, "RTX PRO 6000 Blackwell", 95.6),
        new(2, "RTX PRO 6000 Blackwell", 95.6), new(3, "RTX PRO 6000 Blackwell", 95.6)
    };

    private static ModelConfig Cfg(string devices = "", int mainGpu = -1, string split = "", string mode = "")
        => new() { FileName = "m.gguf", GpuDevices = devices, MainGpu = mainGpu, TensorSplit = split, SplitMode = mode };

    private static string Args(ModelConfig cfg, IReadOnlyList<RigGpu>? rig)
        => new LlamaServerLauncher().BuildArguments(cfg, "/models", rig: rig);

    private static string? Env(ModelConfig cfg, IReadOnlyList<RigGpu>? rig, string key)
        => LlamaServerLauncher.BuildEnvironment(cfg, rig).Where(e => e.Key == key).Select(e => e.Value).FirstOrDefault();

    /// <summary>The app keeps a CUDA_DEVICE_ORDER the user set; only check ours when none is set.</summary>
    private static bool OrderIsOurs => string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CUDA_DEVICE_ORDER"));

    // ---- Defaults: both cards, nothing extra on the command line ----------------------------------

    [Fact]
    public void DualCards_Defaults_UseEveryGpu_WithNoSplitFlags()
    {
        var args = Args(Cfg(), Dual5060Ti);

        Assert.DoesNotContain("-sm ", args);
        Assert.DoesNotContain("-ts ", args);
        Assert.DoesNotContain("-mg ", args);
        Assert.Null(Env(Cfg(), Dual5060Ti, "CUDA_VISIBLE_DEVICES"));
        Assert.Null(LlamaServerLauncher.GpuSplitFor(Cfg(), Dual5060Ti).Note);
    }

    [Fact]
    public void MultiGpuMachine_NumbersCardsLikeNvidiaSmi_EvenWithDefaults()
    {
        if (!OrderIsOurs) return;
        Assert.Equal("PCI_BUS_ID", Env(Cfg(), Dual5060Ti, "CUDA_DEVICE_ORDER"));
        Assert.Equal("PCI_BUS_ID", Env(Cfg(), Quad6000, "CUDA_DEVICE_ORDER"));

        // One card (or an unknown machine) with default settings: no environment at all, as before.
        Assert.Empty(LlamaServerLauncher.BuildEnvironment(Cfg(), new[] { Dual5060Ti[0] }));
        Assert.Empty(LlamaServerLauncher.BuildEnvironment(Cfg()));
    }

    // ---- GPUs the machine doesn't have --------------------------------------------------------

    [Fact]
    public void ProfileNamingAMissingGpu_KeepsTheCardsThatExist()
    {
        var cfg = Cfg(devices: "1,2");

        Assert.Equal("1", Env(cfg, Dual5060Ti, "CUDA_VISIBLE_DEVICES"));
        var note = LlamaServerLauncher.GpuSplitFor(cfg, Dual5060Ti).Note;
        Assert.NotNull(note);
        Assert.Contains("GPU 2 isn't in this machine", note);
    }

    [Fact]
    public void ProfileNamingOnlyMissingGpus_FallsBackToEveryGpu_LikeTheEstimate()
    {
        var cfg = Cfg(devices: "2,3");

        Assert.Null(Env(cfg, Dual5060Ti, "CUDA_VISIBLE_DEVICES"));
        Assert.Contains("uses every GPU", LlamaServerLauncher.GpuSplitFor(cfg, Dual5060Ti).Note);
        Assert.Equal(2, GpuPlanner.Plan(Dual5060Ti, cfg).Gpus.Count);
    }

    [Fact]
    public void MainGpuTheMachineLacks_IsLeftOut_InsteadOfAnInvalidMainGpu()
    {
        var cfg = Cfg(mainGpu: 3);

        Assert.DoesNotContain("-mg ", Args(cfg, Dual5060Ti));
        Assert.Contains("Main GPU 3", LlamaServerLauncher.GpuSplitFor(cfg, Dual5060Ti).Note);
    }

    [Fact]
    public void UnknownMachine_UsesTheProfileAsSaved()
    {
        Assert.Equal("1,2", Env(Cfg(devices: "1,2"), null, "CUDA_VISIBLE_DEVICES"));
        Assert.Contains("-mg 3", Args(Cfg(mainGpu: 3), null));
        Assert.Contains("-mg 1", Args(Cfg(devices: "1,2", mainGpu: 2), null));
        Assert.Null(LlamaServerLauncher.GpuSplitFor(Cfg(devices: "1,2", mainGpu: 2)).Note);
    }

    // ---- Four cards --------------------------------------------------------------------------

    [Fact]
    public void FourCards_Subset_MainGpuIsItsPositionAmongTheVisibleCards()
    {
        var cfg = Cfg(devices: "1,3", mainGpu: 3, split: "3,1", mode: "row");

        var args = Args(cfg, Quad6000);
        Assert.Contains("-sm row", args);
        Assert.Contains("-ts 3,1", args);
        Assert.Contains("-mg 1", args);
        Assert.Equal("1,3", Env(cfg, Quad6000, "CUDA_VISIBLE_DEVICES"));
    }

    [Fact]
    public void FourCards_AllInUse_MainGpuIsItsNvidiaSmiNumber()
    {
        Assert.Contains("-mg 2", Args(Cfg(mainGpu: 2), Quad6000));
        Assert.Null(Env(Cfg(mainGpu: 2), Quad6000, "CUDA_VISIBLE_DEVICES"));
    }

    [Fact]
    public void FourEqualCards_CapacityIsTheirCombinedMemory()
    {
        var plan = GpuPlanner.Plan(Quad6000, Cfg());

        Assert.Equal(4, plan.ActiveCount);
        Assert.Equal(4 * 95.6, plan.CapacityGb(0.6), 3);
        Assert.Contains("Across GPU 0, 1, 2 and 3", plan.Describe());
    }

    [Fact]
    public void DualCards_CapacityIsBothCards()
    {
        var plan = GpuPlanner.Plan(Dual5060Ti, Cfg());
        Assert.Equal(2 * 15.93, plan.CapacityGb(0.6), 3);
    }

    // ---- The launch and the estimate use the same GPUs ------------------------------------------

    [Theory]
    [InlineData("", -1)]
    [InlineData("0", -1)]
    [InlineData("1,3", 3)]
    [InlineData("2,5", 2)]
    [InlineData("4,5", -1)]
    [InlineData("0,1,2,3", 1)]
    public void LaunchedGpus_MatchTheFitEstimate(string devices, int mainGpu)
    {
        var cfg = Cfg(devices: devices, mainGpu: mainGpu);
        var plan = GpuPlanner.Plan(Quad6000, cfg);
        var visible = Env(cfg, Quad6000, "CUDA_VISIBLE_DEVICES");

        var launched = visible is null
            ? Quad6000.Select(g => g.Index).ToList()
            : visible.Split(',').Select(int.Parse).ToList();
        Assert.Equal(plan.Gpus.Select(g => g.Index), launched);

        // -mg, when given, points at the plan's main GPU within the cards llama-server sees.
        var split = LlamaServerLauncher.GpuSplitFor(cfg, Quad6000);
        if (split.MainGpuPosition is int position)
            Assert.Equal(plan.Main!.Index, launched[position]);
        else
            Assert.Equal(plan.Gpus[0].Index, plan.Main!.Index);
    }

    // ---- Preset INI follows the launcher --------------------------------------------------------

    [Fact]
    public void Preset_LeavesOutMissingGpus_AndSaysSo()
    {
        var config = new AppConfig { ModelsFolder = "/models" };
        config.Models["dual"] = new ModelConfig
        {
            ProfileName = "dual", FileName = "m.gguf", IsConfigured = true, GpuDevices = "1,2"
        };

        var svc = new PresetIniService();
        var ini = svc.Build(config, rig: Dual5060Ti);

        Assert.Contains("device = CUDA1", ini);
        Assert.DoesNotContain("CUDA2", ini);
        Assert.Contains(svc.Warnings, w => w.Contains("GPU 2 isn't in this machine"));
        Assert.Contains("CUDA_DEVICE_ORDER=PCI_BUS_ID", ini);
    }

    // ---- Measured memory is per GPU count ----------------------------------------------------------

    [Fact]
    public void Measurement_FromOneGpu_IsNotReusedWhenTheProfileSpreadsOverTwo()
    {
        var cfg = Cfg();

        Assert.Equal(RunHistoryService.SignatureFor(cfg), RunHistoryService.SignatureFor(cfg, 1));
        Assert.NotEqual(RunHistoryService.SignatureFor(cfg, 1), RunHistoryService.SignatureFor(cfg, 2));
        Assert.NotEqual(RunHistoryService.SignatureFor(cfg, 2), RunHistoryService.SignatureFor(cfg, 4));
    }
}
