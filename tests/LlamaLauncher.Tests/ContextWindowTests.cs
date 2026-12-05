using System.Text;
using LlamaLauncher.Models;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// The 512K and 1M context choices: Quick tune presets, labels, the trained-context warning read
/// from the GGUF header, and what the agent syncs write for a 1M window.
/// </summary>
public class ContextWindowTests
{
    // ---- Quick tune presets ------------------------------------------------------------------

    [Theory]
    [InlineData(32768, 0)]
    [InlineData(65536, 1)]
    [InlineData(131072, 2)]
    [InlineData(262144, 3)]
    [InlineData(524288, 4)]
    [InlineData(1048576, 5)]
    [InlineData(1000000, -1)]
    [InlineData(98304, -1)]
    public void ContextPresetIndex_MapsEachPreset(int context, int expectedIndex)
    {
        var editor = new ModelConfigViewModel(new ModelConfig { FileName = "m.gguf", ContextSize = context });
        Assert.Equal(expectedIndex, editor.ContextPresetIndex);
    }

    [Theory]
    [InlineData(4, 524288, "512K")]
    [InlineData(5, 1048576, "1M")]
    public void PickingTheNewSegments_SetsTheContext(int index, int expectedContext, string expectedLabel)
    {
        var editor = new ModelConfigViewModel(new ModelConfig { FileName = "m.gguf", ContextSize = 131072 });
        editor.ContextPresetIndex = index;
        Assert.Equal(expectedContext, editor.ContextSize);
        Assert.Equal(expectedLabel, editor.ContextLabel);
        Assert.Equal(expectedContext, editor.ToModel().ContextSize);
        Assert.True(editor.IsDirty);
    }

    [Fact]
    public void OutOfRangeIndex_LeavesTheContextAlone()
    {
        var editor = new ModelConfigViewModel(new ModelConfig { FileName = "m.gguf", ContextSize = 262144 });
        editor.ContextPresetIndex = 6;
        Assert.Equal(262144, editor.ContextSize);
        editor.ContextPresetIndex = -1;
        Assert.Equal(262144, editor.ContextSize);
    }

    // ---- Labels ------------------------------------------------------------------------------

    [Theory]
    [InlineData(0, "default ctx")]
    [InlineData(32768, "32K")]
    [InlineData(262144, "256K")]
    [InlineData(524288, "512K")]
    [InlineData(1048576, "1M")]
    [InlineData(1572864, "1.5M")]
    [InlineData(2097152, "2M")]
    [InlineData(1310720, "1280K")]
    [InlineData(1000000, "1M")]
    [InlineData(163840, "160K")]
    [InlineData(4000, "4000")]
    public void ContextLabel_UsesMForMillionTokenWindows(int tokens, string expected)
        => Assert.Equal(expected, ModelNaming.ContextLabel(tokens));

    // ---- Trained context from the GGUF header -------------------------------------------------

    [Fact]
    public void GgufReader_ReadsTheTrainedContextLength()
    {
        using var t = new TempDir();
        var path = t.File("ctx.gguf");
        File.WriteAllBytes(path, MinimalGguf("qwen3", contextLength: 262144));

        var info = GgufInfoReader.Get(path);

        Assert.NotNull(info);
        Assert.Equal(262144, info!.TrainedContext);
    }

    [Fact]
    public void GgufReader_MissingContextLength_IsZero()
    {
        using var t = new TempDir();
        var path = t.File("noctx.gguf");
        File.WriteAllBytes(path, MinimalGguf("llama", contextLength: null));

        Assert.Equal(0, GgufInfoReader.Get(path)!.TrainedContext);
    }

    [Fact]
    public void Warning_WhenContextIsPastTheTrainedLength()
    {
        var warning = ModelNaming.ContextBeyondTrainingWarning(1048576, 262144);

        Assert.Contains("1M", warning);
        Assert.Contains("256K", warning);
        Assert.Contains("--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144", warning);
    }

    [Theory]
    [InlineData(262144, 262144, null)]                                  // exactly the trained length
    [InlineData(131072, 262144, null)]                                  // below it
    [InlineData(1048576, 0, null)]                                      // header didn't say
    [InlineData(0, 262144, null)]                                       // model default
    [InlineData(1048576, 262144, "--rope-scaling yarn --rope-scale 4")] // already scaled
    [InlineData(1048576, 262144, "--yarn-orig-ctx 262144")]
    public void NoWarning_WhenWithinTrainingOrAlreadyScaled(int context, int trained, string? extraArgs)
        => Assert.Equal(string.Empty, ModelNaming.ContextBeyondTrainingWarning(context, trained, extraArgs));

    [Fact]
    public void Warning_RoundsTheScaleFactorUp()
        => Assert.Contains("--rope-scale 3.2 ", ModelNaming.ContextBeyondTrainingWarning(524288, 163840));

    // ---- Agent syncs at 1M --------------------------------------------------------------------

    [Fact]
    public void ClaudeCodeSync_At1M_SetsTheWindow_AndCapsAutoCompactAtItsMaximum()
    {
        using var t = new TempDir();
        var path = t.File("settings.json");

        var r = new ClaudeCodeSyncService().Sync(path, "inkling", 1048576, "127.0.0.1", 8080, yoloDangerous: false);

        Assert.True(r.Changed, r.Message);
        var env = Json.Read(path)["env"]!;
        Assert.Equal("1048576", Json.Str(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]));
        Assert.Equal("1000000", Json.Str(env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]));
        Assert.Equal("32768", Json.Str(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]));
    }

    [Fact]
    public void ClaudeCodeSync_At512K_UsesTheFullWindowForAutoCompact()
    {
        using var t = new TempDir();
        var path = t.File("settings.json");

        new ClaudeCodeSyncService().Sync(path, "inkling", 524288, "127.0.0.1", 8080, yoloDangerous: false);

        Assert.Equal("524288", Json.Str(Json.Read(path)["env"]!["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]));
    }

    [Fact]
    public void OpenCodeSync_At1M_WritesTheContextLimit()
    {
        using var t = new TempDir();
        var path = t.File("opencode.json");

        var r = new OpenCodeSyncService().Sync(path, "inkling", "Inkling 1M", 1048576, "127.0.0.1", 8080);

        Assert.True(r.Changed, r.Message);
        var limit = Json.Read(path)["provider"]!["llama-local"]!["models"]!["inkling"]!["limit"]!;
        Assert.Equal(1048576, limit["context"]!.GetValue<int>());
        Assert.Equal(32768, limit["output"]!.GetValue<int>());
    }

    [Fact]
    public void Preset_Passes1MToLlamaServer()
    {
        var config = new AppConfig { ModelsFolder = "/models" };
        config.Models["m"] = new ModelConfig
        {
            ProfileName = "m", FileName = "m.gguf", Alias = "m", IsConfigured = true, ContextSize = 1048576
        };

        var ini = new PresetIniService().Build(config);

        Assert.Contains("ctx-size = 1048576", ini);
    }

    /// <summary>A GGUF header with general.architecture, block_count and optionally context_length.</summary>
    private static byte[] MinimalGguf(string arch, uint? contextLength, uint blocks = 4)
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms, Encoding.UTF8);
        void Str(string s) { var b = Encoding.UTF8.GetBytes(s); w.Write((ulong)b.Length); w.Write(b); }
        w.Write(0x46554747u);   // "GGUF"
        w.Write(3u);            // version
        w.Write(0ul);           // tensors
        w.Write(contextLength is null ? 2ul : 3ul);
        Str("general.architecture"); w.Write(8u); Str(arch);
        Str(arch + ".block_count"); w.Write(4u); w.Write(blocks);
        if (contextLength is uint ctx) { Str(arch + ".context_length"); w.Write(4u); w.Write(ctx); }
        w.Flush();
        return ms.ToArray();
    }
}
