using System.Collections.Generic;
using System.IO;
using System.Linq;
using LlamaLauncher.Models;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// The Setup "Coding agents" picker: only picked agents get a path in Setup and a tick box when a
/// model loads, and the user can skip any of them for one load. The tests that need the headless
/// UI thread live in <see cref="UiSmokeTests"/> (see the note there).
/// </summary>
public class AgentSelectionTests
{
    /// <summary>A saved profile for the load tests in <see cref="UiSmokeTests"/>.</summary>
    internal static ModelConfig Profile() => new()
    {
        ProfileName = "test-profile",
        FileName = "test.gguf",
        Alias = "test-model",
        ContextSize = 32768
    };

    // ---- Config -----------------------------------------------------------------------

    [Fact]
    public void OldConfig_PicksOnlyTheAgentsThatHadAPath()
    {
        using var t = new TempDir();
        var path = t.Write("llama-models.json",
            """{ "OpenCodePath": "C:\\oc\\opencode.json", "ClaudeCodeSettingsPath": "", "Models": {} }""");

        var cfg = new ConfigService(path).Load();

        Assert.True(cfg.UseOpenCode);
        Assert.False(cfg.UseClaudeCode);
        Assert.False(cfg.UseKilo);
    }

    [Fact]
    public void AgentChoices_SurviveSaveAndLoad_AndKeepThePathOfAnUnpickedAgent()
    {
        using var t = new TempDir();
        var svc = new ConfigService(t.File("llama-models.json"));
        var cfg = svc.Load();
        cfg.UseOpenCode = false;
        cfg.OpenCodePath = @"C:\oc\opencode.json";     // kept for when it is picked again
        cfg.UseKilo = true;
        svc.Save(cfg);

        var back = new ConfigService(t.File("llama-models.json")).Load();
        Assert.False(back.UseOpenCode);
        Assert.Equal(@"C:\oc\opencode.json", back.OpenCodePath);
        Assert.True(back.UseKilo);
        Assert.False(back.UseClaudeCode);
    }

    [Fact]
    public void NothingPicked_TheAgentsAreOff_AndTheApplyButtonsAreDisabled()
    {
        var vm = new MainViewModel { OpenCodePath = "o.json", KiloPath = "k.json", ClaudeCodePath = "s.json" };

        Assert.True(vm.HasNoAgentClients);
        Assert.False(vm.OpenCodeOn);
        Assert.False(vm.ClaudeCodeOn);
        Assert.False(vm.KiloOn);
        Assert.False(vm.ApplyOpenCodeFeaturesCommand.CanExecute(null));
        Assert.False(vm.ApplyKiloFeaturesCommand.CanExecute(null));
        Assert.StartsWith("Not used", vm.KiloStatus);

        vm.UseKilo = true;
        Assert.True(vm.HasAgentClients);
        Assert.True(vm.KiloOn);
        Assert.True(vm.ApplyKiloFeaturesCommand.CanExecute(null));
        Assert.False(vm.OpenCodeOn);
    }

    [Fact]
    public void GitHub_IgnoresTheTickOfAnAgentThatIsNotPicked()
    {
        var vm = new MainViewModel { GitHubKilo = true, GitHubToken = "ghp_" + new string('a', 36) };
        Assert.False(vm.AddGitHubAuthCommand.CanExecute(null));

        vm.UseKilo = true;
        Assert.True(vm.AddGitHubAuthCommand.CanExecute(null));
    }

    [Fact]
    public void ClaudeToolsButton_NeedsClaudeCodePicked_AsWellAsTheCli()
    {
        var vm = new MainViewModel();
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli());

        Assert.True(vm.ClaudeCodeCliFound);
        Assert.False(vm.ShowApplyClaudeTools);                       // CLI installed, Claude Code not picked
        Assert.False(vm.ApplyClaudeToolsCommand.CanExecute(null));

        vm.UseClaudeCode = true;
        Assert.True(vm.ShowApplyClaudeTools);
        Assert.True(vm.ApplyClaudeToolsCommand.CanExecute(null));

        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        Assert.False(vm.ShowApplyClaudeTools);
        Assert.False(vm.ApplyClaudeToolsCommand.CanExecute(null));
    }

    [Fact]
    public void PickingAgents_RaisesTheClaudeButtonAndItsCommand()
    {
        var vm = new MainViewModel();
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli());
        var raised = new List<string?>();
        vm.PropertyChanged += (_, e) => raised.Add(e.PropertyName);
        var commandRaised = 0;
        vm.ApplyClaudeToolsCommand.CanExecuteChanged += (_, _) => commandRaised++;

        vm.UseClaudeCode = true;

        Assert.Contains(nameof(MainViewModel.ShowApplyClaudeTools), raised);
        Assert.Contains(nameof(MainViewModel.AgentToolsSubtitle), raised);
        Assert.Contains(nameof(MainViewModel.ShowOpenCodeAndClaudeCode), raised);
        Assert.True(commandRaised > 0);
    }

    [Theory]
    [InlineData(false, false, false, true, "Pick a coding agent in Setup to choose its tools")]
    [InlineData(true, false, false, true, "Turned on in opencode.json when you load")]
    [InlineData(false, false, true, true, "Turned on in the Kilo config when you load")]
    [InlineData(true, false, true, true, "Turned on in opencode.json and the Kilo config when you load")]
    [InlineData(true, true, true, true, "Turned on in opencode.json and the Kilo config when you load")]
    [InlineData(false, true, true, true, "Turned on in the Kilo config when you load")]
    [InlineData(false, true, false, true, "Added to Claude Code with the button below")]
    [InlineData(false, true, false, false, "Claude Code's claude program was not found")]
    public void AgentToolsSubtitle_NamesOnlyThePickedAgents(bool openCode, bool claudeCode, bool kilo,
                                                           bool claudeCli, string expected)
    {
        var vm = new MainViewModel();
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: claudeCli));
        vm.UseOpenCode = openCode;
        vm.UseClaudeCode = claudeCode;
        vm.UseKilo = kilo;

        Assert.Equal(expected, vm.AgentToolsSubtitle);
        Assert.Equal(openCode && claudeCode, vm.ShowOpenCodeAndClaudeCode);
    }
}
