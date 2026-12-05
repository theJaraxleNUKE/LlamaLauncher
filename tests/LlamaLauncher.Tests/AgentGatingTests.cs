using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// v3.6 review: a choice is only offered (and only counts) when the agent it reaches is picked and
/// able to take it. The tests that need the headless UI thread live in <see cref="UiSmokeTests"/>.
/// </summary>
public class AgentGatingTests
{
    private const string Token = "ghp_" + "GATINGGATINGGATINGGATINGGATINGGATING";

    private static GitHubAuthService Service(bool claudeInstalled)
        => new(new FakeUserEnvironment(), new KiloSyncService(new FakeKiloCli(true, "")), new OpenCodeSyncService(),
               new FakeClaudeCli(claudeInstalled), new HttpClient(), "http://127.0.0.1:9");

    // ---- GitHub authentication: the Claude Code tick ------------------------------------

    [Fact]
    public void GitHubClaudeTick_IsHiddenAndIgnored_WhileTheClaudeProgramIsMissing()
    {
        var vm = new MainViewModel { UseClaudeCode = true };
        vm.UseGitHubService(Service(claudeInstalled: false));
        vm.GitHubClaude = true;                     // e.g. saved from a machine that had claude
        vm.GitHubToken = Token;

        Assert.False(vm.ShowGitHubClaude);
        Assert.True(vm.ShowGitHubClaudeMissing);
        Assert.Empty(vm.GitHubTargets());
        Assert.False(vm.AddGitHubAuthCommand.CanExecute(null));     // used to store the token, then fail Claude
        Assert.False(vm.RemoveGitHubAuthCommand.CanExecute(null));

        vm.UseKilo = true;
        vm.GitHubKilo = true;
        Assert.Equal(new[] { GitHubAuthService.Tool.Kilo }, vm.GitHubTargets().ToArray());
        Assert.True(vm.AddGitHubAuthCommand.CanExecute(null));

        Assert.True(vm.GitHubClaude);               // the saved tick is kept for when claude is installed
    }

    [Fact]
    public void GitHubClaudeTick_IsOfferedAndCounts_WithTheClaudeProgram()
    {
        var vm = new MainViewModel { UseClaudeCode = true };
        vm.UseGitHubService(Service(claudeInstalled: true));
        vm.GitHubClaude = true;
        vm.GitHubToken = Token;

        Assert.True(vm.ShowGitHubClaude);
        Assert.False(vm.ShowGitHubClaudeMissing);
        Assert.Equal(new[] { GitHubAuthService.Tool.ClaudeCode }, vm.GitHubTargets().ToArray());
        Assert.True(vm.AddGitHubAuthCommand.CanExecute(null));

        vm.UseClaudeCode = false;                   // unpicked: neither the tick nor the note is shown
        Assert.False(vm.ShowGitHubClaude);
        Assert.False(vm.ShowGitHubClaudeMissing);
        Assert.Empty(vm.GitHubTargets());
    }

    [Fact]
    public void GitHubStatus_NoLongerSaysClaudeIsMissing_ToSomeoneWhoDoesNotUseIt()
    {
        var vm = new MainViewModel { UseKilo = true };
        vm.UseGitHubService(Service(claudeInstalled: false));

        Assert.DoesNotContain("Claude", vm.GitHubStatus);
        Assert.False(vm.ShowGitHubClaudeMissing);
    }

    [Fact]
    public void PickingClaudeCode_RaisesTheGitHubTickAndNote()
    {
        var vm = new MainViewModel();
        vm.UseGitHubService(Service(claudeInstalled: true));
        var raised = new List<string?>();
        vm.PropertyChanged += (_, e) => raised.Add(e.PropertyName);

        vm.UseClaudeCode = true;

        Assert.Contains(nameof(MainViewModel.ShowGitHubClaude), raised);
        Assert.Contains(nameof(MainViewModel.ShowGitHubClaudeMissing), raised);
        Assert.Contains(nameof(MainViewModel.ShowAgentTools), raised);
    }

    // ---- Agent tools list on the main window --------------------------------------------

    [Theory]
    [InlineData(false, false, false, true, false)]   // nothing picked
    [InlineData(false, true, false, false, false)]   // only Claude Code, without its claude program
    [InlineData(false, true, false, true, true)]     // only Claude Code, with it
    [InlineData(true, false, false, false, true)]
    [InlineData(false, false, true, false, true)]
    [InlineData(true, true, true, false, true)]
    public void AgentToolsList_IsShownOnlyWhenAPickedAgentCanReceiveIt(bool openCode, bool claudeCode, bool kilo,
                                                                      bool claudeCli, bool expected)
    {
        var vm = new MainViewModel();
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: claudeCli));
        vm.UseOpenCode = openCode;
        vm.UseClaudeCode = claudeCode;
        vm.UseKilo = kilo;

        Assert.Equal(expected, vm.ShowAgentTools);
    }

    [Fact]
    public void ClaudeCliStatus_SaysWhetherTheClaudeProgramWasFound()
    {
        var vm = new MainViewModel();
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: true));
        Assert.StartsWith("claude program found", vm.ClaudeCliStatus);

        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        Assert.StartsWith("The claude program was not found", vm.ClaudeCliStatus);
        Assert.Contains("Pointing Claude Code at the model still works", vm.ClaudeCliStatus);
    }

    [Fact]
    public void SwappingTheClaudeCli_AlsoUpdatesTheDefaultGitHubService()
    {
        var vm = new MainViewModel { UseClaudeCode = true };
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        Assert.True(vm.ShowGitHubClaudeMissing);

        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: true));
        Assert.True(vm.ShowGitHubClaude);           // the GitHub card and Agent tools agree
        Assert.True(vm.ClaudeCodeCliFound);
    }

    // ---- CLI detection is not stuck at what it found when the app started ---------------

    [Fact]
    public void ClaudeCli_ForgetLocation_FindsAnInstallMadeAfterTheFirstLook()
    {
        using var t = new TempDir();
        var exe = t.File(OperatingSystem.IsWindows() ? "claude.exe" : "claude");
        var cli = new ClaudeCli(exe);
        Assert.False(cli.IsInstalled);

        File.WriteAllText(exe, "");
        Assert.False(cli.IsInstalled);              // cached
        cli.ForgetLocation();
        Assert.True(cli.IsInstalled);
    }

    [Fact]
    public void KiloCli_ForgetLocation_FindsAnInstallMadeAfterTheFirstLook()
    {
        using var t = new TempDir();
        var exe = t.File(OperatingSystem.IsWindows() ? "kilo.exe" : "kilo");
        var cli = new KiloCli(exe);
        Assert.False(cli.IsInstalled);

        File.WriteAllText(exe, "");
        cli.ForgetLocation();
        Assert.True(cli.IsInstalled);
    }

    // ---- OpenCode: the same missing-token warning Kilo gives ----------------------------

    private static OpenCodeFeatures GitHubTicked()
        => new(McpCatalog.All, new HashSet<string>(["github"], StringComparer.OrdinalIgnoreCase), EnableLsp: false);

    [Fact]
    public void OpenCode_WarnsWhenGitHubIsTickedButItsTokenVariableIsNotSet()
    {
        using var t = new TempDir();
        var oc = t.File("opencode.json");

        var r = new OpenCodeSyncService(_ => false).ApplyFeatures(oc, GitHubTicked());
        Assert.True(r.Changed, r.Message);
        Assert.Contains("WARNING: GITHUB_PERSONAL_ACCESS_TOKEN is not set", r.Message);

        var again = new OpenCodeSyncService(_ => true).ApplyFeatures(oc, GitHubTicked());
        Assert.DoesNotContain("WARNING: GITHUB_PERSONAL_ACCESS_TOKEN", again.Message);
    }

    [Fact]
    public void OpenCode_NoTokenWarning_WhenGitHubIsUnticked_OrTheConfigIsInsideWsl()
    {
        var svc = new OpenCodeSyncService(_ => false);
        var none = new OpenCodeFeatures(McpCatalog.All, new HashSet<string>(StringComparer.OrdinalIgnoreCase), EnableLsp: false);

        Assert.Equal(string.Empty, svc.TokenWarning(none, @"C:\oc\opencode.json"));
        Assert.Equal(string.Empty, svc.TokenWarning(GitHubTicked(), @"\\wsl.localhost\Ubuntu\home\me\.config\opencode\opencode.json"));
        Assert.NotEqual(string.Empty, svc.TokenWarning(GitHubTicked(), @"C:\oc\opencode.json"));
    }
}
