using LlamaLauncher.Controls;
using Avalonia.Media.Imaging;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.VisualTree;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;
using Xunit.Abstractions;

[assembly: AvaloniaTestApplication(typeof(LlamaLauncher.Tests.TestAppBuilder))]

namespace LlamaLauncher.Tests;

public static class TestAppBuilder
{
    public static AppBuilder BuildAvaloniaApp() => AppBuilder.Configure<App>()
        .WithInterFont()
        .UseSkia()
        .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false });
}

/// <summary>
/// Every test class with [AvaloniaFact] / [AvaloniaTheory] tests joins this collection. xUnit runs test
/// classes in parallel, and two classes driving the headless dispatcher at once fail at random with
/// PlatformNotSupportedException in Dispatcher.PushFrame; one collection runs them one after another.
/// </summary>
[CollectionDefinition(HeadlessUi.Collection, DisableParallelization = true)]
public sealed class HeadlessUi
{
    public const string Collection = "headless-ui";
}

/// <summary>
/// Renders the real windows headlessly. This proves the XAML (including the new Kilo cards) loads,
/// binds, and draws; it is not a substitute for looking at the app on screen.
/// </summary>
[Collection(HeadlessUi.Collection)]
public class UiSmokeTests(ITestOutputHelper output)
{
    public static string ShotDir => Path.Combine(AppContext.BaseDirectory, "screenshots");

    private static IEnumerable<T> All<T>(Control root) where T : Control
        => root.GetVisualDescendants().OfType<T>();

    private static double kiloHeaderTop(ScrollViewer scroller, Control header)
        => header.TranslatePoint(new Point(0, 0), (Visual)scroller.Content!)?.Y ?? 0;

    [AvaloniaFact]
    public void SetupWindow_ShowsKiloCard_WithOneRowPerPermission_AndRenders()
    {
        var vm = new MainViewModel { UseKilo = true, KiloPath = Path.Combine(Path.GetTempPath(), "kilo-ui-smoke", "kilo.json") };
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();

        var texts = All<TextBlock>(win).Select(t => t.Text ?? "").ToList();
        Assert.Contains(texts, t => t.Contains("Kilo", StringComparison.OrdinalIgnoreCase));

        var combos = All<ComboBox>(win).Where(c => c.ItemsSource is IEnumerable<string> s && s.Contains(KiloPermissions.NotManaged)).ToList();
        Assert.Equal(KiloPermissions.Tools.Count, combos.Count);
        Assert.All(combos, c => Assert.Equal(KiloPermissions.NotManaged, c.SelectedItem));

        Assert.DoesNotContain(vm.KiloPermissionOptions, o => o.Key == "write");   // see KiloPermissions.Tools comment

        Directory.CreateDirectory(ShotDir);
        var frame = win.CaptureRenderedFrame();
        Assert.NotNull(frame);
        var path = Path.Combine(ShotDir, "setup.png");
        frame!.Save(path);
        output.WriteLine("screenshot: " + path);

        // The window is taller than the headless screen: scroll to the bottom, where the Kilo card is.
        var scroller = All<ScrollViewer>(win).OrderByDescending(v => v.Extent.Height).First();
        var kiloTop = kiloHeaderTop(scroller, All<TextBlock>(win).Last(t => t.Text == "Kilo"));   // the card header, not the Coding agents picker
        scroller.Offset = new Vector(0, Math.Max(0, kiloTop - 8));
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        var kiloShot = Path.Combine(ShotDir, "setup-kilo.png");
        win.CaptureRenderedFrame()!.Save(kiloShot);
        output.WriteLine($"screenshot: {kiloShot} (scroll extent {scroller.Extent.Height}, viewport {scroller.Viewport.Height})");
        win.Close();
    }

    [AvaloniaFact]
    public void ChoosingAPermission_FlowsToTheViewModel()
    {
        var vm = new MainViewModel { UseKilo = true };
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();
        var combo = All<ComboBox>(win).First(c => c.ItemsSource is IEnumerable<string> s && s.Contains(KiloPermissions.NotManaged));
        combo.SelectedItem = "deny";
        Assert.Contains(vm.KiloPermissionOptions, o => o.Selected == "deny");
        win.Close();
    }

    [AvaloniaFact]
    public void GitHubCard_ExplainsTheSteps_AndTheAddButtonNeedsATokenAndATool()
    {
        var vm = new MainViewModel { UseKilo = true };
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();

        var texts = All<TextBlock>(win).Select(t => t.Text ?? "").ToList();
        Assert.Contains(texts, t => t == "Add GitHub authentication");
        Assert.Contains(texts, t => t.StartsWith("Recommended: a fine-grained token", StringComparison.Ordinal));
        Assert.Contains(texts, t => t.Contains("repo scope", StringComparison.Ordinal));
        Assert.Contains(texts, t => t.StartsWith("3. Choose where", StringComparison.Ordinal));
        Assert.Contains(texts, t => t == "Read-only GitHub access");
        Assert.True(vm.GitHubReadOnly);                                           // on by default

        Assert.False(vm.AddGitHubAuthCommand.CanExecute(null));                  // no token, no tool
        vm.GitHubToken = "ghp_" + new string('a', 36);
        Assert.False(vm.AddGitHubAuthCommand.CanExecute(null));                  // token but no tool
        vm.GitHubKilo = true;
        Assert.True(vm.AddGitHubAuthCommand.CanExecute(null));
        Assert.True(vm.CheckGitHubTokenCommand.CanExecute(null));

        var tokenBox = All<TextBox>(win).First(b => b.PasswordChar == '●');
        Assert.Equal(vm.GitHubToken, tokenBox.Text);                              // bound, and masked on screen

        var scroller = All<ScrollViewer>(win).OrderByDescending(v => v.Extent.Height).First();
        var header = All<TextBlock>(win).First(t => t.Text == "Add GitHub authentication");
        for (var pass = 0; pass < 3; pass++)                                      // layout settles over a few passes
        {
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            var y = header.TranslatePoint(new Point(0, 0), (Visual)scroller.Content!)?.Y ?? 0;
            scroller.Offset = new Vector(0, Math.Max(0, y - 8));
        }
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Directory.CreateDirectory(ShotDir);
        var shot = Path.Combine(ShotDir, "setup-github.png");
        win.CaptureRenderedFrame()!.Save(shot);
        output.WriteLine("screenshot: " + shot);
        win.Close();
    }

    [AvaloniaFact]
    public async Task AddingGitHubAuth_FromTheCard_WritesTheReference_ClearsTheToken_AndReportsEachTool()
    {
        const string token = "ghp_" + "UITESTUITESTUITESTUITESTUITESTUITEST1";
        using var t = new TempDir();
        using var api = new FakeGitHubApi(_ => (200, """{"login":"octo"}""", "repo"));
        var env = new FakeUserEnvironment();
        var vm = new MainViewModel
        {
            UseKilo = true, UseOpenCode = true, UseClaudeCode = true,
            KiloPath = t.File("kilo.json"), OpenCodePath = t.File("opencode.json")
        };
        vm.UseGitHubService(new GitHubAuthService(env, new KiloSyncService(new FakeKiloCli(true, "")),
                                                  new OpenCodeSyncService(), new FakeClaudeCli(), new HttpClient(), api.Url));
        vm.GitHubToken = token;
        vm.GitHubKilo = true; vm.GitHubOpenCode = true; vm.GitHubClaude = true;

        vm.AddGitHubAuthCommand.Execute(null);
        for (var i = 0; i < 100 && (vm.GitHubBusy || vm.GitHubResult is "" or "Working…"); i++)
        {
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            await Task.Delay(50);
        }

        Assert.Equal(string.Empty, vm.GitHubToken);                               // cleared after success
        Assert.Equal(token, env.Values["GITHUB_PERSONAL_ACCESS_TOKEN"]);
        Assert.Contains("Kilo:", vm.GitHubResult);
        Assert.Contains("OpenCode:", vm.GitHubResult);
        Assert.Contains("Claude Code:", vm.GitHubResult);
        Assert.DoesNotContain(token, vm.GitHubResult);
        Assert.DoesNotContain(token, vm.LogText);                                 // and never in the app log
        Assert.DoesNotContain(token, File.ReadAllText(t.File("kilo.json")));
    }

    // Lives here rather than in ReviewFixTests: every [AvaloniaFact] must share this class so the
    // headless UI thread is never driven by two test classes at once (xUnit runs classes in parallel).
    [AvaloniaFact]
    public async Task AddingGitHubAuth_TicksGitHub_SoTheNextKiloSyncKeepsItEnabled()
    {
        using var t = new TempDir();
        using var api = new FakeGitHubApi(_ => (200, """{"login":"octo"}""", "repo"));
        var kilo = t.File("kilo.json");
        var vm = ReviewFixTests.VmWithCatalog(kiloPath: kilo);
        vm.UseGitHubService(new GitHubAuthService(new FakeUserEnvironment(), new KiloSyncService(null),
                                                  new OpenCodeSyncService(), new FakeClaudeCli(), new HttpClient(), api.Url));
        vm.GitHubToken = ReviewFixTests.Token;
        vm.GitHubKilo = true;

        vm.AddGitHubAuthCommand.Execute(null);
        for (var i = 0; i < 100 && (vm.GitHubBusy || vm.GitHubResult is "" or "Working…"); i++)
        {
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            await Task.Delay(50);
        }

        Assert.True(vm.McpServers.Single(o => o.Id == "github").IsEnabled, vm.GitHubResult);
        Assert.Contains("Agent tools: GitHub is now ticked", vm.GitHubResult);
        Assert.True(ReviewFixTests.GitHubEntry(kilo)!["enabled"]!.GetValue<bool>());

        // What a model load (or "Apply tools to Kilo now") writes next.
        var r = new KiloSyncService(null).ApplyFeatures(kilo, ReviewFixTests.FeaturesFrom(vm));
        Assert.True(r.Ok, r.Message);
        Assert.True(ReviewFixTests.GitHubEntry(kilo)!["enabled"]!.GetValue<bool>());
    }

    // ---- Coding agents (from AgentSelectionTests; [AvaloniaFact] tests must share this class) ----

    // ---- Load ---------------------------------------------------------------------------

    [AvaloniaFact]   // logging posts to the UI dispatcher
    public async Task Load_ListsOnlyPickedAgents_AndSkipsTheOnesUnticked()
    {
        using var t = new TempDir();
        var openCode = t.File("opencode.json");
        var kilo = t.File("kilo.json");
        var claude = t.File("settings.json");
        IReadOnlyList<AgentSyncTarget>? offered = null;

        var vm = new MainViewModel
        {
            UseOpenCode = true, OpenCodePath = openCode,
            UseKilo = true, KiloPath = kilo,
            UseClaudeCode = false, ClaudeCodePath = claude,           // has a path but is not picked
            ChooseAgentSyncs = targets =>
            {
                offered = targets;
                return Task.FromResult<IReadOnlyCollection<AgentClient>>(new[] { AgentClient.OpenCode });   // untick Kilo
            }
        };

        await vm.SyncAgentsAfterLoadAsync(AgentSelectionTests.Profile(), isServing: () => true);

        Assert.NotNull(offered);
        Assert.Equal(new[] { AgentClient.OpenCode, AgentClient.Kilo }, offered!.Select(o => o.Client));
        Assert.True(File.Exists(openCode));
        Assert.Contains("test-model", File.ReadAllText(openCode));
        Assert.False(File.Exists(kilo));
        Assert.False(File.Exists(claude));
        Assert.Equal("Skipped for this load", vm.KiloStatus);
    }

    [AvaloniaFact]   // logging posts to the UI dispatcher
    public async Task Load_SkipAll_ChangesNoFile()
    {
        using var t = new TempDir();
        var openCode = t.File("opencode.json");
        var vm = new MainViewModel
        {
            UseOpenCode = true, OpenCodePath = openCode,
            ChooseAgentSyncs = _ => Task.FromResult<IReadOnlyCollection<AgentClient>>(new List<AgentClient>())
        };

        await vm.SyncAgentsAfterLoadAsync(AgentSelectionTests.Profile(), isServing: () => true);

        Assert.False(File.Exists(openCode));
        Assert.Equal("Skipped for this load", vm.OpenCodeStatus);
    }

    [AvaloniaFact]   // logging posts to the UI dispatcher
    public async Task Load_WithNoAgentPicked_AsksNothing()
    {
        var asked = false;
        var vm = new MainViewModel
        {
            OpenCodePath = "o.json", KiloPath = "k.json", ClaudeCodePath = "s.json",
            ChooseAgentSyncs = _ =>
            {
                asked = true;
                return Task.FromResult<IReadOnlyCollection<AgentClient>>(new List<AgentClient>());
            }
        };

        await vm.SyncAgentsAfterLoadAsync(AgentSelectionTests.Profile(), isServing: () => true);

        Assert.False(asked);
    }

    // ---- Setup window -------------------------------------------------------------------

    [AvaloniaFact]
    public void Setup_ShowsAPathBoxOnlyForPickedAgents()
    {
        var vm = new MainViewModel { UseClaudeCode = true };
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        // OpenCode, Claude Code and Kilo each have one path box with this watermark.
        var pathBoxes = win.GetVisualDescendants().OfType<TextBox>().Where(b => b.Watermark is "Blank: off").ToList();
        Assert.Equal(3, pathBoxes.Count);
        Assert.Single(pathBoxes, b => b.IsEffectivelyVisible);

        vm.UseKilo = true;
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.Equal(2, pathBoxes.Count(b => b.IsEffectivelyVisible));

        win.Close();
    }

    [AvaloniaFact]
    public void PushCard_AsksForTheKeysOnlyWhenSwitchedOn_AndRenders()
    {
        var vm = new MainViewModel { UseClaudeCode = true, ClaudeCodePath = Path.Combine(Path.GetTempPath(), "push-ui-smoke", "settings.json") };
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();

        Assert.Contains(All<TextBlock>(win), t => t.Text == "Push notifications");
        TextBox[] KeyBoxes() => All<TextBox>(win).Where(b => b.Watermark is "30 letters and digits").ToArray();
        Assert.Equal(2, KeyBoxes().Length);
        Assert.All(KeyBoxes(), b => Assert.False(b.IsEffectivelyVisible));          // switched off: no keys asked for
        Assert.False(vm.SendTestPushCommand.CanExecute(null));

        vm.PushEnabled = true;
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.All(KeyBoxes(), b => Assert.True(b.IsEffectivelyVisible));
        Assert.True(vm.SendTestPushCommand.CanExecute(null));
        Assert.True(vm.InstallPushHooksCommand.CanExecute(null));                  // Claude Code picked with a path
        Assert.Contains("Claude Code: hooks not installed", vm.PushHookStatus);

        vm.PushUserKey = "short";
        Assert.Contains("30 letters and digits", vm.PushKeyProblem);

        Directory.CreateDirectory(ShotDir);
        var scroller = All<ScrollViewer>(win).OrderByDescending(v => v.Extent.Height).First();
        var header = All<TextBlock>(win).First(t => t.Text == "Push notifications");
        scroller.Offset = new Vector(0, Math.Max(0, kiloHeaderTop(scroller, header) - 8));
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        var shot = Path.Combine(ShotDir, "setup-push.png");
        win.CaptureRenderedFrame()!.Save(shot);
        output.WriteLine("screenshot: " + shot);
        win.Close();
    }

    // ---- Quick tune: context segments ----

    /// <summary>The Context segments in Quick tune line up one-for-one with the editor's presets, 512K and 1M included.</summary>
    [AvaloniaFact]
    public void QuickTune_ContextSegments_MatchThePresets_Including512KAnd1M()
    {
        var win = new LlamaLauncher.MainWindow();
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var seg = All<ListBox>(win).Single(l => l.Classes.Contains("seg")
            && l.Items.OfType<ListBoxItem>().Any(i => i.Content as string == "1M"));
        var labels = seg.Items.OfType<ListBoxItem>().Select(i => i.Content as string ?? "").ToArray();

        Assert.Equal(["32K", "64K", "128K", "256K", "512K", "1M"], labels);
        Assert.Equal(ModelConfigViewModel.ContextPresets.Select(ModelNaming.ContextLabel), labels);
        win.Close();
    }

    // ---- Quick tune: auto-tune card ----

    /// <summary>The Auto-tune card loads, its lock boxes are there, and a recommendation card binds its text and buttons.</summary>
    [AvaloniaFact]
    public void QuickTune_AutoTuneCard_ShowsRecommendations()
    {
        var win = new LlamaLauncher.MainWindow();
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        Assert.Contains(All<Button>(win), b => b.Content as string is "Auto-tune" or "Tune again");
        var locks = All<CheckBox>(win).Select(c => c.Content as string).ToList();
        Assert.Contains("Context", locks);
        Assert.Contains("Placement", locks);
        Assert.Contains("GPUs", locks);

        var info = AutoTuneTests.Inkling();
        var request = new AutoTuneRequest(new LlamaLauncher.Models.ModelConfig { FileName = "Inkling-2-Mini-IQ4_NL.gguf", UBatchSize = 256 },
            info, info.Tensors!.Sum(t => t.Bytes), AutoTuneTests.Rtx5070());
        var candidate = AutoTuner.Tune(request).Candidates.First(c => c.Goal == TuneGoal.Balanced);
        var vm = (MainViewModel)win.DataContext!;
        var applied = 0;
        var rec = new TuneRecommendation(candidate, _ => applied++, _ => { });
        rec.SetCheck(FitParamsProbe.Parse("projected to use 9950 MiB of device memory vs. 11000 MiB of free device memory"));
        vm.TuneRecommendations.Add(rec);
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var texts = All<TextBlock>(win).Select(t => t.Text ?? string.Empty).ToList();
        Assert.Contains("Balanced (recommended)", texts);
        Assert.Contains(texts, t => t.StartsWith("128K · q4_0", StringComparison.Ordinal));
        Assert.Contains(texts, t => t.Contains("1050 MiB spare", StringComparison.Ordinal));
        All<Button>(win).First(b => b.Content as string == "Apply").Command!.Execute(null);
        Assert.Equal(1, applied);
        win.Close();
    }

    /// <summary>
    /// Apply on an auto-tune card used to only change the editor, so the profile still had to be saved
    /// with the Save button further down Quick tune. It now saves the profile in the same step, and the
    /// profile stays selected in the Garage (saving used to leave nothing highlighted, so the tile had to
    /// be clicked again).
    /// </summary>
    [AvaloniaFact]
    public void QuickTune_AutoTuneApply_SavesTheProfile_AndKeepsItSelected()
    {
        using var t = new TempDir();
        const string file = "Inkling-2-Mini-IQ4_NL.gguf";
        var models = Path.Combine(t.Path, "models");
        Directory.CreateDirectory(models);
        File.WriteAllBytes(Path.Combine(models, file), new byte[64]);
        File.WriteAllBytes(Path.Combine(models, "Other-Q4_K_M.gguf"), new byte[64]);
        var configPath = t.File("config.json");
        File.WriteAllText(configPath, System.Text.Json.JsonSerializer.Serialize(new LlamaLauncher.Models.AppConfig
        {
            ModelsFolder = models,
            Models =
            {
                ["Inkling"] = new LlamaLauncher.Models.ModelConfig
                {
                    ProfileName = "Inkling", FileName = file, IsConfigured = true, ContextSize = 8192
                },
                ["Other"] = new LlamaLauncher.Models.ModelConfig
                {
                    ProfileName = "Other", FileName = "Other-Q4_K_M.gguf", IsConfigured = true
                }
            }
        }));

        var vm = new MainViewModel(new ConfigService(configPath));
        var win = new LlamaLauncher.MainWindow(vm);
        vm.ConfirmConfigSync = null;
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var garage = All<ListBox>(win).Single(l => l.Classes.Contains("garage"));
        var inkling = vm.Models.Single(m => m.ProfileName == "Inkling");
        vm.GarageSelection = inkling;                                        // as if the tile was clicked
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.Same(inkling, garage.SelectedItem);

        var info = AutoTuneTests.Inkling();
        var request = new AutoTuneRequest(new LlamaLauncher.Models.ModelConfig { FileName = file, UBatchSize = 256 },
            info, info.Tensors!.Sum(x => x.Bytes), AutoTuneTests.Rtx5070());
        var candidate = AutoTuner.Tune(request).Candidates.First(c => c.Goal == TuneGoal.Balanced);
        Assert.NotEqual(8192, candidate.Config.ContextSize);

        vm.NewRecommendation(candidate).ApplyCommand.Execute(null);
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        // Saved: nothing left to save, and the settings are on disk.
        Assert.False(vm.Editor!.IsDirty);
        Assert.Equal(candidate.Config.ContextSize, vm.Editor!.ContextSize);
        var saved = new ConfigService(configPath).Load().Models["Inkling"];
        Assert.Equal(candidate.Config.ContextSize, saved.ContextSize);
        Assert.Equal(candidate.Config.TunedFor, saved.TunedFor);
        Assert.Contains("and saved it", vm.LogText);

        // Still selected: the view model and the Garage agree on a tile that is in the list.
        Assert.Equal("Inkling", vm.SelectedModel?.ProfileName);
        Assert.Contains(vm.SelectedModel!, vm.Models);
        Assert.Same(vm.SelectedModel, garage.SelectedItem);

        // The plain Save button keeps the selection too.
        vm.Editor!.ContextSize = 65536;
        vm.SaveCommand.Execute(null);
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.Equal("Inkling", vm.SelectedModel?.ProfileName);
        Assert.Same(vm.SelectedModel, garage.SelectedItem);

        win.Close();                                                        // also shuts the view model down
    }

    /// <summary>
    /// With no coding agent picked in Setup, the whole Agent tools panel is hidden and its column
    /// closes up, so the gauges get the room. Picking any one agent brings it back.
    /// </summary>
    [AvaloniaFact]
    public void AgentToolsPanel_IsHidden_WhenNoCodingAgentIsPicked()
    {
        var win = new LlamaLauncher.MainWindow();
        var vm = (MainViewModel)win.DataContext!;
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        vm.UseOpenCode = false; vm.UseClaudeCode = false; vm.UseKilo = false;
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var header = All<TextBlock>(win).Single(t => t.Text == "Agent tools");
        var panel = header.GetVisualAncestors().OfType<DockPanel>().First(d => Grid.GetColumn(d) == 0);
        Assert.False(header.IsEffectivelyVisible);
        Assert.Equal(0, panel.Bounds.Width);
        Assert.DoesNotContain(All<TextBlock>(win), t => t.Text == "No coding agents" && t.IsEffectivelyVisible);

        foreach (var pick in new Action<bool>[] { v => vm.UseOpenCode = v, v => vm.UseClaudeCode = v, v => vm.UseKilo = v })
        {
            pick(true);
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            win.UpdateLayout();
            Assert.True(header.IsEffectivelyVisible);
            Assert.Equal(270, panel.Bounds.Width);
            pick(false);
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            Assert.False(header.IsEffectivelyVisible);
        }
        win.Close();
    }

    // ---- Agent tools: Claude Code button ----

    [AvaloniaFact]
    public async Task Button_IsShown_AndAppliesTheTickedServers()
    {
        var win = new LlamaLauncher.MainWindow();
        var vm = (LlamaLauncher.ViewModels.MainViewModel)win.DataContext!;
        vm.ConfirmConfigSync = null;                       // no dialog in a test
        var cli = new FakeClaudeToolsCli();
        vm.UseClaudeCliForTools(cli);
        vm.UseClaudeCode = true;                           // the button belongs to a picked Claude Code
        foreach (var o in vm.McpServers) o.IsEnabled = o.Id is "playwright" or "context7";
        win.Show();
        var button = Avalonia.VisualTree.VisualExtensions.GetVisualDescendants(win)
            .OfType<Avalonia.Controls.Button>()
            .Single(b => b.Content as string == "Apply tools to Claude Code now");
        Assert.True(button.IsVisible);
        Assert.True(button.IsEffectivelyEnabled);

        await vm.ApplyClaudeToolsAsync();
        Assert.Equal(["add context7", "add playwright"], cli.Calls.OrderBy(c => c));
        Assert.Contains("Claude Code: MCP (user scope): 2 added", vm.LogText);
        win.Close();
    }

    /// <summary>
    /// Every agent's "Apply tools" button follows its switch under Setup > Coding agents. Claude
    /// Code's used to stay on screen (and usable) whenever the claude CLI was installed, even with
    /// Claude Code switched off, while OpenCode's and Kilo's disappeared.
    /// </summary>
    [AvaloniaFact]
    public void ApplyToolsButtons_FollowTheCodingAgentsPicker()
    {
        var win = new LlamaLauncher.MainWindow();
        var vm = (LlamaLauncher.ViewModels.MainViewModel)win.DataContext!;
        vm.ConfirmConfigSync = null;
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli());  // the CLI is installed throughout
        vm.UseOpenCode = true; vm.UseClaudeCode = true; vm.UseKilo = true;
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        Button Find(string text) => All<Button>(win).Single(b => b.Content as string == text);
        var openCode = Find("Apply tools to opencode.json now");
        var kilo = Find("Apply tools to Kilo now");
        var claude = Find("Apply tools to Claude Code now");

        void Expect(bool oc, bool cc, bool ki)
        {
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            Assert.Equal(oc, openCode.IsEffectivelyVisible);
            Assert.Equal(ki, kilo.IsEffectivelyVisible);
            Assert.Equal(cc, claude.IsEffectivelyVisible);
            Assert.Equal(oc, vm.ApplyOpenCodeFeaturesCommand.CanExecute(null));
            Assert.Equal(ki, vm.ApplyKiloFeaturesCommand.CanExecute(null));
            Assert.Equal(cc, vm.ApplyClaudeToolsCommand.CanExecute(null));
        }

        Expect(oc: true, cc: true, ki: true);

        vm.UseClaudeCode = false;                          // the reported case
        Expect(oc: true, cc: false, ki: true);
        Assert.False(claude.IsEffectivelyEnabled);

        vm.UseOpenCode = false;
        vm.UseKilo = false;
        Expect(oc: false, cc: false, ki: false);

        vm.UseClaudeCode = true;                           // picking it again brings it back
        Expect(oc: false, cc: true, ki: false);
        Assert.True(claude.IsEffectivelyEnabled);

        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        Expect(oc: false, cc: false, ki: false);           // still hidden without the claude CLI

        win.Close();
    }

    /// <summary>
    /// v3.6 review: with Claude Code picked but no claude program, Setup's GitHub card used to show
    /// a live Claude Code tick (and count it, so Add stored the token and then failed). Now a note
    /// replaces it, and the Claude Code card says the program is missing.
    /// </summary>
    [AvaloniaFact]
    public void SetupGitHubCard_HidesTheClaudeTick_WithoutTheClaudeProgram()
    {
        var vm = new MainViewModel { UseClaudeCode = true };
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        vm.UseGitHubService(new GitHubAuthService(new FakeUserEnvironment(), new KiloSyncService(new FakeKiloCli(true, "")),
                                                  new OpenCodeSyncService(), new FakeClaudeCli(installed: false),
                                                  new HttpClient(), "http://127.0.0.1:9"));
        vm.GitHubClaude = true;
        var win = new SetupWindow(vm) { Width = 1000, Height = 1200 };
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var tick = All<CheckBox>(win).Single(c => (c.Content as string ?? "").StartsWith("Claude Code (added", StringComparison.Ordinal));
        var note = All<TextBlock>(win).Single(t => (t.Text ?? "").StartsWith("Claude Code: the claude program was not found", StringComparison.Ordinal));
        var status = All<TextBlock>(win).Single(t => t.Text == vm.ClaudeCliStatus);
        Assert.False(tick.IsEffectivelyVisible);
        Assert.True(note.IsEffectivelyVisible);
        Assert.True(status.IsEffectivelyVisible);
        Assert.StartsWith("The claude program was not found", status.Text);

        vm.UseGitHubService(new GitHubAuthService(new FakeUserEnvironment(), new KiloSyncService(new FakeKiloCli(true, "")),
                                                  new OpenCodeSyncService(), new FakeClaudeCli(installed: true),
                                                  new HttpClient(), "http://127.0.0.1:9"));
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.True(tick.IsEffectivelyVisible);
        Assert.True(tick.IsChecked);                   // the saved tick was kept while hidden
        Assert.False(note.IsEffectivelyVisible);
        win.Close();
    }

    /// <summary>
    /// v3.6 review: the MCP list under Agent tools stayed live (and its ticks were saved) with no
    /// agent able to receive it. It now hides until OpenCode, Kilo, or Claude Code with its claude
    /// program is picked.
    /// </summary>
    [AvaloniaFact]
    public void AgentToolsList_HidesWhenNoPickedAgentCanReceiveIt()
    {
        var win = new LlamaLauncher.MainWindow();
        var vm = (LlamaLauncher.ViewModels.MainViewModel)win.DataContext!;
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: false));
        vm.UseOpenCode = true; vm.UseClaudeCode = false; vm.UseKilo = false;
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var list = All<TextBlock>(win).Single(t => t.Text == "C# LSP diagnostics")
            .GetVisualAncestors().OfType<ScrollViewer>().First();
        Assert.True(list.IsEffectivelyVisible);

        vm.UseOpenCode = false;                            // nothing picked
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.False(list.IsEffectivelyVisible);

        vm.UseClaudeCode = true;                           // Claude Code, but no claude program
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.False(list.IsEffectivelyVisible);

        vm.UseClaudeCliForTools(new FakeClaudeToolsCli(installed: true));
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.True(list.IsEffectivelyVisible);

        vm.UseClaudeCode = false;
        vm.UseKilo = true;
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.True(list.IsEffectivelyVisible);
        win.Close();
    }

    [AvaloniaFact]
    public async Task ApplyClaudeTools_WithClaudeCodeNotPicked_WritesNothing()
    {
        var vm = new MainViewModel { ConfirmConfigSync = null };
        var cli = new FakeClaudeToolsCli();
        vm.UseClaudeCliForTools(cli);
        foreach (var o in vm.McpServers) o.IsEnabled = o.Id is "playwright";

        await vm.ApplyClaudeToolsAsync();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        Assert.Empty(cli.Calls);
        Assert.Contains("Claude Code: not picked under Coding agents in Setup; nothing written.", vm.LogText);
    }

    /// <summary>The C# LSP switch only reaches OpenCode, so it is shown only while OpenCode is picked.</summary>
    [AvaloniaFact]
    public void LspSwitch_IsShownOnlyWithOpenCode_AndTheSubtitleNamesThePickedAgents()
    {
        var win = new LlamaLauncher.MainWindow();
        var vm = (LlamaLauncher.ViewModels.MainViewModel)win.DataContext!;
        vm.UseClaudeCliForTools(new FakeClaudeToolsCli());
        vm.UseOpenCode = true; vm.UseClaudeCode = false; vm.UseKilo = false;
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var lspLabel = All<TextBlock>(win).Single(t => t.Text == "C# LSP diagnostics");
        var subtitle = All<TextBlock>(win).Single(t => t.Text == vm.AgentToolsSubtitle);
        Assert.True(lspLabel.IsEffectivelyVisible);
        Assert.Equal("Turned on in opencode.json when you load", subtitle.Text);

        vm.UseOpenCode = false;
        vm.UseKilo = true;
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.False(lspLabel.IsEffectivelyVisible);
        Assert.Equal("Turned on in the Kilo config when you load", subtitle.Text);

        vm.UseKilo = false;
        vm.UseClaudeCode = true;
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        Assert.Equal("Added to Claude Code with the button below", subtitle.Text);

        win.Close();
    }

    /// <summary>
    /// With only one of OpenCode and Claude Code picked, its Setup card spans the whole content
    /// column like the full-width cards above and below it (it used to keep a 6 px one-sided margin
    /// and stop 6 px short). With both picked, they fill the column with a 12 px gap between them.
    /// Uses Setup's own default width (1020 px).
    /// </summary>
    [AvaloniaTheory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void Setup_OpenCodeAndClaudeCodeCards_FillTheColumn(bool openCode, bool claudeCode)
    {
        var vm = new MainViewModel { UseOpenCode = openCode, UseClaudeCode = claudeCode };
        var win = new SetupWindow(vm);
        win.Show();
        for (var pass = 0; pass < 3; pass++)                                      // let layout settle
        {
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();
            win.UpdateLayout();
        }

        var scroller = All<ScrollViewer>(win).OrderByDescending(v => v.Extent.Height).First();
        var column = (Control)scroller.Content!;                                  // the StackPanel of cards
        (double Left, double Right) Edges(Control c)
        {
            var left = c.TranslatePoint(new Point(0, 0), column)!.Value.X;
            return (left, left + c.Bounds.Width);
        }

        var ocCard = All<Border>(win).Single(b => b.Classes.Contains("opencode"));
        var ccCard = All<Border>(win).Single(b => b.Classes.Contains("claudecode"));
        var width = column.Bounds.Width;
        var layout = $"window {win.ClientSize.Width}, column {width}, OpenCode {Edges(ocCard)} margin {ocCard.Margin}, " +
                     $"Claude Code {Edges(ccCard)} margin {ccCard.Margin}";
        void Near(double expected, double actual, string what)
            => Assert.True(Math.Abs(expected - actual) < 0.5, $"{what}: expected {expected}, got {actual} ({layout})");

        Assert.Equal(1020.0, win.ClientSize.Width);
        if (openCode && claudeCode)
        {
            Assert.Equal(new Thickness(0, 0, 6, 0), ocCard.Margin);
            Assert.Equal(new Thickness(6, 0, 0, 0), ccCard.Margin);
            Near(0, Edges(ocCard).Left, "OpenCode left edge");
            Near(width, Edges(ccCard).Right, "Claude Code right edge");
            Near(12, Edges(ccCard).Left - Edges(ocCard).Right, "gap between the cards");
        }
        else
        {
            var only = openCode ? ocCard : ccCard;
            Assert.True(only.IsEffectivelyVisible);
            Assert.Equal(new Thickness(0), only.Margin);
            Near(0, Edges(only).Left, "lone card left edge");
            Near(width, Edges(only).Right, "lone card right edge");
        }

        win.Close();
    }

    // ---- Gauge rendering: same pixels, cost per frame ----
    // Set GAUGE_FRAMES_DIR to save reference frames before and after a change to Gauge.Render and
    // compare the folders file by file (identical PNGs = identical pixels).
    [AvaloniaFact]
    public void Gauge_RendersSamePixels_AndReportsCost()
    {
        var gauge = new Gauge { Width = 388, Height = 388, Radius = 150, Maximum = 120, MinorStep = 5, LabelStep = 20, Ghost = 40 };
        gauge.Measure(new Size(388, 388));
        gauge.Arrange(new Rect(0, 0, 388, 388));
        using var bmp = new RenderTargetBitmap(new PixelSize(388, 388));

        // Set GAUGE_FRAMES_DIR to save reference frames, e.g. before and after a change to Gauge.Render,
        // then compare the two folders file by file: identical PNGs mean identical pixels.
        var framesRoot = Environment.GetEnvironmentVariable("GAUGE_FRAMES_DIR");
        foreach (var v in new[] { 0.0, 33.3, 87.5, 120.0 })
        {
            gauge.Value = v;
            bmp.Render(gauge);
            if (framesRoot is null) continue;
            var dir = Path.Combine(framesRoot, "gauge-frames");
            Directory.CreateDirectory(dir);
            bmp.Save(Path.Combine(dir, $"v{v:0.0}.png"));
        }

        for (var i = 0; i < 50; i++) { gauge.Value = i; bmp.Render(gauge); }   // warm up
        GC.Collect();
        var bytes = GC.GetAllocatedBytesForCurrentThread();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        const int n = 1000;
        for (var i = 0; i < n; i++) { gauge.Value = i % 120; bmp.Render(gauge); }
        sw.Stop();
        bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
        if (framesRoot is not null) output.WriteLine($"frames saved under {framesRoot}");
        output.WriteLine($"per frame: {sw.Elapsed.TotalMilliseconds / n:0.000} ms, {bytes / n / 1024.0:0.0} KB allocated");
    }
}
