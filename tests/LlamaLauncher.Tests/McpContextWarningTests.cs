using System.Text.Json.Nodes;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.VisualTree;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// REA (reverse engineer anything) in Agent tools: catalog entry, the "uses a lot of context" warning
/// when it is turned on, and what gets written to opencode.json.
/// </summary>
public class McpContextWarningTests
{
    /// <summary>
    /// A view model with only the Agent tools rows built. Deliberately no Initialize(): that starts
    /// telemetry timers and background work on Avalonia's dispatcher, which broke the headless UI
    /// tests running alongside (PlatformNotSupportedException in Dispatcher.PushFrame on CI).
    /// Tests that use this run on the headless UI thread ([AvaloniaFact]) for the same reason.
    /// </summary>
    private static MainViewModel Vm(TempDir t, params string[] enabledMcp)
    {
        var path = t.Write("llama-models.json", "{ \"CheckForUpdatesOnStartup\": false }");
        var vm = new MainViewModel(new ConfigService(path));
        vm.LoadMcpOptions(enabledMcp);
        return vm;
    }

    private static McpOption Rea(MainViewModel vm) => vm.McpServers.Single(o => o.Id == "rea");

    [Fact]
    public void Catalog_HasRea_OffByDefault_WithAWarning()
    {
        var rea = McpCatalog.All.Single(d => d.Id == "rea");
        Assert.False(rea.RecommendedDefault);
        Assert.Equal(["npx", "-y", "rea-agents@latest", "mcp"], rea.Command);
        Assert.False(string.IsNullOrWhiteSpace(rea.ContextWarning));
        Assert.DoesNotContain("rea", McpCatalog.DefaultEnabledIds());

        // Only REA carries the warning, so no other switch asks.
        Assert.Equal(["rea"], McpCatalog.All.Where(d => d.ContextWarning is not null).Select(d => d.Id));
    }

    [AvaloniaFact]
    public async Task TurningReaOn_AsksFirst_AndCancelLeavesItOff()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        var asks = new List<(string Title, string Message, string Ok)>();
        var answered = new TaskCompletionSource<bool>();
        vm.ConfirmAction = (title, message, ok) =>
        {
            asks.Add((title, message, ok));
            return answered.Task;
        };

        Rea(vm).IsEnabled = true;
        var ask = Assert.Single(asks);
        Assert.Contains("context", ask.Title, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("large context windows", ask.Message);
        Assert.Equal("Turn on anyway", ask.Ok);

        answered.SetResult(false);
        await vm.PendingMcpConfirmation!;
        Assert.False(Rea(vm).IsEnabled);
        Assert.Single(asks);      // unticking again does not ask
    }

    [AvaloniaFact]
    public async Task ConfirmingKeepsReaOn()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        vm.ConfirmAction = (_, _, _) => Task.FromResult(true);

        Rea(vm).IsEnabled = true;
        await vm.PendingMcpConfirmation!;
        Assert.True(Rea(vm).IsEnabled);
    }

    [AvaloniaFact]
    public async Task AFailedDialog_LeavesReaOff()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        vm.ConfirmAction = (_, _, _) => throw new InvalidOperationException("no window");

        Rea(vm).IsEnabled = true;
        await vm.PendingMcpConfirmation!;
        Assert.False(Rea(vm).IsEnabled);
    }

    [AvaloniaFact]
    public void OtherServers_DoNotAsk()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        var asked = false;
        vm.ConfirmAction = (_, _, _) => { asked = true; return Task.FromResult(false); };

        foreach (var option in vm.McpServers.Where(o => o.Id != "rea"))
            option.IsEnabled = true;

        Assert.False(asked);
        Assert.All(vm.McpServers.Where(o => o.Id != "rea"), o => Assert.True(o.IsEnabled));
    }

    [AvaloniaFact]
    public void SavedAsOn_LoadsWithoutAsking()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        var asked = false;
        vm.ConfirmAction = (_, _, _) => { asked = true; return Task.FromResult(false); };

        vm.LoadMcpOptions(["roslyn", "rea"]);     // as when a saved config with REA on is loaded

        Assert.True(Rea(vm).IsEnabled);
        Assert.False(asked);
        Assert.Null(vm.PendingMcpConfirmation);
    }

    private static readonly LlamaLauncher.Models.McpServerDefinition ReaDef = McpCatalog.All.Single(d => d.Id == "rea");

    [Fact]
    public void SmallProfile_IsNamedInTheWarning()
    {
        var message = MainViewModel.ContextWarningText(ReaDef, "Inkling", 32768)!;
        Assert.Contains("Inkling, has a 32K context window", message);
        Assert.Contains("128K or more", message);
    }

    [Fact]
    public void LargeProfile_GetsTheGeneralWarningOnly()
    {
        var message = MainViewModel.ContextWarningText(ReaDef, "Inkling", 262144)!;
        Assert.DoesNotContain("is small", message);
        Assert.Contains("has 256K", message);
    }

    [Fact]
    public void NoProfileSelected_GetsTheWarningAlone()
        => Assert.Equal(ReaDef.ContextWarning, MainViewModel.ContextWarningText(ReaDef, null, 0));

    [Fact]
    public void ServersWithoutAWarning_HaveNoText()
        => Assert.Null(MainViewModel.ContextWarningText(McpCatalog.All.Single(d => d.Id == "roslyn"), "p", 4096));

    [AvaloniaFact]
    public void Tooltip_IncludesTheWarning()
    {
        using var t = new TempDir();
        var vm = Vm(t);
        Assert.True(Rea(vm).HasContextWarning);
        Assert.Contains("Warning:", Rea(vm).Tooltip);
        Assert.False(vm.McpServers.Single(o => o.Id == "roslyn").HasContextWarning);
    }

    [Fact]
    public void OpenCode_GetsTheReaEntry_WithALongTimeout()
    {
        using var t = new TempDir();
        var path = t.File("opencode.json");
        var features = new OpenCodeFeatures(McpCatalog.All, TestCatalog.Ids("rea"), EnableLsp: false);

        Assert.True(new OpenCodeSyncService().Sync(path, "qwen", "Qwen", 262144, "127.0.0.1", 8080, features).Wrote);

        var entry = Json.Read(path)["mcp"]?["rea"] as JsonObject;
        Assert.NotNull(entry);
        Assert.Equal("npx -y rea-agents@latest mcp",
                     string.Join(' ', entry!["command"]!.AsArray().Select(n => n!.GetValue<string>())));
        Assert.Equal(120000, entry["timeout"]!.GetValue<int>());
    }

    [Theory]
    [InlineData("rea-agents@7.1.0")]
    [InlineData("rea-agents")]
    [InlineData("@morluto/rea@0.2.1")]
    public void AnExistingReaEntry_IsRecognized(string package)
    {
        var container = new JsonObject
        {
            ["my-rea"] = new JsonObject { ["command"] = new JsonArray("npx", "-y", package, "mcp") }
        };
        Assert.Equal("my-rea", OpenCodeSyncService.FindExisting(container, McpCatalog.All.Single(d => d.Id == "rea")));
    }

    [Fact]
    public void AnUnrelatedServerMentioningRea_IsNotTakenOver()
    {
        var container = new JsonObject
        {
            ["mine"] = new JsonObject { ["command"] = new JsonArray("npx", "-y", "react-mcp") }
        };
        Assert.Null(OpenCodeSyncService.FindExisting(container, McpCatalog.All.Single(d => d.Id == "rea")));
    }

    [AvaloniaFact]
    public void AgentTools_ShowsTheBigContextMark_OnlyOnRea()
    {
        using var t = new TempDir();
        t.Write("models/m.gguf", "");
        var folder = System.Text.Json.JsonSerializer.Serialize(t.File("models"));
        var openCode = System.Text.Json.JsonSerializer.Serialize(t.File("opencode.json"));
        var path = t.Write("llama-models.json",
            "{ \"ModelsFolder\": " + folder + ", \"CheckForUpdatesOnStartup\": false, \"UseOpenCode\": true, " +
            "\"OpenCodePath\": " + openCode + ", \"EnabledMcpServers\": [\"roslyn\", \"rea\"], " +
            "\"Models\": { \"p\": { \"ProfileName\": \"p\", \"FileName\": \"m.gguf\", \"IsConfigured\": true } } }");
        var vm = new MainViewModel(new ConfigService(path));
        var win = new LlamaLauncher.MainWindow(vm) { Width = 1600, Height = 1000 };
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        // Every row carries the mark; only REA's is shown.
        var marks = win.GetVisualDescendants().OfType<TextBlock>().Where(b => b.Text == "BIG CTX").ToList();
        Assert.Equal(McpCatalog.All.Count, marks.Count);
        var shown = Assert.Single(marks, b => b.IsEffectivelyVisible);

        // REA is the last row: scroll the Agent tools list to it for the screenshot.
        shown.FindAncestorOfType<ScrollViewer>()!.ScrollToEnd();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var dir = Path.Combine(AppContext.BaseDirectory, "screenshots");
        Directory.CreateDirectory(dir);
        win.CaptureRenderedFrame()!.Save(Path.Combine(dir, "agent-tools-rea.png"));
        win.Close();
    }
}
