using System.Reflection;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.Media;
using Avalonia.Threading;
using Avalonia.VisualTree;
using LlamaLauncher.Controls;
using LlamaLauncher.Models;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;
using Xunit.Abstractions;

namespace LlamaLauncher.Tests;

/// <summary>
/// The Web UI button beside Load / Stop (opens llama-server's chat page), and the generation sparkline,
/// whose trace used to draw over the "best" figure.
/// </summary>
[Collection(HeadlessUi.Collection)]
public class WebUiButtonTests(ITestOutputHelper output)
{
    // ---- Address ----

    [Theory]
    [InlineData("0.0.0.0", 8080, "", "http://127.0.0.1:8080/")]
    [InlineData("", 8080, "", "http://127.0.0.1:8080/")]
    [InlineData("127.0.0.1", 9001, "", "http://127.0.0.1:9001/")]
    [InlineData("192.168.1.20", 8080, "", "http://192.168.1.20:8080/")]
    [InlineData("::", 8080, "", "http://127.0.0.1:8080/")]
    [InlineData("::1", 8080, "", "http://[::1]:8080/")]
    [InlineData("0.0.0.0", 8080, "--port 9100", "http://127.0.0.1:9100/")]
    [InlineData("0.0.0.0", 8080, "--host=10.0.0.5 --port=9100", "http://10.0.0.5:9100/")]
    [InlineData("0.0.0.0", 8080, "--port 9100 --port 9200", "http://127.0.0.1:9200/")]
    [InlineData("0.0.0.0", 8080, "--ssl-key-file k.pem --ssl-cert-file c.pem", "https://127.0.0.1:8080/")]
    [InlineData("0.0.0.0", 8080, "--api-prefix /llm", "http://127.0.0.1:8080/llm/")]
    [InlineData("0.0.0.0", 8080, "--no-webui --webui", "http://127.0.0.1:8080/")]
    [InlineData("0.0.0.0", 8080, "--jinja -fa on --api-key secret", "http://127.0.0.1:8080/")]
    public void Address_FollowsTheProfileAndItsExtraArguments(string host, int port, string extra, string expected)
    {
        var cfg = new ModelConfig { Host = host, Port = port, ExtraArgs = extra };
        Assert.Equal(expected, ServerWebAddress.For(cfg, out var reason));
        Assert.Null(reason);
    }

    [Theory]
    [InlineData("0.0.0.0", 8080, "--no-webui", "--no-webui")]
    [InlineData("/tmp/llama.sock", 8080, "", "Unix socket")]
    [InlineData("0.0.0.0", 0, "", "port")]
    public void Address_IsNull_WhenThereIsNoPageToOpen(string host, int port, string extra, string reasonContains)
    {
        var cfg = new ModelConfig { Host = host, Port = port, ExtraArgs = extra };
        Assert.Null(ServerWebAddress.For(cfg, out var reason));
        Assert.Contains(reasonContains, reason);
    }

    // ---- Sparkline ----

    /// <summary>Every value, the scale's top included, lands above the strip that holds the "best" label.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(45.3)]
    [InlineData(80)]
    [InlineData(500)]
    public void Sparkline_TraceStaysOutOfTheLabelStrip(double value)
    {
        const double height = 40;
        var y = Sparkline.TraceY(value, 80, height);
        Assert.InRange(y, 1, height - Sparkline.LabelBand - 1);
    }

    /// <summary>Pixels in the label strip are the same with and without a trace running at the best speed.</summary>
    [AvaloniaFact]
    public void Sparkline_TraceAtTheBestSpeed_LeavesTheLabelUntouched()
    {
        var flat = Enumerable.Repeat(45.3, 60).ToArray();
        var withTrace = Render(new Sparkline { Width = 200, Height = 40, Maximum = 80, Best = 45.3, Values = flat });
        var labelOnly = Render(new Sparkline { Width = 200, Height = 40, Maximum = 80, Best = 45.3 });

        var bandTop = (int)(40 - Sparkline.LabelBand);
        for (var y = bandTop; y < 40; y++)
            for (var x = 0; x < 200; x++)
                Assert.Equal(labelOnly[x, y], withTrace[x, y]);
    }

    private static uint[,] Render(Sparkline line)
    {
        var win = new Window { Width = 200, Height = 40, Content = line, Background = new SolidColorBrush(Color.Parse("#212B3E")) };
        win.Show();
        Dispatcher.UIThread.RunJobs();
        using var frame = win.CaptureRenderedFrame()!;
        win.Close();

        var stride = frame.PixelSize.Width * 4;
        var pixels = new int[frame.PixelSize.Width * frame.PixelSize.Height];
        var buffer = System.Runtime.InteropServices.Marshal.AllocHGlobal(pixels.Length * 4);
        try
        {
            frame.CopyPixels(new Avalonia.PixelRect(frame.PixelSize), buffer, pixels.Length * 4, stride);
            System.Runtime.InteropServices.Marshal.Copy(buffer, pixels, 0, pixels.Length);
        }
        finally
        {
            System.Runtime.InteropServices.Marshal.FreeHGlobal(buffer);
        }

        var grid = new uint[200, 40];
        for (var y = 0; y < 40; y++)
            for (var x = 0; x < 200; x++)
                grid[x, y] = unchecked((uint)pixels[y * frame.PixelSize.Width + x]);
        return grid;
    }

    // ---- Button ----

    /// <summary>
    /// Stopped: the button is there but disabled. Running and loaded: enabled, pointing at the running profile's
    /// address. Stopped again: disabled. The running state is set up the way LoadModel leaves it, without a real
    /// llama-server: the selected profile marked running, telemetry started, and an "eval time" log line, which
    /// is what ends the Loading phase when /slots can't be reached.
    /// </summary>
    [AvaloniaFact]
    public void WebUiButton_IsEnabledOnlyWhileTheSelectedModelIsLoaded()
    {
        using var t = new TempDir();
        t.Write("models/m.gguf", "");
        var folder = System.Text.Json.JsonSerializer.Serialize(t.File("models"));
        var path = t.Write("llama-models.json",
            "{ \"ModelsFolder\": " + folder + ", \"CheckForUpdatesOnStartup\": false, " +
            "\"Models\": { \"p\": { \"ProfileName\": \"p\", \"FileName\": \"m.gguf\", \"IsConfigured\": true, " +
            "\"Host\": \"0.0.0.0\", \"Port\": 1 } } }");   // port 1: nothing answers /slots
        var vm = new MainViewModel(new ConfigService(path));
        var win = new LlamaLauncher.MainWindow(vm) { Width = 1440, Height = 900 };
        win.Show();
        Dispatcher.UIThread.RunJobs();

        var button = win.GetVisualDescendants().OfType<Button>().Single(b => b.Classes.Contains("webui"));
        Assert.Same(vm.OpenWebUiCommand, button.Command);
        Assert.False(vm.IsWebUiReady);
        Assert.False(button.IsEffectivelyEnabled);
        Assert.Contains("once a model is loaded", vm.WebUiToolTip);

        // Running the selected profile, still loading: not yet.
        var cfg = new ModelConfig { ProfileName = "p", FileName = "m.gguf", Host = "0.0.0.0", Port = 1, IsConfigured = true };
        typeof(MainViewModel).GetField("_runningProfile", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(vm, "p");
        vm.Telemetry.OnServerStarted(cfg);
        Dispatcher.UIThread.RunJobs();
        Assert.Equal("Stop", vm.StartButtonText);
        Assert.True(vm.Telemetry.IsLoading);
        Assert.False(vm.IsWebUiReady);
        Assert.Contains("when the model has finished loading", vm.WebUiToolTip);

        // Loaded.
        vm.Telemetry.OnLogLine("eval time =    1000.00 ms /    45 tokens (   22.22 ms per token,    45.00 tokens per second)");
        Dispatcher.UIThread.RunJobs();
        Assert.False(vm.Telemetry.IsLoading);
        Assert.True(vm.IsWebUiReady);
        Assert.True(button.IsEffectivelyEnabled);
        Assert.Equal("http://127.0.0.1:1/", vm.WebUiAddress);
        Assert.Contains("http://127.0.0.1:1/", vm.WebUiToolTip);

        Directory.CreateDirectory(UiSmokeTests.ShotDir);
        var shot = Path.Combine(UiSmokeTests.ShotDir, "web-ui-button.png");
        win.CaptureRenderedFrame()!.Save(shot);
        output.WriteLine("screenshot: " + shot);

        // Stopped.
        typeof(MainViewModel).GetField("_runningProfile", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(vm, null);
        vm.Telemetry.OnServerStopped();
        Dispatcher.UIThread.RunJobs();
        Assert.Null(vm.Telemetry.RunningConfig);
        Assert.False(vm.IsWebUiReady);
        Assert.False(button.IsEffectivelyEnabled);
        win.CaptureRenderedFrame()!.Save(Path.Combine(UiSmokeTests.ShotDir, "web-ui-button-stopped.png"));
        win.Close();
    }
}
