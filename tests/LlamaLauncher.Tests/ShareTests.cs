using System;
using System.IO;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.VisualTree;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;
using Xunit.Abstractions;

namespace LlamaLauncher.Tests;

/// <summary>The top-bar Share button and the links it builds.</summary>
[Collection(HeadlessUi.Collection)]   // has an [AvaloniaFact]: must not run beside UiSmokeTests
public class ShareTests(ITestOutputHelper output)
{
    private const string Releases = "https://github.com/theJaraxleNUKE/LlamaLauncher/releases";

    [Fact]
    public void ReleasesUrl_IsTheGitHubReleasesPage()
        => Assert.Equal(Releases, ShareLinks.ReleasesUrl);

    [Fact]
    public void Message_EndsWithTheLink()
    {
        Assert.StartsWith(ShareLinks.Pitch, ShareLinks.Message);
        Assert.EndsWith(Releases, ShareLinks.Message);
    }

    [Theory]
    [InlineData("x")]
    [InlineData("reddit")]
    [InlineData("linkedin")]
    public void WebShareLinks_AreHttps_AndCarryTheEscapedReleasesUrl(string target)
    {
        var url = target switch
        {
            "x" => ShareLinks.XUrl,
            "reddit" => ShareLinks.RedditUrl,
            _ => ShareLinks.LinkedInUrl,
        };

        var uri = new Uri(url);
        Assert.Equal(Uri.UriSchemeHttps, uri.Scheme);
        Assert.Contains("url=" + Uri.EscapeDataString(Releases), uri.Query);
        Assert.DoesNotContain(" ", url);
    }

    [Fact]
    public void EmailLink_HasSubjectAndBody_WithTheLink()
    {
        var url = ShareLinks.EmailUrl;
        Assert.StartsWith("mailto:?subject=", url);
        Assert.Contains("&body=", url);
        Assert.DoesNotContain(" ", url);

        var body = Uri.UnescapeDataString(url[(url.IndexOf("&body=", StringComparison.Ordinal) + 6)..]);
        Assert.Contains(Releases, body);
        Assert.Contains(ShareLinks.Pitch, body);
    }

    [Fact]
    public void ViewModel_ExposesTheShareCommands()
    {
        var vm = new MainViewModel();
        Assert.Equal(Releases, vm.ShareUrl);
        Assert.NotNull(vm.ShareByEmailCommand);
        Assert.NotNull(vm.ShareOnXCommand);
        Assert.NotNull(vm.ShareOnRedditCommand);
        Assert.NotNull(vm.ShareOnLinkedInCommand);
        Assert.NotNull(vm.OpenReleasesPageCommand);
    }

    /// <summary>The Share button sits at the top right, right of the gear, and its menu lists every option.</summary>
    [AvaloniaFact]
    public void ShareButton_IsTopRight_AndItsMenuListsTheOptions()
    {
        var win = new LlamaLauncher.MainWindow { Width = 1600, Height = 1000 };
        win.Show();
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();

        var share = win.GetVisualDescendants().OfType<Button>().Single(b => b.Name == "ShareButton");
        var shareTopLeft = share.TranslatePoint(new Point(0, 0), win)!.Value;
        Assert.True(shareTopLeft.Y < 60, $"Share button should be in the top bar (y = {shareTopLeft.Y}).");
        Assert.True(shareTopLeft.X + share.Bounds.Width > win.Bounds.Width - 80,
            $"Share button should be at the right edge (right = {shareTopLeft.X + share.Bounds.Width}, window = {win.Bounds.Width}).");

        // Rightmost button in the top bar: no other top-bar button starts further right.
        // (Only the top bar's own buttons: the closed tune-sheet drawer also sits off to the right.)
        var topBar = share.FindAncestorOfType<DockPanel>()!;
        var topButtons = topBar.GetVisualDescendants().OfType<Button>().Where(b => b.IsEffectivelyVisible).ToList();
        Assert.Contains(topButtons, b => b.Classes.Contains("icon"));   // the gear is in the same bar
        Assert.All(topButtons, b => Assert.True(b.TranslatePoint(new Point(0, 0), win)!.Value.X <= shareTopLeft.X,
            $"'{b.Name ?? b.Content?.ToString()}' is right of the Share button."));

        var flyout = Assert.IsType<MenuFlyout>(share.Flyout);
        var headers = flyout.Items.OfType<MenuItem>().Select(i => i.Header as string ?? "").ToList();
        Assert.Contains("Copy link", headers);
        Assert.Contains("Copy message and link", headers);
        Assert.Contains("Send by e-mail…", headers);
        Assert.Contains("Post on X", headers);
        Assert.Contains("Post on Reddit", headers);
        Assert.Contains("Share on LinkedIn", headers);
        Assert.Contains("Open the Releases page", headers);

        Directory.CreateDirectory(UiSmokeTests.ShotDir);
        var path = Path.Combine(UiSmokeTests.ShotDir, "share-topbar.png");
        win.CaptureRenderedFrame()!.Save(path);
        output.WriteLine("screenshot: " + path);

        // Flyout items take the window's DataContext when the menu opens, so check the bindings after opening it.
        share.Flyout!.ShowAt(share);
        Avalonia.Threading.Dispatcher.UIThread.RunJobs();
        var vm = (MainViewModel)win.DataContext!;
        MenuItem Item(string header) => flyout.Items.OfType<MenuItem>().Single(i => i.Header as string == header);
        Assert.Same(vm.ShareByEmailCommand, Item("Send by e-mail…").Command);
        Assert.Same(vm.ShareOnXCommand, Item("Post on X").Command);
        Assert.Same(vm.ShareOnRedditCommand, Item("Post on Reddit").Command);
        Assert.Same(vm.ShareOnLinkedInCommand, Item("Share on LinkedIn").Command);
        Assert.Same(vm.OpenReleasesPageCommand, Item("Open the Releases page").Command);
        Assert.Equal(Releases, flyout.Items.OfType<MenuItem>().First().Header);
        var menuPath = Path.Combine(UiSmokeTests.ShotDir, "share-menu.png");
        win.CaptureRenderedFrame()!.Save(menuPath);
        output.WriteLine("screenshot: " + menuPath);
        share.Flyout.Hide();
        win.Close();
    }
}
