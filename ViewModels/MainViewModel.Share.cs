using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>Top-bar Share button: sends people a link to the GitHub Releases page.</summary>
public sealed partial class MainViewModel
{
    public RelayCommand ShareByEmailCommand { get; private set; } = null!;
    public RelayCommand ShareOnXCommand { get; private set; } = null!;
    public RelayCommand ShareOnRedditCommand { get; private set; } = null!;
    public RelayCommand ShareOnLinkedInCommand { get; private set; } = null!;
    public RelayCommand OpenReleasesPageCommand { get; private set; } = null!;

    /// <summary>The Releases page address, shown in the Share menu and copied by "Copy link".</summary>
    public string ShareUrl => ShareLinks.ReleasesUrl;

    private void InitializeShareCommands()
    {
        ShareByEmailCommand = new RelayCommand(_ => OpenUrl(ShareLinks.EmailUrl));
        ShareOnXCommand = new RelayCommand(_ => OpenUrl(ShareLinks.XUrl));
        ShareOnRedditCommand = new RelayCommand(_ => OpenUrl(ShareLinks.RedditUrl));
        ShareOnLinkedInCommand = new RelayCommand(_ => OpenUrl(ShareLinks.LinkedInUrl));
        OpenReleasesPageCommand = new RelayCommand(_ => OpenUrl(ShareLinks.ReleasesUrl));
    }
}
