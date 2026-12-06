using System;

namespace LlamaLauncher.Services;

/// <summary>
/// Links for the top-bar Share button. Every one points people at the GitHub Releases page,
/// where the Windows installer, portable exe, .deb and tarball are published.
/// </summary>
public static class ShareLinks
{
    /// <summary>The page every share option sends people to.</summary>
    public static string ReleasesUrl => UpdateService.ReleasesPage;

    /// <summary>Title used for e-mail subjects and Reddit posts.</summary>
    public const string Title = "Llama Launcher: pick, tune and launch local llama.cpp models";

    /// <summary>One-line pitch placed before the link.</summary>
    public const string Pitch =
        "Llama Launcher picks, tunes and launches local llama.cpp models, with live tok/s gauges and one-click " +
        "OpenCode, Claude Code and Kilo setup. Free and open source for Windows and Linux.";

    /// <summary>The pitch and the link together, for pasting into a chat or forum.</summary>
    public static string Message => Pitch + Environment.NewLine + ReleasesUrl;

    /// <summary>Opens the user's mail app with a ready-to-send message (no recipient filled in).</summary>
    public static string EmailUrl =>
        "mailto:?subject=" + Escape(Title) +
        "&body=" + Escape(Pitch + "\r\n\r\n" + ReleasesUrl);

    /// <summary>X (Twitter) post composer.</summary>
    public static string XUrl =>
        "https://x.com/intent/tweet?text=" + Escape(Pitch) + "&url=" + Escape(ReleasesUrl);

    /// <summary>Reddit link-post composer (the user picks the subreddit).</summary>
    public static string RedditUrl =>
        "https://www.reddit.com/submit?url=" + Escape(ReleasesUrl) + "&title=" + Escape(Title);

    /// <summary>LinkedIn share dialog.</summary>
    public static string LinkedInUrl =>
        "https://www.linkedin.com/sharing/share-offsite/?url=" + Escape(ReleasesUrl);

    private static string Escape(string value) => Uri.EscapeDataString(value);
}
