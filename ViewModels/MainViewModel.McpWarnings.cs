using System.ComponentModel;
using LlamaLauncher.Models;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// Agent tools: servers marked with <see cref="McpServerDefinition.ContextWarning"/> (REA) ask
/// for confirmation when the user turns them on, because they take a large share of the context window.
/// </summary>
public sealed partial class MainViewModel
{
    /// <summary>
    /// The confirmation shown for the most recent turn-on of a context-heavy server, or null.
    /// Tests await it; the app does not need to.
    /// </summary>
    internal Task? PendingMcpConfirmation { get; private set; }

    /// <summary>
    /// Rebuilds the Agent tools rows from the catalog, ticking <paramref name="enabledIds"/>.
    /// Loading never asks for confirmation: only a later turn-on by the user does.
    /// </summary>
    internal void LoadMcpOptions(IEnumerable<string> enabledIds)
    {
        var enabled = new HashSet<string>(enabledIds, StringComparer.OrdinalIgnoreCase);
        foreach (var option in McpServers)
            option.PropertyChanged -= OnMcpOptionChanged;
        McpServers.Clear();

        foreach (var def in McpCatalog.All)
        {
            var option = new McpOption(def, enabled.Contains(def.Id));
            if (option.HasContextWarning)
                option.PropertyChanged += OnMcpOptionChanged;
            McpServers.Add(option);
        }
    }

    private void OnMcpOptionChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName != nameof(McpOption.IsEnabled) || sender is not McpOption { IsEnabled: true } option)
            return;
        PendingMcpConfirmation = ConfirmContextHeavyMcpAsync(option);
    }

    /// <summary>
    /// Warns that <paramref name="option"/> uses a lot of context and unticks it again unless the user
    /// confirms. Without a dialog (no view) it stays on and the warning goes to the log.
    /// </summary>
    private async Task ConfirmContextHeavyMcpAsync(McpOption option)
    {
        var message = ContextWarningText(option.Definition, Editor?.ProfileName, Editor?.ContextSize ?? 0);
        if (message is null)
            return;

        var keep = true;
        if (ConfirmAction is not null)
        {
            try
            {
                keep = await ConfirmAction($"{option.DisplayName} uses a lot of context", message, "Turn on anyway");
            }
            catch (Exception ex)
            {
                // Could not ask: leave it off rather than silently filling the context window.
                AppendLog($"Agent tools: could not show the {option.DisplayName} warning ({ex.Message}).");
                keep = false;
            }
        }

        if (keep)
        {
            AppendLog($"Agent tools: {option.DisplayName} turned on. It takes a large share of the context window; " +
                      "use it with large-context profiles.");
        }
        else
        {
            option.IsEnabled = false;
            AppendLog($"Agent tools: {option.DisplayName} left off.");
        }
    }

    /// <summary>
    /// The warning text for <paramref name="def"/>. When a profile is selected it adds a line about its
    /// context size, saying it is small when below the server's minimum. Null for servers without a warning.
    /// </summary>
    internal static string? ContextWarningText(McpServerDefinition def, string? profileName, int contextSize)
    {
        if (string.IsNullOrWhiteSpace(def.ContextWarning))
            return null;

        var text = def.ContextWarning;
        if (profileName is null || def.MinimumContextTokens <= 0)
            return text;

        var minimum = ModelNaming.ContextLabel(def.MinimumContextTokens);
        return text + Environment.NewLine + Environment.NewLine +
               (contextSize > 0 && contextSize < def.MinimumContextTokens
                   ? $"The selected profile, {profileName}, has a {ModelNaming.ContextLabel(contextSize)} context window. " +
                     $"That is small for {def.DisplayName}: use a profile with {minimum} or more."
                   : $"Suggested: a profile with {minimum} or more context (the selected profile, " +
                     $"{profileName}, has {ModelNaming.ContextLabel(contextSize)}).");
    }
}
