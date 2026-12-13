using System.ComponentModel;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// Agent tools: servers marked with <see cref="Models.McpServerDefinition.ContextWarning"/> (REA) ask
/// for confirmation when the user turns them on, because they take a large share of the context window.
/// </summary>
public sealed partial class MainViewModel
{
    /// <summary>Adds an Agent tools row and watches it for a user turning on a context-heavy server.</summary>
    private void AddMcpOption(McpOption option)
    {
        if (option.HasContextWarning)
            option.PropertyChanged += OnMcpOptionChanged;
        McpServers.Add(option);
    }

    /// <summary>Removes every Agent tools row and its watcher.</summary>
    private void ClearMcpOptions()
    {
        foreach (var option in McpServers)
            option.PropertyChanged -= OnMcpOptionChanged;
        McpServers.Clear();
    }

    private void OnMcpOptionChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName != nameof(McpOption.IsEnabled) || sender is not McpOption { IsEnabled: true } option)
            return;
        _ = ConfirmContextHeavyMcpAsync(option);
    }

    /// <summary>
    /// Warns that <paramref name="option"/> uses a lot of context and unticks it again unless the user
    /// confirms. Without a dialog (tests, no view) it stays on and the warning goes to the log.
    /// </summary>
    internal async Task ConfirmContextHeavyMcpAsync(McpOption option)
    {
        var message = BuildContextWarning(option);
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
    /// The warning text for <paramref name="option"/>, with a line about the selected profile's context
    /// size when it is below the server's minimum. Null for servers without a warning.
    /// </summary>
    internal string? BuildContextWarning(McpOption option)
    {
        var def = option.Definition;
        if (string.IsNullOrWhiteSpace(def.ContextWarning))
            return null;

        var text = def.ContextWarning;
        if (Editor is { } editor && def.MinimumContextTokens > 0)
        {
            var size = editor.ContextSize;
            var minimum = ModelNaming.ContextLabel(def.MinimumContextTokens);
            text += Environment.NewLine + Environment.NewLine +
                    (size > 0 && size < def.MinimumContextTokens
                        ? $"The selected profile, {editor.ProfileName}, has a {ModelNaming.ContextLabel(size)} context window. " +
                          $"That is small for {def.DisplayName}: use a profile with {minimum} or more."
                        : $"Suggested: a profile with {minimum} or more context (the selected profile, " +
                          $"{editor.ProfileName}, has {ModelNaming.ContextLabel(size)}).");
        }

        return text;
    }
}
