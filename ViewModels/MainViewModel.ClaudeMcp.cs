using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// "Apply tools to Claude Code now" under Agent tools: adds the ticked MCP servers to Claude Code's
/// user scope (see <see cref="ClaudeMcpSync"/>). Shown only when Claude Code is picked under Coding
/// agents in Setup, like the OpenCode and Kilo buttons. It does not need the settings.json path or
/// the local-model sync, so it also works when Claude Code keeps using Anthropic's models.
/// </summary>
public sealed partial class MainViewModel
{
    private ClaudeCli? _claudeCliForTools;
    private ClaudeCli ClaudeCliForTools => _claudeCliForTools ??= new ClaudeCli();

    /// <summary>Lets tests supply a Claude CLI that does not touch the real Claude Code.</summary>
    internal void UseClaudeCliForTools(ClaudeCli cli)
    {
        _claudeCliForTools = cli;
        OnPropertyChanged(nameof(ClaudeCodeCliFound));
        OnPropertyChanged(nameof(ShowApplyClaudeTools));
        OnPropertyChanged(nameof(AgentToolsSubtitle));
        ApplyClaudeToolsCommand.RaiseCanExecuteChanged();
    }

    private RelayCommand? _applyClaudeToolsCommand;
    public RelayCommand ApplyClaudeToolsCommand => _applyClaudeToolsCommand ??=
        new RelayCommand(_ => _ = ApplyClaudeToolsAsync(), _ => !_applyingClaudeTools && ShowApplyClaudeTools);

    /// <summary>A native Claude Code CLI was found (on PATH or in ~/.local/bin).</summary>
    public bool ClaudeCodeCliFound => ClaudeCliForTools.IsInstalled;

    /// <summary>
    /// The "Apply tools to Claude Code now" button is shown: Claude Code is picked in Setup and its
    /// CLI was found. Unpicking Claude Code hides it, as unpicking OpenCode or Kilo hides theirs.
    /// </summary>
    public bool ShowApplyClaudeTools => UseClaudeCode && ClaudeCodeCliFound;

    private bool _applyingClaudeTools;

    internal async Task ApplyClaudeToolsAsync()
    {
        if (_applyingClaudeTools) return;
        if (!UseClaudeCode)
        {
            AppendLog("Claude Code: not picked under Coding agents in Setup; nothing written.");
            return;
        }
        _applyingClaudeTools = true;
        ApplyClaudeToolsCommand.RaiseCanExecuteChanged();
        try
        {
            PersistSettings();
            var enabled = new HashSet<string>(McpServers.Where(o => o.IsEnabled).Select(o => o.Id),
                                              StringComparer.OrdinalIgnoreCase);
            var proceed = ConfirmConfigSync is null ||
                          await ConfirmConfigSync("Claude Code user-scope MCP servers (through the claude CLI)",
                                                  "Claude Code (MCP servers only; model and settings.json unchanged)\n" +
                                                  DescribeFeatures().Split('\n')[0]);
            if (!proceed)
            {
                AppendLog("Claude Code: tools update skipped (declined).");
                return;
            }

            var sync = new ClaudeMcpSync(ClaudeCliForTools);
            var result = await Task.Run(() => sync.Apply(McpCatalog.All, enabled));
            AppendLog("Claude Code: " + SecretMask.Mask(result.Message));
        }
        catch (Exception ex)
        {
            AppendLog($"Claude Code: tools update failed: {SecretMask.Mask(ex.Message)}");
        }
        finally
        {
            _applyingClaudeTools = false;
            ApplyClaudeToolsCommand.RaiseCanExecuteChanged();
        }
    }
}
