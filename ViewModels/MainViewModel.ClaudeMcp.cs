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
        if (!_gitHubServiceInjected) _github = null;   // rebuilt on next use with this CLI
        OnClaudeCliChanged();
    }

    /// <summary>
    /// Looks for the claude and kilo programs again. Called when Setup opens, so an install made
    /// while LlamaLauncher is running shows up (and un-hides what needs it) without a restart.
    /// </summary>
    public void RefreshAgentCliDetection()
    {
        ClaudeCliForTools.ForgetLocation();
        _github?.ForgetClaudeLocation();   // the same CLI in the app; a separate fake in tests
        _kiloCli.ForgetLocation();
        RefreshKiloCliStatus();
        OnClaudeCliChanged();
    }

    /// <summary>Everything shown or enabled by whether the claude program was found.</summary>
    private void OnClaudeCliChanged()
    {
        OnPropertyChanged(nameof(ClaudeCodeCliFound));
        OnPropertyChanged(nameof(ClaudeCliStatus));
        OnPropertyChanged(nameof(ShowApplyClaudeTools));
        OnPropertyChanged(nameof(ShowAgentTools));
        OnPropertyChanged(nameof(AgentToolsSubtitle));
        ApplyClaudeToolsCommand.RaiseCanExecuteChanged();
        RefreshGitHubStatus();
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

    /// <summary>
    /// Setup's Claude Code card: whether the claude program was found. Pointing Claude Code at the
    /// model only edits settings.json, but the MCP servers under Agent tools and GitHub
    /// authentication go through the claude command, so they are hidden without it.
    /// </summary>
    public string ClaudeCliStatus => ClaudeCodeCliFound
        ? "claude program found: Agent tools and GitHub authentication can add MCP servers to Claude Code."
        : $"The claude program was not found (a native {(OperatingSystem.IsWindows() ? "claude.exe" : "claude")} " +
          "on PATH or in ~/.local/bin). Pointing Claude Code at the model still works, but adding MCP servers " +
          "and GitHub authentication need it. Install Claude Code, then reopen Setup.";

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
