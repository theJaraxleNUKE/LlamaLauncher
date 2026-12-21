using LlamaLauncher.Mvvm;
using LlamaLauncher.Services;

namespace LlamaLauncher.ViewModels;

/// <summary>
/// The "Web UI" button beside Load / Stop: opens llama-server's built-in chat page in the default browser,
/// for people who chat in the browser rather than through a coding agent. It is available only while the
/// selected profile is running and has finished loading (the big button reads Stop).
/// </summary>
public sealed partial class MainViewModel
{
    private const string WebUiNotReadyTip = "Opens llama-server's chat page in your browser once a model is loaded.";

    public RelayCommand OpenWebUiCommand { get; private set; } = null!;

    private void InitializeWebUiCommands()
    {
        OpenWebUiCommand = new RelayCommand(_ =>
        {
            var url = WebUiAddress;
            if (url is null) return;
            AppendLog($"Opening {url} in your browser.");
            OpenUrl(url);
        }, _ => IsWebUiReady);
    }

    /// <summary>The address of the running server's web page, or null when there is nothing to open.</summary>
    public string? WebUiAddress
        => Telemetry.RunningConfig is { } cfg ? ServerWebAddress.For(cfg, out _) : null;

    /// <summary>True when the selected profile's server is up, done loading, and has a web page.</summary>
    public bool IsWebUiReady
        => IsSelectedRunning && !_stopping && Telemetry.IsServerRunning && !Telemetry.IsLoading && WebUiAddress is not null;

    public string WebUiToolTip
    {
        get
        {
            if (Telemetry.RunningConfig is { } cfg && IsSelectedRunning)
            {
                var url = ServerWebAddress.For(cfg, out var reason);
                if (url is null) return reason ?? WebUiNotReadyTip;
                if (Telemetry.IsLoading) return $"Opens {url} in your browser when the model has finished loading.";
                return $"Open {url} in your browser to chat with the model.";
            }
            return WebUiNotReadyTip;
        }
    }

    private void RefreshWebUi()
    {
        OnPropertyChanged(nameof(IsWebUiReady));
        OnPropertyChanged(nameof(WebUiToolTip));
        OpenWebUiCommand?.RaiseCanExecuteChanged();
    }
}
