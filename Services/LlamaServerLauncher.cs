using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>
/// Turns a <see cref="ModelConfig"/> into a llama-server command line,
/// starts the process, streams its stdout/stderr, and stops it on demand.
/// Only one server is kept alive at a time.
/// </summary>
public sealed class LlamaServerLauncher
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    // Start/Stop may run on a worker thread (the UI awaits Start so the old server's
    // shutdown doesn't freeze the window), so they are serialised: a Stop() from app
    // shutdown waits for an in-flight Start() and then stops what it launched.
    private readonly object _gate = new();
    private volatile Process? _process;

    public bool IsRunning
    {
        get
        {
            var process = _process;
            if (process is null) return false;
            try { return !process.HasExited; }
            catch (InvalidOperationException) { return false; } // disposed by a concurrent Stop()
        }
    }

    /// <summary>Raised for every line of server output (already off the process thread pool).</summary>
    public event Action<string>? OutputReceived;

    /// <summary>Raised when the server process exits, with its exit code.</summary>
    public event Action<int>? Exited;

    /// <param name="caps">What the target llama-server build accepts; null treats it as a
    /// pre-<c>--load-mode</c> build. <see cref="Start"/> detects it from the executable.</param>
    /// <param name="serverDirectory">llama-server's working directory, to check a relative --mmproj path; null skips that check.</param>
    /// <param name="rig">The machine's GPUs (nvidia-smi numbers), or null when unknown; see <see cref="GpuSplitFor"/>.</param>
    public string BuildArguments(ModelConfig cfg, string modelsFolder, ServerCapabilities? caps = null,
                                 string? serverDirectory = null, IReadOnlyList<RigGpu>? rig = null)
    {
        caps ??= ServerCapabilities.Legacy;
        var modelPath = Path.Combine(modelsFolder, cfg.FileName);
        var sb = new StringBuilder();

        void Add(string token)
        {
            sb.Append(token);
            sb.Append(' ');
        }

        // Every free-text value goes through QuoteArg: a space or quote in a path, alias or
        // host must stay inside its own argument instead of corrupting the command line.
        Add($"--model {QuoteArg(modelPath)}");
        Add($"-ngl {cfg.GpuLayers}");
        AddGpuSplitArgs(cfg, rig, Add);
        if (cfg.NCpuMoe > 0) Add($"--n-cpu-moe {cfg.NCpuMoe.ToString(Ci)}");
        if (cfg.FlashAttention) Add("-fa on");
        Add($"-c {cfg.ContextSize}");
        if (!string.IsNullOrWhiteSpace(cfg.Alias)) Add($"--alias {QuoteArg(cfg.Alias.Trim())}");
        // A blank host would make "--port" the host's value; leave it to llama-server's default.
        if (!string.IsNullOrWhiteSpace(cfg.Host)) Add($"--host {QuoteArg(cfg.Host.Trim())}");
        Add($"--port {cfg.Port.ToString(Ci)}");

        if (cfg.SpeculativeEnabled && !string.IsNullOrWhiteSpace(cfg.SpecType))
        {
            Add($"--spec-type {QuoteArg(cfg.SpecType.Trim())}");
            Add($"--spec-draft-n-max {cfg.SpecDraftNMax.ToString(Ci)}");
        }

        if (!string.IsNullOrWhiteSpace(cfg.CacheTypeK)) Add($"--cache-type-k {QuoteArg(cfg.CacheTypeK.Trim())}");
        if (!string.IsNullOrWhiteSpace(cfg.CacheTypeV)) Add($"--cache-type-v {QuoteArg(cfg.CacheTypeV.Trim())}");
        if (cfg.KvUnified) Add("--kv-unified");

        // Integer perf flags: 0 means "omit — use llama-server's own default".
        if (cfg.Parallel > 0) Add($"-np {cfg.Parallel.ToString(Ci)}");
        if (cfg.BatchSize > 0) Add($"-b {cfg.BatchSize.ToString(Ci)}");
        if (cfg.UBatchSize > 0) Add($"-ub {cfg.UBatchSize.ToString(Ci)}");
        if (cfg.Threads > 0) Add($"-t {cfg.Threads.ToString(Ci)}");
        if (cfg.ThreadsBatch > 0) Add($"-tb {cfg.ThreadsBatch.ToString(Ci)}");
        if (cfg.ThreadsHttp > 0) Add($"--threads-http {cfg.ThreadsHttp.ToString(Ci)}");

        if (caps.HasLoadMode)
        {
            // Current llama.cpp: --no-mmap/--mlock were replaced by --load-mode (and later removed).
            var mode = caps.LoadModeFor(cfg.NoMmap, cfg.Mlock);
            if (mode is not null) Add($"--load-mode {mode}");
        }
        else
        {
            if (cfg.NoMmap) Add("--no-mmap");
            if (cfg.Mlock) Add("--mlock");
        }
        if (cfg.Jinja) Add("--jinja");
        if (!string.IsNullOrWhiteSpace(cfg.ChatTemplateFile))
            Add($"--chat-template-file {QuoteArg(cfg.ChatTemplateFile.Trim())}");
        if (cfg.CacheReuse > 0) Add($"--cache-reuse {cfg.CacheReuse.ToString(Ci)}");
        if (!string.IsNullOrWhiteSpace(cfg.ChatTemplateKwargs))
            Add($"--chat-template-kwargs {QuoteArg(cfg.ChatTemplateKwargs.Trim())}");
        if (cfg.Perf) Add("--perf");

        if (cfg.SamplingEnabled)
        {
            Add($"--temp {cfg.Temperature.ToString(Ci)}");
            Add($"--top-p {cfg.TopP.ToString(Ci)}");
            Add($"--top-k {cfg.TopK.ToString(Ci)}");
            Add($"--min-p {cfg.MinP.ToString(Ci)}");
            Add($"--presence-penalty {cfg.PresencePenalty.ToString(Ci)}");
        }

        var extra = ExtraArgs.Expand(cfg.ExtraArgs, modelsFolder, serverDirectory, out _);
        if (extra.Length > 0) Add(extra);

        return sb.ToString().TrimEnd();
    }

    /// <summary>
    /// Quotes a single argument value using the Win32 CommandLineToArgvW rules that
    /// .NET also applies to <see cref="ProcessStartInfo.Arguments"/> on all platforms.
    /// Needed for values with spaces or embedded quotes, e.g. a JSON
    /// --chat-template-kwargs payload like {"reasoning_effort":"high"}.
    /// </summary>
    internal static string QuoteArg(string value)
    {
        if (value.Length > 0 && value.IndexOfAny(new[] { ' ', '\t', '"' }) < 0)
            return value;

        var sb = new StringBuilder();
        sb.Append('"');
        var backslashes = 0;
        foreach (var c in value)
        {
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                sb.Append('\\', backslashes * 2 + 1);
                sb.Append('"');
                backslashes = 0;
            }
            else
            {
                if (backslashes > 0) { sb.Append('\\', backslashes); backslashes = 0; }
                sb.Append(c);
            }
        }
        sb.Append('\\', backslashes * 2);
        sb.Append('"');
        return sb.ToString();
    }

    /// <summary>
    /// -sm / -ts / -mg for a profile that spreads over several GPUs. Nothing is added for
    /// the defaults, so single-GPU command lines are unchanged.
    /// </summary>
    private static void AddGpuSplitArgs(ModelConfig cfg, IReadOnlyList<RigGpu>? rig, Action<string> add)
    {
        var split = GpuSplitFor(cfg, rig);
        if (split.Mode is not null) add($"-sm {split.Mode}");
        if (split.TensorSplit is not null) add($"-ts {split.TensorSplit}");
        if (split.MainGpuPosition is int position) add($"-mg {position.ToString(Ci)}");
    }

    /// <summary>The multi-GPU options of a profile, shared by the command line and the INI preset.</summary>
    /// <param name="Mode">split-mode, or null for the default.</param>
    /// <param name="TensorSplit">tensor-split ("3,1"), or null.</param>
    /// <param name="MainGpuPosition">main-gpu as llama-server counts it, or null.</param>
    /// <param name="Devices">The nvidia-smi numbers the profile is limited to; empty = all.</param>
    /// <param name="Note">What was dropped because the machine doesn't have it (a GPU or the main GPU), or null.</param>
    internal readonly record struct GpuSplit(string? Mode, string? TensorSplit, int? MainGpuPosition, IReadOnlyList<int> Devices,
                                             string? Note = null);

    /// <param name="rig">The machine's GPUs, numbered as nvidia-smi numbers them; null or empty when unknown.
    /// When known, GPUs the profile names that the machine doesn't have are dropped, exactly as
    /// <see cref="GpuPlanner.Plan"/> drops them for the fit estimate, so the launch never points CUDA at
    /// a card that isn't there (CUDA_VISIBLE_DEVICES stops at the first missing number, and a -mg past
    /// the last visible GPU makes llama-server refuse to start). When unknown, the profile is used as saved.</param>
    internal static GpuSplit GpuSplitFor(ModelConfig cfg, IReadOnlyList<RigGpu>? rig = null)
    {
        var mode = (cfg.SplitMode ?? string.Empty).Trim().ToLowerInvariant();
        var modeArg = mode is GpuPlanner.ModeLayer or GpuPlanner.ModeRow or GpuPlanner.ModeNone ? mode : null;

        var notes = new List<string>();
        var devices = GpuPlanner.ParseDevices(cfg.GpuDevices);
        IReadOnlyList<int>? present = rig is { Count: > 0 }
            ? rig.Select(g => g.Index).Distinct().OrderBy(i => i).ToList()
            : null;

        if (present is { } known && devices.Count > 0)
        {
            var kept = devices.Where(d => known.Contains(d)).ToList();
            if (kept.Count < devices.Count)
            {
                var missing = devices.Where(d => !known.Contains(d)).ToList();
                notes.Add(kept.Count == 0
                    ? $"None of this profile's GPUs ({GpuPlanner.JoinIndices(devices)}) are in this machine, so llama-server uses every GPU."
                    : $"GPU {GpuPlanner.JoinIndices(missing)} {(missing.Count == 1 ? "isn't" : "aren't")} in this machine, " +
                      $"so llama-server uses GPU {GpuPlanner.JoinIndices(kept)}.");
            }
            devices = kept; // none left: every GPU, as the fit estimate assumes
        }

        // --main-gpu counts the GPUs llama-server can see, so with CUDA_VISIBLE_DEVICES (or
        // --device) set it is the position in that list, not the nvidia-smi number.
        int? mainPosition = null;
        if (cfg.MainGpu >= 0)
        {
            var visible = devices.Count > 0 ? devices : present;
            var position = visible is null ? cfg.MainGpu : IndexOf(visible, cfg.MainGpu);
            if (position >= 0)
                mainPosition = position;
            else
                notes.Add($"Main GPU {cfg.MainGpu.ToString(Ci)} isn't one of the GPUs llama-server uses, so --main-gpu is " +
                          "left out and the first GPU in use is the main GPU.");
        }

        return new GpuSplit(modeArg, GpuPlanner.FormatSplit(cfg.TensorSplit), mainPosition, devices,
                            notes.Count == 0 ? null : string.Join(" ", notes));
    }

    private static int IndexOf(IReadOnlyList<int> list, int value)
    {
        for (var i = 0; i < list.Count; i++)
            if (list[i] == value) return i;
        return -1;
    }

    /// <summary>
    /// Environment for llama-server. A profile limited to some of the GPUs gets CUDA_VISIBLE_DEVICES
    /// (its own choice replaces any value inherited from the app's environment). On a machine with
    /// more than one GPU, or for any profile with GPU settings, CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA
    /// number the cards the way nvidia-smi does (CUDA's own default puts the fastest card first), so
    /// "GPU 1" in the app, CUDA1 in llama-server's log and -mg all mean the same card; a
    /// CUDA_DEVICE_ORDER the user has set is kept. Empty for a single-GPU profile with default settings.
    /// </summary>
    /// <param name="rig">The machine's GPUs, or null when unknown; see <see cref="GpuSplitFor"/>.</param>
    public static IReadOnlyList<KeyValuePair<string, string>> BuildEnvironment(ModelConfig cfg, IReadOnlyList<RigGpu>? rig = null)
    {
        var env = new List<KeyValuePair<string, string>>();
        var split = GpuSplitFor(cfg, rig);
        var touchesGpus = split.Devices.Count > 0 || split.MainGpuPosition is not null || split.TensorSplit is not null
                          || rig is { Count: > 1 };
        if (!touchesGpus) return env;

        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CUDA_DEVICE_ORDER")))
            env.Add(new KeyValuePair<string, string>("CUDA_DEVICE_ORDER", "PCI_BUS_ID"));
        if (split.Devices.Count > 0)
            env.Add(new KeyValuePair<string, string>("CUDA_VISIBLE_DEVICES",
                string.Join(",", split.Devices.Select(d => d.ToString(Ci)))));
        return env;
    }

    /// <summary>
    /// A note for the log when llama-server will inherit a CUDA_VISIBLE_DEVICES from the app's own
    /// environment (the profile uses every GPU, so the app doesn't set one): llama-server then sees
    /// only those GPUs while the fit checks count every card nvidia-smi lists. Null otherwise.
    /// </summary>
    internal static string? InheritedVisibleDevicesNote(ModelConfig cfg, IReadOnlyList<RigGpu>? rig = null)
    {
        if (GpuSplitFor(cfg, rig).Devices.Count > 0) return null;
        var inherited = Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES");
        if (string.IsNullOrWhiteSpace(inherited)) return null;
        return $"CUDA_VISIBLE_DEVICES={inherited.Trim()} is set in the environment LlamaLauncher was started from, so " +
               "llama-server only sees those GPUs, while the fit checks count every GPU nvidia-smi lists. Clear it, or " +
               "pick the GPUs in the tune sheet instead.";
    }

    /// <summary>The environment as a shell prefix for the command preview ("set A=1 && " on Windows, "A=1 " elsewhere).</summary>
    public static string EnvironmentPrefix(ModelConfig cfg, IReadOnlyList<RigGpu>? rig = null)
    {
        var env = BuildEnvironment(cfg, rig);
        if (env.Count == 0) return string.Empty;
        return OperatingSystem.IsWindows()
            ? string.Concat(env.Select(e => $"set {e.Key}={e.Value} && "))
            : string.Concat(env.Select(e => $"{e.Key}={e.Value} "));
    }

    /// <summary>
    /// Stops any running server, then starts one for <paramref name="cfg"/>. Blocks while the
    /// old server shuts down (up to 5 s, so its GPU memory is free for the new one) and, the
    /// first time per executable, while <c>llama-server --help</c> is probed; call it off the UI thread.
    /// </summary>
    /// <param name="rig">The machine's GPUs (what the fit checks use), or null when unknown. GPUs the
    /// profile names that aren't in it are left out of the launch; see <see cref="GpuSplitFor"/>.</param>
    public void Start(string serverExePath, ModelConfig cfg, string modelsFolder, IReadOnlyList<RigGpu>? rig = null)
    {
        lock (_gate)
        {
            StartLocked(serverExePath, cfg, modelsFolder, rig);
        }
    }

    private void StartLocked(string serverExePath, ModelConfig cfg, string modelsFolder, IReadOnlyList<RigGpu>? rig)
    {
        // Check what can be checked BEFORE stopping the running server, so a profile that can't
        // start (wrong exe path, missing model file) doesn't leave the user with no server at all.
        if (!File.Exists(serverExePath))
            throw new FileNotFoundException($"llama-server not found at: {serverExePath}. The running server was left as is.");
        var modelPath = Path.Combine(modelsFolder, cfg.FileName);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Model file not found: {modelPath}. The running server was left as is.");
        if (NotExecutableReason(serverExePath) is { } notExecutable)
            throw new InvalidOperationException(notExecutable + " The running server was left as is.");

        var caps = ServerCapabilities.Detect(serverExePath, out var capsWarning);
        var serverDirectory = Path.GetDirectoryName(serverExePath) ?? Environment.CurrentDirectory;
        var args = BuildArguments(cfg, modelsFolder, caps, serverDirectory, rig);

        Stop(); // guarantee a single running server (the lock is re-entrant)

        var psi = new ProcessStartInfo
        {
            FileName = serverExePath,
            Arguments = args,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            WorkingDirectory = serverDirectory
        };
        var env = BuildEnvironment(cfg, rig);
        foreach (var (key, value) in env) psi.Environment[key] = value;

        var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, e) => { if (e.Data is not null) OutputReceived?.Invoke(e.Data); };
        process.ErrorDataReceived += (_, e) => { if (e.Data is not null) OutputReceived?.Invoke(e.Data); };
        // Only report exits we didn't cause: Stop() (and a restart) clears _process first.
        process.Exited += (_, _) =>
        {
            if (ReferenceEquals(process, _process)) Exited?.Invoke(TryGetExitCode(process));
        };

        try
        {
            process.Start();
        }
        catch (Exception ex)
        {
            // The old server had to be stopped first (its port and GPU memory are needed), so
            // say plainly that nothing is running now, and don't leak the Process object.
            process.Dispose();
            throw new InvalidOperationException(
                $"llama-server could not be started ({ex.Message}). The previously running server was " +
                "already stopped, so no server is running now.", ex);
        }
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        _process = process;

        foreach (var (key, value) in env) OutputReceived?.Invoke($"> {key}={value}");
        // Masked: Extra Arguments may carry --api-key, --hf-token or a URL with a password, and the log can be copied.
        OutputReceived?.Invoke(SecretMask.MaskCommandLine($"> {QuoteArg(serverExePath)} {args}"));
        if (capsWarning is not null) OutputReceived?.Invoke("WARNING: " + capsWarning);
        if (GpuSplitFor(cfg, rig).Note is { } gpuNote) OutputReceived?.Invoke("NOTE: " + gpuNote);
        if (InheritedVisibleDevicesNote(cfg, rig) is { } inheritedNote) OutputReceived?.Invoke("NOTE: " + inheritedNote);
        if (caps.LoadModeNote(cfg.NoMmap, cfg.Mlock) is { } loadNote) OutputReceived?.Invoke("NOTE: " + loadNote);
        ExtraArgs.Expand(cfg.ExtraArgs, modelsFolder, serverDirectory, out var note);
        if (note is not null) OutputReceived?.Invoke("NOTE: " + note);
    }

    /// <summary>
    /// On Linux and macOS, why <paramref name="path"/> can't be run (no execute permission),
    /// or null. Checked before the running server is stopped, so a build that lost its
    /// execute bit (an unzip or copy that dropped it) doesn't leave the user with no server.
    /// Windows has no execute bit; anything unexpected is left for Process.Start to report.
    /// </summary>
    internal static string? NotExecutableReason(string path)
    {
        if (OperatingSystem.IsWindows()) return null;
        try
        {
            const UnixFileMode anyExecute = UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute;
            return (File.GetUnixFileMode(path) & anyExecute) == 0
                ? $"llama-server at {path} is not marked as executable. Run: chmod +x \"{path}\"."
                : null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or PlatformNotSupportedException)
        {
            return null;
        }
    }

    public void Stop()
    {
        lock (_gate)
        {
            StopLocked();
        }
    }

    private void StopLocked()
    {
        var process = _process;
        if (process is null) return;
        _process = null; // first, so its Exited event isn't reported as a crash

        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
                if (!process.WaitForExit(5000))
                {
                    // Nothing more can be done from here; say so instead of reporting a clean stop.
                    OutputReceived?.Invoke($"WARNING: llama-server (PID {process.Id}) did not exit within 5 s of being " +
                                           "killed and may still be running and holding its port and GPU memory. " +
                                           "End it in Task Manager (or with kill) if the next load fails.");
                }
            }
        }
        catch
        {
            // Nothing actionable if the kill races the process ending on its own.
        }
        finally
        {
            process.Dispose();
        }
    }

    private static int TryGetExitCode(Process p)
    {
        try { return p.ExitCode; }
        catch { return -1; }
    }
}
