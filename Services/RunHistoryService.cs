using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace LlamaLauncher.Services;

/// <summary>What LlamaLauncher remembers about past runs of one profile.</summary>
public sealed class ProfileRunStats
{
    /// <summary>Fastest generation speed seen, from llama-server's own end-of-request timing.</summary>
    public double BestGenTps { get; set; }

    /// <summary>Generation speed of the most recent request.</summary>
    public double LastGenTps { get; set; }

    /// <summary>Most GPU memory the server used while this profile ran, in GB.</summary>
    public double PeakVramGb { get; set; }

    /// <summary>
    /// The memory-relevant settings when <see cref="PeakVramGb"/> was measured
    /// (context, layers, cache types...). A different signature means the measurement no longer applies.
    /// </summary>
    public string VramSignature { get; set; } = string.Empty;

    /// <summary>
    /// llama.cpp's own memory breakdown from the last run, summed over the GPUs, in MiB: model weights,
    /// KV cache ("context") and compute buffers. 0 when the build didn't print one. Auto-tune and the
    /// Garage use the compute figure to correct their estimate for this model file.
    /// </summary>
    public double ModelMiB { get; set; }
    public double ContextMiB { get; set; }
    public double ComputeMiB { get; set; }

    /// <summary>The <see cref="RunHistoryService.SignatureFor"/> of the settings the breakdown was printed for.</summary>
    public string BreakdownSignature { get; set; } = string.Empty;

    public DateTime UpdatedUtc { get; set; }
}

/// <summary>Stores <see cref="ProfileRunStats"/> in run-history.json next to the config.</summary>
public sealed class RunHistoryService
{
    private static readonly JsonSerializerOptions Options = new() { WriteIndented = true };

    private readonly string _path;
    private Dictionary<string, ProfileRunStats> _stats = new(StringComparer.Ordinal);

    /// <summary>Set when run-history.json couldn't be read: what happened and where the file was kept.</summary>
    public string? LoadWarning { get; private set; }

    public RunHistoryService(string dataDirectory)
    {
        _path = Path.Combine(dataDirectory, "run-history.json");
        Load();
    }

    public ProfileRunStats? Get(string profile)
        => _stats.TryGetValue(profile, out var s) ? s : null;

    public ProfileRunStats GetOrAdd(string profile)
    {
        if (!_stats.TryGetValue(profile, out var s))
        {
            s = new ProfileRunStats();
            _stats[profile] = s;
        }
        return s;
    }

    public void Rename(string oldProfile, string newProfile)
    {
        if (oldProfile == newProfile || !_stats.Remove(oldProfile, out var s)) return;
        _stats[newProfile] = s;
        Save();
    }

    /// <summary>Forgets a deleted profile so its stats don't linger (or reattach to a later profile of the same name).</summary>
    public void Delete(string profile)
    {
        if (_stats.Remove(profile)) Save();
    }

    public void Clear()
    {
        _stats.Clear();
        Save();
    }

    public void Save()
    {
        try
        {
            AtomicFile.WriteAllText(_path, JsonSerializer.Serialize(_stats, Options));
        }
        catch (Exception)
        {
            // History is a convenience; a write failure must never interrupt the app.
        }
    }

    private void Load()
    {
        try
        {
            if (!File.Exists(_path)) return;
            var loaded = JsonSerializer.Deserialize<Dictionary<string, ProfileRunStats>>(File.ReadAllText(_path));
            if (loaded is not null)
            {
                _stats = new Dictionary<string, ProfileRunStats>(StringComparer.Ordinal);
                foreach (var (key, value) in loaded)
                    if (value is not null) _stats[key] = value;
            }
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            // Start empty, but keep the unreadable bytes: the next Save() would otherwise
            // replace the user's history with an empty file.
            _stats = new Dictionary<string, ProfileRunStats>(StringComparer.Ordinal);
            LoadWarning = $"Run history could not be read ({ex.Message}); starting with no saved speeds. " +
                          PreserveUnreadable();
        }
    }

    private string PreserveUnreadable()
    {
        try
        {
            var stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", System.Globalization.CultureInfo.InvariantCulture);
            var dir = Path.GetDirectoryName(_path) ?? string.Empty;
            var target = Path.Combine(dir, $"run-history.unreadable-{stamp}.json");
            for (var n = 2; File.Exists(target); n++)
                target = Path.Combine(dir, $"run-history.unreadable-{stamp}-{n}.json");
            File.Copy(_path, target, overwrite: false);
            return $"The old file was kept as {target}.";
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return $"The old file could not be copied aside ({ex.Message}) and will be replaced on the next save.";
        }
    }

    /// <summary>The settings that change memory use; used to decide whether a measurement still applies.</summary>
    /// <param name="activeGpus">GPUs the run spreads over (<see cref="GpuPlan.ActiveCount"/>). Each GPU
    /// adds its own CUDA context and buffers, so the same profile measured on one card isn't reused for
    /// a machine where it spreads over two. Only appended above one, so single-GPU measurements stay valid.</param>
    public static string SignatureFor(Models.ModelConfig cfg, int activeGpus = 1)
    {
        var sig = string.Join('|', cfg.FileName, cfg.ContextSize, cfg.GpuLayers, cfg.CacheTypeK, cfg.CacheTypeV,
                              cfg.NCpuMoe, cfg.Parallel, cfg.UBatchSize, cfg.BatchSize, cfg.SpeculativeEnabled, cfg.SpecType,
                              // -ot overrides and --mmproj in extra args change VRAM use too.
                              cfg.ExtraArgs?.Trim() ?? string.Empty);

        // Flash attention off needs bigger compute buffers, and a split (non-unified) KV cache with
        // several slots is sized differently. Only appended when off (both default on), so existing
        // measurements of default profiles stay valid. Threads, --cache-reuse, --perf and --jinja
        // don't change GPU memory and are deliberately not part of the signature.
        if (!cfg.FlashAttention) sig += "|no-fa";
        if (!cfg.KvUnified) sig += "|kv-split";

        // Which GPUs and how the model is split change the total too (each GPU has its own
        // buffers). Only appended when set, so single-GPU profiles keep their measurements.
        var hasGpuSettings = !string.IsNullOrWhiteSpace(cfg.GpuDevices) || !string.IsNullOrWhiteSpace(cfg.SplitMode)
                             || !string.IsNullOrWhiteSpace(cfg.TensorSplit) || cfg.MainGpu >= 0;
        if (hasGpuSettings)
            sig = string.Join('|', sig, "gpu", cfg.GpuDevices?.Trim(), cfg.SplitMode?.Trim(), cfg.TensorSplit?.Trim(), cfg.MainGpu);
        return activeGpus > 1
            ? sig + "|gpus=" + activeGpus.ToString(System.Globalization.CultureInfo.InvariantCulture)
            : sig;
    }
}
