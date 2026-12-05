using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.RegularExpressions;

namespace LlamaLauncher.Services;

/// <summary>One GPU's row of llama.cpp's memory breakdown, in MiB.</summary>
public sealed record DeviceMemory(string Device, double TotalMiB, double FreeMiB, double ModelMiB, double ContextMiB, double ComputeMiB)
{
    public double SelfMiB => ModelMiB + ContextMiB + ComputeMiB;
}

/// <summary>What llama.cpp itself reported about a load: its projection and/or its per-GPU breakdown.</summary>
/// <param name="Devices">The GPU rows of the latest memory breakdown table (host rows left out); empty when none was printed.</param>
/// <param name="ProjectedMiB">"projected to use X MiB of device memory", or null.</param>
/// <param name="FreeMiB">"... vs. Y MiB of free device memory", or null.</param>
public sealed record LlamaMemoryReport(IReadOnlyList<DeviceMemory> Devices, double? ProjectedMiB, double? FreeMiB)
{
    public double ModelMiB => Devices.Sum(d => d.ModelMiB);
    public double ContextMiB => Devices.Sum(d => d.ContextMiB);
    public double ComputeMiB => Devices.Sum(d => d.ComputeMiB);
    public bool HasBreakdown => Devices.Count > 0;
}

/// <summary>
/// Picks llama.cpp's own memory figures out of llama-server (or llama-fit-params) output:
/// <list type="bullet">
/// <item><c>common_params_fit_impl: projected to use 9950 MiB of device memory vs. 11000 MiB of free device memory</c></item>
/// <item>the memory breakdown table, one row per device:
/// <c>|   - CUDA0 (RTX 5070) | 12227 = 1050 + (9950 = 7889 + 1152 + 909) + 227 |</c>
/// (total = free + (self = model + context + compute) + unaccounted).</item>
/// </list>
/// Feed it every line; <see cref="Latest"/> holds the newest complete report.
/// </summary>
public sealed class LlamaMemoryLog
{
    private static readonly Regex Projected = new(
        @"projected to use\s+(?<used>\d+)\s*MiB of device memory vs\.?\s+(?<free>\d+)\s*MiB of free device memory",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static readonly Regex Row = new(
        @"\|\s*-\s*(?<dev>[A-Za-z_]+\d+)\b[^|]*\|\s*(?<total>\d+)\s*=\s*(?<free>\d+)\s*\+\s*\(\s*(?<self>\d+)\s*=\s*(?<model>\d+)\s*\+\s*(?<ctx>\d+)\s*\+\s*(?<compute>\d+)\s*\)",
        RegexOptions.Compiled);

    private readonly List<DeviceMemory> _pending = new();
    private double? _projected;
    private double? _free;
    private bool _inTable;

    /// <summary>The newest report, or null before llama.cpp printed one.</summary>
    public LlamaMemoryReport? Latest { get; private set; }

    /// <summary>Raised when <see cref="Latest"/> changes.</summary>
    public event Action<LlamaMemoryReport>? Reported;

    public void Reset()
    {
        _pending.Clear();
        _projected = null;
        _free = null;
        _inTable = false;
        Latest = null;
    }

    /// <summary>Feeds one line of output.</summary>
    public void Feed(string line)
    {
        if (string.IsNullOrEmpty(line)) return;

        var p = Projected.Match(line);
        if (p.Success)
        {
            // The first projection is for the settings as given; later ones are llama.cpp's own adjustments.
            if (_projected is null)
            {
                _projected = Num(p.Groups["used"].Value);
                _free = Num(p.Groups["free"].Value);
                Publish(Latest?.Devices ?? Array.Empty<DeviceMemory>());
            }
            return;
        }

        if (line.Contains("memory breakdown [MiB]", StringComparison.Ordinal))
        {
            _pending.Clear();
            _inTable = true;
            return;
        }

        if (!_inTable) return;

        var r = Row.Match(line);
        if (r.Success)
        {
            _pending.Add(new DeviceMemory(r.Groups["dev"].Value, Num(r.Groups["total"].Value), Num(r.Groups["free"].Value),
                Num(r.Groups["model"].Value), Num(r.Groups["ctx"].Value), Num(r.Groups["compute"].Value)));
            return;
        }

        // Host rows ("|   - Host | 466 = 466 + 0 + 0 |") belong to the table but aren't GPUs.
        if (line.Contains("|", StringComparison.Ordinal) && line.Contains("- ", StringComparison.Ordinal)) return;

        _inTable = false;
        if (_pending.Count > 0)
        {
            Publish(_pending.ToList());
            _pending.Clear();
        }
    }

    /// <summary>Ends a table that was the last thing printed.</summary>
    public void Flush()
    {
        if (_inTable && _pending.Count > 0) Publish(_pending.ToList());
        _pending.Clear();
        _inTable = false;
    }

    private void Publish(IReadOnlyList<DeviceMemory> devices)
    {
        Latest = new LlamaMemoryReport(devices, _projected, _free);
        Reported?.Invoke(Latest);
    }

    private static double Num(string s) => double.Parse(s, NumberStyles.Integer, CultureInfo.InvariantCulture);

    /// <summary>Parses a whole block of output at once.</summary>
    public static LlamaMemoryReport? Parse(string output)
    {
        var log = new LlamaMemoryLog();
        foreach (var line in (output ?? string.Empty).Split('\n')) log.Feed(line.TrimEnd('\r'));
        log.Flush();
        return log.Latest;
    }
}
