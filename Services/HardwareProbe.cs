using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using System.Threading;

namespace LlamaLauncher.Services;

/// <summary>What auto-tune knows about the machine.</summary>
/// <param name="Gpus">The GPUs in nvidia-smi order, with the memory other programs already use (<see cref="RigGpu.ReservedGb"/>).</param>
/// <param name="PerformanceCores">Physical performance cores (P-cores on hybrid Intel CPUs, every core elsewhere).
/// llama.cpp waits for its slowest thread, so this is the thread count for the CPU-side work.</param>
/// <param name="LogicalProcessors">Logical processors (hardware threads) in all.</param>
/// <param name="SystemRamGb">Physical memory in GB; caps how much of the model can be kept in system RAM.</param>
/// <param name="LlamaBuild">llama.cpp build number from <c>llama-server --version</c> ("8064"), or empty when unknown.</param>
/// <param name="ReserveAssumed">True when GPU memory used by other programs couldn't be read (no nvidia-smi), so
/// auto-tune assumed a typical desktop's share on the first GPU.</param>
public sealed record HardwareProfile(
    IReadOnlyList<RigGpu> Gpus,
    int PerformanceCores,
    int LogicalProcessors,
    double SystemRamGb,
    string LlamaBuild = "",
    bool ReserveAssumed = false)
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>
    /// The hardware a profile was tuned for, as stored in <see cref="Models.ModelConfig.TunedFor"/>:
    /// the cards and their memory, rounded to whole GB so driver-to-driver differences don't count.
    /// A different value means the profile should be tuned again.
    /// </summary>
    public string Signature => string.Join(" + ", Gpus
        .GroupBy(g => (Name: g.Name.Trim(), Gb: Math.Round(g.MemoryGb)))
        .Select(grp => (grp.Count() > 1 ? grp.Count().ToString(Ci) + "x " : string.Empty)
                       + grp.Key.Name + " " + grp.Key.Gb.ToString("0", Ci) + " GB"));

    /// <summary>"RTX 5070 · 11.1 GB free · 8 P-cores · 32 GB RAM · llama.cpp b8064".</summary>
    public string Describe()
    {
        var parts = new List<string>();
        if (Gpus.Count > 0)
        {
            parts.Add(Signature);
            parts.Add(Gpus.Sum(g => g.AvailableGb).ToString("0.0", Ci) + " GB free" + (ReserveAssumed ? " (assumed)" : string.Empty));
        }
        else
        {
            parts.Add("no GPU found");
        }
        parts.Add(PerformanceCores.ToString(Ci) + (PerformanceCores == 1 ? " core" : " cores") + " for llama.cpp");
        if (SystemRamGb > 0) parts.Add(SystemRamGb.ToString("0", Ci) + " GB RAM");
        if (LlamaBuild.Length > 0) parts.Add("llama.cpp b" + LlamaBuild);
        return string.Join(" · ", parts);
    }
}

/// <summary>Reads the CPU, RAM and llama.cpp build for <see cref="HardwareProfile"/>. Never throws.</summary>
public static class HardwareProbe
{
    /// <summary>Memory Windows and the desktop typically take on the card driving the display, when it can't be read.</summary>
    public const double AssumedDesktopReserveGb = 1.2;

    private static readonly ConcurrentDictionary<string, Lazy<string>> BuildCache = new(StringComparer.OrdinalIgnoreCase);
    private static readonly Regex VersionLine = new(@"version:\s*(\d+)", RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static int? _cores;

    /// <summary>
    /// Builds the profile for <paramref name="gpus"/>. When <paramref name="reserveKnown"/> is false (nvidia-smi
    /// isn't reporting, so the cards come from Setup's list), a typical desktop's share is assumed on the first GPU.
    /// </summary>
    public static HardwareProfile Detect(IReadOnlyList<RigGpu> gpus, bool reserveKnown, string? serverPath)
    {
        var list = gpus.ToList();
        var assumed = false;
        if (!reserveKnown && list.Count > 0 && list[0].ReservedGb <= 0)
        {
            list[0] = list[0] with { ReservedGb = Math.Min(AssumedDesktopReserveGb, list[0].MemoryGb * 0.15) };
            assumed = true;
        }

        return new HardwareProfile(list, PerformanceCores(), Environment.ProcessorCount, SystemRamGb(),
                                   LlamaBuild(serverPath), assumed);
    }

    /// <summary>Physical memory in GB (what .NET reports as available to the process), or 0 when unknown.</summary>
    public static double SystemRamGb()
    {
        try
        {
            var bytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            return bytes > 0 ? bytes / (1024d * 1024 * 1024) : 0;
        }
        catch (Exception)
        {
            return 0;
        }
    }

    /// <summary>
    /// Physical performance cores: on hybrid Intel CPUs only the P-cores (Windows: the cores in the highest
    /// efficiency class; Linux: the cores listed in /sys/devices/cpu_core/cpus), elsewhere every physical
    /// core. Falls back to half the logical processors. Cached after the first call.
    /// </summary>
    public static int PerformanceCores()
    {
        if (_cores is int cached) return cached;
        int? found = null;
        try
        {
            if (OperatingSystem.IsWindows()) found = WindowsPerformanceCores();
            else if (OperatingSystem.IsLinux()) found = LinuxPerformanceCores("/sys/devices");
        }
        catch (Exception)
        {
            found = null;
        }
        var cores = found is > 0 ? found.Value : Math.Max(1, Environment.ProcessorCount / 2);
        _cores = cores;
        return cores;
    }

    // ---- Linux ---------------------------------------------------------------------------------

    /// <summary>Counts performance cores from a sysfs tree rooted at <paramref name="devicesRoot"/> (/sys/devices). Testable.</summary>
    internal static int? LinuxPerformanceCores(string devicesRoot)
    {
        var cpuRoot = Path.Combine(devicesRoot, "system", "cpu");
        if (!Directory.Exists(cpuRoot)) return null;

        IEnumerable<int> logical;
        var hybridList = Path.Combine(devicesRoot, "cpu_core", "cpus");
        if (File.Exists(hybridList))
        {
            logical = ParseCpuList(File.ReadAllText(hybridList));
        }
        else
        {
            logical = Directory.EnumerateDirectories(cpuRoot, "cpu*")
                .Select(d => Path.GetFileName(d)[3..])
                .Where(n => n.Length > 0 && n.All(char.IsDigit))
                .Select(n => int.Parse(n, Ci));
        }

        var cores = new HashSet<string>(StringComparer.Ordinal);
        foreach (var id in logical)
        {
            var topology = Path.Combine(cpuRoot, "cpu" + id.ToString(Ci), "topology");
            var siblings = ReadFirst(Path.Combine(topology, "core_cpus_list"), Path.Combine(topology, "thread_siblings_list"));
            var package = ReadFirst(Path.Combine(topology, "physical_package_id")) ?? "0";
            cores.Add(package + ":" + (siblings ?? id.ToString(Ci)));
        }
        return cores.Count > 0 ? cores.Count : null;
    }

    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    private static string? ReadFirst(params string[] paths)
    {
        foreach (var p in paths)
        {
            try
            {
                if (File.Exists(p)) return File.ReadAllText(p).Trim();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // try the next one
            }
        }
        return null;
    }

    /// <summary>Parses a kernel CPU list such as "0-15" or "0-7,16,18-19".</summary>
    internal static IEnumerable<int> ParseCpuList(string text)
    {
        var result = new SortedSet<int>();
        foreach (var part in text.Trim().Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var dash = part.IndexOf('-');
            if (dash < 0)
            {
                if (int.TryParse(part, NumberStyles.None, Ci, out var single)) result.Add(single);
                continue;
            }
            if (int.TryParse(part[..dash], NumberStyles.None, Ci, out var lo)
                && int.TryParse(part[(dash + 1)..], NumberStyles.None, Ci, out var hi) && hi >= lo && hi - lo < 4096)
                for (var i = lo; i <= hi; i++) result.Add(i);
        }
        return result;
    }

    // ---- Windows -------------------------------------------------------------------------------

    private const int RelationProcessorCore = 0;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformationEx(int relationshipType, IntPtr buffer, ref uint returnedLength);

    /// <summary>
    /// Cores in the highest efficiency class from GetLogicalProcessorInformationEx(RelationProcessorCore).
    /// Each record is SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (4 bytes), Size (4), then
    /// PROCESSOR_RELATIONSHIP with Flags at offset 8 and EfficiencyClass at offset 9. On CPUs that aren't
    /// hybrid every core is class 0, so every core counts.
    /// </summary>
    private static int? WindowsPerformanceCores()
    {
        uint length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, IntPtr.Zero, ref length);
        if (length == 0 || length > 16 * 1024 * 1024) return null;

        var buffer = Marshal.AllocHGlobal((int)length);
        try
        {
            if (!GetLogicalProcessorInformationEx(RelationProcessorCore, buffer, ref length)) return null;
            var classes = new List<byte>();
            var offset = 0;
            while (offset + 10 <= length)
            {
                var size = Marshal.ReadInt32(buffer, offset + 4);
                if (size <= 0) break;
                if (Marshal.ReadInt32(buffer, offset) == RelationProcessorCore)
                    classes.Add(Marshal.ReadByte(buffer, offset + 9));
                offset += size;
            }
            if (classes.Count == 0) return null;
            var top = classes.Max();
            return classes.Count(c => c == top);
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    // ---- llama.cpp build -----------------------------------------------------------------------

    /// <summary>
    /// The build number from <c>llama-server --version</c> ("version: 8064 (1a2b3c4)"), cached per path, or
    /// empty when it can't be read. Starts a short-lived process the first time; call it off the UI thread.
    /// </summary>
    public static string LlamaBuild(string? serverPath)
    {
        if (string.IsNullOrWhiteSpace(serverPath) || !File.Exists(serverPath)) return string.Empty;
        return BuildCache.GetOrAdd(serverPath, p => new Lazy<string>(() => ReadBuild(p), LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    /// <summary>Picks the build number out of <c>--version</c> output, or empty.</summary>
    internal static string ParseBuild(string output)
    {
        var m = VersionLine.Match(output ?? string.Empty);
        return m.Success ? m.Groups[1].Value : string.Empty;
    }

    private static string ReadBuild(string serverPath)
    {
        try
        {
            var psi = new ProcessStartInfo(serverPath)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                WorkingDirectory = Path.GetDirectoryName(serverPath) ?? string.Empty
            };
            psi.ArgumentList.Add("--version");
            using var proc = Process.Start(psi);
            if (proc is null) return string.Empty;
            var stdout = proc.StandardOutput.ReadToEndAsync();
            var stderr = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(10_000))
            {
                try { proc.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                return string.Empty;
            }
            return ParseBuild(stdout.Result + "\n" + stderr.Result);
        }
        catch (Exception)
        {
            return string.Empty;
        }
    }
}
