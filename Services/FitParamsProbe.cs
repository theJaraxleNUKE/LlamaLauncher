using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>The answer from <c>llama-fit-params</c> for one profile.</summary>
/// <param name="Ran">True when the tool ran and printed its projection.</param>
/// <param name="ProjectedMiB">Device memory llama.cpp projects for the profile.</param>
/// <param name="FreeMiB">Free device memory llama.cpp found.</param>
/// <param name="Message">One line for the user: the result, or why there isn't one.</param>
public sealed record FitCheck(bool Ran, double ProjectedMiB, double FreeMiB, string Message)
{
    /// <summary>The spare memory below which a profile is too tight to rely on.</summary>
    public const double MinSpareMiB = 400;

    public double SpareMiB => FreeMiB - ProjectedMiB;

    /// <summary>True when llama.cpp's own projection leaves enough free.</summary>
    public bool Fits => Ran && SpareMiB >= MinSpareMiB;

    public static FitCheck NotRun(string why) => new(false, 0, 0, why);
}

/// <summary>
/// Asks llama.cpp itself how much memory a profile needs, with the <c>llama-fit-params</c> tool that ships next
/// to llama-server. It reads the model's metadata and the GPUs' free memory without loading any weights, so it
/// takes about a second. Only the options that change memory use are passed (llama-fit-params refuses
/// server-only ones such as --port), plus <c>-lv 4</c>, without which it prints only errors.
/// </summary>
public static class FitParamsProbe
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>The llama-fit-params next to <paramref name="serverPath"/>, or null when the build doesn't include it.</summary>
    public static string? FindTool(string? serverPath)
    {
        if (string.IsNullOrWhiteSpace(serverPath)) return null;
        try
        {
            var dir = Path.GetDirectoryName(serverPath);
            if (string.IsNullOrEmpty(dir)) return null;
            var ext = Path.GetExtension(serverPath);
            foreach (var name in new[] { "llama-fit-params" + ext, "llama-fit-params" })
            {
                var candidate = Path.Combine(dir, name);
                if (File.Exists(candidate)) return candidate;
            }
        }
        catch (Exception ex) when (ex is ArgumentException or IOException)
        {
            // fall through
        }
        return null;
    }

    /// <summary>The memory-relevant options of <paramref name="cfg"/> as llama-fit-params arguments.</summary>
    public static IReadOnlyList<string> BuildArguments(ModelConfig cfg, string modelsFolder, IReadOnlyList<RigGpu>? rig = null)
    {
        var args = new List<string>
        {
            "--model", Path.Combine(modelsFolder, cfg.FileName),
            "-ngl", cfg.GpuLayers.ToString(Ci),
            "-c", cfg.ContextSize.ToString(Ci),
            "-fa", cfg.FlashAttention ? "on" : "off"
        };
        if (!string.IsNullOrWhiteSpace(cfg.CacheTypeK)) args.AddRange(new[] { "--cache-type-k", cfg.CacheTypeK.Trim() });
        if (!string.IsNullOrWhiteSpace(cfg.CacheTypeV)) args.AddRange(new[] { "--cache-type-v", cfg.CacheTypeV.Trim() });
        if (cfg.BatchSize > 0) args.AddRange(new[] { "-b", cfg.BatchSize.ToString(Ci) });
        if (cfg.UBatchSize > 0) args.AddRange(new[] { "-ub", cfg.UBatchSize.ToString(Ci) });
        if (cfg.NCpuMoe > 0) args.AddRange(new[] { "--n-cpu-moe", cfg.NCpuMoe.ToString(Ci) });

        var split = LlamaServerLauncher.GpuSplitFor(cfg, rig);
        if (split.Mode is not null) args.AddRange(new[] { "-sm", split.Mode });
        if (split.TensorSplit is not null) args.AddRange(new[] { "-ts", split.TensorSplit });
        if (split.MainGpuPosition is int main) args.AddRange(new[] { "-mg", main.ToString(Ci) });

        // From the extra arguments, only the placement options.
        var tokens = ExtraArgs.Tokenize(ExtraArgs.Expand(cfg.ExtraArgs, modelsFolder));
        for (var i = 0; i < tokens.Count; i++)
        {
            var tok = tokens[i];
            var eq = tok.StartsWith("--", StringComparison.Ordinal) ? tok.IndexOf('=') : -1;
            var name = eq > 0 ? tok[..eq] : tok;
            switch (name)
            {
                case "-ot" or "--override-tensor" or "-ncmoe" or "--n-cpu-moe":
                    if (eq > 0) args.AddRange(new[] { name, tok[(eq + 1)..] });
                    else if (i + 1 < tokens.Count) args.AddRange(new[] { name, tokens[++i] });
                    break;
                case "-cmoe" or "--cpu-moe" or "--no-op-offload":
                    args.Add(name);
                    break;
            }
        }

        args.AddRange(new[] { "-lv", "4" });
        return args;
    }

    /// <summary>Reads llama-fit-params output.</summary>
    public static FitCheck Parse(string output)
    {
        var report = LlamaMemoryLog.Parse(output);
        if (report?.ProjectedMiB is double projected && report.FreeMiB is double free)
        {
            var spare = free - projected;
            var message = string.Format(Ci,
                "llama.cpp projects {0:0} MiB of {1:0} MiB free: {2}",
                projected, free,
                spare >= FitCheck.MinSpareMiB ? $"{spare:0} MiB spare." : spare >= 0 ? $"only {spare:0} MiB spare (too tight)." : $"{-spare:0} MiB over.");
            return new FitCheck(true, projected, free, message);
        }

        var error = (output ?? string.Empty).Split('\n')
            .Select(l => l.Trim())
            .FirstOrDefault(l => l.StartsWith("error", StringComparison.OrdinalIgnoreCase) || l.Contains(": error", StringComparison.OrdinalIgnoreCase)
                                 || l.Contains("invalid argument", StringComparison.OrdinalIgnoreCase));
        return FitCheck.NotRun(error is null
            ? "llama-fit-params didn't print a memory projection."
            : "llama-fit-params: " + error);
    }

    /// <summary>
    /// Runs llama-fit-params for <paramref name="cfg"/> and parses its projection. Never throws; a tool that
    /// is missing, fails or times out gives a <see cref="FitCheck"/> with <see cref="FitCheck.Ran"/> false.
    /// </summary>
    public static async Task<FitCheck> RunAsync(string toolPath, ModelConfig cfg, string modelsFolder, IReadOnlyList<RigGpu>? rig,
                                                CancellationToken cancel = default)
    {
        try
        {
            var psi = new ProcessStartInfo(toolPath)
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                WorkingDirectory = Path.GetDirectoryName(toolPath) ?? string.Empty
            };
            foreach (var a in BuildArguments(cfg, modelsFolder, rig)) psi.ArgumentList.Add(a);
            foreach (var (key, value) in LlamaServerLauncher.BuildEnvironment(cfg, rig)) psi.Environment[key] = value;

            using var proc = Process.Start(psi);
            if (proc is null) return FitCheck.NotRun("llama-fit-params could not be started.");

            var stdout = proc.StandardOutput.ReadToEndAsync(cancel);
            var stderr = proc.StandardError.ReadToEndAsync(cancel);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel);
            timeout.CancelAfter(TimeSpan.FromSeconds(60));
            try
            {
                await proc.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                try { proc.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                return FitCheck.NotRun(cancel.IsCancellationRequested ? "Check cancelled." : "llama-fit-params did not finish within 60 s.");
            }

            return Parse(await stdout.ConfigureAwait(false) + "\n" + await stderr.ConfigureAwait(false));
        }
        catch (Exception ex)
        {
            return FitCheck.NotRun("llama-fit-params could not run: " + ex.Message);
        }
    }
}
