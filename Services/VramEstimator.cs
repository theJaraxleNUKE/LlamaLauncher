using System;
using System.Text.RegularExpressions;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>An estimate of how much GPU memory a profile needs, split for the fit bar.</summary>
/// <param name="WeightsGb">Model weights placed on the GPU.</param>
/// <param name="KvGb">KV cache for the profile's context size and cache types. 0 when unknown.</param>
/// <param name="OverheadGb">Compute buffers and CUDA context.</param>
/// <param name="KvKnown">False when the GGUF header could not be read, so KV is missing.</param>
/// <param name="Measured">True when the total comes from a real run, not the estimate.</param>
/// <param name="GpuCount">GPUs the model is spread over; each carries its own share of <paramref name="OverheadGb"/>.</param>
/// <param name="ComputeGb">The compute-buffer part of <paramref name="OverheadGb"/>, summed over the GPUs (the rest is CUDA
/// context); 0 when unknown.</param>
/// <param name="OpOffloadGb">The part of <paramref name="ComputeGb"/> that holds GPU copies of looped layers kept on the CPU
/// (llama.cpp's op offload); 0 with <c>--no-op-offload</c> or when no looped layer is on the CPU.</param>
public sealed record VramEstimate(double WeightsGb, double KvGb, double OverheadGb, bool KvKnown, bool Measured = false, int GpuCount = 1,
                                  double ComputeGb = 0, double OpOffloadGb = 0)
{
    public double TotalGb => WeightsGb + KvGb + OverheadGb;

    /// <summary>Compute buffers and CUDA context on each GPU.</summary>
    public double OverheadPerGpuGb => OverheadGb / Math.Max(1, GpuCount);
}

/// <summary>
/// Estimates a profile's GPU memory from the GGUF's tensor sizes (minus whatever the
/// profile keeps in system RAM), its attention shape and its context. It is
/// a planning aid, not a guarantee: llama.cpp's buffers vary by build, batch size and
/// model, so the Garage labels it as an estimate until the profile has actually run.
/// </summary>
/// <remarks>
/// The compute buffer is modelled on llama-server logs of Inkling 2 Mini (q4_0 cache, -ub 256): it
/// grows with the context (906 MiB at 128K, 2,666 MiB at 448K, 3,018 MiB at 512K), at a rate of one
/// layer's K+V in f16 plus the attention masks per token. <see cref="ComputeBytes"/> matches those
/// three readings to within 1%. Looped layers whose weights stay on the CPU are copied into the
/// compute buffer for prompt processing unless <c>--no-op-offload</c> is set (the same logs show
/// moving them to the CPU saves no VRAM without it), so they are counted there.
/// With several GPUs (layer split) every GPU has a compute buffer of its own, and the part that grows with
/// the context repeats on each, so the compute buffer is counted once per GPU. The op-offload copies are
/// counted once: each looped layer is copied to the one GPU that runs it.
/// </remarks>
public static class VramEstimator
{
    private const double Gb = 1024d * 1024 * 1024;

    /// <summary>CUDA context and driver state llama-server takes on each GPU, in GB.</summary>
    public const double CudaContextGb = 0.35;

    /// <summary>Compute buffer that doesn't depend on the context, per 512 tokens of -ub, in GB.</summary>
    public const double ComputeBaseGbPer512 = 0.4;

    /// <summary>Allowance on the context-dependent part of the compute buffer (temporary tensors around attention).</summary>
    public const double ContextComputeFactor = 1.1;

    /// <param name="gpuCount">GPUs the model is spread over. Each one has its own CUDA context
    /// and compute buffers, so the overhead is counted once per GPU.</param>
    /// <param name="computeScale">Correction for this model file learned from llama-server's own memory
    /// report on an earlier run (1 = none). Multiplies the compute buffer only.</param>
    public static VramEstimate Estimate(ModelConfig cfg, GgufInfo? info, long fileBytes, int gpuCount = 1, double computeScale = 1)
    {
        gpuCount = Math.Max(1, gpuCount);
        computeScale = double.IsFinite(computeScale) && computeScale > 0 ? computeScale : 1;
        var weights = fileBytes / Gb;
        long loopedOnCpuBytes = 0;

        if (info is not null)
        {
            var placement = TensorPlacement.For(cfg);

            if (info.Tensors is { Count: > 0 } tensors)
            {
                // Exact: add up the tensors llama.cpp puts on the GPU. -ngl N offloads the last
                // N repeating layers (blk.i with i >= BlockCount - N) and, once N > BlockCount,
                // the output layer too; --n-cpu-moe, --cpu-moe and -ot/--override-tensor then
                // pin tensors back to the CPU (the input embeddings always stay there). The
                // tensor table already reflects -ngl this way, so no further scaling is applied.
                var ngl = Math.Max(0, cfg.GpuLayers);
                var firstGpuLayer = Math.Max(info.BlockCount - ngl, 0);
                var outputOnGpu = ngl > info.BlockCount;

                long gpuBytes = 0;
                foreach (var t in tensors)
                {
                    var layer = LayerOf(t.Name);
                    var onGpu = !placement.IsOnCpu(t.Name) && (layer >= 0 ? layer >= firstGpuLayer : outputOnGpu);
                    if (onGpu) gpuBytes += t.Bytes;
                    else if (layer >= 0 && info.Passes(layer) > 1) loopedOnCpuBytes += t.Bytes;
                }
                weights = gpuBytes / Gb;
            }
            else
            {
                if (placement.HasRules && info.IsMoe)
                {
                    // No tensor table: expert tensors are most of an MoE file, so each layer
                    // whose experts are on the CPU moves its share off the GPU.
                    var cpuLayers = 0;
                    for (var l = 0; l < info.BlockCount; l++)
                        if (placement.ExpertsOnCpu(l)) cpuLayers++;
                    weights *= 1 - Math.Clamp(cpuLayers / (double)info.BlockCount, 0, 1) * 0.9;
                }

                // -ngl counts the output layer too, so N+1 or more puts everything on the GPU.
                var onGpu = Math.Clamp(cfg.GpuLayers / (double)(info.BlockCount + 1), 0, 1);
                weights *= onGpu;
            }
        }
        else if (cfg.GpuLayers <= 0)
        {
            weights = 0;
        }

        var ubatch = cfg.UBatchSize > 0 ? cfg.UBatchSize : 512;

        if (info is null)
        {
            var legacy = (CudaContextGb + 0.25 * (ubatch / 512d)) * gpuCount;
            return new VramEstimate(weights, 0, legacy, KvKnown: false, GpuCount: gpuCount);
        }

        var ctx = Math.Max(cfg.ContextSize, 0);
        var gpuShare = GpuLayerShare(cfg.GpuLayers, info.BlockCount);
        var kv = KvBytes(info, ctx, cfg.CacheTypeK, cfg.CacheTypeV, ubatch, gpuShare) / Gb;

        var opOffload = HasNoOpOffload(cfg.ExtraArgs) ? 0 : loopedOnCpuBytes / Gb;
        var compute = ComputeBytes(info, ctx, ubatch, cfg.FlashAttention, gpuShare, computeScale) / Gb * gpuCount + opOffload;

        return new VramEstimate(weights, kv, CudaContextGb * gpuCount + compute, KvKnown: true, GpuCount: gpuCount,
                                ComputeGb: compute, OpOffloadGb: opOffload);
    }

    /// <summary>Share of the repeating layers -ngl puts on the GPU (their KV cache goes with them).</summary>
    public static double GpuLayerShare(int gpuLayers, int blockCount)
        => blockCount <= 0 ? 0 : Math.Clamp(gpuLayers / (double)blockCount, 0, 1);

    /// <summary>
    /// KV cache in bytes for <paramref name="contextSize"/> tokens: every full-attention layer keeps the whole
    /// context, sliding-window layers keep their window plus one micro-batch. <paramref name="gpuShare"/> is the
    /// share of layers on the GPU; the rest of the cache stays in system RAM.
    /// </summary>
    public static double KvBytes(GgufInfo info, int contextSize, string? cacheTypeK, string? cacheTypeV, int ubatch, double gpuShare)
    {
        var ctx = Math.Max(contextSize, 0);
        var kBytes = BytesPerElement(cacheTypeK);
        var vBytes = BytesPerElement(cacheTypeV);
        var full = (double)ctx * (info.KeyElementsPerToken * kBytes + info.ValueElementsPerToken * vBytes);
        var swaTokens = info.SlidingWindow > 0 ? Math.Min(ctx, info.SlidingWindow + Math.Max(1, ubatch)) : ctx;
        var swa = (double)swaTokens * (info.SwaKeyElementsPerToken * kBytes + info.SwaValueElementsPerToken * vBytes);
        return (full + swa) * Math.Clamp(gpuShare, 0, 1);
    }

    /// <summary>
    /// llama.cpp's compute buffer in bytes, without op-offload copies: a part that scales with -ub, plus a part
    /// that scales with the context (one layer's K+V in f16 and the attention masks per token; the full
    /// attention matrix as well when flash attention is off). <paramref name="scale"/> is a per-model
    /// correction learned from an earlier run.
    /// </summary>
    public static double ComputeBytes(GgufInfo info, int contextSize, int ubatch, bool flashAttention, double gpuShare, double scale = 1)
    {
        var ub = Math.Max(1, ubatch);
        var baseBytes = ComputeBaseGbPer512 * Gb * ub / 512d;
        if (gpuShare <= 0) return baseBytes * scale;

        var masks = info.SlidingWindow > 0 ? 2 : 1;
        var perToken = info.MaxLayerKvElements * 2d + ub * 2d * masks;
        if (!flashAttention) perToken += ub * 4d * Math.Max(1, info.HeadCount);
        return (baseBytes + ContextComputeFactor * Math.Max(contextSize, 0) * perToken) * scale;
    }

    /// <summary>True when the extra arguments turn off llama.cpp's op offload (<c>--no-op-offload</c>).</summary>
    public static bool HasNoOpOffload(string? extraArgs)
    {
        foreach (var token in ExtraArgs.Tokenize(extraArgs))
            if (string.Equals(token, "--no-op-offload", StringComparison.Ordinal)) return true;
        return false;
    }

    /// <summary>The repeating-layer index of a GGUF tensor ("blk.12.attn_q.weight" gives 12), or -1 for other tensors.</summary>
    public static int LayerOf(string tensorName)
    {
        const string prefix = "blk.";
        if (!tensorName.StartsWith(prefix, StringComparison.Ordinal)) return -1;
        var end = tensorName.IndexOf('.', prefix.Length);
        if (end <= prefix.Length) return -1;
        return int.TryParse(tensorName.AsSpan(prefix.Length, end - prefix.Length),
            System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var layer)
            ? layer
            : -1;
    }

    /// <summary>
    /// Bytes per cached element for a llama.cpp KV cache type (ggml block size / elements per
    /// block). Covers the types mainline llama.cpp accepts for --cache-type-k/v plus the other
    /// ggml block types forks expose. An unknown name (a fork's own type) is counted as f16, a
    /// deliberate over-estimate: better a "Tight" bar than an out-of-memory load.
    /// </summary>
    public static double BytesPerElement(string? cacheType) => (cacheType ?? string.Empty).Trim().ToLowerInvariant() switch
    {
        "f32" => 4,
        "f16" or "bf16" or "" => 2,
        "q8_0" => 34 / 32d,
        "q8_1" => 36 / 32d,
        "q5_1" => 24 / 32d,
        "q5_0" => 22 / 32d,
        "q4_1" => 20 / 32d,
        "q4_0" or "iq4_nl" => 18 / 32d,
        "q8_k" => 292 / 256d,
        "q6_k" => 210 / 256d,
        "q5_k" => 176 / 256d,
        "q4_k" => 144 / 256d,
        "q3_k" => 110 / 256d,
        "q2_k" => 84 / 256d,
        "iq4_xs" => 136 / 256d,
        _ => 2
    };
}

/// <summary>Display helpers that read a model's family and quantisation from its file name.</summary>
public static class ModelNaming
{
    private static readonly Regex QuantPattern = new(
        @"(?<![A-Za-z0-9])(?:UD-)?((?:I?Q\d(?:_[A-Z0-9]+)*)|MXFP4(?:_MOE)?|BF16|F16|F32)(?![A-Za-z0-9])",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>"IQ3_XXS", "Q4_K_M", "MXFP4"... or an empty string.</summary>
    public static string Quant(string fileName)
    {
        var stem = System.IO.Path.GetFileNameWithoutExtension(fileName);
        var matches = QuantPattern.Matches(stem);
        return matches.Count == 0 ? string.Empty : matches[^1].Groups[1].Value.ToUpperInvariant();
    }

    /// <summary>"Qwen", "Gemma", "gpt-oss", "Devstral"... from the start of the file name.</summary>
    public static string Family(string fileName)
    {
        var stem = System.IO.Path.GetFileNameWithoutExtension(fileName);
        if (stem.StartsWith("gpt-oss", StringComparison.OrdinalIgnoreCase)) return "gpt-oss";

        var end = 0;
        while (end < stem.Length && char.IsLetter(stem[end])) end++;
        var word = end == 0 ? stem : stem[..end];
        if (word.Length == 0) return "Model";
        return char.ToUpperInvariant(word[0]) + word[1..];
    }

    /// <summary>"1M", "512K", "128K", "32K"... for a context size in tokens.</summary>
    public static string ContextLabel(int tokens)
    {
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        if (tokens <= 0) return "default ctx";
        if (tokens % 1024 == 0)
        {
            var k = tokens / 1024;
            // 1048576 is "1M", 1572864 "1.5M"; 1280K and other odd multiples stay in K.
            if (k >= 1024 && k % 512 == 0) return (k / 1024d).ToString("0.#", ci) + "M";
            return k.ToString(ci) + "K";
        }
        if (tokens >= 1_000_000) return (tokens / 1_000_000d).ToString("0.#", ci) + "M";
        return tokens >= 10000 ? (tokens / 1000d).ToString("0.#", ci) + "K" : tokens.ToString(ci);
    }

    /// <summary>
    /// A warning when <paramref name="contextSize"/> is past the context the model was trained on
    /// (<paramref name="trainedContext"/>, from the GGUF header), otherwise an empty string.
    /// llama-server still starts, but without RoPE/YaRN scaling the model degrades past that point.
    /// No warning when <paramref name="extraArgs"/> already sets RoPE scaling.
    /// </summary>
    public static string ContextBeyondTrainingWarning(int contextSize, int trainedContext, string? extraArgs = null)
    {
        if (contextSize <= 0 || trainedContext <= 0 || contextSize <= trainedContext) return string.Empty;
        if (!string.IsNullOrEmpty(extraArgs)
            && (extraArgs.Contains("--rope-scal", StringComparison.OrdinalIgnoreCase)
                || extraArgs.Contains("--yarn-", StringComparison.OrdinalIgnoreCase)))
            return string.Empty;
        var ci = System.Globalization.CultureInfo.InvariantCulture;
        var factor = Math.Ceiling(contextSize * 100d / trainedContext) / 100d;
        return $"{ContextLabel(contextSize)} is past this model's trained {ContextLabel(trainedContext)} context. " +
               $"Add RoPE scaling in Extra args (--rope-scaling yarn --rope-scale {factor.ToString("0.##", ci)} " +
               $"--yarn-orig-ctx {trainedContext.ToString(ci)}) or expect quality to drop past {ContextLabel(trainedContext)}.";
    }
}
