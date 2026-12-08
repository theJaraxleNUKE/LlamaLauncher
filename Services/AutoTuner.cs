using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>What a recommendation is optimised for.</summary>
public enum TuneGoal
{
    /// <summary>Fastest generation with at least 64K of context (or the model's trained context, if smaller).</summary>
    Fastest,

    /// <summary>The fastest layout with at least 128K of context (or the model's trained context, if smaller).</summary>
    Balanced,

    /// <summary>The most context that still runs at half the Balanced speed or better.</summary>
    LongestContext
}

/// <summary>Settings auto-tune must leave as they are.</summary>
[Flags]
public enum TuneLocks
{
    None = 0,
    Context = 1,
    CacheType = 2,
    /// <summary>GPU layers, expert placement (-ot, --n-cpu-moe), --no-op-offload and memory mapping.</summary>
    Placement = 4,
    Threads = 8,
    /// <summary>Which GPUs the profile uses and how it splits over them.</summary>
    Gpus = 16
}

/// <summary>Everything auto-tune needs for one model file.</summary>
/// <param name="Base">The profile to start from. Settings auto-tune doesn't manage (sampling, template, alias,
/// port, other extra arguments) are kept as they are.</param>
/// <param name="Info">The model's GGUF header.</param>
/// <param name="FileBytes">Size of the .gguf file.</param>
/// <param name="Hardware">The machine.</param>
/// <param name="Locks">Settings to keep.</param>
/// <param name="ComputeScale">Correction for this model's compute buffer learned from an earlier run (1 = none).</param>
/// <param name="ExtraReserveGb">Memory to keep free on top of the usual margin, e.g. after llama.cpp's own check
/// found the estimate short.</param>
public sealed record AutoTuneRequest(
    ModelConfig Base,
    GgufInfo Info,
    long FileBytes,
    HardwareProfile Hardware,
    TuneLocks Locks = TuneLocks.None,
    double ComputeScale = 1,
    double ExtraReserveGb = 0);

/// <summary>One line of a recommendation's "why": a setting, its value and the reason.</summary>
public sealed record TuneReason(string Setting, string Value, string Why);

/// <summary>A recommended profile with the numbers behind it.</summary>
/// <param name="Goal">What it is optimised for.</param>
/// <param name="Config">The tuned profile (a copy of the request's base with the managed settings changed).</param>
/// <param name="Estimate">Memory estimate for <paramref name="Config"/> (the same one the Garage shows).</param>
/// <param name="CapacityGb">Memory llama-server can use on the GPUs this profile runs on.</param>
/// <param name="RelativeSpeed">Estimated generation speed as a share of the same model fully on the GPU (0..1).</param>
/// <param name="CpuWeightsGb">Model weights kept in system RAM.</param>
/// <param name="Reasons">Why each setting has its value.</param>
public sealed record TuneCandidate(
    TuneGoal Goal,
    ModelConfig Config,
    VramEstimate Estimate,
    double CapacityGb,
    double RelativeSpeed,
    double CpuWeightsGb,
    IReadOnlyList<TuneReason> Reasons)
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>Memory left on the GPUs after the estimate.</summary>
    public double SpareGb => CapacityGb - Estimate.TotalGb;

    public string Title => Goal switch
    {
        TuneGoal.Fastest => "Fastest",
        TuneGoal.Balanced => "Balanced",
        _ => "Longest context"
    };

    /// <summary>"128K · q4_0 · 12 of 24 expert layers on GPU".</summary>
    public string Headline { get; init; } = string.Empty;

    /// <summary>"10.3 of 11.1 GB · 0.8 GB spare · ~62% of full-GPU speed".</summary>
    public string Detail => string.Format(Ci, "{0:0.0} of {1:0.0} GB · {2:0.0} GB spare · ~{3:0}% of full-GPU speed",
        Estimate.TotalGb, CapacityGb, SpareGb, RelativeSpeed * 100);

    /// <summary>The reasons as one block of text, for a tooltip.</summary>
    public string ReasonsText => string.Join("\n", Reasons.Select(r => $"{r.Setting}: {r.Value}. {r.Why}"));
}

/// <summary>The recommendations for one model, or why there are none.</summary>
public sealed record AutoTuneResult(IReadOnlyList<TuneCandidate> Candidates, string? Problem, string HardwareText)
{
    public static AutoTuneResult Fail(string problem, string hardware) => new(Array.Empty<TuneCandidate>(), problem, hardware);
}

/// <summary>
/// Works out the best llama-server settings for a model on this machine. It tries every combination of
/// context size, KV cache type, weight placement and GPU set, estimates each with the same formulas as the
/// Garage's fit bar (<see cref="VramEstimator"/>), keeps those that fit with a safety margin, and picks the
/// best for each <see cref="TuneGoal"/>.
/// </summary>
/// <remarks>
/// <para>Placement. For mixture-of-experts models every layer stays on the GPU (-ngl all) and expert weights
/// move to system RAM one layer at a time, cheapest first: the layer whose experts do the least work per
/// byte leaves first. A looped layer (Inkling 2's layers 6-17 run three times per token) does three times
/// the work of a layer that runs once, so single-pass layers leave first, the largest (Q8_0) of them before
/// the rest. The layers are named exactly in one <c>-ot</c> pattern. When a looped layer's experts are in RAM,
/// <c>--no-op-offload</c> is added: without it llama.cpp copies them back into VRAM for prompt processing and
/// nothing is saved. Dense models lower -ngl instead.</para>
/// <para>Speed. Generation is limited by reading the weights once per token: time per token is taken as the
/// bytes read from VRAM over the GPU's bandwidth plus the bytes read from RAM over the CPU's, with the
/// GPU about 12 times faster. Only the experts a token uses are read. The result is shown relative to the
/// model fully on the GPU.</para>
/// <para>Margin. A layout must leave 6.5% of the GPUs' free memory (at least 0.55 GB) unused, so the
/// Garage shows it as "Fits", not "Tight", and other programs have some room.</para>
/// </remarks>
public static class AutoTuner
{
    private const double Gb = 1024d * 1024 * 1024;
    private const double GpuToCpuBandwidth = 12;
    private const double MarginShare = 0.065;
    private const double MarginMinGb = 0.55;
    private const double SpeedTolerance = 0.005;
    private const int FastestMinContext = 65536;
    private const int BalancedContext = 131072;
    private const int UnknownTrainedContext = 131072;

    /// <summary>Context sizes auto-tune considers (plus the model's trained context).</summary>
    internal static readonly int[] ContextOptions =
    {
        16384, 32768, 49152, 65536, 98304, 131072, 163840, 196608, 262144, 393216, 524288, 786432, 1048576
    };

    /// <summary>KV cache types from best quality to smallest.</summary>
    internal static readonly string[] CacheTypes = { "f16", "q8_0", "q4_0" };

    /// <summary>llama.cpp's expert-tensor pattern (LLM_FFN_EXPS_REGEX without the leading dot).</summary>
    internal const string ExpertsSuffix = @"ffn_(up|down|gate|gate_up)_(ch|)exps";

    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    // ---- Entry point -------------------------------------------------------------------------------

    public static AutoTuneResult Tune(AutoTuneRequest request)
    {
        var hw = request.Hardware;
        var hwText = hw.Describe();
        if (hw.Gpus.Count == 0)
            return AutoTuneResult.Fail("No GPU to tune for. Auto-tune needs an NVIDIA card that nvidia-smi can see, or your cards listed in Setup.", hwText);
        if (request.Info.BlockCount <= 0)
            return AutoTuneResult.Fail("The model's header has no layer count, so its memory use can't be worked out.", hwText);

        var space = new SearchSpace(request);
        var options = space.Enumerate().ToList();
        if (options.Count == 0)
            return AutoTuneResult.Fail(space.NothingFitsReason(), hwText);

        var picks = new List<TuneCandidate>();
        var balanced = Pick(space, options, TuneGoal.Balanced, null);
        if (balanced is not null) picks.Add(balanced);

        var fastest = Pick(space, options, TuneGoal.Fastest, balanced);
        if (fastest is not null && !picks.Any(p => SameLayout(p.Config, fastest.Config))) picks.Insert(0, fastest);

        var longest = Pick(space, options, TuneGoal.LongestContext, balanced);
        if (longest is not null && !picks.Any(p => SameLayout(p.Config, longest.Config))) picks.Add(longest);

        return picks.Count == 0
            ? AutoTuneResult.Fail(space.NothingFitsReason(), hwText)
            : new AutoTuneResult(picks, null, hwText);
    }

    /// <summary>
    /// True when <paramref name="cfg"/> fits this machine's GPUs with auto-tune's safety margin, by the same
    /// estimate the Garage shows. The benchmark uses it before trying a larger u-batch.
    /// </summary>
    public static bool Fits(ModelConfig cfg, GgufInfo info, long fileBytes, HardwareProfile hardware,
                            double computeScale = 1, double extraReserveGb = 0)
    {
        if (hardware.Gpus.Count == 0) return true; // nothing to check against; llama-server will say
        var scale = double.IsFinite(computeScale) && computeScale > 0 ? Math.Clamp(computeScale, 0.5, 3) : 1;
        var plan = GpuPlanner.Plan(hardware.Gpus, cfg);
        var estimate = VramEstimator.Estimate(cfg, info, fileBytes, plan.ActiveCount, scale);
        var capacity = plan.CapacityGb(estimate.OverheadPerGpuGb);
        return estimate.TotalGb <= capacity - MarginGb(capacity, extraReserveGb);
    }

    /// <summary>Memory a layout must leave unused: 6.5% of the free memory, at least 0.55 GB, plus any extra reserve.</summary>
    internal static double MarginGb(double capacityGb, double extraReserveGb = 0)
        => Math.Max(MarginMinGb, capacityGb * MarginShare) + Math.Max(0, extraReserveGb);

    /// <summary>True when two profiles would launch with the same memory-relevant settings.</summary>
    public static bool SameLayout(ModelConfig a, ModelConfig b)
        => a.ContextSize == b.ContextSize
           && string.Equals(a.CacheTypeK, b.CacheTypeK, StringComparison.OrdinalIgnoreCase)
           && string.Equals(a.CacheTypeV, b.CacheTypeV, StringComparison.OrdinalIgnoreCase)
           && a.GpuLayers == b.GpuLayers
           && string.Equals(a.ExtraArgs?.Trim(), b.ExtraArgs?.Trim(), StringComparison.Ordinal)
           && string.Equals(a.GpuDevices, b.GpuDevices, StringComparison.Ordinal);

    // ---- Choosing ----------------------------------------------------------------------------------

    private static TuneCandidate? Pick(SearchSpace space, List<Option> options, TuneGoal goal, TuneCandidate? balanced)
    {
        IEnumerable<Option> pool = options;
        switch (goal)
        {
            case TuneGoal.Fastest:
            {
                var floor = Math.Min(FastestMinContext, space.MaxContext);
                pool = pool.Where(o => o.Context >= floor);
                break;
            }
            case TuneGoal.Balanced:
            {
                // At least the target context (or the largest below it that fits at all). More context is
                // only taken when it costs no speed and no cache quality (see the ranking below).
                var target = Math.Min(BalancedContext, space.MaxContext);
                if (space.Locks.HasFlag(TuneLocks.Context)) target = space.Base.ContextSize;
                var reachable = options.Where(o => o.Context <= target).Select(o => o.Context).DefaultIfEmpty(0).Max();
                if (reachable == 0) reachable = options.Min(o => o.Context);
                pool = pool.Where(o => o.Context >= reachable);
                break;
            }
            case TuneGoal.LongestContext:
            {
                var minSpeed = balanced is null ? 0 : balanced.RelativeSpeed * 0.5;
                pool = pool.Where(o => o.Speed >= minSpeed - 1e-9);
                break;
            }
        }

        var ranked = goal switch
        {
            TuneGoal.Fastest => pool.OrderByDescending(o => Bucket(o.Speed)).ThenByDescending(o => o.Context)
                                    .ThenBy(o => o.CacheRank).ThenBy(o => o.GpuCount),
            TuneGoal.Balanced => pool.OrderByDescending(o => Bucket(o.Speed)).ThenBy(o => o.CacheRank)
                                     .ThenByDescending(o => o.Context).ThenBy(o => o.GpuCount),
            _ => pool.OrderByDescending(o => o.Context).ThenByDescending(o => Bucket(o.Speed))
                     .ThenBy(o => o.CacheRank).ThenBy(o => o.GpuCount)
        };

        // The fast search and VramEstimator agree exactly when the tensor table could be read; check the
        // top few anyway, so an estimate that disagrees can never be recommended.
        foreach (var option in ranked.Take(25))
        {
            var candidate = space.Build(option, goal);
            if (candidate is not null) return candidate;
        }
        return null;
    }

    /// <summary>Speeds within half a percent count as equal, so a negligible gain doesn't cost context or cache quality.</summary>
    private static long Bucket(double speed) => (long)Math.Floor(speed / SpeedTolerance + 1e-9);

    // ---- The search --------------------------------------------------------------------------------

    /// <summary>One point in the search: which GPUs, how much context, which cache type, how many weights in RAM.</summary>
    private readonly record struct Option(int GpuSet, int GpuCount, int Context, int CacheRank, int Level, double Speed, double TotalGb);

    private sealed class SearchSpace
    {
        private readonly AutoTuneRequest _req;
        private readonly GgufInfo _info;
        private readonly LayerTable _table;
        private readonly List<IReadOnlyList<RigGpu>> _gpuSets = new();
        private readonly List<int> _contexts = new();
        private readonly List<int> _cacheRanks = new();
        private readonly int _ubatch;
        private readonly bool _flash;
        private double _smallestTotalGb = double.MaxValue;
        private double _largestCapacityGb;

        // Placement levels: level k moves the first k entries of _order to system RAM (MoE),
        // or puts (layers + 1 - k) layers on the GPU (dense).
        private readonly List<int> _order = new();
        private readonly double[] _gpuWeightBytes;
        private readonly double[] _cpuWeightBytes;
        private readonly double[] _speed;
        private readonly bool[] _loopOnCpu;
        private readonly int _levels;

        public SearchSpace(AutoTuneRequest req)
        {
            _req = req;
            _info = req.Info;
            _table = LayerTable.From(req.Info, req.FileBytes);
            _ubatch = req.Base.UBatchSize > 0 ? req.Base.UBatchSize : 512;
            _flash = req.Base.FlashAttention;
            Locks = req.Locks;

            MaxContext = req.Info.TrainedContext > 0 ? req.Info.TrainedContext : UnknownTrainedContext;
            if (Locks.HasFlag(TuneLocks.Context))
            {
                _contexts.Add(Math.Max(0, req.Base.ContextSize));
            }
            else
            {
                _contexts.AddRange(ContextOptions.Where(c => c <= MaxContext));
                if (req.Info.TrainedContext > 0 && !_contexts.Contains(MaxContext)) _contexts.Add(MaxContext);
                if (_contexts.Count == 0) _contexts.Add(MaxContext);
                _contexts.Sort();
            }

            if (Locks.HasFlag(TuneLocks.CacheType))
                _cacheRanks.Add(-1); // the base profile's own types
            else if (!_flash)
                _cacheRanks.Add(0);  // a quantized V cache needs flash attention
            else
                _cacheRanks.AddRange(Enumerable.Range(0, CacheTypes.Length));

            BuildGpuSets();

            if (Locks.HasFlag(TuneLocks.Placement))
            {
                _levels = 1;
            }
            else if (_info.IsMoe)
            {
                _order.AddRange(Enumerable.Range(0, _info.BlockCount)
                    .Where(l => _table.Expert[l] > 0)
                    .OrderBy(l => _info.Passes(l))
                    .ThenByDescending(l => _table.Expert[l])
                    .ThenBy(l => _info.Passes(l) > 1 ? -l : l)); // looped: from the end of the loop (as Inkling's 256K profile)
                _levels = _order.Count + 1;
            }
            else
            {
                _levels = _info.BlockCount + 2; // -ngl BlockCount+1 (all) down to 0
            }

            _gpuWeightBytes = new double[_levels];
            _cpuWeightBytes = new double[_levels];
            _speed = new double[_levels];
            _loopOnCpu = new bool[_levels];
            var fullTime = TrafficTime(_ => true, _ => true, outputOnGpu: true);
            for (var k = 0; k < _levels; k++) Describe(k, fullTime);
        }

        public ModelConfig Base => _req.Base;
        public TuneLocks Locks { get; }
        public int MaxContext { get; }

        private void BuildGpuSets()
        {
            var rig = _req.Hardware.Gpus;
            if (Locks.HasFlag(TuneLocks.Gpus))
            {
                _gpuSets.Add(rig); // planned with the profile's own GPU choice and split
                return;
            }
            // The fewest GPUs that fit win ties, so try the cards with the most free memory first.
            var byFree = rig.OrderByDescending(g => g.AvailableGb).ThenBy(g => g.Index).ToList();
            for (var n = 1; n <= byFree.Count; n++)
                _gpuSets.Add(byFree.Take(n).OrderBy(g => g.Index).ToList());
        }

        // ---- Placement levels -----------------------------------------------------------------

        private bool ExpertOnGpu(int level, int layer)
        {
            if (Locks.HasFlag(TuneLocks.Placement)) return !BasePlacement.ExpertsOnCpu(layer);
            for (var i = 0; i < level; i++)
                if (_order[i] == layer) return false;
            return true;
        }

        private TensorPlacement? _basePlacement;
        private TensorPlacement BasePlacement => _basePlacement ??= TensorPlacement.For(_req.Base);

        private int NglFor(int level)
        {
            if (Locks.HasFlag(TuneLocks.Placement)) return _req.Base.GpuLayers;
            return _info.IsMoe ? _info.BlockCount + 1 : _info.BlockCount + 1 - level;
        }

        private bool LayerOnGpu(int level, int layer)
        {
            var ngl = Math.Max(0, NglFor(level));
            return layer >= Math.Max(_info.BlockCount - ngl, 0);
        }

        private bool OutputOnGpu(int level) => NglFor(level) > _info.BlockCount;

        private void Describe(int level, double fullTime)
        {
            double gpu = 0, cpu = _table.TokenEmbd;
            var loopCpu = false;
            for (var l = 0; l < _info.BlockCount; l++)
            {
                var layerGpu = LayerOnGpu(level, l);
                var expertGpu = layerGpu && (!_info.IsMoe || ExpertOnGpu(level, l));
                if (layerGpu) gpu += _table.Other[l]; else cpu += _table.Other[l];
                if (expertGpu) gpu += _table.Expert[l]; else cpu += _table.Expert[l];
                if ((!layerGpu || !expertGpu) && _info.Passes(l) > 1) loopCpu = true;
            }
            if (OutputOnGpu(level)) gpu += _table.Output; else cpu += _table.Output;

            _gpuWeightBytes[level] = gpu;
            _cpuWeightBytes[level] = cpu;
            _loopOnCpu[level] = loopCpu;
            var time = TrafficTime(l => LayerOnGpu(level, l), l => LayerOnGpu(level, l) && (!_info.IsMoe || ExpertOnGpu(level, l)),
                                   OutputOnGpu(level));
            _speed[level] = time > 0 ? Math.Clamp(fullTime / time, 0, 1) : 1;
        }

        /// <summary>Relative time to read one token's weights: VRAM bytes / GPU bandwidth + RAM bytes / CPU bandwidth.</summary>
        private double TrafficTime(Func<int, bool> otherOnGpu, Func<int, bool> expertsOnGpu, bool outputOnGpu)
        {
            var used = _info.ExpertCount > 0 && _info.ExpertUsedCount > 0
                ? _info.ExpertUsedCount / (double)_info.ExpertCount
                : _info.IsMoe ? 1 / 16d : 1;
            double gpu = 0, cpu = 0;
            for (var l = 0; l < _info.BlockCount; l++)
            {
                var passes = _info.Passes(l);
                var other = _table.Other[l] * passes;
                var experts = _table.Expert[l] * used * passes;
                if (otherOnGpu(l)) gpu += other; else cpu += other;
                if (expertsOnGpu(l)) gpu += experts; else cpu += experts;
            }
            if (outputOnGpu) gpu += _table.Output; else cpu += _table.Output;
            return gpu / GpuToCpuBandwidth + cpu;
        }

        // ---- Enumeration ----------------------------------------------------------------------

        public IEnumerable<Option> Enumerate()
        {
            var ram = _req.Hardware.SystemRamGb;
            var ramLimit = ram > 0 ? Math.Max(0, ram * 0.85 - 4) * Gb : double.MaxValue;

            for (var s = 0; s < _gpuSets.Count; s++)
            {
                var set = _gpuSets[s];
                var plan = Locks.HasFlag(TuneLocks.Gpus)
                    ? GpuPlanner.Plan(set, _req.Base)
                    : GpuPlanner.Plan(set, new ModelConfig { MainGpu = -1 });
                for (var level = 0; level < _levels; level++)
                {
                    if (_cpuWeightBytes[level] > ramLimit) continue;
                    foreach (var ctx in _contexts)
                    foreach (var rank in _cacheRanks)
                    {
                        var (k, v) = CacheFor(rank);
                        var ngl = NglFor(level);
                        var share = VramEstimator.GpuLayerShare(ngl, _info.BlockCount);
                        var kv = VramEstimator.KvBytes(_info, ctx, k, v, _ubatch, share);
                        var compute = VramEstimator.ComputeBytes(_info, ctx, _ubatch, _flash, share, ComputeScale);
                        // Every GPU in a layer split has a compute buffer of its own (as VramEstimator counts it).
                        var overhead = (VramEstimator.CudaContextGb + compute / Gb) * plan.ActiveCount;
                        var total = (_gpuWeightBytes[level] + kv) / Gb + overhead;
                        var capacity = plan.CapacityGb(overhead / plan.ActiveCount);
                        _smallestTotalGb = Math.Min(_smallestTotalGb, total);
                        _largestCapacityGb = Math.Max(_largestCapacityGb, capacity);
                        if (total > capacity - Margin(capacity)) continue;
                        yield return new Option(s, plan.ActiveCount, ctx, rank, level, _speed[level], total);
                    }
                }
            }
        }

        private double ComputeScale => double.IsFinite(_req.ComputeScale) && _req.ComputeScale > 0
            ? Math.Clamp(_req.ComputeScale, 0.5, 3) : 1;

        private double Margin(double capacityGb) => MarginGb(capacityGb, _req.ExtraReserveGb);

        private (string K, string V) CacheFor(int rank)
            => rank < 0 ? (_req.Base.CacheTypeK, _req.Base.CacheTypeV) : (CacheTypes[rank], CacheTypes[rank]);

        public string NothingFitsReason()
        {
            if (_smallestTotalGb == double.MaxValue)
                return "This model needs more system RAM for the weights that don't fit on the GPU than this PC has.";
            return string.Format(Ci,
                "Nothing fits: even the smallest layout needs about {0:0.0} GB on the GPU and {1:0.0} GB is free. " +
                "Close other programs that use the GPU, or pick a smaller quant of this model.",
                _smallestTotalGb, _largestCapacityGb);
        }

        // ---- Turning an option into a profile -------------------------------------------------

        public TuneCandidate? Build(Option o, TuneGoal goal)
        {
            var set = _gpuSets[o.GpuSet];
            var allGpus = set.Count == _req.Hardware.Gpus.Count;
            var cfg = _req.Base.Clone();
            var reasons = new List<TuneReason>();
            var (k, v) = CacheFor(o.CacheRank);

            cfg.ContextSize = o.Context;
            cfg.CacheTypeK = k;
            cfg.CacheTypeV = v;

            if (!Locks.HasFlag(TuneLocks.Gpus))
            {
                cfg.GpuDevices = allGpus ? string.Empty : string.Join(",", set.Select(g => g.Index.ToString(Ci)));
                cfg.SplitMode = string.Empty;
                cfg.TensorSplit = string.Empty;
                cfg.MainGpu = -1;
            }

            var cpuLayers = new List<int>();
            if (!Locks.HasFlag(TuneLocks.Placement))
            {
                cfg.GpuLayers = NglFor(o.Level);
                cfg.NCpuMoe = 0;
                var added = new List<string>();
                if (_info.IsMoe)
                {
                    cpuLayers.AddRange(_order.Take(o.Level).OrderBy(l => l));
                    if (cpuLayers.Count > 0)
                    {
                        added.Add("-ot");
                        added.Add(ExpertPattern(cpuLayers));
                    }
                }
                if (_loopOnCpu[o.Level]) added.Add("--no-op-offload");
                cfg.ExtraArgs = WithPlacementArgs(_req.Base.ExtraArgs, added);
                // Weights in RAM are read for every token: load them up front unless RAM is tight, then let the OS map them.
                var ram = _req.Hardware.SystemRamGb;
                if (_cpuWeightBytes[o.Level] > 0.5 * Gb)
                    cfg.NoMmap = ram <= 0 || _cpuWeightBytes[o.Level] / Gb <= ram * 0.6;
            }

            if (!Locks.HasFlag(TuneLocks.Threads) && _req.Hardware.PerformanceCores > 0)
            {
                cfg.Threads = _req.Hardware.PerformanceCores;
                cfg.ThreadsBatch = _req.Hardware.PerformanceCores;
            }

            var specManaged = string.IsNullOrWhiteSpace(_req.Base.SpecType)
                              || string.Equals(_req.Base.SpecType.Trim(), "draft-mtp", StringComparison.OrdinalIgnoreCase);
            if (specManaged)
            {
                cfg.SpeculativeEnabled = _info.MtpLayers > 0;
                if (cfg.SpeculativeEnabled) cfg.SpecType = "draft-mtp";
            }

            cfg.FlashAttention = _flash;
            cfg.TunedFor = _req.Hardware.Signature;

            // The authoritative estimate: exactly what the Garage and the tune sheet will show.
            var plan = GpuPlanner.Plan(_req.Hardware.Gpus, cfg);
            var estimate = VramEstimator.Estimate(cfg, _info, _req.FileBytes, plan.ActiveCount, ComputeScale);
            var capacity = plan.CapacityGb(estimate.OverheadPerGpuGb);
            if (estimate.TotalGb > capacity - Margin(capacity)) return null;

            // ---- Why ----
            reasons.Add(new TuneReason("Context", ModelNaming.ContextLabel(o.Context), ContextWhy(goal, o)));
            reasons.Add(new TuneReason("KV cache", k == v ? k : $"{k} / {v}", CacheWhy(o, k)));
            reasons.Add(new TuneReason("Placement", PlacementValue(o.Level, cpuLayers), PlacementWhy(o.Level, cpuLayers)));
            if (_loopOnCpu[o.Level] && !Locks.HasFlag(TuneLocks.Placement))
                reasons.Add(new TuneReason("--no-op-offload", "on",
                    "Looped layers are in RAM, and without this flag llama.cpp copies them back into VRAM for prompt " +
                    "processing, so moving them would save nothing. Long prompts are read more slowly instead."));
            if (!Locks.HasFlag(TuneLocks.Gpus) && _req.Hardware.Gpus.Count > 1)
                reasons.Add(new TuneReason("GPUs", allGpus ? "all " + set.Count.ToString(Ci) : "GPU " + GpuPlanner.JoinIndices(set.Select(g => g.Index)),
                    allGpus ? "Split by layer in proportion to each card's free memory."
                            : "Fits without the other cards; spreading further would only add buffers on each card."));
            if (!Locks.HasFlag(TuneLocks.Threads) && _req.Hardware.PerformanceCores > 0)
                reasons.Add(new TuneReason("Threads", cfg.Threads.ToString(Ci),
                    "One per performance core. llama.cpp waits for its slowest thread, so efficiency cores and " +
                    "hyper-threads usually slow the CPU-side work down."));
            if (specManaged)
                reasons.Add(new TuneReason("Speculative decoding", cfg.SpeculativeEnabled ? "draft-mtp" : "off",
                    cfg.SpeculativeEnabled
                        ? $"The model has {_info.MtpLayers.ToString(Ci)} built-in MTP draft layer(s)."
                        : "The model has no built-in MTP draft layers, so draft-mtp would do nothing."));

            var headline = string.Join(" · ", new[]
            {
                ModelNaming.ContextLabel(o.Context),
                k == v ? k : $"{k}/{v}",
                PlacementValue(o.Level, cpuLayers),
                o.GpuCount > 1 ? o.GpuCount.ToString(Ci) + " GPUs" : string.Empty
            }.Where(p => p.Length > 0));

            return new TuneCandidate(goal, cfg, estimate, capacity, _speed[o.Level], _cpuWeightBytes[o.Level] / Gb, reasons)
            {
                Headline = headline
            };
        }

        private string ContextWhy(TuneGoal goal, Option o)
        {
            if (Locks.HasFlag(TuneLocks.Context)) return "Kept (locked).";
            var trained = _info.TrainedContext > 0
                ? $" The model was trained for {ModelNaming.ContextLabel(_info.TrainedContext)}."
                : " The model's header doesn't give its trained context, so auto-tune stops at 128K.";
            return goal switch
            {
                TuneGoal.Fastest => "The most context that fits with the fastest layout (at least 64K for coding agents)." + trained,
                TuneGoal.Balanced => o.Context > Math.Min(BalancedContext, MaxContext)
                    ? "More than the usual 128K, because the extra context costs no speed here." + trained
                    : o.Context == Math.Min(BalancedContext, MaxContext)
                    ? "128K suits most coding-agent sessions." + trained
                    : "128K doesn't fit on this GPU, so this is the most that does." + trained,
                _ => "The most context that still runs at half the Balanced speed or better." + trained
            };
        }

        private string CacheWhy(Option o, string k)
        {
            if (o.CacheRank < 0) return "Kept (locked).";
            return k switch
            {
                "f16" => "Full precision. It fits, so nothing is gained by compressing it.",
                "q8_0" => "Half of f16's memory with almost no loss.",
                _ => "A quarter of f16's memory. The smaller cache leaves room for more context or more layers on the GPU."
            };
        }

        private string PlacementValue(int level, IReadOnlyList<int> cpuLayers)
        {
            if (Locks.HasFlag(TuneLocks.Placement)) return "kept";
            if (_info.IsMoe)
            {
                var onGpu = _info.BlockCount - cpuLayers.Count;
                return onGpu == _info.BlockCount
                    ? "all on GPU"
                    : $"{onGpu.ToString(Ci)} of {_info.BlockCount.ToString(Ci)} expert layers on GPU";
            }
            var ngl = NglFor(level);
            return ngl > _info.BlockCount ? "all on GPU" : $"{ngl.ToString(Ci)} of {(_info.BlockCount + 1).ToString(Ci)} layers on GPU";
        }

        private string PlacementWhy(int level, IReadOnlyList<int> cpuLayers)
        {
            if (Locks.HasFlag(TuneLocks.Placement)) return "Kept (locked).";
            var ramGb = _cpuWeightBytes[level] / Gb - _table.TokenEmbd / Gb;
            if (_info.IsMoe)
            {
                if (cpuLayers.Count == 0) return "The whole model fits on the GPU.";
                var looped = cpuLayers.Where(l => _info.Passes(l) > 1).ToList();
                var text = new StringBuilder();
                text.Append(string.Format(Ci, "Experts of layer{0} {1} are in system RAM ({2:0.0} GB). ",
                    cpuLayers.Count == 1 ? string.Empty : "s", RangeText(cpuLayers), ramGb));
                if (_info.HasLoop)
                {
                    text.Append(looped.Count == 0
                        ? string.Format(Ci, "All looped layers ({0}-{1}, run {2}x per token) stay on the GPU; ",
                            _info.LoopStart, _info.LoopEnd - 1, _info.LoopCount)
                        : string.Format(Ci, "{0} looped layer{1} also moved to make room; ", looped.Count, looped.Count == 1 ? string.Empty : "s"));
                }
                text.Append("layers that do the least work per byte move first, the largest of them first.");
                return text.ToString();
            }
            return NglFor(level) > _info.BlockCount
                ? "The whole model fits on the GPU."
                : string.Format(Ci, "The first layers run on the CPU from system RAM ({0:0.0} GB).", ramGb);
        }
    }

    // ---- Helpers shared with the tests -------------------------------------------------------------

    /// <summary>
    /// The <c>-ot</c> value that keeps the experts of <paramref name="layers"/> in system RAM:
    /// <c>blk\.(0|1|2|18)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU</c>.
    /// </summary>
    public static string ExpertPattern(IEnumerable<int> layers)
    {
        var list = layers.Distinct().OrderBy(l => l).Select(l => l.ToString(Ci)).ToList();
        return @"blk\.(" + string.Join("|", list) + @")\." + ExpertsSuffix + "=CPU";
    }

    /// <summary>"0-5, 18-23" for a sorted list of layer numbers.</summary>
    public static string RangeText(IReadOnlyList<int> sorted)
    {
        var parts = new List<string>();
        for (var i = 0; i < sorted.Count;)
        {
            var j = i;
            while (j + 1 < sorted.Count && sorted[j + 1] == sorted[j] + 1) j++;
            parts.Add(j == i ? sorted[i].ToString(Ci) : sorted[i].ToString(Ci) + "-" + sorted[j].ToString(Ci));
            i = j + 1;
        }
        return string.Join(", ", parts);
    }

    /// <summary>
    /// Replaces the placement flags auto-tune manages (<c>-ot</c>/<c>--override-tensor</c>, <c>--cpu-moe</c>,
    /// <c>--n-cpu-moe</c>, <c>--no-op-offload</c>) in <paramref name="extra"/> with <paramref name="added"/>,
    /// keeping every other argument. The string is left untouched when there is nothing to remove or add.
    /// </summary>
    public static string WithPlacementArgs(string? extra, IReadOnlyList<string> added)
    {
        var original = extra ?? string.Empty;
        var tokens = ExtraArgs.Tokenize(original);
        var kept = new List<string>();
        var removed = false;
        for (var i = 0; i < tokens.Count; i++)
        {
            var tok = tokens[i];
            var name = tok.StartsWith("--", StringComparison.Ordinal) && tok.IndexOf('=') > 0 ? tok[..tok.IndexOf('=')] : tok;
            var inline = !ReferenceEquals(name, tok);
            switch (name)
            {
                case "-ot" or "--override-tensor" or "-ncmoe" or "--n-cpu-moe":
                    removed = true;
                    if (!inline) i++; // its value
                    continue;
                case "-cmoe" or "--cpu-moe" or "--no-op-offload":
                    removed = true;
                    continue;
            }
            kept.Add(tok);
        }

        if (!removed)
        {
            if (added.Count == 0) return original;
            var tail = string.Join(" ", added.Select(LlamaServerLauncher.QuoteArg));
            return original.Trim().Length == 0 ? tail : original.TrimEnd() + " " + tail;
        }

        return string.Join(" ", kept.Concat(added).Select(LlamaServerLauncher.QuoteArg));
    }
}

/// <summary>Bytes per layer for auto-tune's search: expert weights, other weights, and the rest of the file.</summary>
internal sealed class LayerTable
{
    public double[] Expert { get; private init; } = Array.Empty<double>();
    public double[] Other { get; private init; } = Array.Empty<double>();
    /// <summary>Weights outside the repeating layers that go on the GPU with -ngl all (output, norms).</summary>
    public double Output { get; private init; }
    /// <summary>The input embeddings, which llama.cpp always keeps on the CPU.</summary>
    public double TokenEmbd { get; private init; }

    public static LayerTable From(GgufInfo info, long fileBytes)
    {
        var n = info.BlockCount;
        var expert = new double[n];
        var other = new double[n];
        double output = 0, embd = 0;

        if (info.Tensors is { Count: > 0 } tensors)
        {
            foreach (var t in tensors)
            {
                if (t.Name.StartsWith("token_embd.", StringComparison.Ordinal)) { embd += t.Bytes; continue; }
                var layer = VramEstimator.LayerOf(t.Name);
                if (layer < 0 || layer >= n) { output += t.Bytes; continue; }
                if (t.Name.Contains("_exps", StringComparison.Ordinal)) expert[layer] += t.Bytes;
                else other[layer] += t.Bytes;
            }
        }
        else if (info.IsMoe)
        {
            // Mirrors VramEstimator's fallback: experts are 90% of the file, spread evenly.
            for (var l = 0; l < n; l++) expert[l] = fileBytes * 0.9 / n;
            output = fileBytes * 0.1;
        }
        else
        {
            // Mirrors VramEstimator's fallback: -ngl N of BlockCount+1 puts N/(BlockCount+1) of the file on the GPU.
            for (var l = 0; l < n; l++) other[l] = fileBytes / (double)(n + 1);
            output = fileBytes / (double)(n + 1);
        }

        return new LayerTable { Expert = expert, Other = other, Output = output, TokenEmbd = embd };
    }
}
