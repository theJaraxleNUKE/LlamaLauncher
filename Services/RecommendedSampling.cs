using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>
/// Sampling values a source recommends. A null value means the source doesn't give it; <see cref="ApplyTo"/>
/// then turns that sampler off, which is what the source's own runtime (Hugging Face transformers) does by default
/// for min-p and the presence penalty, and keeps llama.cpp's own defaults (top-k 40, min-p 0.05) from sneaking in.
/// </summary>
public sealed record SamplingValues(
    double? Temperature = null,
    double? TopP = null,
    int? TopK = null,
    double? MinP = null,
    double? PresencePenalty = null,
    double? RepeatPenalty = null)
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>How many of the values LlamaLauncher can send (all but the repeat penalty) are given.</summary>
    public int Count => (Temperature.HasValue ? 1 : 0) + (TopP.HasValue ? 1 : 0) + (TopK.HasValue ? 1 : 0)
                        + (MinP.HasValue ? 1 : 0) + (PresencePenalty.HasValue ? 1 : 0);

    public bool IsEmpty => Count == 0 && !RepeatPenalty.HasValue;

    /// <summary>"temp 0.6 · top-p 0.95 · top-k 20 · min-p 0".</summary>
    public string Describe()
    {
        var parts = new List<string>();
        if (Temperature is { } t) parts.Add("temp " + t.ToString(Ci));
        if (TopP is { } p) parts.Add("top-p " + p.ToString(Ci));
        if (TopK is { } k) parts.Add("top-k " + k.ToString(Ci));
        if (MinP is { } m) parts.Add("min-p " + m.ToString(Ci));
        if (PresencePenalty is { } pp) parts.Add("presence " + pp.ToString(Ci));
        if (RepeatPenalty is { } rp) parts.Add("repeat " + rp.ToString(Ci));
        return string.Join(" · ", parts);
    }

    /// <summary>The samplers the source leaves out ("top-k, min-p"), or an empty string.</summary>
    public string Missing()
    {
        var parts = new List<string>();
        if (!Temperature.HasValue) parts.Add("temperature");
        if (!TopP.HasValue) parts.Add("top-p");
        if (!TopK.HasValue) parts.Add("top-k");
        if (!MinP.HasValue) parts.Add("min-p");
        if (!PresencePenalty.HasValue) parts.Add("presence penalty");
        return string.Join(", ", parts);
    }

    /// <summary>
    /// Writes the values into <paramref name="cfg"/> and turns its sampling flags on. Values the source doesn't
    /// give are set to "off" (temperature 1, top-p 1, top-k 0, min-p 0, no presence penalty).
    /// </summary>
    public void ApplyTo(ModelConfig cfg)
    {
        cfg.SamplingEnabled = true;
        cfg.Temperature = Temperature ?? 1.0;
        cfg.TopP = TopP ?? 1.0;
        cfg.TopK = TopK ?? 0;
        cfg.MinP = MinP ?? 0;
        cfg.PresencePenalty = PresencePenalty ?? 0;
    }

    /// <summary>Keeps only values in the range llama.cpp accepts; null when none are left.</summary>
    public SamplingValues? Sanitized()
    {
        // Rounded: a GGUF stores float32, so 0.6 comes back as 0.6000000238418579.
        static double? In(double? v, double lo, double hi)
            => v is { } x && double.IsFinite(x) && x >= lo && x <= hi ? Math.Round(x, 4) : null;
        var s = new SamplingValues(
            In(Temperature, 0, 5),
            In(TopP, 0, 1),
            TopK is { } k && k >= 0 && k <= 10000 ? k : null,
            In(MinP, 0, 1),
            In(PresencePenalty, -2, 2),
            In(RepeatPenalty, 0, 5));
        return s.IsEmpty ? null : s;
    }
}

/// <summary>Where a recommendation came from.</summary>
public enum SamplingSourceKind
{
    /// <summary><c>general.sampling.*</c> in the .gguf file itself.</summary>
    Gguf,
    /// <summary><c>generation_config.json</c> in a Hugging Face repo.</summary>
    GenerationConfig,
    /// <summary>Text of a Hugging Face model card (README.md).</summary>
    ModelCard
}

/// <summary>One set of recommended sampling settings and where it came from.</summary>
/// <param name="Label">"Thinking", "Non-thinking", "Coding" or "General".</param>
/// <param name="Values">The values.</param>
/// <param name="Kind">The kind of source.</param>
/// <param name="Source">"this file's GGUF metadata", "Qwen/Qwen3-8B generation_config.json"...</param>
/// <param name="Evidence">The text the values were read from, for the user to check.</param>
/// <param name="Url">A page that shows the source, or null.</param>
public sealed record SamplingRecommendation(
    string Label,
    SamplingValues Values,
    SamplingSourceKind Kind,
    string Source,
    string Evidence,
    string? Url)
{
    /// <summary>What <see cref="ModelConfig.SamplingSource"/> records after Apply.</summary>
    public string SourceText => Label == "General" ? Source : $"{Source} ({Label.ToLowerInvariant()})";
}

/// <summary>Recommended sampling values and Hugging Face repos from a GGUF header's <c>general.*</c> keys.</summary>
public static class GgufSampling
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    /// <summary>
    /// The author's recommended sampling values (<c>general.sampling.temp</c>, <c>top_p</c>, <c>top_k</c>,
    /// <c>min_p</c>, <c>penalty_repeat</c>), which llama.cpp itself uses when no sampling flags are given.
    /// Null when the file has none.
    /// </summary>
    public static SamplingValues? FromMetadata(IReadOnlyDictionary<string, string>? general)
    {
        if (general is null) return null;
        double? D(string key) => general.TryGetValue("general.sampling." + key, out var s)
                                 && double.TryParse(s, NumberStyles.Float, Ci, out var v) ? v : null;
        int? I(string key) => D(key) is { } v && v == Math.Floor(v) && Math.Abs(v) < int.MaxValue ? (int)v : null;
        return new SamplingValues(D("temp"), D("top_p"), I("top_k"), D("min_p"), null, D("penalty_repeat")).Sanitized();
    }

    /// <summary>
    /// Hugging Face repos named in the header, most specific first: the source weights
    /// (<c>general.source.*</c>), the model's own repo (<c>general.repo_url</c>, <c>general.url</c>), then its base
    /// models (<c>general.base_model.N.repo_url</c>). Each as "owner/name".
    /// </summary>
    public static IReadOnlyList<string> Repos(IReadOnlyDictionary<string, string>? general)
    {
        var repos = new List<string>();
        if (general is null) return repos;

        void Add(string key)
        {
            if (general.TryGetValue(key, out var value) && HuggingFace.RepoId(value) is { } id
                && !repos.Contains(id, StringComparer.OrdinalIgnoreCase))
                repos.Add(id);
        }

        Add("general.source.huggingface.repository");
        Add("general.source.repo_url");
        Add("general.source.url");
        Add("general.repo_url");
        Add("general.url");
        var count = general.TryGetValue("general.base_model.count", out var c) && int.TryParse(c, NumberStyles.Integer, Ci, out var n)
            ? Math.Clamp(n, 0, 8) : 0;
        for (var i = 0; i < count; i++)
        {
            Add($"general.base_model.{i.ToString(Ci)}.repo_url");
            Add($"general.base_model.{i.ToString(Ci)}.url");
            // Some converters write only the organisation and name.
            if (general.TryGetValue($"general.base_model.{i.ToString(Ci)}.organization", out var org)
                && general.TryGetValue($"general.base_model.{i.ToString(Ci)}.name", out var name)
                && HuggingFace.RepoId(org.Trim().Replace(' ', '-') + "/" + name.Trim().Replace(' ', '-')) is { } guess
                && !repos.Contains(guess, StringComparer.OrdinalIgnoreCase))
                repos.Add(guess);
        }
        return repos;
    }

    /// <summary>
    /// A search term for Hugging Face when the header names no repo: <c>general.basename</c> with its size label,
    /// or the file name without its quant ("Inkling-2-Mini-IQ4_NL.gguf" gives "Inkling-2-Mini").
    /// </summary>
    public static string SearchTerm(IReadOnlyDictionary<string, string>? general, string fileName)
    {
        if (general is not null && general.TryGetValue("general.basename", out var basename) && basename.Trim().Length > 0)
        {
            var term = basename.Trim();
            if (general.TryGetValue("general.size_label", out var size) && size.Trim().Length > 0
                && !term.Contains(size.Trim(), StringComparison.OrdinalIgnoreCase))
                term += "-" + size.Trim();
            return term.Replace(' ', '-');
        }
        return StemWithoutQuant(fileName);
    }

    private static readonly Regex QuantTail = new(
        @"([-_.](UD|I?Q\d(_[A-Z0-9]+)*|MXFP4(_MOE)?|BF16|F16|F32|GGUF|\d+(-of-|_of_)\d+|0000\d))+$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>"Qwen3-8B-UD-Q4_K_XL.gguf" gives "Qwen3-8B"; split files ("-00001-of-00003") lose that too.</summary>
    public static string StemWithoutQuant(string fileName)
    {
        var stem = System.IO.Path.GetFileNameWithoutExtension(fileName ?? string.Empty);
        var cut = QuantTail.Replace(stem, string.Empty);
        return cut.Length > 0 ? cut : stem;
    }
}

/// <summary>Reads the sampling defaults from a Hugging Face <c>generation_config.json</c>.</summary>
public static class GenerationConfigParser
{
    /// <summary>The values, or null when the file has none (only token ids, or greedy decoding with no sampler values).</summary>
    public static SamplingValues? Parse(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json, new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return null;
            var root = doc.RootElement;

            double? D(string name) => root.TryGetProperty(name, out var e) && e.ValueKind == JsonValueKind.Number && e.TryGetDouble(out var v) ? v : null;
            int? I(string name) => D(name) is { } v && v == Math.Floor(v) && Math.Abs(v) < int.MaxValue ? (int)v : null;

            return new SamplingValues(D("temperature"), D("top_p"), I("top_k"), D("min_p"), D("presence_penalty"), D("repetition_penalty"))
                .Sanitized();
        }
        catch (JsonException)
        {
            return null;
        }
    }
}

/// <summary>
/// Finds recommended sampling settings in the text of a model card: sentences such as
/// "use Temperature=0.6, TopP=0.95, TopK=20, and MinP=0", bullet lists with one setting per line, and tables with
/// one column (or one row) per mode. Each set is labelled Thinking, Non-thinking, Coding or General from the
/// surrounding text.
/// </summary>
public static class ModelCardParser
{
    private static readonly CultureInfo Ci = CultureInfo.InvariantCulture;

    private enum Param { Temperature, TopP, TopK, MinP, Presence, Repeat }

    // Names as cards write them: Temperature, temp, TopP, top_p, Top-P, top p, MinP, presence_penalty...
    private static readonly (Param P, Regex Name)[] Names =
    {
        (Param.Temperature, new Regex(@"(?<![A-Za-z_])(temperature|temp)(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled)),
        (Param.TopP, new Regex(@"(?<![A-Za-z_])top[\s_-]?p(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled)),
        (Param.TopK, new Regex(@"(?<![A-Za-z_])top[\s_-]?k(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled)),
        (Param.MinP, new Regex(@"(?<![A-Za-z_])min[\s_-]?p(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled)),
        (Param.Presence, new Regex(@"(?<![A-Za-z_])presence[\s_-]?penalty(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled)),
        (Param.Repeat, new Regex(@"(?<![A-Za-z_])(repetition|repeat)[\s_-]?penalty(?![A-Za-z])", RegexOptions.IgnoreCase | RegexOptions.Compiled))
    };

    // After a name: "=0.6", ": 0.6", " 0.6", " of 0.6", " to 0.6", " is 0.6", " = `0.6`", "\": 0.6". Not a range ("0.0-2.0", "0 to 1").
    private static readonly Regex ValueAfterName = new(
        @"^[\s""'`*]*(?:=|:|\bof\b|\bto\b|\bis\b|\bat\b|\bset to\b|\bshould be\b)?[\s""'`*]*(?<v>-?\d+(?:\.\d+)?)(?![\d.]*\s*(?:-|–|to)\s*\d)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly Regex Number = new(@"^\s*[`*]*\s*(?<v>-?\d+(?:\.\d+)?)\s*[`*]*\s*$", RegexOptions.Compiled);

    /// <summary>The sets found in <paramref name="markdown"/>, in the order they appear, without duplicates.</summary>
    public static IReadOnlyList<(string Label, SamplingValues Values, string Evidence)> Parse(string? markdown)
    {
        var found = new List<(string Label, SamplingValues Values, string Evidence)>();
        if (string.IsNullOrWhiteSpace(markdown)) return found;

        var lines = StripFrontMatter(markdown).Replace("\r\n", "\n").Split('\n');
        var context = string.Empty;  // the latest heading or lead-in line, for labels
        var run = new List<(Param P, double V, string Line)>();
        var runContext = string.Empty;

        void FlushRun()
        {
            if (run.Count >= 2) Add(found, runContext, ToValues(run.Select(r => (r.P, r.V))), string.Join(" / ", run.Select(r => r.Line.Trim())));
            run.Clear();
        }

        for (var i = 0; i < lines.Length; i++)
        {
            var line = lines[i];

            // Tables are read as a whole.
            if (IsTableRow(line))
            {
                FlushRun();
                var start = i;
                while (i + 1 < lines.Length && IsTableRow(lines[i + 1])) i++;
                ReadTable(lines[start..(i + 1)], context, found);
                continue;
            }

            var hits = Find(line);
            if (hits.Count >= 2)
            {
                FlushRun();
                Add(found, LabelFor(line, context), ToValues(hits), Clip(line));
                continue;
            }

            if (hits.Count == 1)
            {
                // Bullet lists: one setting per line. A repeated setting starts a new set.
                if (run.Any(r => r.P == hits[0].P)) FlushRun();
                if (run.Count == 0) runContext = LabelFor(line, context);
                run.Add((hits[0].P, hits[0].V, line));
                continue;
            }

            if (line.Trim().Length == 0)
            {
                // A blank line inside a list is common in rendered cards; a second ends the list.
                if (i + 1 < lines.Length && lines[i + 1].Trim().Length == 0) FlushRun();
                continue;
            }

            FlushRun();
            // Code fences and bare brackets say nothing about the mode; keep the sentence before them.
            var trimmed = line.Trim();
            if (!trimmed.StartsWith("```", StringComparison.Ordinal) && trimmed.Any(char.IsLetter)) context = line;
        }
        FlushRun();
        return found;
    }

    private static void Add(List<(string Label, SamplingValues Values, string Evidence)> found, string label, SamplingValues? values, string evidence)
    {
        if (values is null || values.Count < 2) return; // one number alone is too likely to be something else
        if (found.Any(f => f.Label == label && f.Values == values)) return;
        found.Add((label, values, evidence));
    }

    private static List<(Param P, double V)> Find(string line)
    {
        var hits = new List<(Param P, double V)>();
        foreach (var (p, name) in Names)
        {
            foreach (Match m in name.Matches(line))
            {
                // "temperature" inside "presence_penalty"? No; but "Top-P" must not also count as part of "top_p_x".
                var rest = line[(m.Index + m.Length)..];
                var v = ValueAfterName.Match(rest);
                if (!v.Success) continue;
                if (!double.TryParse(v.Groups["v"].Value, NumberStyles.Float, Ci, out var value)) continue;
                if (hits.Any(h => h.P == p)) continue; // first mention wins within a line
                hits.Add((p, value));
                break;
            }
        }
        return hits;
    }

    private static SamplingValues? ToValues(IEnumerable<(Param P, double V)> hits)
    {
        double? t = null, p = null, m = null, pres = null, rep = null;
        int? k = null;
        foreach (var (param, v) in hits)
        {
            switch (param)
            {
                case Param.Temperature: t ??= v; break;
                case Param.TopP: p ??= v; break;
                case Param.TopK: if (v == Math.Floor(v)) k ??= (int)v; break;
                case Param.MinP: m ??= v; break;
                case Param.Presence: pres ??= v; break;
                case Param.Repeat: rep ??= v; break;
            }
        }
        return new SamplingValues(t, p, k, m, pres, rep).Sanitized();
    }

    // ---- Tables ---------------------------------------------------------------------------------

    private static bool IsTableRow(string line)
    {
        var t = line.Trim();
        return t.StartsWith('|') && t.Count(c => c == '|') >= 2;
    }

    private static List<string> Cells(string row)
    {
        var t = row.Trim();
        if (t.StartsWith('|')) t = t[1..];
        if (t.EndsWith('|')) t = t[..^1];
        return t.Split('|').Select(c => c.Trim()).ToList();
    }

    private static bool IsSeparator(List<string> cells) => cells.All(c => c.Length > 0 && c.All(ch => ch is '-' or ':' or ' '));

    private static Param? ParamOf(string cell)
    {
        var text = cell.Trim().Trim('*', '`', '_', ' ');
        foreach (var (p, name) in Names)
        {
            var m = name.Match(text);
            // The cell must be (almost) just the name: "Temperature", "**Top_P**", "top-k (int)".
            if (m.Success && m.Index <= 1 && text.Length - m.Length <= 8) return p;
        }
        return null;
    }

    private static double? NumberOf(string cell)
        => Number.Match(cell) is { Success: true } m && double.TryParse(m.Groups["v"].Value, NumberStyles.Float, Ci, out var v) ? v : null;

    private static void ReadTable(string[] rows, string context, List<(string Label, SamplingValues Values, string Evidence)> found)
    {
        var table = rows.Select(Cells).Where(c => !IsSeparator(c)).ToList();
        if (table.Count < 2) return;
        var header = table[0];
        var body = table.Skip(1).ToList();
        var evidence = string.Join(" / ", rows.Take(8).Select(r => r.Trim()));

        // Settings down the first column, one column per mode: | Setting | Thinking | Non-thinking |.
        var rowParams = body.Select(r => r.Count > 0 ? ParamOf(r[0]) : null).ToList();
        if (rowParams.Count(p => p is not null) >= 2)
        {
            for (var col = 1; col < header.Count; col++)
            {
                var hits = new List<(Param, double)>();
                for (var r = 0; r < body.Count; r++)
                    if (rowParams[r] is { } p && col < body[r].Count && NumberOf(body[r][col]) is { } v) hits.Add((p, v));
                Add(found, LabelFor(header[col], context), ToValues(hits), evidence);
            }
            return;
        }

        // Settings across the header, one row per mode: | Mode | Temperature | Top-P |.
        var colParams = header.Select(ParamOf).ToList();
        if (colParams.Count(p => p is not null) >= 2)
        {
            foreach (var row in body)
            {
                var hits = new List<(Param, double)>();
                for (var c = 0; c < row.Count && c < colParams.Count; c++)
                    if (colParams[c] is { } p && NumberOf(row[c]) is { } v) hits.Add((p, v));
                var name = row.Count > 0 && colParams[0] is null ? row[0] : string.Empty;
                Add(found, LabelFor(name, context), ToValues(hits), evidence);
            }
        }
    }

    // ---- Labels ---------------------------------------------------------------------------------

    private static readonly Regex NonThinking = new(
        @"non[\s_-]?thinking|no[\s_-]?think|without thinking|thinking[\s_-]?(?:mode\s*)?(?:off|disabled)|enable_thinking\s*=\s*false|\binstruct(?:ion)?\s+mode\b|/no_think",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);
    private static readonly Regex Thinking = new(
        @"thinking|reasoning|enable_thinking\s*=\s*true|/think\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    // Not a bare "code": "use the code below with temperature=..." is not a coding-specific set.
    private static readonly Regex Coding = new(@"\bcoding\b|code generation|programming|\bagentic\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>The mode a line (or its lead-in) talks about.</summary>
    internal static string LabelFor(string line, string context)
    {
        // The line itself decides first, then the heading or sentence before it.
        foreach (var text in new[] { line, context })
        {
            if (string.IsNullOrWhiteSpace(text)) continue;
            if (NonThinking.IsMatch(text)) return "Non-thinking";
            if (Thinking.IsMatch(text)) return "Thinking";
            if (Coding.IsMatch(text)) return "Coding";
        }
        return "General";
    }

    private static string Clip(string line)
    {
        var t = line.Trim();
        return t.Length <= 300 ? t : t[..297] + "...";
    }

    private static string StripFrontMatter(string text)
    {
        var t = text.TrimStart('﻿');
        if (!t.StartsWith("---", StringComparison.Ordinal)) return t;
        var end = t.IndexOf("\n---", 3, StringComparison.Ordinal);
        if (end < 0) return t;
        var after = t.IndexOf('\n', end + 4);
        return after < 0 ? string.Empty : t[(after + 1)..];
    }
}
