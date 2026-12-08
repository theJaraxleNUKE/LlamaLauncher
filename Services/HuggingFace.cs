using System;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace LlamaLauncher.Services;

/// <summary>What a Hugging Face lookup found.</summary>
/// <param name="Recommendations">Sets of sampling settings, most specific source first.</param>
/// <param name="Notes">Things the user should know (a gated repo, a repo that wasn't found, a search was used).</param>
/// <param name="ReposChecked">The repos that were read, in order.</param>
public sealed record HfLookupResult(
    IReadOnlyList<SamplingRecommendation> Recommendations,
    IReadOnlyList<string> Notes,
    IReadOnlyList<string> ReposChecked);

/// <summary>
/// Reads recommended sampling settings from public Hugging Face repos: <c>generation_config.json</c> (the
/// defaults the model's authors ship) and the model card text. Uses the public API without a token, so gated
/// repos (Llama, Gemma...) can't be read; their GGUF repos usually can. Nothing is sent but the repo names.
/// </summary>
public sealed class HuggingFace
{
    public const string Site = "https://huggingface.co";

    /// <summary>Repos read per lookup at most (the named ones plus base models they point to).</summary>
    internal const int MaxRepos = 4;

    private const int MaxFileBytes = 2 * 1024 * 1024;

    private static readonly Regex RepoPattern = new(@"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9._-]{1,96}$", RegexOptions.Compiled);

    private readonly HttpClient _http;

    public HuggingFace(HttpMessageHandler? handler = null)
    {
        _http = handler is null ? new HttpClient() : new HttpClient(handler, disposeHandler: false);
        _http.Timeout = TimeSpan.FromSeconds(20);
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("LlamaLauncher/1.0 (+https://github.com/theJaraxleNUKE/LlamaLauncher)");
    }

    /// <summary>
    /// "owner/name" from a repo id or a Hugging Face URL ("https://huggingface.co/Qwen/Qwen3-8B",
    /// "hf.co/unsloth/Qwen3-8B-GGUF/blob/main/README.md", "Qwen/Qwen3-8B"). Null for anything else, including
    /// URLs on other sites.
    /// </summary>
    public static string? RepoId(string? urlOrId)
    {
        var t = (urlOrId ?? string.Empty).Trim().Trim('"', '\'', '<', '>');
        if (t.Length == 0) return null;

        if (t.Contains("://", StringComparison.Ordinal) || t.StartsWith("huggingface.co/", StringComparison.OrdinalIgnoreCase)
                                                         || t.StartsWith("hf.co/", StringComparison.OrdinalIgnoreCase))
        {
            if (!t.Contains("://", StringComparison.Ordinal)) t = "https://" + t;
            if (!Uri.TryCreate(t, UriKind.Absolute, out var uri)) return null;
            var host = uri.Host.ToLowerInvariant();
            if (host is not ("huggingface.co" or "www.huggingface.co" or "hf.co")) return null;
            var segs = uri.AbsolutePath.Split('/', StringSplitOptions.RemoveEmptyEntries);
            if (segs.Length < 2) return null;
            // Not models: datasets/..., spaces/..., api/...
            if (segs[0] is "datasets" or "spaces" or "api" or "docs" or "blog" or "models" or "collections") return null;
            t = segs[0] + "/" + segs[1];
        }

        return RepoPattern.IsMatch(t) ? t : null;
    }

    /// <summary>
    /// Reads <paramref name="repos"/> in order (then base models they name, up to <see cref="MaxRepos"/> in all).
    /// When no repo is given, searches GGUF repos for <paramref name="searchTerm"/> and starts from the most
    /// downloaded match. Never throws for network or HTTP errors; they become notes.
    /// </summary>
    public async Task<HfLookupResult> LookupAsync(IReadOnlyList<string> repos, string? searchTerm, CancellationToken cancel = default)
    {
        var recs = new List<SamplingRecommendation>();
        var notes = new List<string>();
        var checkedRepos = new List<string>();
        var queue = new List<string>();
        foreach (var r in repos)
            if (RepoId(r) is { } id && !queue.Contains(id, StringComparer.OrdinalIgnoreCase)) queue.Add(id);

        try
        {
            if (queue.Count == 0 && !string.IsNullOrWhiteSpace(searchTerm))
            {
                var hit = await SearchGgufAsync(searchTerm.Trim(), cancel).ConfigureAwait(false);
                if (hit is null)
                {
                    notes.Add($"No Hugging Face GGUF repo matched \"{searchTerm.Trim()}\". Paste the model's repo or URL and try again.");
                }
                else
                {
                    queue.Add(hit);
                    notes.Add($"The file names no Hugging Face repo, so {hit} (the most downloaded GGUF repo matching \"{searchTerm.Trim()}\") was used. If that's the wrong model, paste the right repo.");
                }
            }

            for (var i = 0; i < queue.Count && checkedRepos.Count < MaxRepos; i++)
            {
                cancel.ThrowIfCancellationRequested();
                var repo = queue[i];
                checkedRepos.Add(repo);

                var info = await GetModelInfoAsync(repo, cancel).ConfigureAwait(false);
                if (info.Status == HttpStatusCode.NotFound)
                {
                    notes.Add($"{repo} wasn't found on Hugging Face.");
                    continue;
                }

                var hasConfigValues = false;
                if (info.HasFile("generation_config.json"))
                {
                    var (status, text) = await GetFileAsync(repo, "generation_config.json", cancel).ConfigureAwait(false);
                    if (text is not null && GenerationConfigParser.Parse(text) is { } values)
                    {
                        hasConfigValues = true;
                        recs.Add(new SamplingRecommendation("General", values, SamplingSourceKind.GenerationConfig,
                            repo + " generation_config.json", Compact(text), $"{Site}/{repo}/blob/main/generation_config.json"));
                    }
                    else if (status is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
                    {
                        notes.Add($"{repo} is gated (its licence must be accepted on Hugging Face), so its generation_config.json can't be read without signing in.");
                    }
                }

                if (info.HasFile("README.md"))
                {
                    var (status, text) = await GetFileAsync(repo, "README.md", cancel).ConfigureAwait(false);
                    if (text is not null)
                    {
                        foreach (var (label, values, evidence) in ModelCardParser.Parse(text))
                            recs.Add(new SamplingRecommendation(label, values, SamplingSourceKind.ModelCard,
                                repo + " model card", evidence, $"{Site}/{repo}"));
                    }
                    else if (status is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden && !hasConfigValues
                             && !notes.Any(n => n.StartsWith(repo + " is gated", StringComparison.Ordinal)))
                    {
                        notes.Add($"{repo} is gated, so its model card can't be read without signing in.");
                    }
                }

                // The authors' generation_config is the best source; a GGUF or fine-tune repo usually lacks one, so
                // follow its base model to find it.
                if (!hasConfigValues)
                    foreach (var b in info.BaseModels)
                        if (RepoId(b) is { } id && !queue.Contains(id, StringComparer.OrdinalIgnoreCase)) queue.Add(id);
            }
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException)
        {
            notes.Add("The Hugging Face lookup failed: " + (ex is TaskCanceledException ? "the request timed out." : ex.Message));
        }

        if (recs.Count == 0 && checkedRepos.Count > 0)
            notes.Add("No recommended sampling settings were found in " + string.Join(", ", checkedRepos) + ".");

        return new HfLookupResult(Dedupe(recs), notes, checkedRepos);
    }

    /// <summary>Same label and values from several places: keep the first (most specific) one.</summary>
    private static List<SamplingRecommendation> Dedupe(List<SamplingRecommendation> recs)
    {
        var kept = new List<SamplingRecommendation>();
        foreach (var r in recs)
            if (!kept.Any(k => k.Label == r.Label && k.Values == r.Values)) kept.Add(r);
        return kept;
    }

    private static string Compact(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json, new JsonDocumentOptions { AllowTrailingCommas = true, CommentHandling = JsonCommentHandling.Skip });
            var keep = new[] { "do_sample", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty" };
            var parts = doc.RootElement.EnumerateObject()
                .Where(p => keep.Contains(p.Name))
                .Select(p => $"\"{p.Name}\": {p.Value.GetRawText()}");
            return "{ " + string.Join(", ", parts) + " }";
        }
        catch (JsonException)
        {
            return json.Length <= 300 ? json : json[..297] + "...";
        }
    }

    // ---- HTTP ---------------------------------------------------------------------------------------

    internal sealed record ModelInfo(HttpStatusCode Status, IReadOnlyList<string>? Files, IReadOnlyList<string> BaseModels)
    {
        /// <summary>True when the repo lists the file, or when the file list couldn't be read (then just try).</summary>
        public bool HasFile(string name) => Status != HttpStatusCode.NotFound
                                            && (Files is null || Files.Contains(name, StringComparer.OrdinalIgnoreCase));
    }

    private static string Escape(string repo) => string.Join("/", repo.Split('/').Select(Uri.EscapeDataString));

    internal async Task<ModelInfo> GetModelInfoAsync(string repo, CancellationToken cancel)
    {
        using var resp = await _http.GetAsync($"{Site}/api/models/{Escape(repo)}", cancel).ConfigureAwait(false);
        if (resp.StatusCode == HttpStatusCode.NotFound) return new ModelInfo(HttpStatusCode.NotFound, null, Array.Empty<string>());
        if (!resp.IsSuccessStatusCode) return new ModelInfo(resp.StatusCode, null, Array.Empty<string>());

        var text = await ReadCappedAsync(resp, cancel).ConfigureAwait(false);
        using var doc = JsonDocument.Parse(text);
        var root = doc.RootElement;

        List<string>? files = null;
        if (root.TryGetProperty("siblings", out var sib) && sib.ValueKind == JsonValueKind.Array)
        {
            files = new List<string>();
            foreach (var s in sib.EnumerateArray())
                if (s.ValueKind == JsonValueKind.Object && s.TryGetProperty("rfilename", out var f) && f.ValueKind == JsonValueKind.String)
                    files.Add(f.GetString()!);
        }

        var bases = new List<string>();
        if (root.TryGetProperty("cardData", out var card) && card.ValueKind == JsonValueKind.Object
                                                         && card.TryGetProperty("base_model", out var bm))
        {
            if (bm.ValueKind == JsonValueKind.String) bases.Add(bm.GetString()!);
            else if (bm.ValueKind == JsonValueKind.Array)
                bases.AddRange(bm.EnumerateArray().Where(e => e.ValueKind == JsonValueKind.String).Select(e => e.GetString()!));
        }
        return new ModelInfo(resp.StatusCode, files, bases);
    }

    internal async Task<(HttpStatusCode Status, string? Text)> GetFileAsync(string repo, string file, CancellationToken cancel)
    {
        using var resp = await _http.GetAsync($"{Site}/{Escape(repo)}/resolve/main/{file}", cancel).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode) return (resp.StatusCode, null);
        return (resp.StatusCode, await ReadCappedAsync(resp, cancel).ConfigureAwait(false));
    }

    internal async Task<string?> SearchGgufAsync(string term, CancellationToken cancel)
    {
        var url = $"{Site}/api/models?search={Uri.EscapeDataString(term)}&filter=gguf&sort=downloads&direction=-1&limit=5";
        using var resp = await _http.GetAsync(url, cancel).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode) return null;
        using var doc = JsonDocument.Parse(await ReadCappedAsync(resp, cancel).ConfigureAwait(false));
        if (doc.RootElement.ValueKind != JsonValueKind.Array) return null;
        foreach (var m in doc.RootElement.EnumerateArray())
            if (m.ValueKind == JsonValueKind.Object && m.TryGetProperty("id", out var id) && id.ValueKind == JsonValueKind.String
                && RepoId(id.GetString()) is { } repo)
                return repo;
        return null;
    }

    private static async Task<string> ReadCappedAsync(HttpResponseMessage resp, CancellationToken cancel)
    {
        await using var stream = await resp.Content.ReadAsStreamAsync(cancel).ConfigureAwait(false);
        var buffer = new byte[81920];
        using var ms = new System.IO.MemoryStream();
        int read;
        while ((read = await stream.ReadAsync(buffer, cancel).ConfigureAwait(false)) > 0)
        {
            var room = MaxFileBytes - (int)ms.Length;
            if (room <= 0) break;
            ms.Write(buffer, 0, Math.Min(read, room));
        }
        return System.Text.Encoding.UTF8.GetString(ms.ToArray());
    }
}
