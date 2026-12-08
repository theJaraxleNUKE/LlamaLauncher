using System.Net;
using System.Text;
using LlamaLauncher.Models;
using LlamaLauncher.Services;
using LlamaLauncher.ViewModels;
using Xunit;

namespace LlamaLauncher.Tests;

/// <summary>
/// Recommended sampling settings: the author's values embedded in the .gguf (general.sampling.*), Hugging Face
/// generation_config.json, and model card text in the formats cards actually use.
/// </summary>
public class RecommendedSettingsTests
{
    // ---- Model card text -------------------------------------------------------------------------

    [Fact]
    public void Card_SentencesPerMode_AreLabelled()
    {
        const string card = """
            ---
            license: apache-2.0
            base_model: Qwen/Qwen3-8B-Base
            ---
            ## Best Practices

            1. **Sampling Parameters**:
               - For thinking mode (`enable_thinking=True`), use `Temperature=0.6`, `TopP=0.95`, `TopK=20`, and `MinP=0`. **DO NOT use greedy decoding**.
               - For non-thinking mode (`enable_thinking=False`), we suggest using `Temperature=0.7`, `TopP=0.8`, `TopK=20`, and `MinP=0`.
               - For supported frameworks, you can adjust the `presence_penalty` parameter between 0 and 2 to reduce endless repetitions.
            """;

        var sets = ModelCardParser.Parse(card);

        Assert.Equal(2, sets.Count);
        Assert.Equal("Thinking", sets[0].Label);
        Assert.Equal(new SamplingValues(0.6, 0.95, 20, 0), sets[0].Values);
        Assert.Equal("Non-thinking", sets[1].Label);
        Assert.Equal(new SamplingValues(0.7, 0.8, 20, 0), sets[1].Values);
        Assert.Contains("enable_thinking=False", sets[1].Evidence);
    }

    [Fact]
    public void Card_BulletListOneSettingPerLine_IsOneSet()
    {
        const string card = """
            ### Official Recommended Settings

            According to the authors, these are the recommended settings for inference:

            * Temperature = 1.0
            * Top_K = 64
            * Top_P = 0.95
            * Min_P = 0.0 (optional, but 0.01 works well, llama.cpp default is 0.1)
            * Repetition Penalty = 1.0. (1.0 means disabled in llama.cpp and transformers)
            """;

        var set = Assert.Single(ModelCardParser.Parse(card));

        Assert.Equal("General", set.Label);
        Assert.Equal(new SamplingValues(1.0, 0.95, 64, 0.0, null, 1.0), set.Values);
    }

    [Fact]
    public void Card_TableWithAColumnPerMode_GivesOneSetPerColumn()
    {
        const string card = """
            Recommended sampling:

            | Setting | Thinking | Non-thinking |
            |---|---|---|
            | Temperature | 0.6 | 0.7 |
            | **Top_P** | 0.95 | 0.8 |
            | Top_K | 20 | 20 |
            | Min_P | 0 | 0 |
            """;

        var sets = ModelCardParser.Parse(card);

        Assert.Equal(new[] { "Thinking", "Non-thinking" }, sets.Select(s => s.Label));
        Assert.Equal(new SamplingValues(0.6, 0.95, 20, 0), sets[0].Values);
        Assert.Equal(new SamplingValues(0.7, 0.8, 20, 0), sets[1].Values);
    }

    [Fact]
    public void Card_TableWithARowPerMode_GivesOneSetPerRow()
    {
        const string card = """
            | Mode | temperature | top_p | top_k |
            |------|------|------|------|
            | Coding | 0.2 | 0.95 | 40 |
            | Chat | 0.8 | 0.9 | 40 |
            """;

        var sets = ModelCardParser.Parse(card);

        Assert.Equal(2, sets.Count);
        Assert.Equal("Coding", sets[0].Label);
        Assert.Equal(new SamplingValues(0.2, 0.95, 40), sets[0].Values);
        Assert.Equal("General", sets[1].Label);
    }

    [Fact]
    public void Card_RangesAndSingleMentions_AreNotRecommendations()
    {
        const string card = """
            The temperature (0.0-2.0) controls randomness. Valid top_p is 0 to 1.
            Lower the temperature to 0.3 if answers ramble.
            You can adjust the presence_penalty between 0 and 2.
            """;

        Assert.Empty(ModelCardParser.Parse(card));
    }

    [Fact]
    public void Card_JsonBlockAfterALeadIn_TakesTheLeadInsLabel()
    {
        const string card = """
            For coding we recommend:
            ```json
            {
              "temperature": 0.2,
              "top_p": 0.9
            }
            ```
            """;

        var set = Assert.Single(ModelCardParser.Parse(card));
        Assert.Equal("Coding", set.Label);
        Assert.Equal(new SamplingValues(0.2, 0.9), set.Values);
    }

    [Fact]
    public void Card_LlamaCppFlags_AreRead()
    {
        var set = Assert.Single(ModelCardParser.Parse("llama-server -m model.gguf --temp 0.8 --top-p 0.95 --min-p 0.05 -c 32768"));
        Assert.Equal(new SamplingValues(0.8, 0.95, null, 0.05), set.Values);
    }

    [Fact]
    public void Card_OutOfRangeValues_AreDropped()
    {
        // top_p 95 is a percentage typo; top_k -1 is nonsense; what's left is too little to be a set.
        Assert.Empty(ModelCardParser.Parse("Use temperature=7, top_p=95 and top_k=-1."));
    }

    // ---- generation_config.json ------------------------------------------------------------------

    [Fact]
    public void GenerationConfig_ReadsSamplerValues()
    {
        var v = GenerationConfigParser.Parse("""
            {"bos_token_id": 151643, "do_sample": true, "eos_token_id": [151645, 151643],
             "pad_token_id": 151643, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "transformers_version": "4.51.0"}
            """);

        Assert.Equal(new SamplingValues(0.6, 0.95, 20), v);
    }

    [Fact]
    public void GenerationConfig_WithOnlyTokenIds_HasNothing()
    {
        Assert.Null(GenerationConfigParser.Parse("""{"bos_token_id": 1, "eos_token_id": 2}"""));
        Assert.Null(GenerationConfigParser.Parse("not json"));
    }

    // ---- GGUF metadata ---------------------------------------------------------------------------

    [Fact]
    public void Gguf_SamplingAndRepos_ComeFromGeneralKeys()
    {
        var general = new Dictionary<string, string>
        {
            ["general.sampling.temp"] = "0.6000000238418579", // float32 as stored
            ["general.sampling.top_k"] = "20",
            ["general.sampling.top_p"] = "0.95",
            ["general.repo_url"] = "https://huggingface.co/unsloth/Qwen3-8B-GGUF",
            ["general.source.url"] = "https://huggingface.co/Qwen/Qwen3-8B",
            ["general.base_model.count"] = "1",
            ["general.base_model.0.repo_url"] = "https://huggingface.co/Qwen/Qwen3-8B-Base"
        };

        Assert.Equal(new SamplingValues(0.6, 0.95, 20), GgufSampling.FromMetadata(general));
        Assert.Equal(new[] { "Qwen/Qwen3-8B", "unsloth/Qwen3-8B-GGUF", "Qwen/Qwen3-8B-Base" }, GgufSampling.Repos(general));
    }

    [Fact]
    public void Gguf_WithoutSamplingKeys_HasNoRecommendation()
    {
        Assert.Null(GgufSampling.FromMetadata(new Dictionary<string, string> { ["general.name"] = "Qwen3 8B" }));
        Assert.Null(GgufSampling.FromMetadata(null));
    }

    [Theory]
    [InlineData("Inkling-2-Mini-IQ4_NL.gguf", "Inkling-2-Mini")]
    [InlineData("Qwen3-8B-UD-Q4_K_XL.gguf", "Qwen3-8B")]
    [InlineData("gpt-oss-120b-MXFP4-00001-of-00003.gguf", "gpt-oss-120b")]
    [InlineData("gemma-4-12B-Q8_0.gguf", "gemma-4-12B")]
    [InlineData("model.gguf", "model")]
    public void SearchTerm_DropsTheQuant(string file, string expected)
        => Assert.Equal(expected, GgufSampling.SearchTerm(null, file));

    [Fact]
    public void SearchTerm_PrefersBasenameAndSize()
        => Assert.Equal("Qwen3-8B", GgufSampling.SearchTerm(
            new Dictionary<string, string> { ["general.basename"] = "Qwen3", ["general.size_label"] = "8B" }, "whatever.gguf"));

    [Fact]
    public void GgufReader_KeepsGeneralStringsAndFloats()
    {
        var path = Path.Combine(Path.GetTempPath(), "llt-" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            File.WriteAllBytes(path, Header());
            var info = GgufInfoReader.Get(path);

            Assert.NotNull(info?.General);
            Assert.Equal("https://huggingface.co/Qwen/Qwen3-8B", info!.General!["general.base_model.0.repo_url"]);
            Assert.Equal("20", info.General["general.sampling.top_k"]);
            Assert.Equal(new SamplingValues(0.6, 0.95, 20), GgufSampling.FromMetadata(info.General));
            Assert.Equal(36, info.BlockCount); // the memory fields still read
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static byte[] Header()
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms, Encoding.UTF8);
        void Str(string s) { var b = Encoding.UTF8.GetBytes(s); w.Write((ulong)b.Length); w.Write(b); }
        w.Write(0x46554747u);   // "GGUF"
        w.Write(3u);            // version
        w.Write(0ul);           // tensors
        w.Write(6ul);           // metadata entries
        Str("general.architecture"); w.Write(8u); Str("qwen3");
        Str("general.base_model.0.repo_url"); w.Write(8u); Str("https://huggingface.co/Qwen/Qwen3-8B");
        Str("general.sampling.temp"); w.Write(6u); w.Write(0.6f);
        Str("general.sampling.top_p"); w.Write(6u); w.Write(0.95f);
        Str("general.sampling.top_k"); w.Write(5u); w.Write(20);
        Str("qwen3.block_count"); w.Write(4u); w.Write(36u);
        w.Flush();
        return ms.ToArray();
    }

    // ---- Repo names ------------------------------------------------------------------------------

    [Theory]
    [InlineData("https://huggingface.co/Qwen/Qwen3-8B", "Qwen/Qwen3-8B")]
    [InlineData("hf.co/unsloth/Qwen3-8B-GGUF/blob/main/README.md", "unsloth/Qwen3-8B-GGUF")]
    [InlineData("  Qwen/Qwen3-8B ", "Qwen/Qwen3-8B")]
    [InlineData("https://github.com/ggml-org/llama.cpp", null)]
    [InlineData("https://huggingface.co/datasets/owner/data", null)]
    [InlineData("just-a-name", null)]
    [InlineData("", null)]
    public void RepoId_AcceptsIdsAndHuggingFaceUrlsOnly(string input, string? expected)
        => Assert.Equal(expected, HuggingFace.RepoId(input));

    // ---- Applying --------------------------------------------------------------------------------

    [Fact]
    public void Apply_TurnsSamplersTheSourceLeavesOutOff()
    {
        var cfg = new ModelConfig { SamplingEnabled = false, TopK = 40, MinP = 0.05, PresencePenalty = 1.5 };

        new SamplingValues(0.6, 0.95).ApplyTo(cfg);

        Assert.True(cfg.SamplingEnabled);
        Assert.Equal(0.6, cfg.Temperature);
        Assert.Equal(0.95, cfg.TopP);
        Assert.Equal(0, cfg.TopK);
        Assert.Equal(0, cfg.MinP);
        Assert.Equal(0, cfg.PresencePenalty);
    }

    [Fact]
    public void NewModel_StartsFromTheEmbeddedValues_ButSetUpProfilesAreLeftAlone()
    {
        var info = WithGeneral(new Dictionary<string, string>
        {
            ["general.sampling.temp"] = "1", ["general.sampling.top_p"] = "0.95", ["general.sampling.top_k"] = "64"
        });
        var fresh = new ModelConfig { FileName = "g.gguf" };
        var mine = new ModelConfig { FileName = "g.gguf", IsConfigured = true, Temperature = 0.3 };

        Assert.True(MainViewModel.ApplyEmbeddedSampling(fresh, info));
        Assert.False(MainViewModel.ApplyEmbeddedSampling(mine, info));

        Assert.Equal(64, fresh.TopK);
        Assert.Equal(0, fresh.MinP);
        Assert.Equal(MainViewModel.GgufSourceText, fresh.SamplingSource);
        Assert.Equal(0.3, mine.Temperature);
        Assert.False(MainViewModel.ApplyEmbeddedSampling(fresh, info)); // only once
        Assert.False(MainViewModel.ApplyEmbeddedSampling(new ModelConfig(), WithGeneral(new Dictionary<string, string>())));
    }

    private static GgufInfo WithGeneral(Dictionary<string, string> general)
        => new("qwen3", 36, 0, 0, 0, 0, 0, 0, General: general);

    [Fact]
    public void Editor_ApplySampling_RecordsTheSource_AndAHandEditClearsIt()
    {
        var vm = new ModelConfigViewModel(new ModelConfig { ProfileName = "p", FileName = "m.gguf", HfRepo = "Qwen/Qwen3-8B" });

        vm.ApplySampling(new SamplingValues(0.7, 0.8, 20, 0), "Qwen/Qwen3-8B model card (non-thinking)");

        Assert.True(vm.IsDirty);
        Assert.Equal(0.7, vm.Temperature);
        Assert.Equal("Qwen/Qwen3-8B model card (non-thinking)", vm.SamplingSource);
        Assert.Contains("from Qwen/Qwen3-8B model card", vm.SamplingSummary);

        var saved = vm.ToModel();
        Assert.Equal("Qwen/Qwen3-8B", saved.HfRepo);
        Assert.Equal("Qwen/Qwen3-8B model card (non-thinking)", saved.SamplingSource);

        vm.TopK = 40;
        Assert.Equal(string.Empty, vm.SamplingSource);

        var reloaded = new ModelConfigViewModel(saved);
        Assert.Equal("Qwen/Qwen3-8B model card (non-thinking)", reloaded.SamplingSource);
        Assert.False(reloaded.IsDirty);
    }

    [Fact]
    public void RecommendationItem_ExplainsWhatApplyDoes()
    {
        var card = new SamplingRecommendation("General", new SamplingValues(1.0, 0.95, 64, null, null, 1.05),
            SamplingSourceKind.ModelCard, "unsloth/X-GGUF model card", "* Temperature = 1.0 ...", "https://huggingface.co/unsloth/X-GGUF");
        var item = new SamplingRecommendationItem(card, _ => { }, _ => { });

        Assert.Contains("Not given: min-p, presence penalty", item.NoteText);
        Assert.Contains("--repeat-penalty 1.05", item.NoteText);
        Assert.Contains("check it against the line below", item.NoteText);
        Assert.Equal("unsloth/X-GGUF model card", item.Title);
    }

    [Fact]
    public void LaunchAndPreset_DontCarryTheLookupFields()
    {
        var cfg = new ModelConfig { ProfileName = "p", FileName = "m.gguf", HfRepo = "Qwen/Qwen3-8B", SamplingSource = "Qwen/Qwen3-8B model card" };

        var args = new LlamaServerLauncher().BuildArguments(cfg, "models");
        var config = new AppConfig { ModelsFolder = "models" };
        config.Models[cfg.ProfileName] = cfg;
        cfg.IsConfigured = true;
        var ini = new PresetIniService().Build(config);

        Assert.DoesNotContain("Qwen/Qwen3-8B", args);
        Assert.DoesNotContain("Qwen/Qwen3-8B", ini);
    }

    // ---- Hugging Face lookup (no network: a fake handler) ----------------------------------------

    private sealed class FakeHub : HttpMessageHandler
    {
        public readonly Dictionary<string, (HttpStatusCode Code, string Body)> Routes = new(StringComparer.Ordinal);
        public readonly List<string> Requested = new();

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var url = request.RequestUri!.ToString();
            Requested.Add(url);
            var (code, body) = Routes.TryGetValue(url, out var r) ? r : (HttpStatusCode.NotFound, "{}");
            return Task.FromResult(new HttpResponseMessage(code) { Content = new StringContent(body, Encoding.UTF8) });
        }
    }

    private const string GgufRepoCard = """
        # Qwen3-8B GGUF
        For thinking mode, use Temperature=0.6, TopP=0.95, TopK=20, and MinP=0.
        For non-thinking mode, use Temperature=0.7, TopP=0.8, TopK=20, and MinP=0.
        """;

    private static FakeHub QwenHub()
    {
        var hub = new FakeHub();
        hub.Routes["https://huggingface.co/api/models/unsloth/Qwen3-8B-GGUF"] = (HttpStatusCode.OK,
            """{"id":"unsloth/Qwen3-8B-GGUF","siblings":[{"rfilename":"README.md"},{"rfilename":"Qwen3-8B-Q4_K_M.gguf"}],"cardData":{"base_model":"Qwen/Qwen3-8B"}}""");
        hub.Routes["https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/README.md"] = (HttpStatusCode.OK, GgufRepoCard);
        hub.Routes["https://huggingface.co/api/models/Qwen/Qwen3-8B"] = (HttpStatusCode.OK,
            """{"id":"Qwen/Qwen3-8B","siblings":[{"rfilename":"README.md"},{"rfilename":"generation_config.json"}],"cardData":{"base_model":["Qwen/Qwen3-8B-Base"]}}""");
        hub.Routes["https://huggingface.co/Qwen/Qwen3-8B/resolve/main/generation_config.json"] = (HttpStatusCode.OK,
            """{"do_sample":true,"temperature":0.6,"top_k":20,"top_p":0.95}""");
        hub.Routes["https://huggingface.co/Qwen/Qwen3-8B/resolve/main/README.md"] = (HttpStatusCode.OK, GgufRepoCard);
        return hub;
    }

    [Fact]
    public async Task Lookup_FollowsTheGgufRepoToItsBaseModelsGenerationConfig()
    {
        var hub = QwenHub();
        var result = await new HuggingFace(hub).LookupAsync(new[] { "unsloth/Qwen3-8B-GGUF" }, null);

        Assert.Equal(new[] { "unsloth/Qwen3-8B-GGUF", "Qwen/Qwen3-8B" }, result.ReposChecked);
        Assert.Contains(result.Recommendations, r => r.Kind == SamplingSourceKind.GenerationConfig
                                                     && r.Source == "Qwen/Qwen3-8B generation_config.json"
                                                     && r.Values == new SamplingValues(0.6, 0.95, 20));
        // The same card text in both repos is listed once, from the first (most specific) repo.
        Assert.Single(result.Recommendations, r => r.Label == "Thinking");
        Assert.Equal("unsloth/Qwen3-8B-GGUF model card", result.Recommendations.First(r => r.Label == "Non-thinking").Source);
        // Qwen/Qwen3-8B has a generation_config, so its own base model isn't read.
        Assert.DoesNotContain(hub.Requested, u => u.Contains("Qwen3-8B-Base", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Lookup_GatedRepo_SaysSo()
    {
        var hub = new FakeHub();
        hub.Routes["https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct"] = (HttpStatusCode.OK,
            """{"id":"meta-llama/Llama-3.1-8B-Instruct","gated":"manual","siblings":[{"rfilename":"README.md"},{"rfilename":"generation_config.json"}]}""");
        hub.Routes["https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/main/generation_config.json"] = (HttpStatusCode.Unauthorized, "");
        hub.Routes["https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/main/README.md"] = (HttpStatusCode.Unauthorized, "");

        var result = await new HuggingFace(hub).LookupAsync(new[] { "meta-llama/Llama-3.1-8B-Instruct" }, null);

        Assert.Empty(result.Recommendations);
        Assert.Contains(result.Notes, n => n.Contains("gated", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Lookup_WithoutRepos_SearchesGgufReposByName()
    {
        var hub = QwenHub();
        hub.Routes["https://huggingface.co/api/models?search=Qwen3-8B&filter=gguf&sort=downloads&direction=-1&limit=5"] =
            (HttpStatusCode.OK, """[{"id":"unsloth/Qwen3-8B-GGUF"},{"id":"Qwen/Qwen3-8B-GGUF"}]""");

        var result = await new HuggingFace(hub).LookupAsync(Array.Empty<string>(), "Qwen3-8B");

        Assert.Equal("unsloth/Qwen3-8B-GGUF", result.ReposChecked[0]);
        Assert.Contains(result.Notes, n => n.Contains("most downloaded GGUF repo", StringComparison.Ordinal));
        Assert.NotEmpty(result.Recommendations);
    }

    [Fact]
    public async Task Lookup_UnknownRepo_IsANoteNotAnError()
    {
        var result = await new HuggingFace(new FakeHub()).LookupAsync(new[] { "nobody/nothing" }, null);

        Assert.Empty(result.Recommendations);
        Assert.Contains(result.Notes, n => n.Contains("wasn't found", StringComparison.Ordinal));
    }
}
