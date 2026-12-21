using System;
using System.Globalization;
using LlamaLauncher.Models;

namespace LlamaLauncher.Services;

/// <summary>
/// The address of llama-server's built-in web chat for a profile, for the "Web UI" button next to Load / Stop.
/// Follows the same rules llama-server does: Extra arguments come after the profile's own --host / --port on the
/// command line, so a --host, --port, --api-prefix or --no-webui there wins (the last one given counts).
/// </summary>
public static class ServerWebAddress
{
    /// <summary>
    /// The URL to open, or null when this profile has no web page to open; <paramref name="reason"/> then says why.
    /// </summary>
    public static string? For(ModelConfig cfg, out string? reason)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        reason = null;

        var host = cfg.Host ?? string.Empty;
        var port = cfg.Port;
        var prefix = string.Empty;
        var tls = false;
        var webUi = true;

        var tokens = ExtraArgs.Tokenize(cfg.ExtraArgs);
        for (var i = 0; i < tokens.Count; i++)
        {
            var tok = tokens[i];
            var eq = tok.StartsWith("--", StringComparison.Ordinal) ? tok.IndexOf('=') : -1;
            var name = eq > 0 ? tok[..eq] : tok;
            string? Value()
            {
                if (eq > 0) return tok[(eq + 1)..];
                return i + 1 < tokens.Count ? tokens[++i] : null;
            }

            switch (name)
            {
                case "--host":
                    host = Value() ?? host;
                    break;
                case "--port":
                    if (int.TryParse(Value(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var p)) port = p;
                    break;
                case "--api-prefix":
                    prefix = Value() ?? prefix;
                    break;
                case "--ssl-cert-file":
                    tls = !string.IsNullOrWhiteSpace(Value());
                    break;
                case "--no-webui":
                    webUi = false;
                    break;
                case "--webui":
                    webUi = true;
                    break;
            }
        }

        if (!webUi)
        {
            reason = "This profile turns llama-server's web page off (--no-webui in Extra arguments).";
            return null;
        }

        host = host.Trim();
        if (host.EndsWith(".sock", StringComparison.OrdinalIgnoreCase))
        {
            reason = "This profile listens on a Unix socket, which a browser can't open.";
            return null;
        }

        if (port is <= 0 or > 65535)
        {
            reason = "This profile's port isn't a valid port number.";
            return null;
        }

        // 0.0.0.0 / :: mean "all interfaces" when listening; the browser on this PC connects to loopback.
        if (host is "" or "0.0.0.0" or "::" or "[::]") host = "127.0.0.1";
        if (host.Contains(':') && !host.StartsWith('[')) host = "[" + host + "]";

        prefix = prefix.Trim().Trim('/');
        var path = prefix.Length == 0 ? "/" : "/" + prefix + "/";

        return string.Create(CultureInfo.InvariantCulture, $"{(tls ? "https" : "http")}://{host}:{port}{path}");
    }
}
