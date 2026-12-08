#!/usr/bin/env node
// A stand-in for llama-server for the benchmark tests. It answers /health (503 while "loading", then 200),
// /tokenize (one token per word) and /completion (with a timings object), and reports prompt speed that grows
// with -ub so the u-batch search has something to find.
//   FAKE_ARGS_FILE  append each start's arguments (one line per start) to this file
//   FAKE_FAIL_UB    exit as if out of memory when started with this -ub
//   FAKE_BEST_UB    prompt speed rises up to this -ub and falls after it (default 512)
import http from 'node:http';
import fs from 'node:fs';

const args = process.argv.slice(2);
if (args.includes('--help')) {
  console.log('usage: llama-server [options]\n  -m, --model FNAME\n  --port PORT\n  --load-mode MODE  none, mmap, mlock, mmap+mlock');
  process.exit(0);
}

const value = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const port = Number(value('--port', '8080'));
const host = value('--host', '127.0.0.1');
const ub = Number(value('-ub', '512'));

if (process.env.FAKE_ARGS_FILE) fs.appendFileSync(process.env.FAKE_ARGS_FILE, args.join(' ') + '\n');
if (process.env.FAKE_FAIL_UB && Number(process.env.FAKE_FAIL_UB) === ub) {
  console.error('ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9999.00 MiB on device 0: cudaMalloc failed: out of memory');
  process.exit(1);
}

const best = Number(process.env.FAKE_BEST_UB || '512');
const promptTps = ub <= best ? 300 * (ub / 128) : 300 * (best / 128) * 0.8;
let ready = false;
setTimeout(() => { ready = true; }, 300);

const readBody = (req) => new Promise((resolve) => {
  let data = '';
  req.on('data', (c) => { data += c; });
  req.on('end', () => { try { resolve(JSON.parse(data || '{}')); } catch { resolve({}); } });
});

http.createServer(async (req, res) => {
  const send = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
  if (req.url === '/health') return ready ? send(200, { status: 'ok' }) : send(503, { error: { message: 'Loading model' } });
  if (req.method === 'POST' && req.url === '/tokenize') {
    const body = await readBody(req);
    const n = String(body.content || '').split(/\s+/).filter(Boolean).length;
    return send(200, { tokens: Array.from({ length: n }, (_, i) => i) });
  }
  if (req.method === 'POST' && req.url === '/completion') {
    const body = await readBody(req);
    const promptN = String(body.prompt || '').split(/\s+/).filter(Boolean).length;
    const predicted = Number(body.n_predict || 16);
    return send(200, {
      content: ' x'.repeat(predicted),
      timings: {
        prompt_n: promptN, prompt_ms: promptN / promptTps * 1000, prompt_per_second: promptTps,
        predicted_n: predicted, predicted_ms: predicted / 44 * 1000, predicted_per_second: 44.0,
        draft_n: 40, draft_n_accepted: 30
      }
    });
  }
  send(404, { error: 'not found' });
}).listen(port, host, () => console.log(`main: server is listening on http://${host}:${port}`));
