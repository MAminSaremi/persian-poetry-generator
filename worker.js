/* Runs the model off the main thread so the page stays responsive. */
importScripts('vendor/ort.min.js', 'engine.js');
let engine = null;
ort.env.wasm.wasmPaths = new URL('vendor/', self.location.href).href;
ort.env.wasm.numThreads = 1;            // no cross-origin isolation on static hosting -> single thread
ort.env.wasm.proxy = false;

async function init(base) {
  const cfg = await (await fetch(base + 'config.json')).json();
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const [enc, dec] = await Promise.all([
    ort.InferenceSession.create(base + 'encoder.onnx', opt),
    ort.InferenceSession.create(base + 'decoder.onnx', opt)]);
  engine = new PoetLib.PoetEngine(cfg, ort, enc, dec);
  return { version: cfg.model_version || 'unknown' };
}
self.onmessage = async (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === 'init') self.postMessage({ id, ok: true, result: await init(payload.base) });
    else if (type === 'generate') {
      const want = payload.n, seen = new Set([PoetLib.normalize(payload.first)]), res = [];
      for (let round = 0; round < 3 && res.length < want; round++) {
        for (const c of await engine.generate(payload.first, want * 2 - res.length, {})) {
          const k = PoetLib.normalize(c); if (k && !seen.has(k)) { seen.add(k); res.push(c); }
        }
      }
      self.postMessage({ id, ok: true, result: res.slice(0, want) });
    }
  } catch (e) { self.postMessage({ id, ok: false, error: String(e && e.message || e) }); }
};
