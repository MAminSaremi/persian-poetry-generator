/* Poet engine: tokenizer + top-p sampling loop on top of two ONNX sessions.
   Works in a Worker (browser) and in Node (for tests). */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------- tokenizer
  const DIACRITICS = /[\u064B-\u065F\u0670\u0640]/g;      // harakat, dagger alif, tatweel
  const SUFFIX = ['ها', 'های', 'ترین', 'تر'];
  function normalize(t) {
    t = String(t).normalize('NFC')
      .replace(/ي/g, 'ی').replace(/ك/g, 'ک').replace(/ۀ/g, 'هٔ')
      .replace(DIACRITICS, '')
      .replace(/[\u200B\u200E\u200F\uFEFF]/g, '')
      .replace(/[ \t\r\n\u00A0]+/g, ' ').trim();
    t = t.replace(/(^|\s)(ن?می) (?=[\u0621-\u06CC])/g, '$1$2\u200c');          // «می کنم» -> «می‌کنم»
    for (const s of SUFFIX) t = t.replace(new RegExp('([\\u0621-\\u06CC]) ' + s + '(?=\\s|$)', 'g'), '$1\u200c' + s);
    return t;
  }
  const PUNCT = /([.,،؛:؟?!()«»"'…\-–—])/g;
  const IS_PUNCT = /^[.,،؛:؟?!()«»"'…\-–—]$/;
  function tokenize(text, cfg) {
    const keep = new Set((cfg && cfg.punct_tokens) || []);
    return normalize(text).replace(PUNCT, ' $1 ').split(/\s+/).filter(w => w && (!IS_PUNCT.test(w) || keep.has(w)));
  }
  function encode(text, cfg) { return tokenize(text, cfg).map(w => (w in cfg.word_to_id ? cfg.word_to_id[w] : cfg.unk_id)); }

  // ---------------------------------------------------------------- sampling
  /** one decoding step: returns next token id. Mirrors the training script's generation(). */
  function pickNext(logits, gen, cfg, step, o, rand) {
    const V = logits.length, s = new Float64Array(V);
    for (let i = 0; i < V; i++) s[i] = logits[i];
    for (const t of new Set(gen)) s[t] = s[t] > 0 ? s[t] / o.repetitionPenalty : s[t] * o.repetitionPenalty;
    for (let i = 0; i < V; i++) s[i] /= o.temperature;
    s[cfg.sos_id] = s[cfg.unk_id] = s[cfg.pad_id] = -Infinity;
    if (gen.length) s[gen[gen.length - 1]] = -Infinity;
    if (step < o.minTokens) s[cfg.eos_id] = -Infinity;
    const idx = Array.from({ length: V }, (_, i) => i).sort((a, b) => s[b] - s[a]);
    const mx = s[idx[0]];
    const p = new Float64Array(V); let z = 0;
    for (let k = 0; k < V; k++) { const e = Math.exp(s[idx[k]] - mx); p[k] = e; z += e; }
    let cum = 0, keepN = 0; const cums = new Float64Array(V);
    for (let k = 0; k < V; k++) { cum += p[k] / z; cums[k] = cum; }
    // remove = cum > topP, shifted by one so the first token crossing the threshold is kept
    for (let k = 0; k < V; k++) { const remove = k > 0 && cums[k - 1] > o.topP; if (!remove) keepN = k + 1; else break; }
    let zz = 0; for (let k = 0; k < keepN; k++) zz += p[k];
    let r = rand() * zz;
    for (let k = 0; k < keepN; k++) { r -= p[k]; if (r <= 0) return idx[k]; }
    return idx[keepN - 1];
  }

  // ---------------------------------------------------------------- engine
  class PoetEngine {
    constructor(cfg, ort, encoder, decoder) { this.cfg = cfg; this.ort = ort; this.enc = encoder; this.dec = decoder; }
    opts(over) {
      const g = this.cfg.gen || {};
      return Object.assign({ topP: g.top_p ?? 0.85, temperature: g.temperature ?? 1.0,
        repetitionPenalty: g.repetition_penalty ?? 1.2, minTokens: g.min_tokens ?? 3,
        newTokens: Math.min(35, (this.cfg.max_tgt_len || 18) - 1) }, over || {});
    }
    async generate(first, n, over, rand) {
      rand = rand || Math.random;
      const o = this.opts(over), T = this.ort.Tensor, cfg = this.cfg;
      const ids = encode(first, cfg);
      if (!ids.length) return [];
      const src = new T('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]);
      const e = await this.enc.run({ source: src });
      const out = [];
      for (let c = 0; c < n; c++) {
        const gen = [];
        for (let step = 0; step < o.newTokens; step++) {
          const dIn = new T('int64', BigInt64Array.from([cfg.sos_id, ...gen], BigInt), [1, gen.length + 1]);
          const r = await this.dec.run({ decoder_input: dIn, memory: e.memory, source_embedded: e.source_embedded, source_mask: e.source_mask });
          const next = pickNext(Float32Array.from(r.logits.data), gen, cfg, step, o, rand);
          if (next === cfg.eos_id) break;
          gen.push(next);
        }
        out.push(gen.map(i => cfg.vocab[i]).join(' '));
      }
      return out;
    }
  }

  const api = { PoetEngine, normalize, tokenize, encode, pickNext };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PoetLib = api;
})(typeof self !== 'undefined' ? self : this);
