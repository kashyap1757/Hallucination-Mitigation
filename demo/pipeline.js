// HalluciGuard in the browser: the same four stages as src/run_benchmark_eval.py,
// ported to transformers.js so the whole pipeline runs on the visitor's machine.
//
//   1. RAG     all-MiniLM-L6-v2 embeddings, cosine top-3 over the 2928 passages
//   2. LLM     Llama-3.2-1B-Instruct (4-bit), N = 5 sampled answers + token log-probs
//   3. Verify  semantic entropy (bidirectional DeBERTa NLI) + NLI vs. the context
//   4. Gate    logistic H-score fitted on 2100 real Llama-3.2 answers
//
// The library is passed in (`T`), so the same file runs in the page (CDN import)
// and in the Bun test that compares it with the Python pipeline.

const EMBED_MODEL = 'Xenova/all-MiniLM-L6-v2';
const NLI_MODEL = 'Xenova/nli-deberta-v3-base';
const LLM_MODEL = 'onnx-community/Llama-3.2-1B-Instruct-ONNX';
const SYSTEM_PROMPT =
  'You are a factual question-answering assistant. Answer the question with a ' +
  'short, direct answer: a few words or one sentence. Do not explain.';
const N_SAMPLES = 5, TOP_K = 3, MAX_NEW_TOKENS = 40, TEMPERATURE = 0.7, TOP_P = 0.9, TOP_K_SAMPLE = 50;

// ── small numeric helpers ──────────────────────────────────────────────────
function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (m / 1024)
      : e === 31 ? (m ? NaN : s * Infinity)
      : s * 2 ** (e - 15) * (1 + m / 1024);
  }
  return out;
}
const softmax = (xs) => { const m = Math.max(...xs); const e = xs.map((x) => Math.exp(x - m)); const z = e.reduce((a, b) => a + b, 0); return e.map((x) => x / z); };
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const argmax = (xs) => xs.indexOf(Math.max(...xs));

function norm(s) {
  return s.toLowerCase().replace(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g, '')
    .replace(/\b(a|an|the)\b/g, ' ').split(/\s+/).filter(Boolean).join(' ');
}
function clean(text) {
  text = text.trim().replace(/^(answer|a)\s*:\s*/i, '');
  return text.split('\n')[0].trim() || "I don't know.";
}
function today() { // matches Python's strftime("%d %b %Y") in the Llama chat template
  const d = new Date(), mon = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ');
  return `${String(d.getDate()).padStart(2, '0')} ${mon[d.getMonth()]} ${d.getFullYear()}`;
}
function buildPrompt(question, context) {
  const user = `Context:\n${context}\n\nUse the context if it is relevant.\n\nQuestion: ${question}\nAnswer:`;
  return '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n' +
    `Cutting Knowledge Date: December 2023\nToday Date: ${today()}\n\n${SYSTEM_PROMPT}<|eot_id|>` +
    `<|start_header_id|>user<|end_header_id|>\n\n${user}<|eot_id|>` +
    '<|start_header_id|>assistant<|end_header_id|>\n\n';
}

// ── the guard ───────────────────────────────────────────────────────────────
export async function createGuard(T, { dataUrl, device = 'wasm', llmDtype = 'q4f16', cpuDevice = 'wasm', fetchFn = fetch, onProgress = () => {} } = {}) {
  const getJSON = async (f) => (await fetchFn(`${dataUrl}/${f}`)).json();
  const [docs, hscore, vecBuf] = await Promise.all([
    getJSON('passages.json'), getJSON('hscore.json'),
    fetchFn(`${dataUrl}/passages_minilm.f16`).then((r) => r.arrayBuffer()),
  ]);
  const vecs = f16ToF32(new Uint16Array(vecBuf)), dim = 384;

  const progress = (name) => (p) => onProgress({ model: name, ...p });
  const embed = await T.pipeline('feature-extraction', EMBED_MODEL,
    { dtype: 'fp32', device: cpuDevice, progress_callback: progress('embedder') });
  const nliTok = await T.AutoTokenizer.from_pretrained(NLI_MODEL);
  const nliModel = await T.AutoModelForSequenceClassification.from_pretrained(NLI_MODEL,
    { dtype: 'fp16', device: cpuDevice, progress_callback: progress('nli') });
  const llmTok = await T.AutoTokenizer.from_pretrained(LLM_MODEL);
  const llm = await T.AutoModelForCausalLM.from_pretrained(LLM_MODEL,
    { dtype: llmDtype, device, progress_callback: progress('llm') });

  const id2label = nliModel.config.id2label;
  const ENT = +Object.keys(id2label).find((k) => id2label[k].toLowerCase() === 'entailment');
  const CON = +Object.keys(id2label).find((k) => id2label[k].toLowerCase() === 'contradiction');
  const probe = nliTok('a', { text_pair: 'b' }).input_ids.tolist()[0].map(Number);
  const CLS = probe[0], SEP = probe[probe.length - 1];
  const nliInputs = nliModel.sessions?.model?.inputNames ?? ['input_ids', 'attention_mask', 'token_type_ids'];

  // NLI over (premise, hypothesis) pairs. The premise is cut first when the
  // pair is too long ("only_first" truncation, as in the Python pipeline).
  async function nliProbs(pairs, batch = 8) {
    const out = [];
    for (let s = 0; s < pairs.length; s += batch) {
      const rows = pairs.slice(s, s + batch).map(([p, h]) => {
        const pi = nliTok.encode(p, { add_special_tokens: false });
        const hi = nliTok.encode(h, { add_special_tokens: false }).slice(0, 256);
        const pt = pi.slice(0, 512 - hi.length - 3);
        const ids = [CLS, ...pt, SEP, ...hi, SEP];
        const tt = ids.map((_, i) => (i >= pt.length + 2 ? 1 : 0));
        return { ids, tt };
      });
      const L = Math.max(...rows.map((r) => r.ids.length));
      const pad = (a, v) => [...a, ...Array(L - a.length).fill(v)];
      const big = (a) => BigInt64Array.from(a.flat().map(BigInt));
      const feeds = {
        input_ids: new T.Tensor('int64', big(rows.map((r) => pad(r.ids, 0))), [rows.length, L]),
        attention_mask: new T.Tensor('int64', big(rows.map((r) => pad(r.ids.map(() => 1), 0))), [rows.length, L]),
      };
      if (nliInputs.includes('token_type_ids'))
        feeds.token_type_ids = new T.Tensor('int64', big(rows.map((r) => pad(r.tt, 0))), [rows.length, L]);
      const { logits } = await nliModel(feeds);
      const data = Array.from(logits.data), C = logits.dims[1];
      for (let i = 0; i < rows.length; i++) out.push(softmax(data.slice(i * C, (i + 1) * C)));
    }
    return out;
  }

  // Records the log-prob of each sampled token under the raw model logits (as
  // Python's output_logits), then applies temperature and top-p for sampling.
  class SampleAndRecord extends T.LogitsProcessor {
    constructor() { super(); this.prev = null; this.lp = []; }
    record(input_ids) {
      if (!this.prev) return;
      const { data, lse, V } = this.prev;
      input_ids.forEach((row, b) => this.lp[b].push(data[b * V + Number(row.at(-1))] - lse[b]));
    }
    _call(input_ids, logits) {
      this.record(input_ids);
      const [B, V] = logits.dims, x = logits.data;
      if (!this.lp.length) this.lp = Array.from({ length: B }, () => []);
      const lse = new Float64Array(B);
      for (let b = 0; b < B; b++) {
        let m = -Infinity; for (let i = b * V; i < (b + 1) * V; i++) if (x[i] > m) m = x[i];
        let z = 0; for (let i = b * V; i < (b + 1) * V; i++) z += Math.exp(x[i] - m);
        lse[b] = m + Math.log(z);
      }
      this.prev = { data: Float32Array.from(x), lse, V };
      // Same warpers, same order as Hugging Face's Python generate():
      // temperature → top-k (50) → top-p (0.9). Every other token gets -inf.
      for (let b = 0; b < B; b++) {
        const off = b * V, top = []; // the 50 highest logits, kept sorted (desc)
        for (let i = 0; i < V; i++) {
          const v = x[off + i];
          if (top.length < TOP_K_SAMPLE || v > x[off + top[top.length - 1]]) {
            let k = Math.min(top.length, TOP_K_SAMPLE - 1);
            if (top.length < TOP_K_SAMPLE) top.push(i);
            while (k > 0 && x[off + top[k - 1]] < v) { top[k] = top[k - 1]; k--; }
            top[k] = i;
          }
        }
        const scaled = top.map((i) => x[off + i] / TEMPERATURE);
        const p = softmax(scaled);
        let cum = 0, keep = 0;
        while (keep < p.length) { cum += p[keep++]; if (cum >= TOP_P) break; }
        x.fill(-Infinity, off, off + V);
        for (let k = 0; k < keep; k++) x[off + top[k]] = scaled[k];
      }
      return logits;
    }
  }

  async function generate(prompt) {
    const enc = llmTok(Array(N_SAMPLES).fill(prompt), { add_special_tokens: false });
    const rec = new SampleAndRecord();
    // temperature 1 switches off the library's warper; ours does temperature/top-k/top-p.
    const seqs = await llm.generate({
      ...enc, max_new_tokens: MAX_NEW_TOKENS, do_sample: true, temperature: 1.0,
      top_k: 50, top_p: 1.0, logits_processor: [rec],
    });
    const rows = seqs.tolist().map((r) => r.map(Number));
    rec.record(rows);
    const start = enc.input_ids.dims[1], eos = new Set([128001, 128008, 128009, 128004]);
    return rows.map((r, b) => {
      const toks = r.slice(start);
      let L = toks.findIndex((t) => eos.has(t)); if (L < 0) L = toks.length;
      const lps = rec.lp[b].slice(0, Math.max(L, 1));
      return { text: clean(llmTok.decode(toks.slice(0, L), { skip_special_tokens: true })),
        logprob: lps.reduce((a, c) => a + c, 0) / lps.length };
    });
  }

  async function semanticClusters(question, samples) {
    const key = (s) => norm(s.text) || s.text;
    const uniq = [...new Set(samples.map(key))];
    const pairs = [], owners = [];
    uniq.forEach((a, i) => uniq.forEach((b, j) => { if (i !== j) { pairs.push([`${question} ${a}`, `${question} ${b}`]); owners.push(`${i},${j}`); } }));
    const probs = await nliProbs(pairs);
    const entails = Object.fromEntries(owners.map((o, k) => [o, argmax(probs[k]) === ENT]));
    const reps = [], assign = {};
    uniq.forEach((_, i) => {
      const c = reps.findIndex((r) => entails[`${i},${r}`] && entails[`${r},${i}`]);
      if (c >= 0) assign[i] = c; else { assign[i] = reps.length; reps.push(i); }
    });
    const labels = samples.map((s) => assign[uniq.indexOf(key(s))]);
    const n = samples.length, counts = {};
    labels.forEach((l) => { counts[l] = (counts[l] || 0) + 1; });
    let ent = n > 1 ? -Object.values(counts).reduce((a, c) => a + (c / n) * Math.log(c / n), 0) / Math.log(n) : 0;
    ent = Math.max(0, ent);
    const conf = (c) => Math.max(...samples.filter((_, i) => labels[i] === c).map((s) => s.logprob));
    const best = Object.keys(counts).map(Number).sort((a, b) => counts[b] - counts[a] || conf(b) - conf(a))[0];
    const chosen = samples.filter((_, i) => labels[i] === best).sort((a, b) => b.logprob - a.logprob)[0];
    return { entropy: ent, chosen, labels, best };
  }

  async function run(question, onStage = () => {}) {
    const t0 = performance.now(), timings = {};
    onStage('retrieval');
    const q = (await embed(question, { pooling: 'mean', normalize: true })).data;
    const scores = new Float32Array(docs.length);
    for (let d = 0; d < docs.length; d++) { let s = 0; for (let k = 0; k < dim; k++) s += q[k] * vecs[d * dim + k]; scores[d] = s; }
    const top = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]).slice(0, TOP_K);
    const hits = top.map((j) => ({ text: docs[j].slice(0, 800), score: scores[j] }));
    const context = hits.map((h) => h.text).join('\n\n');
    const retrieval = hits[0].score;
    timings.retrieval = (performance.now() - t0) / 1000;

    onStage('generation');
    let t = performance.now();
    const samples = await generate(buildPrompt(question, context));
    timings.generation = (performance.now() - t) / 1000;

    onStage('verification');
    t = performance.now();
    const { entropy, chosen, labels, best } = await semanticClusters(question, samples);
    const [p] = await nliProbs([[context, `${question} ${chosen.text}`]]);
    const entail = p[ENT], contra = p[CON];
    timings.verification = (performance.now() - t) / 1000;

    const feats = { semantic_entropy: entropy, nli_gap: 1 - entail, nli_contradiction: contra,
      neg_logprob: -chosen.logprob, retrieval_gap: 1 - retrieval };
    const contrib = Object.fromEntries(hscore.features.map((f) => [f, hscore.coef[f] * feats[f]]));
    const h = sigmoid(hscore.intercept + Object.values(contrib).reduce((a, c) => a + c, 0));
    timings.total = (performance.now() - t0) / 1000;
    return { question, answer: chosen.text, h, threshold: hscore.threshold, flagged: h >= hscore.threshold,
      samples, labels, best, entropy, entail, contra, logprob: chosen.logprob, retrieval,
      hits, feats, contrib, intercept: hscore.intercept, timings };
  }

  return { run, hscore };
}
