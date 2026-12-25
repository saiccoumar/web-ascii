// Conversion worker: holds the source image, caches edge maps, lazily loads models.
import { run, edgeMap } from "./algorithms.js";
import { parseClassical } from "./classical.js";

// Deep models always try WebGPU first and fall back to multithreaded WASM if the device
// has no WebGPU adapter, or if creating or running the GPU session fails.
// Classical ONNX models (kNN, SVM) always use WASM.
// Messages that arrive while the backend is still being chosen are replayed afterwards.
const early = [];
self.onmessage = (e) => early.push(e);
const DEEP = new Set(["nn", "cnn", "resnet", "mobile", "ae"]);
const GPU_CHUNK = 8192;
let gpu = false;
if (navigator.gpu) {
  // Prefer the discrete GPU on dual-GPU machines (the browser may still choose).
  try { gpu = !!(await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })); } catch { gpu = false; }
}
const ort = gpu
  ? await import("../vendor/ort/ort.webgpu.min.mjs")
  : await import("../vendor/ort/ort.wasm.min.mjs");
ort.env.logLevel = "error";
if (gpu) ort.env.webgpu.powerPreference = "high-performance";
ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 1) : 1;

// Model file per backend: cnn has an fp32 copy for the GPU (its int8 layers have no
// WebGPU kernel); the int8 cnn.onnx is the smaller CPU download.
const GPU_FILE = { cnn: "cnn_gpu" };
const gpuFile = (name) => (gpu && DEEP.has(name) ? GPU_FILE[name] || name : name);

let src = null; // { rgba, w, h, id }
const edgeCache = new Map();
let createQueue = Promise.resolve();
const sessions = new Map(), classical = new Map(), jsons = new Map();

const memo = (map, key, make) => {
  if (!map.has(key)) map.set(key, make().catch((e) => { map.delete(key); throw e; }));
  return map.get(key);
};

async function fetchProgress(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get("content-length") || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    postMessage({ type: "progress", label, got, total });
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  postMessage({ type: "progress", label, got, total, done: true });
  return buf.buffer;
}

const ctx = {
  json: (name) => memo(jsons, name, () => fetch(`../models/${name}.json`).then((r) => r.json())),
  classical: (name) => memo(classical, name, async () => parseClassical(await fetchProgress(`../models/${name}.bin`, name))),
  bytes: (file) => memo(jsons, "onnx:" + file, () => fetchProgress(`../models/${file}.onnx`, file)),
  // Resolves to { s: InferenceSession, be: "gpu" | "cpu" }. ORT allows only one WebGPU
  // session creation at a time, so creations are queued.
  session: (name, cpuOnly = false) => memo(sessions, name + (cpuOnly ? "|cpu" : ""), async () => {
    const create = async (file, be) => {
      const buf = await ctx.bytes(file);
      const make = () => ort.InferenceSession.create(new Uint8Array(buf), {
        executionProviders: be === "gpu" ? ["webgpu", "wasm"] : ["wasm"],
        graphOptimizationLevel: "all", logSeverityLevel: 3,
      });
      const p = createQueue.then(make, make);
      createQueue = p.catch(() => {});
      const s = await p;
      jsons.delete("onnx:" + file); // the session holds the weights now
      return { s, be };
    };
    if (!cpuOnly && gpu && DEEP.has(name)) {
      try { return await create(gpuFile(name), "gpu"); }
      catch (e) { console.warn(`WebGPU session failed for ${name}; using CPU`, e); }
    }
    return create(name, "cpu");
  }),
  used: {},
  // Run a model over n rows of `data` in chunks (keeps kNN's [n, 20000] distance matrix small).
  async onnx(name, data, n, rowShape = [1, 10, 10], input = "tiles", chunk = 512) {
    let { s, be } = await ctx.session(name);
    const runAll = async (s, chunk) => {
      const row = rowShape.reduce((a, b) => a * b, 1);
      const parts = [];
      let outRow = 0, Ctor = Float32Array;
      for (let i = 0; i < n; i += chunk) {
        const m = Math.min(chunk, n - i);
        const t = new ort.Tensor("float32", data.subarray(i * row, (i + m) * row), [m, ...rowShape]);
        const o = (await s.run({ [input]: t })).out;
        outRow = o.data.length / m; Ctor = o.data.constructor;
        parts.push(o.data);
      }
      const out = new Ctor(n * outRow);
      let off = 0;
      for (const p of parts) { out.set(p, off); off += p.length; }
      return out;
    };
    let out;
    if (be === "gpu") {
      try { out = await runAll(s, Math.max(chunk, GPU_CHUNK)); }
      catch (e) {
        // GPU run failed (lost device, out of memory...): switch this model to the CPU for good.
        console.warn(`WebGPU run failed for ${name}; using CPU`, e);
        sessions.set(name, ctx.session(name, true));
        ({ s, be } = await sessions.get(name));
      }
    }
    if (!out) out = await runAll(s, chunk);
    ctx.used[name] = be;
    return out;
  },
  // Full-resolution intermediates (edge maps, filtered images), cached per source image.
  memo(key, make) {
    key = src.id + "|" + key;
    if (!edgeCache.has(key)) {
      if (edgeCache.size > 6) edgeCache.delete(edgeCache.keys().next().value);
      edgeCache.set(key, make());
    }
    return edgeCache.get(key);
  },
  cached(kind, s, p) {
    return ctx.memo([kind, p.ded ? "ded" : "canny", p.low, p.high].join("|"), () => edgeMap(s, p));
  },
};

const handle = async ({ data: m }) => {
  if (m.type === "image") {
    src = { rgba: m.rgba, w: m.w, h: m.h, id: m.id };
    edgeCache.clear();
    return;
  }
  if (m.type === "preload") {
    // Warm a model in the background without blocking conversions.
    const p = m.kind === "onnx" ? ctx.session(m.name) : ctx.classical(m.name);
    p.catch(() => {});
    return;
  }
  if (m.type === "run") {
    if (!src) return postMessage({ type: "result", gen: m.gen, error: "no image" });
    try {
      const t0 = performance.now();
      ctx.used = {};
      const r = await run(ctx, src, m.params);
      r.used = ctx.used;
      r.timings.total = performance.now() - t0;
      postMessage({ type: "result", gen: m.gen, ...r }, r.colours ? [r.colours.buffer] : []);
    } catch (e) {
      postMessage({ type: "result", gen: m.gen, error: String(e && e.message || e) });
    }
  }
};
self.onmessage = handle;
postMessage({ type: "ready", threads: ort.env.wasm.numThreads, gpu });
for (const e of early.splice(0)) handle(e);
