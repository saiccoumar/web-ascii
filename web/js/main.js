import { ALGORITHMS } from "./algorithms.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

// ---------------------------------------------------------------- state + URL hash
const DEFAULTS = { algo: "cnn", factor: 2.5, low: 0, high: 50,
  ded: false, binarize: false, ae: false, hog: true, color: false, paper: false, overlay: false, max: 1600 };
const SHORT = { algo: "a", factor: "f", low: "lo", high: "hi", ded: "ded", binarize: "bin",
  ae: "ae", hog: "hog", color: "c", paper: "p", overlay: "ov", max: "max" };
const state = { ...DEFAULTS };

function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  for (const [k, s] of Object.entries(SHORT)) {
    if (!q.has(s)) continue;
    const v = q.get(s), d = DEFAULTS[k];
    state[k] = typeof d === "boolean" ? v === "1" : typeof d === "number" ? +v : v;
  }
  if (!ALGORITHMS[state.algo]) state.algo = DEFAULTS.algo;
}
function writeHash() {
  const q = new URLSearchParams();
  for (const [k, s] of Object.entries(SHORT)) {
    if (state[k] === DEFAULTS[k]) continue;
    q.set(s, typeof state[k] === "boolean" ? (state[k] ? "1" : "0") : state[k]);
  }
  history.replaceState(null, "", "#" + q.toString());
}

// ---------------------------------------------------------------- worker
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let hasGPU = false;
let gen = 0, busy = false, pending = false, hasImage = false, last = null;
const loads = new Map();

worker.onmessage = ({ data: m }) => {
  if (m.type === "progress") return progress(m);
  if (m.type === "ready") {
    hasGPU = m.gpu; threads = m.threads;
    $("#t-dev").title = m.gpu ? "WebGPU available" : "WebGPU unavailable: all models run on the CPU (WASM)";
    devLabel(); syncControls(); renderMenu();
    return;
  }
  if (m.type === "result") {
    busy = false;
    if (m.error) { ticker(m.error, "err"); }
    else if (m.gen === gen) { last = m; draw(); stats(m); devLabel(m.used); ticker(`${ALGORITHMS[state.algo].label} · ${m.cols}×${m.rows}`); }
    if (pending) { pending = false; convert(); }
  }
};

function convert() {
  if (!hasImage) return;
  if (busy) { pending = true; return; }
  busy = true;
  gen++;
  ticker(`converting · ${ALGORITHMS[state.algo].label}`, "busy");
  const { algo, factor, low, high, ded, binarize, ae, hog, color } = state;
  worker.postMessage({ type: "run", gen, params: { algo, factor, low, high, ded, binarize, ae, hog, color } });
}
let debounce = 0;
const schedule = () => { clearTimeout(debounce); debounce = setTimeout(convert, 16); };

function progress(m) {
  const box = $("#loader");
  if (m.done) { loads.delete(m.label); sizes.loaded.add(m.label); renderMenu(); }
  else loads.set(m.label, m);
  if (!loads.size) { box.hidden = true; return; }
  const p = [...loads.values()][0];
  box.hidden = false;
  $("#ld-label").textContent = `loading ${p.label} · ${(p.got / 1e6).toFixed(1)}${p.total ? " / " + (p.total / 1e6).toFixed(1) : ""} MB`;
  $("#ld-fill").style.width = p.total ? `${(100 * p.got) / p.total}%` : "30%";
}

// ---------------------------------------------------------------- image input
let srcId = 0, srcBlob = null;
async function loadImage(blob, name = "image") {
  try {
    const bmp = await createImageBitmap(blob);
    srcBlob = blob;
    let w = bmp.width, h = bmp.height;
    const cap = state.max || Infinity;
    if (Math.max(w, h) > cap) { const s = cap / Math.max(w, h); w = Math.round(w * s); h = Math.round(h * s); }
    const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.drawImage(bmp, 0, 0, w, h);
    const rgba = g.getImageData(0, 0, w, h).data;
    worker.postMessage({ type: "image", rgba, w, h, id: ++srcId }, [rgba.buffer]);
    const url = URL.createObjectURL(blob);
    $("#ref-img").src = url; $("#overlay-img").src = url;
    $("#ref-dim").textContent = `${bmp.width}×${bmp.height}${w !== bmp.width ? " → " + w : ""}`;
    document.body.classList.add("has-img");
    hasImage = true;
    ticker(`loaded ${name}`);
    convert();
  } catch (e) { ticker("could not read image: " + e.message, "err"); }
}
const pick = () => $("#file").click();
$("#file").onchange = (e) => e.target.files[0] && loadImage(e.target.files[0], e.target.files[0].name);
$("#open").onclick = pick; $("#empty-open").onclick = pick; $("#ref").onclick = pick;
$("#ref-min").onclick = (e) => {
  e.stopPropagation();
  const m = $("#ref").classList.toggle("min");
  e.target.textContent = m ? "[+]" : "[–]";
};
$("#paste-hint").onclick = async () => {
  try {
    for (const item of await navigator.clipboard.read())
      for (const t of item.types) if (t.startsWith("image/")) return loadImage(await item.getType(t), "clipboard");
    toast("no image on clipboard");
  } catch { toast("press ctrl+v to paste"); }
};
addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (f) loadImage(f.getAsFile(), "clipboard");
});
let dragDepth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); if (++dragDepth === 1) document.body.classList.add("dragging"); });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
  const f = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
  if (f) loadImage(f, f.name); else toast("not an image");
});

async function initSamples() {
  const list = await fetch("samples/index.json").then((r) => r.json()).catch(() => []);
  const box = $("#samples");
  for (const s of list) {
    const b = document.createElement("button");
    b.style.backgroundImage = `url(samples/${s})`;
    b.title = s;
    b.onclick = async () => {
      $$(".samples button").forEach((x) => x.classList.toggle("on", x === b));
      loadImage(await fetch(`samples/${s}`).then((r) => r.blob()), s);
    };
    box.append(b);
  }
}

// ---------------------------------------------------------------- controls
const sizes = { bytes: {}, loaded: new Set() };
const MODEL_FILE = (a) => ({ knn: "knn", svm: "svm", rforest: "rf" }[a] ? `${{ knn: "knn", svm: "svm", rforest: "rf" }[a]}_${state.hog ? "hog" : "raw"}` : ALGORITHMS[a].group === "deep" ? a : null);
// The file this device downloads for model f: GPU devices get cnn's fp32 copy.
const dlFile = (f) => (f === "cnn" && hasGPU ? "cnn_gpu" : f);
const fmtMB = (b) => (b >= 1e6 ? (b / 1e6).toFixed(b >= 1e7 ? 0 : 1) + "M" : Math.round(b / 1e3) + "K");

function renderMenu() {
  const ul = $("#algos");
  ul.innerHTML = "";
  let grp = null, i = 0;
  const groups = { basic: "direct mapping", match: "template", classical: "classical ml", deep: "deep learning" };
  for (const [k, a] of Object.entries(ALGORITHMS)) {
    if (a.group !== grp) { grp = a.group; const g = document.createElement("li"); g.className = "grp"; g.textContent = groups[grp]; ul.append(g); }
    const li = document.createElement("li");
    li.className = "item" + (k === state.algo ? " on" : "");
    const f = MODEL_FILE(k), key = i < 10 ? (i + 1) % 10 : "";
    const df = dlFile(f);
    const size = f ? (sizes.loaded.has(df) ? "ready" : sizes.bytes[df] ? fmtMB(sizes.bytes[df]) : "") : "";
    li.innerHTML = `<span class="k">${key}</span><span class="n">${a.label}</span><span class="s">${size}</span>`;
    li.title = a.desc;
    li.onclick = () => set({ algo: k });
    ul.append(li); i++;
  }
  let d = ul.nextElementSibling;
  if (!d) { d = document.createElement("div"); d.className = "desc"; ul.after(d); }
  d.textContent = "› " + ALGORITHMS[state.algo].desc;
}

function syncControls() {
  const g = ALGORITHMS[state.algo].group, a = state.algo;
  const learned = ["match", "classical", "deep"].includes(g);
  const vis = {
    learned,
    canny: (learned && !state.ded) || a === "pitur",
    binarize: g === "classical" || g === "deep",
    classical: g === "classical",
  };
  $$("[data-show]").forEach((el) => el.toggleAttribute("data-hidden", !vis[el.dataset.show]));
  $$(".seg").forEach((s) => s.querySelectorAll("button").forEach((b) => b.classList.toggle("on", String(state[s.dataset.for]) === b.dataset.v)));
  for (const id of ["factor", "low", "high"]) $("#" + id).value = state[id];
  for (const id of ["binarize", "ae", "hog", "color", "paper", "overlay"]) $("#" + id).checked = state[id];
  $("#max").value = String(state.max);
  $("#factor-out").textContent = `${(+state.factor).toFixed(1)} · ≈${Math.round(state.factor * 50)} cols`;
  $("#low-out").textContent = state.low; $("#high-out").textContent = state.high;
  document.body.classList.toggle("paper", state.paper);
  $("#overlay-img").classList.toggle("on", state.overlay);
  renderMenu();
}

const VISUAL_ONLY = new Set(["paper", "overlay"]);
function set(patch) {
  Object.assign(state, patch);
  if (state.low >= state.high) state.low = state.high - 1;
  syncControls(); writeHash();
  const keys = Object.keys(patch);
  if (keys.includes("max")) { if (srcBlob) loadImage(srcBlob, "image"); return; }
  if (keys.every((k) => VISUAL_ONLY.has(k))) return draw();
  schedule();
  const f = MODEL_FILE(state.algo);
  if (f && !sizes.loaded.has(dlFile(f))) worker.postMessage({ type: "preload", kind: f.startsWith("rf_") ? "classical" : "onnx", name: f });
}

for (const id of ["factor", "low", "high"]) $("#" + id).oninput = (e) => set({ [id]: +e.target.value });
for (const id of ["binarize", "ae", "hog", "color", "paper", "overlay"]) $("#" + id).onchange = (e) => set({ [id]: e.target.checked });
$("#max").onchange = (e) => set({ max: +e.target.value });
$$(".seg").forEach((s) => s.querySelectorAll("button").forEach((b) => (b.onclick = () => set({ [s.dataset.for]: { true: true, false: false }[b.dataset.v] ?? b.dataset.v }))));

addEventListener("keydown", (e) => {
  if (e.target.matches("input, select") && e.target.type !== "checkbox" && e.target.type !== "range") return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const keys = Object.keys(ALGORITHMS);
  if (/^[0-9]$/.test(e.key)) { const i = (+e.key + 9) % 10; if (keys[i]) set({ algo: keys[i] }); }
  else if (e.key === "[") set({ factor: Math.max(0.4, +(state.factor - 0.1).toFixed(1)) });
  else if (e.key === "]") set({ factor: Math.min(6, +(state.factor + 0.1).toFixed(1)) });
  else if (e.key === "c") set({ color: !state.color });
  else if (e.key === "p") set({ paper: !state.paper });
  else if (e.key === "o") pick();
  else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const i = keys.indexOf(state.algo) + (e.key === "ArrowDown" ? 1 : -1);
    set({ algo: keys[(i + keys.length) % keys.length] });
  }
});

// ---------------------------------------------------------------- render
const canvas = $("#out");
const FONT = '"Share Tech Mono", monospace';
let charRatio = 0.5;
document.fonts.load(`20px ${FONT}`).then(() => {
  const g = document.createElement("canvas").getContext("2d");
  g.font = `100px ${FONT}`;
  charRatio = g.measureText("M").width / 100;
  draw();
});

function palette() {
  return state.paper ? { bg: "#dad4bb", fg: "#4e4b42" } : { bg: "#141414", fg: "#d0d0d0" };
}

function paint(g, r, size, W, H) {
  const { bg, fg } = palette();
  g.fillStyle = bg; g.fillRect(0, 0, W, H);
  g.font = `${size}px ${FONT}`;
  g.textBaseline = "top";
  const cw = size * charRatio, lh = cw * 2, dy = (lh - size) / 2;
  if (r.colours) {
    const c = r.colours;
    for (let y = 0; y < r.rows; y++) {
      const line = r.lines[y];
      for (let x = 0; x < r.cols; x++) {
        const ch = line[x];
        if (ch === " ") continue;
        const i = (y * r.cols + x) * 3;
        let R = c[i], G = c[i + 1], B = c[i + 2];
        if (state.paper) { R *= 0.7; G *= 0.7; B *= 0.7; }
        g.fillStyle = `rgb(${R | 0},${G | 0},${B | 0})`;
        g.fillText(ch, x * cw, y * lh + dy);
      }
    }
  } else {
    g.fillStyle = fg;
    for (let y = 0; y < r.rows; y++) {
      const line = r.lines[y];
      // draw per char so glyph advance can't drift from the grid
      for (let x = 0; x < line.length; x++) if (line[x] !== " ") g.fillText(line[x], x * cw, y * lh + dy);
    }
  }
}

function draw() {
  if (!last || !last.rows) return;
  const st = $("#frame").getBoundingClientRect();
  const size = Math.max(2, Math.min(st.width / (last.cols * charRatio), st.height / (last.rows * charRatio * 2)));
  const cw = size * charRatio, W = Math.ceil(last.cols * cw), H = Math.ceil(last.rows * cw * 2);
  const dpr = devicePixelRatio || 1;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.width = W + "px"; canvas.style.height = H + "px";
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  paint(g, last, size, W, H);
  const ov = $("#overlay-img"), cr = canvas.getBoundingClientRect(), fr = $("#frame").getBoundingClientRect();
  Object.assign(ov.style, { left: cr.left - fr.left + "px", top: cr.top - fr.top + "px", width: W + "px", height: H + "px" });
}
new ResizeObserver(draw).observe($("#stage"));

let threads = 1;
// Header "dev" readout: which backend ran this conversion's main model.
function devLabel(used = {}) {
  const be = used[state.algo] || used.ae;
  const cpu = `cpu×${threads}`;
  const deep = ALGORITHMS[state.algo].group === "deep";
  $("#t-dev").textContent = be === "gpu" || (!be && deep && hasGPU) ? "webgpu" : cpu;
}

function stats(m) {
  const f = (v) => (v == null ? "--" : v < 10 ? v.toFixed(1) + "ms" : Math.round(v) + "ms");
  $("#t-pre").textContent = f(m.timings.pre);
  $("#t-model").textContent = f(m.timings.model);
  $("#t-grid").textContent = `${m.cols}×${m.rows}` + (m.timings.unique != null ? ` · ${m.timings.unique} uniq` : "");
}

let tickTimer = 0;
function ticker(msg, cls = "") {
  const t = $("#ticker");
  t.className = "ticker " + cls;
  clearTimeout(tickTimer);
  // type-on effect
  let i = 0;
  const step = () => { t.textContent = msg.slice(0, ++i); if (i < msg.length) tickTimer = setTimeout(step, 8); };
  step();
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.classList.add("on");
  clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("on"), 1400);
}

// ---------------------------------------------------------------- export
const text = () => (last ? last.lines.join("\n") + "\n" : "");
const download = (blob, name) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); };
$("#copy").onclick = async () => { if (!last) return; await navigator.clipboard.writeText(text()); toast("copied"); };
$("#save-txt").onclick = () => last && download(new Blob([text()], { type: "text/plain" }), `ascii_${state.algo}.txt`);
$("#save-png").onclick = () => {
  if (!last) return;
  const size = 16, cw = size * charRatio, W = Math.ceil(last.cols * cw), H = Math.ceil(last.rows * cw * 2);
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  paint(c.getContext("2d"), last, size, W, H);
  c.toBlob((b) => download(b, `ascii_${state.algo}.png`));
};
$("#link").onclick = async () => { writeHash(); await navigator.clipboard.writeText(location.href); toast("link copied · settings only"); };

// ---------------------------------------------------------------- boot
readHash();
Promise.all(["classical", "dl"].map((n) => fetch(`models/${n}.json`).then((r) => r.json()).catch(() => ({}))))
  .then(([a, b]) => { for (const [k, v] of Object.entries({ ...a, ...b })) sizes.bytes[k] = v.bytes; renderMenu(); });
syncControls();
initSamples();

// Handle for tests / console tinkering.
window.ascii = { state, set, loadImage, get result() { return last; }, get busy() { return busy || pending; } };
