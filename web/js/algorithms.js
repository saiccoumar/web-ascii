// Port of ASCIIv2's convert_static.py / legacy_static.py algorithms.
// Runs inside the worker. `ctx` supplies model loaders (ONNX sessions, classical models, JSON assets).
import {
  img, lumaPIL, lumaSwapped, resample, resampleN, rgbaToRGB,
  cannyClassic, ditherPIL, maxOf,
} from "./imageops.js";
import { hog10, predictClassical } from "./classical.js";

export const ALGORITHMS = {
  bnw: { group: "basic", label: "black / white", desc: "2x2 dithered blocks -> 16 glyphs" },
  grey: { group: "basic", label: "greyscale", desc: "luminance -> 70-step ramp" },
  pitur: { group: "basic", label: "edges", desc: "canny edges + 11 edge templates" },
  aiss: { group: "match", label: "aiss", desc: "log-polar histogram match" },
  euclid: { group: "match", label: "euclid", desc: "nearest of 95 glyph vectors" },
  knn: { group: "classical", label: "knn", desc: "k=5 nearest neighbours" },
  svm: { group: "classical", label: "svm", desc: "linear svm, one-vs-one" },
  rforest: { group: "classical", label: "random forest", desc: "40 trees, depth 18" },
  nn: { group: "deep", label: "mlp", desc: "4-layer perceptron" },
  cnn: { group: "deep", label: "cnn", desc: "vgg-style cnn" },
  resnet: { group: "deep", label: "resnet18", desc: "resnet-18, grayscale" },
  mobile: { group: "deep", label: "mobilenetv2", desc: "mobilenet v2, grayscale" },
};

const AE_THRESHOLD = 0.1;
const now = () => performance.now();

// The 2x2 black/white lookup (True = white pixel), keyed as a 4-bit number
// (p[y,x], p[y+1,x], p[y,x+1], p[y+1,x+1]) -> bits 3..0.
const BW = { 0b0000: " ", 0b0100: ".", 0b1000: ",", 0b0010: "'", 0b0001: "-", 0b1100: ":", 0b0011: ";", 0b1010: "|",
  0b0101: "\\", 0b0110: "/", 0b1001: "[", 0b0111: "]", 0b1101: "J", 0b1011: "I", 0b1110: "0", 0b1111: "@" };
const GREY_RAMP = " ....________,:;'`^\"l!i><~+_-?][}{1)*#(|/tfjrxnuvczmwqpdbkhaoIXYUJCLQ0OZMW&8%B@$";

// ASCIIv2 sizing: scale = W / (factor * base); out = (int(W/scale), int(H/(scale*2)))
function outSize(W, H, factor, base) {
  const scale = W / (factor * base);
  return [Math.trunc(W / scale), Math.trunc(H / (scale * 2))];
}

// Split into floor(h/10) x floor(w/10) tiles -> Float32Array(n*100)
function tiles10(im) {
  const rows = Math.floor(im.h / 10), cols = Math.floor(im.w / 10), n = rows * cols;
  const t = new Float32Array(n * 100);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const o = (r * cols + c) * 100;
      for (let y = 0; y < 10; y++)
        for (let x = 0; x < 10; x++) t[o + y * 10 + x] = im.d[(r * 10 + y) * im.w + c * 10 + x];
    }
  return { t, rows, cols, n };
}

// Classify each distinct tile once. Edge maps are mostly blank, so this removes most of the work.
function dedupe(t, n) {
  const u16 = new Uint16Array(t.buffer, t.byteOffset, n * 200);
  const seen = new Map(), inv = new Uint32Array(n), first = [];
  for (let i = 0; i < n; i++) {
    let key = "";
    for (let k = i * 200, e = k + 200; k < e; k += 50) key += String.fromCharCode.apply(null, u16.subarray(k, k + 50));
    let id = seen.get(key);
    if (id === undefined) { id = first.length; seen.set(key, id); first.push(i); }
    inv[i] = id;
  }
  const ut = new Float32Array(first.length * 100);
  first.forEach((i, j) => ut.set(t.subarray(i * 100, i * 100 + 100), j * 100));
  return { ut, un: first.length, inv };
}

// Class i -> chr(i + 32). The training set has 96 labels; label 95 is DEL (0x7f), a blank,
// non-printing glyph that the classifiers can predict for empty tiles. Emit a space instead.
const toChar = (i) => (i >= 95 ? " " : String.fromCharCode(i + 32));
const joinRows = (idx, rows, cols, map = toChar) => {
  const lines = [];
  for (let r = 0; r < rows; r++) {
    let s = "";
    for (let c = 0; c < cols; c++) s += map(idx[r * cols + c]);
    lines.push(s);
  }
  return lines;
};

function normalizeMax(im) {
  const m = maxOf(im.d);
  if (m > 1) for (let i = 0; i < im.d.length; i++) im.d[i] /= m;
}
const binarizeF4 = (im) => { for (let i = 0; i < im.d.length; i++) im.d[i] = im.d[i] < 10 / 255 ? 0 : 1; };

// Autoencoder over the whole (padded) image, then zero small values, as apply_autoencoder + threshold.
async function autoencode(ctx, im) {
  const rows = Math.ceil(im.h / 10), cols = Math.ceil(im.w / 10), n = rows * cols;
  const t = new Float32Array(n * 100);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++)
      for (let y = 0; y < 10; y++)
        for (let x = 0; x < 10; x++) {
          const yy = r * 10 + y, xx = c * 10 + x;
          t[(r * cols + c) * 100 + y * 10 + x] = yy < im.h && xx < im.w ? im.d[yy * im.w + xx] : 0;
        }
  const dec = await ctx.onnx("ae", t, n, [1, 10, 10], "tiles", 4096);
  const o = img(im.w, im.h);
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++)
      for (let y = 0; y < 10; y++)
        for (let x = 0; x < 10; x++) {
          const yy = r * 10 + y, xx = c * 10 + x;
          if (yy < im.h && xx < im.w) {
            const v = dec[(r * cols + c) * 100 + y * 10 + x];
            o.d[yy * im.w + xx] = v <= AE_THRESHOLD ? 0 : v;
          }
        }
  return o;
}

// Full-resolution edge map shared by aiss / euclid / classical / deep (cached by the caller).
export function edgeMap(src, p) {
  const { rgba, w, h } = src;
  if (p.ded) {
    const g = lumaSwapped(rgba, w, h);
    for (let i = 0; i < g.d.length; i++) g.d[i] = 255 - g.d[i];
    return g;
  }
  return cannyClassic(rgba, w, h, p.low, p.high);
}

function argmax96(logits, n) {
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let b = 0, bv = -Infinity;
    for (let k = 0; k < 96; k++) { const v = logits[i * 96 + k]; if (v > bv) { bv = v; b = k; } }
    out[i] = b;
  }
  return out;
}

// Average source colour per output cell (for colour output on every algorithm).
function cellColours(src, cols, rows) {
  if (!cols || !rows) return null;
  const rgb = resampleN(rgbaToRGB(src.rgba), src.w, src.h, 3, cols, rows, "bilinear");
  return Uint8Array.from(rgb);
}

export async function run(ctx, src, p) {
  const T = { pre: 0, model: 0 };
  let t0 = now();
  const W = src.w, H = src.h, algo = p.algo;
  let lines, rows, cols;

  if (algo === "bnw") {
    const [ow, oh] = outSize(W, H, p.factor, 100);
    const rgb = resampleN(rgbaToRGB(src.rgba), W, H, 3, ow, oh, "lanczos");
    const b = ditherPIL(rgb, ow, oh);
    rows = Math.floor(oh / 2); cols = Math.floor(ow / 2);
    lines = [];
    for (let r = 0; r < rows; r++) {
      let s = "";
      for (let c = 0; c < cols; c++) {
        const y = r * 2, x = c * 2;
        s += BW[(b[y * ow + x] << 3) | (b[(y + 1) * ow + x] << 2) | (b[y * ow + x + 1] << 1) | b[(y + 1) * ow + x + 1]];
      }
      lines.push(s);
    }
    T.pre = now() - t0;
  } else if (algo === "grey") {
    const [ow, oh] = outSize(W, H, p.factor, 50);
    const rgb = resampleN(rgbaToRGB(src.rgba), W, H, 3, ow, oh, "lanczos");
    rows = oh; cols = ow; lines = [];
    const n = GREY_RAMP.length;
    for (let r = 0; r < oh; r++) {
      let s = "";
      for (let c = 0; c < ow; c++) {
        const i = r * ow + c;
        const L = Math.round((rgb[i * 3] * 299 + rgb[i * 3 + 1] * 587 + rgb[i * 3 + 2] * 114) / 1000);
        // ASCIIv2 indexed floor(L*n/255)-1, which wrapped pure black to '$'; clamp instead.
        s += GREY_RAMP[Math.max(0, Math.min(n - 1, Math.floor((L * n) / 255) - 1))];
      }
      lines.push(s);
    }
    T.pre = now() - t0;
  } else if (algo === "pitur") {
    const V = await ctx.json("vectors");
    const e = ctx.cached("edges", src, { ...p, ded: false });
    const [ow, oh] = outSize(W, H, p.factor, 500);
    const r = resample(e, ow, oh, "bicubic");
    // f3: >= 50 -> 1. 'pitur' then multiplied tiles by 255 before matching 0/1 templates; kept as-is.
    for (let i = 0; i < r.d.length; i++) r.d[i] = r.d[i] < 50 ? 0 : 255;
    T.pre = now() - t0; t0 = now();
    const tl = tiles10(r);
    ({ rows, cols } = tl);
    const idx = nearest(tl.t, tl.n, V.v1);
    lines = joinRows(idx, rows, cols, (i) => V.v1_chars[i]);
    T.model = now() - t0;
  } else {
    // Edge-based tile classifiers.
    const e = ctx.cached("edges", src, p);
    const [ow, oh] = outSize(W, H, p.factor, 500);
    let r = resample(e, ow, oh, "bicubic");
    const deep = ALGORITHMS[algo].group === "deep";
    if (algo === "aiss") {
      // aiss works on raw 0..255 values
    } else if (algo === "cnn") {
      if (p.binarize) binarizeF4(r); else normalizeMax(r);
    } else if (algo === "euclid") {
      normalizeMax(r);
    } else {
      normalizeMax(r);
      if (p.binarize) binarizeF4(r);
    }
    if (p.ae) r = await autoencode(ctx, r);
    T.pre = now() - t0; t0 = now();
    const tl = tiles10(r);
    ({ rows, cols } = tl);
    const { ut, un, inv } = dedupe(tl.t, tl.n);
    let uidx;
    if (algo === "aiss") {
      uidx = aiss(ut, un, await ctx.json("aiss"));
    } else if (algo === "euclid") {
      uidx = nearest(ut, un, (await ctx.json("vectors")).v3);
    } else if (ALGORITHMS[algo].group === "classical") {
      const name = { knn: "knn", svm: "svm", rforest: "rf" }[algo] + (p.hog ? "_hog" : "_raw");
      let X = ut;
      const dim = p.hog ? 225 : 100;
      if (p.hog) {
        X = new Float32Array(un * 225);
        for (let i = 0; i < un; i++) hog10(ut.subarray(i * 100, i * 100 + 100), X.subarray(i * 225, i * 225 + 225));
      }
      if (algo === "rforest") uidx = predictClassical(await ctx.classical(name), X, un);
      else if (algo === "knn") uidx = voteKNN(un ? await ctx.onnx(name, X, un, [dim], "x", 256) : [], un, 5);
      else uidx = voteOVO(un ? await ctx.onnx(name, X, un, [dim], "x", 512) : [], un, (await ctx.json(name)).classes);
    } else if (deep) {
      uidx = un ? argmax96(await ctx.onnx(algo, ut, un, [1, 10, 10], "tiles", 1024), un) : new Uint8Array(0);
    }
    const idx = new Uint8Array(tl.n);
    for (let i = 0; i < tl.n; i++) idx[i] = uidx[inv[i]];
    T.unique = un;
    lines = joinRows(idx, rows, cols);
    T.model = now() - t0;
  }

  const colours = p.color ? cellColours(src, cols, rows) : null;
  return { lines, rows, cols, colours, timings: T };
}

// sklearn KNeighborsClassifier (uniform): most common of the k labels, ties -> smallest label.
function voteKNN(labels, n, k) {
  const out = new Uint8Array(n), cnt = new Uint8Array(96);
  for (let i = 0; i < n; i++) {
    cnt.fill(0);
    let best = 255, bv = 0;
    for (let j = 0; j < k; j++) cnt[Number(labels[i * k + j])]++;
    for (let j = 0; j < k; j++) {
      const l = Number(labels[i * k + j]), v = cnt[l];
      if (v > bv || (v === bv && l < best)) { best = l; bv = v; }
    }
    out[i] = best;
  }
  return out;
}

// libsvm one-vs-one: positive decision votes for the first class of pair (i, j); ties -> lower index.
function voteOVO(scores, n, classes) {
  const nc = classes.length, P = (nc * (nc - 1)) / 2, out = new Uint8Array(n), votes = new Int32Array(nc);
  for (let t = 0; t < n; t++) {
    votes.fill(0);
    let p = t * P;
    for (let i = 0; i < nc; i++) for (let j = i + 1; j < nc; j++, p++) votes[scores[p] > 0 ? i : j]++;
    let bi = 0;
    for (let i = 1; i < nc; i++) if (votes[i] > votes[bi]) bi = i;
    out[t] = classes[bi];
  }
  return out;
}

// Nearest template by Euclidean distance; first minimum wins (as the original loop).
function nearest(t, n, V) {
  const out = new Uint8Array(n);
  const flat = V.map((v) => Float32Array.from(v));
  for (let i = 0; i < n; i++) {
    let best = 0, bd = Infinity;
    for (let j = 0; j < flat.length; j++) {
      let d = 0;
      const v = flat[j];
      for (let k = 0; k < 100; k++) { const e = v[k] - t[i * 100 + k]; d += e * e; }
      if (d < bd) { bd = d; best = j; }
    }
    out[i] = best;
  }
  return out;
}

// --- aiss: log-polar histograms (5 radial x 12 angular bins), mean-abs-diff match -----------

let LP = null;
function logPolarBins() {
  if (LP) return LP;
  // center (5,5), radius 5, r_bins = logspace(0.1, log2(5), 6, base=2), theta_bins = linspace(-pi, pi, 13)
  const rb = [], tb = [];
  const lo = 0.1, hi = Math.log2(5);
  for (let i = 0; i <= 5; i++) rb.push(2 ** (lo + ((hi - lo) * i) / 5));
  for (let j = 0; j <= 12; j++) tb.push(-Math.PI + (2 * Math.PI * j) / 12);
  const bin = new Int8Array(100).fill(-1);
  for (let y = 0; y < 10; y++)
    for (let x = 0; x < 10; x++) {
      const r = Math.hypot(x - 5, y - 5), th = Math.atan2(y - 5, x - 5);
      for (let i = 0; i < 5; i++)
        for (let j = 0; j < 12; j++)
          if (r >= rb[i] && r < rb[i + 1] && th >= tb[j] && th < tb[j + 1]) bin[y * 10 + x] = i * 12 + j;
    }
  return (LP = bin);
}

export function logPolarHist(cell) {
  const bin = logPolarBins(), h = new Float64Array(60);
  for (let k = 0; k < 100; k++) if (bin[k] >= 0) h[bin[k]] += cell[k];
  return h;
}

function aiss(t, n, A) {
  const out = new Uint8Array(n);
  const H = A.hists;
  for (let i = 0; i < n; i++) {
    const h = logPolarHist(t.subarray(i * 100, i * 100 + 100));
    let best = 0, bd = Infinity;
    for (let j = 0; j < H.length; j++) {
      let d = 0;
      for (let k = 0; k < 60; k++) d += Math.abs(h[k] - H[j][k]);
      if (d < bd) { bd = d; best = j; }
    }
    out[i] = best;
  }
  return out;
}
