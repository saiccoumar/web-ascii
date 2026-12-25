// HOG features + the random forest (format written by tools/train_classical.py).
// kNN and SVM run as ONNX graphs (tools/export_classical_onnx.py); their voting lives in algorithms.js.

// skimage.feature.hog(tile10x10, orientations=9, pixels_per_cell=(2,2), cells_per_block=(1,1), L2-Hys)
// -> Float32Array(225). `t` is a 100-length tile, row-major.
export function hog10(t, out = new Float32Array(225)) {
  const mag = new Float32Array(100), ori = new Float32Array(100);
  for (let r = 0; r < 10; r++)
    for (let c = 0; c < 10; c++) {
      const gr = r === 0 || r === 9 ? 0 : t[(r + 1) * 10 + c] - t[(r - 1) * 10 + c];
      const gc = c === 0 || c === 9 ? 0 : t[r * 10 + c + 1] - t[r * 10 + c - 1];
      mag[r * 10 + c] = Math.hypot(gc, gr);
      let o = ((Math.atan2(gr, gc) * 180) / Math.PI) % 180;
      if (o < 0) o += 180;
      ori[r * 10 + c] = o;
    }
  const per = 180 / 9, eps2 = 1e-10;
  let k = 0;
  for (let cr = 0; cr < 5; cr++)
    for (let cc = 0; cc < 5; cc++) {
      const h = new Float64Array(9);
      for (let i = 0; i < 9; i++) {
        const start = per * (i + 1), end = per * i;
        let s = 0;
        for (let y = cr * 2; y < cr * 2 + 2; y++)
          for (let x = cc * 2; x < cc * 2 + 2; x++) {
            const o = ori[y * 10 + x];
            if (o >= start || o < end) continue;
            s += mag[y * 10 + x];
          }
        h[i] = s / 4;
      }
      let n = 0;
      for (const v of h) n += v * v;
      n = Math.sqrt(n + eps2);
      let n2 = 0;
      for (let i = 0; i < 9; i++) { h[i] = Math.min(h[i] / n, 0.2); n2 += h[i] * h[i]; }
      n2 = Math.sqrt(n2 + eps2);
      for (let i = 0; i < 9; i++) out[k++] = h[i] / n2;
    }
  return out;
}

const magic = (dv) => String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));

export function parseClassical(buf) {
  const dv = new DataView(buf);
  const m = magic(dv);
  if (m === "RF02") {
    const nt = dv.getUint32(4, true), dim = dv.getUint32(8, true);
    let off = 16;
    const trees = [];
    const take = (Ctor, count) => { const a = new Ctor(buf.slice(off, off + count * Ctor.BYTES_PER_ELEMENT)); off += count * Ctor.BYTES_PER_ELEMENT; return a; };
    for (let t = 0; t < nt; t++) {
      const nn = dv.getUint32(off, true), ne = dv.getUint32(off + 4, true); off += 8;
      const feat = take(Int16Array, nn), thr = take(Float32Array, nn);
      const left = take(Int32Array, nn), right = take(Int32Array, nn);
      const offs = take(Int32Array, nn + 1), prob = take(Uint16Array, ne), cls = take(Uint8Array, ne);
      off += (4 - (off % 4)) % 4;
      trees.push({ feat, thr, left, right, offs, prob, cls });
    }
    return { kind: "rf", dim, trees };
  }
  throw new Error("unknown model format " + m);
}

// Random forest (format RF02): sum of leaf class distributions (sklearn soft vote).
// X: Float32Array(n * dim). Returns Uint8Array(n) class indices (char = idx + 32).
export function predictClassical(model, X, n) {
  const out = new Uint8Array(n), dim = model.dim, acc = new Float32Array(96);
  for (let t = 0; t < n; t++) {
    acc.fill(0);
    for (const tr of model.trees) {
      let node = 0;
      while (tr.left[node] !== -1) node = X[t * dim + tr.feat[node]] <= tr.thr[node] ? tr.left[node] : tr.right[node];
      for (let e = tr.offs[node]; e < tr.offs[node + 1]; e++) acc[tr.cls[e]] += tr.prob[e];
    }
    let bi = 0;
    for (let i = 1; i < 96; i++) if (acc[i] > acc[bi]) bi = i;
    out[t] = bi;
  }
  return out;
}
