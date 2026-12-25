"""Check that the browser runs the retrained classical models exactly like scikit-learn.

Feeds the same feature rows (dataset tiles + random sparse edge-like tiles) to sklearn and to
the web code (ONNX kNN/SVM + JS voting, JS random forest, JS HOG) in headless Chromium.

Usage: .venv/bin/python tests/classical_check.py [url]
"""
import json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[2]
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
B = ROOT / "tools/build"

df = pd.read_csv(ROOT.parent / "ASCIIv2/archive/ascii_character_classification_10_x_10.csv",
                 skiprows=range(1, 150001), nrows=800, dtype=np.float32)
real = df.iloc[:, 1:].to_numpy(np.float32)
rng = np.random.default_rng(1)
edge = (rng.random((400, 100)) < 0.12).astype(np.float32)  # sparse binary, like canny tiles
tiles = np.vstack([real, edge])
hogs = np.array([hog(t.reshape(10, 10), pixels_per_cell=(2, 2), cells_per_block=(1, 1), feature_vector=True)
                 for t in tiles], dtype=np.float32)

expect = {}
for algo in ("knn", "svm", "rf"):
    for feat, X in (("raw", tiles), ("hog", hogs)):
        expect[f"{algo}_{feat}"] = joblib.load(B / f"{algo}_{feat}.joblib").predict(X).astype(int).tolist()

JS = """
async ({tiles, n}) => {
  const ort = await import('./vendor/ort/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = new URL('./vendor/ort/', location.href).href;
  const C = await import('./js/classical.js');
  const T = Float32Array.from(tiles);
  const H = new Float32Array(n * 225);
  for (let i = 0; i < n; i++) C.hog10(T.subarray(i*100, i*100+100), H.subarray(i*225, i*225+225));
  const out = {hog: Array.from(H)};
  const vote = (lab, k) => { const r = []; for (let i = 0; i < n; i++) { const c = {}; let b = 255, bv = 0;
    for (let j = 0; j < k; j++) { const l = Number(lab[i*k+j]); c[l] = (c[l]||0)+1; }
    for (let j = 0; j < k; j++) { const l = Number(lab[i*k+j]); if (c[l] > bv || (c[l] === bv && l < b)) { b = l; bv = c[l]; } }
    r.push(b); } return r; };
  for (const feat of ['raw', 'hog']) {
    const X = feat === 'raw' ? T : H, dim = feat === 'raw' ? 100 : 225;
    const run = async (name) => { const s = await ort.InferenceSession.create('./models/' + name + '.onnx');
      return (await s.run({x: new ort.Tensor('float32', X, [n, dim])})).out.data; };
    out['knn_' + feat] = vote(await run('knn_' + feat), 5);
    const sc = await run('svm_' + feat), cls = (await (await fetch('./models/svm_' + feat + '.json')).json()).classes;
    const nc = cls.length, P = nc*(nc-1)/2, r = [];
    for (let t = 0; t < n; t++) { const v = new Int32Array(nc); let p = t*P;
      for (let i = 0; i < nc; i++) for (let j = i+1; j < nc; j++, p++) v[sc[p] > 0 ? i : j]++;
      let bi = 0; for (let i = 1; i < nc; i++) if (v[i] > v[bi]) bi = i; r.push(cls[bi]); }
    out['svm_' + feat] = r;
    const rf = C.parseClassical(await (await fetch('./models/rf_' + feat + '.bin')).arrayBuffer());
    out['rf_' + feat] = Array.from(C.predictClassical(rf, X, n));
  }
  return out;
}
"""
# NOTE: the knn/svm voting above mirrors voteKNN / voteOVO in web/js/algorithms.js.

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(URL)
    got = pg.evaluate(JS, {"tiles": tiles.flatten().tolist(), "n": len(tiles)})
    b.close()

print(f"hog max |js - skimage|: {np.abs(np.array(got['hog']).reshape(-1, 225) - hogs).max():.2e}")
for k, v in expect.items():
    g = np.array(got[k]); e = np.array(v)
    print(f"{k:8s} agree {np.mean(g == e):6.1%}   dataset {np.mean(g[:800] == e[:800]):6.1%}   edge-like {np.mean(g[800:] == e[800:]):6.1%}")
