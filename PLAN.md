# ASCIIv2 → Interactive Web App: Port Plan

Goal: a static, client-side web app in the style of the zkingston.com tools.
- A full-viewport output canvas with a floating control panel.
- Terse labels, keyboard shortcuts and drag-and-drop input.
- "Copy link" state stored in the URL hash.
- Everything runs on the user's device, with no server inference.

The user drops a photo into a reference box and can switch between every ASCIIv2 option live.


**Status (2026-12-24): working prototype.** All 13 algorithms run in the browser and match ASCIIv2's
Python per character (README › Fidelity). The classical models are retrained compact versions
(about 23 MB instead of about 3.9 GB). It's no-build vanilla JS plus onnxruntime-web (WASM).
I chose that over Vite/TS because there's no Node on this machine. Still to do: a compare grid,
WebGPU for resnet18, deployment.
---

## 1. Inventory: what has to be ported

| ASCIIv2 option | Kind | Web strategy |
|---|---|---|
| `bnw`, `grey` (+color) | luminance → char ramp | Pure JS / WebGL shader |
| `edge` (sobel / laplace) | convolution + ramp | WebGL shader |
| `pitur` / Canny (`canny_edge_detector_pytorch.py`) | edge detector | Reimplement Canny in a WebGL/WebGPU shader chain (blur → sobel → NMS → hysteresis) |
| `aiss`, `edgev3/v4` (euclid) | tile vs. glyph-template distance | Precompute glyph bitmaps (`characters3/`, 95 glyphs) as a texture; tile matching in a shader or as a tiny matmul |
| `nn`, `cnn`, `resnet`, `mobile` (10×10 only) | PyTorch classifiers, 96 classes | Export to **ONNX** → run with **onnxruntime-web** (WebGPU backend, WASM fallback) |
| Autoencoder (`-ae`) | PyTorch denoiser | ONNX, optional pre-pass |
| `knn`, `svm`, `rforest` (raw / HOG) | sklearn `.pkl`, 16 MB to 711 MB | See §3: convert where feasible, otherwise distill or drop |
| HOG features | skimage | Reimplement in JS/shader, or bake into the ONNX graph |
| Flags: `increment` (fixed at 10), `factor`, low/high thresh, `binarize`, `discludeEdge`, `-ae` | params | Panel controls |

Shared pipeline (every learned algorithm follows it):
`image → (canny | inverted grey) → resize(w = factor·500, h/2 aspect) → normalize/binarize → [AE] → split into inc×inc tiles → batch classify → chr(idx+32)`

This lets the web app use one pipeline with pluggable stages.

---

## 2. Architecture

```
web/
  index.html            single page, no backend
  src/
    main.ts             UI wiring, URL-hash state
    pipeline/
      preprocess.ts     WebGL/WebGPU: grey, sobel/laplace, canny, resize, binarize
      tiler.ts          image → Float32 [N,1,inc,inc]
      classifiers/
        onnx.ts         onnxruntime-web session cache (lazy per model)
        template.ts     aiss / euclid glyph matching
        ramp.ts         bnw / grey
      render.ts         ASCII → <canvas> (monospace atlas) + optional color
    worker.ts           runs pipeline off the main thread (OffscreenCanvas)
  public/models/*.onnx  fetched lazily, cached via Cache API
tools/
  export_onnx.py        .pth → .onnx (opset 17), fp16/int8 quantize
  export_sklearn.py     .pkl → .onnx via skl2onnx (where sensible)
  verify_parity.py      compare PyTorch vs ONNX char output on test/ images
```

- **Stack:** Vite + TypeScript, plain DOM for the controls (or lil-gui/Tweakpane for the fast slider-panel look) and canvas for output. A heavy framework isn't needed.
- **Real time:** preprocessing runs on the GPU. A 10×10-tile image at factor 2.5 gives about 125×60 ≈ 7.5k tiles per frame, which a small CNN handles well within a frame budget on WebGPU. Inference runs in a Web Worker, and re-runs are debounced on slider drag. Stale frames are cancelled with a generation counter.

---

## 3. Model conversion (the main risk)

**PyTorch models.** These are straightforward.
- Load each class from `model_architectures.py` and call `torch.onnx.export` with a dynamic batch dimension.
- Note that `CNN.forward` returns `(logits, features)`. Export only the logits, and fold softmax and argmax into the graph so the browser receives int indices.
- Quantize: fp16 for WebGPU, and int8 dynamic quantization as a size fallback.

| Model | .pth now | Expected ONNX (fp16) |
|---|---|---|
| nn 10 | 1.5 MB | ~0.8 MB |
| mobilenetv2 | 9.2 MB | ~4.6 MB |
| resnet18 | 43 MB | ~22 MB |
| cnn 10 | 77 MB | ~38 MB (int8 ~20 MB) |
| autoencoder 10 | 0.08 MB | tiny |

64×64 models are out of scope, so only the 10×10 weights are exported.

**sklearn models.** These are hard to ship as they are.
- **SVM:** `skl2onnx` works, and the 10×10 SVM is 34 to 48 MB, which will be shrunk by retraining. Alternatively, convert to a linear or approximate-kernel model.
- **kNN:** this is just the training set. Replace it with a compact prototype set by running k-means on the training tiles per class, then do nearest-neighbour search in a shader. This is effectively the `aiss` path with learned prototypes.
- **Random forest:** 600 to 700 MB each, which is not viable. Options are (a) retrain with `max_depth`/`n_estimators` capped to under 20 MB and convert with skl2onnx, or (b) distill into a small MLP. **Recommendation: (a)**, because it keeps the "rforest" option honest.
- **HOG variants:** implement HOG in TS, or retrain with HOG fused into the ONNX graph as fixed conv ops.

You need to decide how faithful the sklearn options must be. See the open questions in §7.

**Parity testing.** `verify_parity.py` runs ASCIIv2 and the ONNX models on `test/` images and checks that the per-tile character agreement is at least 99%. The web Canny is checked separately against `canny_edge_detector_pytorch.py`, measured by SSIM using the existing `ssim.ipynb` approach.

---

## 4. UI (modelled on the zkingston examples)

- **Layout:** a full-viewport ASCII canvas, with a collapsible left panel and a small reference thumbnail in the top-right corner.
- **Drop zone:** an empty-state box that says "drop an image". It also accepts paste and a file picker, and ships with sample images from `examples/`.
- **Panel sections:**
  - **source:** uploaded image or a sample.
  - **algorithm:** a segmented group with three options. *ramp* (bnw, grey), *edge* (sobel, laplace, canny) and *learned* (aiss, euclid, knn, svm, rforest, nn, cnn, resnet, mobile). Unavailable or large models show their size before loading.
  - **preprocess:** low/high threshold, binarize, skip-edges (`ded`), autoencoder, HOG on/off (classical models only).
  - **output:** factor/width, color, invert, font size, background.
  - **export:** copy text, .txt, .png, .svg, copy link.
- **Compare mode:** a grid that renders the same image through N algorithms side by side. This replaces the research notebooks for quick visual comparison and is a natural headline feature.
- **Stats overlay:** preprocessing and inference times per frame, mirroring the timing prints in `convert_static.py`.
- **URL hash:** stores every parameter except the image (for example `#a=cnn&i=10&f=2.5&lo=0&hi=50&ae=1`).
- **Keyboard:** `1`–`9` switch algorithm, `[`/`]` change the factor, `c` toggles colour, `space` toggles compare mode.

---

## 5. Phases

1. **Scaffold + non-ML (about 2 days).** Vite app, drop zone, panel, hash state, canvas renderer, and the bnw/grey/sobel/laplace modes. Gives a working, shareable app early.
2. **Canny + template matching (about 2 days).** GPU Canny, glyph atlas from `characters3/`, and the aiss/euclid modes.
3. **ONNX export + DL models (2 to 3 days).** `export_onnx.py`, parity tests, onnxruntime-web in a worker, lazy loading and caching. Delivers nn, mobile, resnet, cnn10 and the AE.
4. **Classical ML (2 to 4 days, depending on the decision in §7).** Retrain or compress, convert, implement HOG.
5. **Polish (about 2 days).** Compare grid, exports, mobile layout, loading states, WASM fallback when WebGPU is missing.
6. **Deploy.** Static hosting (GitHub Pages or Cloudflare Pages). Serve models from a GitHub Release or Hugging Face, because Pages has a file-size cap.

---

## 6. ASCIIv2 fixes (done 2026-12-24, `convert_static.py`, uncommitted)

- `convert_edge_aiss` now takes its own `inc` parameter.
- `resnet` dispatch now passes `binarize`.
- HOG flag renamed to `use_hog`. Behavior is unchanged; only the name was misleading.
- Device is auto-detected (cuda, else cpu) and weights load with `map_location`.

---

## 7. Open questions for you

1. ~~sklearn fidelity~~ **Decided:** retrain knn/svm/rforest smaller.
2. ~~Scope~~ **Decided:** 10×10 models only; 64×64 dropped.
3. ~~Webcam/video~~ **Decided:** dropped entirely. The app is photo upload → ASCII only.
4. ~~Location~~ **Decided:** new repo `ASCII_ART/ascii-web`. Model export/retrain scripts live in `ascii-web/tools/` and read weights from `../ASCIIv2/artifacts`.
