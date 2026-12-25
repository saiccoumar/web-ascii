# ascii-web

A browser port of [ASCIIv2](https://github.com/saiccoumar/deep_ascii_converter). Drop in a photo,
then switch between 12 of ASCIIv2's conversion algorithms live. Everything runs on your machine:
there's no server-side inference.

**Live demo:** https://saiccoumar.github.io/web-ascii/ · **Paper:** [arXiv:2503.14375](https://arxiv.org/abs/2503.14375)

## Run it

```bash
python3 tools/serve.py        # all interfaces, port 8000; open http://localhost:8000
```

`serve.py` is a static server that sends the COOP/COEP headers onnxruntime-web needs for
multithreaded WASM. WebGPU and threads both need a secure context (`localhost` or HTTPS), so over
plain `http://<lan-ip>` the app runs on a single CPU thread.

## Deploy

`.github/workflows/pages.yml` publishes `web/` to GitHub Pages on every push to `main`. One-time
setup: repo Settings → Pages → Source: **GitHub Actions**.

GitHub Pages can't send COOP/COEP headers, so `web/coi-serviceworker.js`
([coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker), MIT) adds them from a
service worker. A visitor's first load reloads the page once; after that it's cross-origin isolated.
It does nothing when the server already sends the headers.

## What's in it

| group | algorithms | runs as |
|---|---|---|
| direct mapping | black/white, greyscale, edges (canny + edge templates) | JS (PIL-exact Lanczos resize + PIL's integer Floyd–Steinberg) |
| template | aiss (log-polar), euclid (95 glyph vectors) | JS |
| classical ML | knn, svm, random forest (raw or HOG features) | ONNX (knn, svm) / JS (forest, HOG) |
| deep learning | mlp, cnn, resnet18, mobilenetv2, + autoencoder pre-pass | ONNX via onnxruntime-web (WebGPU or WASM) |

Every parameter of `convert_static.py` maps to a control:
- width (`--factor`)
- canny thresholds (classic detector only; ASCIIv2's `--accelerated` torch Canny was removed)
- low/high thresholds
- input: outlines (Canny) or tones (ASCIIv2's skip edges, `-ded`)
- bold strokes (binarize)
- denoise tiles (autoencoder, `-ae`)
- HOG (`--disable_hog`)

The web app adds:
- colour for every algorithm
- a "paper" palette
- a source overlay
- copy, .txt and .png export
- settings in the URL hash, so "link" copies a shareable link

Models load lazily the first time you pick them. Download sizes are shown next to each algorithm.

Keys: `1`–`0` or `↑`/`↓` pick the algorithm, `[` `]` change width, `c` colour, `p` paper, `o` open.

## GPU vs CPU

The deep models (mlp, cnn, resnet, mobilenet, autoencoder) always try WebGPU first. They fall back to
multithreaded WASM on the CPU if the browser has no WebGPU, or if creating or running a model on the
GPU fails. kNN and SVM always run on the CPU. The header's `dev` readout shows which backend ran the
last conversion.

GPU devices download `cnn_gpu.onnx` (fp32, 80 MB) instead of the int8 `cnn.onnx` (25 MB), because the
int8 layers have no WebGPU kernel and would otherwise run on the CPU. Browsers without WebGPU load only
the WASM runtime and the small models.

Model time on the bridge sample, RTX 4070 Ti vs 8 CPU threads:

| model | WebGPU | CPU |
|---|---|---|
| mlp | 7 ms | 14 ms |
| cnn | 38 ms | 643 ms |
| resnet18 | 87 ms | 2.7 s |
| mobilenet | 9 ms | 417 ms |

On an Intel Iris Xe iGPU only mobilenet was faster on the GPU, so weak integrated GPUs can be slower
than the CPU fallback.

`tests/gpu_check.py` compares WebGPU with the CPU fallback (speed and agreement), and
`PARITY_GPU=1 tests/parity.py` checks the GPU output against ASCIIv2.

## Fidelity

`tools/tests/parity.py` runs ASCIIv2's own Python (with its original weights) and this app on the
same image, then compares the output character by character:

| | agreement with ASCIIv2 |
|---|---|
| bnw, grey, pitur, aiss, euclid, mlp, resnet, mobilenet | 100% |
| cnn | 99.9% on GPU (fp32); 99.6% on CPU (MatMul weights int8-quantized: 80 MB → 25 MB) |
| knn, svm | ~82–85% (retrained compact models, see below) |

To match ASCIIv2's output, the port reproduces some of its quirks on purpose:
- The classic Canny's hysteresis bounds check (`new_x >= 0 & new_x < size[0] & ...`) only promotes
  weak pixels in columns where `height & col != 0`.
- The skip-edges path reads BGR as RGB.

## Retrained classical models

The original sklearn pickles were 16–711 MB each, about 3.9 GB in total. `tools/train_classical.py`
retrains them on the same dataset and features:

| model | original | retrained | test accuracy (orig → new) |
|---|---|---|---|
| knn raw / hog | 16 / 35 MB | 2.2 / 4.7 MB (20k uint8 prototypes) | 95.7 → 95.7% / 85.1 → 84.6% |
| svm raw / hog | 34 / 48 MB | 1.8 / 4.0 MB (one-vs-one hyperplanes) | 93.8 → 93.7% / 94.5 → 94.9% |
| random forest raw / hog | 711 / 683 MB | 6.5 / 5.4 MB (40 trees, depth 18) | 91.4 → 97.1% / 95.0 → 97.2% |

`tools/tests/classical_check.py` confirms the browser matches scikit-learn on these models
(HOG to 6e-8; predictions 99–100%).

## Rebuilding the assets

Run these from `tools/` with the venv (`uv venv -p 3.12 .venv` and the packages listed at the top of each script):

```bash
.venv/bin/python export_onnx.py            # ASCIIv2 .pth -> web/models/*.onnx (+ parity check)
.venv/bin/python train_classical.py        # retrain knn/svm/rf -> web/models/*.bin
.venv/bin/python export_classical_onnx.py  # knn/svm .bin -> .onnx
.venv/bin/python build_assets.py           # glyph vectors, aiss histograms, samples
```

Tests (with `serve.py` running on port 8765): `tests/smoke.py`, `tests/parity.py`, `tests/classical_check.py`, `tests/shots.py`,
`tests/gpu_check.py` (WebGPU vs CPU fallback). Set `PARITY_GPU=1` to run `tests/parity.py` on the GPU.

## Layout

```
web/            the static site
  js/main.js        UI, URL state, rendering, export
  js/worker.js      conversion worker: image, edge cache, lazy model loading
  js/algorithms.js  the 12 algorithms (port of convert_static.py / legacy_static.py)
  js/imageops.js    PIL/OpenCV-exact resize, blur, Canny variants, dithering
  js/classical.js   HOG + random forest
  models/           ONNX models, forest binaries, JSON assets
  vendor/           onnxruntime-web 1.31.1 (wasm build), Share Tech Mono
tools/          export/training scripts, dev server, browser tests
```

## Known limits

- On the CPU fallback, resnet18 takes about 1–3 s on a busy photo. The others run in well under a second.
- Input is capped at 1600 px on the long side by default (the "max input" control).
- The sample images in `web/samples` come from `ASCIIv2/test`. Check their licensing before publishing.

ASCIIv2's sobel/laplace "edge filter" mode was removed from the web app; `-cf` has no equivalent.
