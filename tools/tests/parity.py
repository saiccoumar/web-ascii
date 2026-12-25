"""Compare the browser port against the original ASCIIv2 Python on the same image.

Runs ASCIIv2's convert_* functions (with its original weights) and the web app (headless Chromium)
on a small PNG fixture, then reports per-character agreement for every algorithm.
knn / svm / rforest use retrained compact models in the web app, so agreement there measures
how close the retrained models are, not port correctness.

Usage: .venv/bin/python tests/parity.py [url] [source-image] [width]
"""
import contextlib, io, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT.parent / "ASCIIv2"
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
SRC = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "web/samples/bridge.webp"
WIDTH = int(sys.argv[3]) if len(sys.argv) > 3 else 480

from PIL import Image  # noqa: E402

fixture = OUT / "fixture.png"
im = Image.open(SRC).convert("RGB")
im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS).save(fixture)

# ---------------------------------------------------------------- python side
Image.ANTIALIAS = Image.LANCZOS  # removed in Pillow 10; ASCIIv2 pinned Pillow 8
from PIL import ImageFont  # noqa: E402
_tt = ImageFont.truetype  # aiss renders glyphs with arial.ttf; use the metric-compatible Liberation Sans
ImageFont.truetype = lambda f, *a, **k: _tt("/usr/share/fonts/liberation/LiberationSans-Regular.ttf" if f == "arial.ttf" else f, *a, **k)
os.chdir(V2)
sys.path.insert(0, str(V2))
with contextlib.redirect_stdout(io.StringIO()):
    import convert_static as cs  # noqa: E402

F = str(fixture)
PY = {
    "bnw": lambda s: cs.convert_blackwhite(Image.open(F), s, 2.5),
    "grey": lambda s: cs.convert_grey(Image.open(F), s, False, 2.5),
    "pitur": lambda s: cs.convert_edge_cv2(F, s, 2.5),
    "aiss": lambda s: cs.convert_edge_aiss(F, s, accelerated=False),
    "euclid": lambda s: cs.convert_edge_euclid(F, s, inc=10, accelerated=False),
    "knn": lambda s: cs.convert_edge_classical(F, s, "knn", inc=10, accelerated=False),
    "svm": lambda s: cs.convert_edge_classical(F, s, "svm", inc=10, accelerated=False),
    "rforest": lambda s: cs.convert_edge_classical(F, s, "rforest", inc=10, accelerated=False),
    "nn": lambda s: cs.convert_edge_nn(F, s, inc=10, accelerated=False),
    "cnn": lambda s: cs.convert_edge_cnn(F, s, inc=10, accelerated=False),
    "resnet": lambda s: cs.convert_edge_resnet(F, s, inc=10, accelerated=False),
    "mobile": lambda s: cs.convert_edge_mobile(F, s, inc=10, accelerated=False),
    "cnn+ded": lambda s: cs.convert_edge_cnn(F, s, inc=10, ded=True),
}
py = {}
for k, fn in PY.items():
    p = OUT / f"py_{k}.txt"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(str(p))
        py[k] = p.read_text().rstrip("\n").split("\n")
    except Exception as e:  # report, keep going
        py[k] = None
        print(f"python {k} failed: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- browser side
from playwright.sync_api import sync_playwright  # noqa: E402

web = {}
with sync_playwright() as p:
    # PARITY_GPU=1 runs the browser side with WebGPU (deep models on the GPU).
    gpu_args = ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=vulkan", "--ignore-gpu-blocklist"]
    b = p.chromium.launch(args=gpu_args if os.environ.get("PARITY_GPU") else [])
    pg = b.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(URL + "#max=0")
    pg.wait_for_function("window.ascii")
    pg.set_input_files("#file", str(fixture))
    pg.wait_for_function("ascii.result", timeout=120000)
    for k in PY:
        algo, _, mod = k.partition("+")
        patch = {"algo": algo, "ded": mod == "ded"}
        pg.evaluate(f"ascii.set({json.dumps(patch)})")
        pg.wait_for_timeout(100)
        pg.wait_for_function(f"!ascii.busy && ascii.state.algo === '{algo}'", timeout=180000)
        web[k] = pg.evaluate("ascii.result.lines")
    b.close()
    if errs:
        print("page errors:", errs)

# ---------------------------------------------------------------- compare
print(f"\nfixture {fixture.name} {im.width}x{im.height} -> {WIDTH}px wide\n")
print(f"{'algorithm':12s} {'python':>9s} {'web':>9s} {'agree':>7s}  {'non-space agree':>15s}")
for k in PY:
    a, w = py.get(k), web.get(k)
    if a is None:
        print(f"{k:12s} {'error':>9s}"); continue
    shape_a, shape_w = f"{len(a[0]) if a else 0}x{len(a)}", f"{len(w[0]) if w else 0}x{len(w)}"
    same = tot = ns_same = ns_tot = 0
    for ra, rw in zip(a, w):
        for ca, cw in zip(ra, rw):
            tot += 1; same += ca == cw
            if ca != " " or cw != " ":
                ns_tot += 1; ns_same += ca == cw
    agree = same / tot if tot else 0
    ns = ns_same / ns_tot if ns_tot else 1
    note = "  (retrained model)" if k in ("knn", "svm", "rforest") else ""
    print(f"{k:12s} {shape_a:>9s} {shape_w:>9s} {agree:7.1%}  {ns:15.1%}{note}")
    (OUT / f"web_{k}.txt").write_text("\n".join(w) + "\n")
