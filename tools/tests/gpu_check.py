"""Compare deep-model output and speed on WebGPU vs the CPU fallback (WASM).

The GPU run uses Chromium with WebGPU enabled; the CPU run uses Chromium without it, which
exercises the fallback path.

Usage: .venv/bin/python tests/gpu_check.py [url] [sample]
If no adapter is found, the 'gpu' run reports dev=cpu.
"""
import sys, time
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "bridge.webp"
ALGOS = ["nn", "cnn", "resnet", "mobile"]
ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan,WebGPU", "--use-angle=vulkan", "--ignore-gpu-blocklist"]

def run(b, hash_):
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    pg.goto(URL + hash_)
    pg.wait_for_function("window.ascii && document.querySelector('#t-dev').textContent !== '--'")
    dev = pg.text_content("#t-dev")
    pg.evaluate(f"fetch('samples/{SAMPLE}').then(r=>r.blob()).then(b=>ascii.loadImage(b,'{SAMPLE}'))")
    out = {}
    for a in ALGOS + ["ae"]:
        algo, extra = ("cnn", "ae:true") if a == "ae" else (a, "ae:false")
        pg.evaluate(f"ascii.set({{algo:'{algo}', {extra}}})")
        pg.wait_for_function(f"!ascii.busy && ascii.result && ascii.state.algo==='{algo}'", timeout=300000)
        time.sleep(0.3); pg.wait_for_function("!ascii.busy", timeout=300000)
        ms = []
        for f in (2.5, 2.4, 2.5):  # warm runs
            pg.evaluate(f"ascii.set({{factor:{f}}})"); time.sleep(0.1)
            pg.wait_for_function("!ascii.busy", timeout=300000)
            ms.append(pg.evaluate("ascii.result.timings.model"))
        out[a] = (min(ms), pg.evaluate("ascii.result.lines.join('\\n')"))
    pg.close()
    return dev, out, errs

with sync_playwright() as p:
    b = p.chromium.launch(args=ARGS)
    dg, g, eg = run(b, "")
    b.close()
    b = p.chromium.launch()
    dc, c, ec = run(b, "")
    b.close()
print(f"gpu run dev={dg}   cpu run dev={dc}")
for a in g:
    tg, xg = g[a]; tc, xc = c[a]
    same = sum(x == y for x, y in zip(xg, xc)) / max(len(xc), 1)
    print(f"{a:7s} gpu {tg:7.0f}ms  cpu {tc:7.0f}ms  agree {same*100:.2f}%")
print("errors:", (eg + ec)[:6])
