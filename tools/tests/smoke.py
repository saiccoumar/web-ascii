"""Browser smoke test: load a sample, run every algorithm, report errors, grid, timings; save screenshots.

Usage: .venv/bin/python tests/smoke.py [url] [sample]
"""
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
SAMPLE = sys.argv[2] if len(sys.argv) > 2 else "shapes.png"
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    pg.on("console", lambda m: m.type in ("error", "warning") and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL)
    pg.wait_for_function("window.ascii")
    pg.screenshot(path=str(OUT / "empty.png"))
    print("crossOriginIsolated:", pg.evaluate("crossOriginIsolated"))
    pg.evaluate(f"fetch('samples/{SAMPLE}').then(r=>r.blob()).then(b=>ascii.loadImage(b,'{SAMPLE}'))")
    algos = pg.evaluate("Object.keys(document.querySelectorAll('#algos .item')).length")
    results = {}
    for algo in ["bnw","grey","pitur","aiss","euclid","knn","svm","rforest","nn","cnn","resnet","mobile"]:
        t = time.time()
        pg.evaluate(f"ascii.set({{algo:'{algo}'}})")
        pg.wait_for_function(f"!ascii.busy && ascii.result && ascii.state.algo==='{algo}'", timeout=180000)
        time.sleep(0.3)
        pg.wait_for_function("!ascii.busy", timeout=180000)
        # second run = steady state (models cached)
        pg.evaluate("ascii.set({factor: ascii.state.factor})")
        time.sleep(0.1)
        pg.wait_for_function("!ascii.busy", timeout=180000)
        r = pg.evaluate("({cols:ascii.result.cols, rows:ascii.result.rows, t:ascii.result.timings, text:ascii.result.lines.join('\\n')})")
        results[algo] = r
        print(f"{algo:8s} {r['cols']}x{r['rows']}  pre {r['t']['pre']:.0f}ms  model {r['t']['model']:.0f}ms  uniq {r['t'].get('unique','-')}  wall {time.time()-t:.1f}s")
        pg.screenshot(path=str(OUT / f"{algo}.png"))
    (OUT / "results.json").write_text(json.dumps(results))
    print("errors:", errors[:10])
    b.close()
