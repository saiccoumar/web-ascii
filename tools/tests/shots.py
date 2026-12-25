"""UI screenshots: a few algorithm / output combinations plus a phone layout."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
OUT = Path(__file__).parent / "out"
SHOTS = [("photo_grey_color", "fruit.jpeg", {"algo": "grey", "color": True}),
         ("photo_cnn", "bridge.webp", {"algo": "cnn"}),
         ("photo_rf_paper", "car.jpg", {"algo": "rforest", "paper": True}),
         ("photo_bnw_overlay", "pinwheel.png", {"algo": "bnw", "overlay": True})]
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, sample, patch in SHOTS:
        pg = b.new_page(viewport={"width": 1440, "height": 900})
        pg.goto(URL)
        pg.wait_for_function("window.ascii")
        pg.evaluate(f"fetch('samples/{sample}').then(r=>r.blob()).then(b=>ascii.loadImage(b,'{sample}'))")
        pg.wait_for_function("ascii.result", timeout=120000)
        pg.evaluate(f"ascii.set({__import__('json').dumps(patch)})")
        pg.wait_for_timeout(200)
        pg.wait_for_function("!ascii.busy", timeout=120000)
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(OUT / f"{name}.png"))
        pg.close()
    pg = b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
    pg.goto(URL); pg.wait_for_function("window.ascii")
    pg.evaluate("fetch('samples/fruit.jpeg').then(r=>r.blob()).then(b=>ascii.loadImage(b,'fruit'))")
    pg.wait_for_function("ascii.result && !ascii.busy", timeout=120000); pg.wait_for_timeout(400)
    pg.screenshot(path=str(OUT / "mobile.png"))
    b.close()
