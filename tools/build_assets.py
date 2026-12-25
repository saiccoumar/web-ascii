"""Build static data for the web app from ASCIIv2 sources.

- web/models/vectors.json : edge_vectors1 (11 glyph templates for the legacy 'edge'/'pitur' modes)
                            and edge_vectors3 (95 templates for 'edgev3/v4' euclid matching)
- web/models/aiss.json    : log-polar histograms of the 95 printable glyphs, rendered exactly as
                            ASCIIv2's generate_ascii_images (Arial -> Liberation Sans, metric compatible)
- web/samples/*           : a few neutral sample images from ASCIIv2/test

Usage: .venv/bin/python build_assets.py
"""
import json, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "ASCIIv2"
OUT = ROOT / "web/models"
FONT = "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"
SAMPLES = ["shapes.png", "pinwheel.png", "fruit.jpeg", "bridge.webp", "car.jpg", "smileyFace.png"]


def log_polar_histogram(center, image, bins_r=5, bins_theta=12):
    # Verbatim port target for web/js/algorithms.js (aiss).
    h, w = image.shape
    y, x = np.ogrid[:h, :w]
    radius = min(h, w) // 2
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    theta = np.arctan2(y - center[1], x - center[0])
    r_bins = np.logspace(0.1, np.log2(radius), bins_r + 1, base=2)
    theta_bins = np.linspace(-np.pi, np.pi, bins_theta + 1)
    hist = np.zeros((bins_r, bins_theta))
    for i in range(bins_r):
        for j in range(bins_theta):
            mask = (r >= r_bins[i]) & (r < r_bins[i + 1]) & (theta >= theta_bins[j]) & (theta < theta_bins[j + 1])
            hist[i, j] = np.sum(image[mask])
    return hist.flatten()


def glyphs(size=10):
    font = ImageFont.truetype(FONT, size * 0.75)
    out = {}
    for c in map(chr, range(32, 127)):
        img = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(img)
        b = d.textbbox((0, 0), c, font=font)
        d.text(((size - (b[2] - b[0])) // 2, (size - (b[3] - b[1])) // 2), c, fill=255, font=font)
        out[c] = np.array(img)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vec = {k: np.loadtxt(V2 / f"vectors/edge_vectors{n}.txt").astype(int).tolist() for k, n in (("v1", 1), ("v3", 3))}
    vec["v1_chars"] = ['`', '|', '^', '"', '\\', ',', '.', '/', '_', 'V', ' ']
    (OUT / "vectors.json").write_text(json.dumps(vec))

    g = glyphs()
    hists = {c: log_polar_histogram((5, 5), img).tolist() for c, img in g.items()}
    # Reference cases for the JS port's self-test.
    rng = np.random.default_rng(0)
    cells = [rng.integers(0, 256, (10, 10)).astype(float) for _ in range(4)]
    test = [{"cell": c.flatten().tolist(), "hist": log_polar_histogram((5, 5), c).tolist()} for c in cells]
    (OUT / "aiss.json").write_text(json.dumps({"chars": list(hists), "hists": list(hists.values()), "test": test}))

    sd = ROOT / "web/samples"
    sd.mkdir(parents=True, exist_ok=True)
    for s in SAMPLES:
        shutil.copy(V2 / "test" / s, sd / s)
    (sd / "index.json").write_text(json.dumps(SAMPLES))
    print("ok")


if __name__ == "__main__":
    main()
