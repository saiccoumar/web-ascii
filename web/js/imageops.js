// Image operations that mirror what ASCIIv2 did with PIL / OpenCV.
// All single-channel images are {w, h, d: Float32Array} with values on the same scale ASCIIv2 used.

export const img = (w, h, d = new Float32Array(w * h)) => ({ w, h, d });

// --- colour -> grey -------------------------------------------------------------------------

// PIL convert("L"): L = R*299/1000 + G*587/1000 + B*114/1000 (rounded)
export function lumaPIL(rgba, w, h) {
  const o = img(w, h);
  for (let i = 0, p = 0; i < o.d.length; i++, p += 4)
    o.d[i] = Math.round((rgba[p] * 299 + rgba[p + 1] * 587 + rgba[p + 2] * 114) / 1000);
  return o;
}

// ASCIIv2 read images with cv2.imread (BGR) and then treated channel 0 as red in
// the "disclude edge" inverted-grey path. Reproduce that channel swap.
export function lumaSwapped(rgba, w, h) {
  const o = img(w, h);
  for (let i = 0, p = 0; i < o.d.length; i++, p += 4)
    o.d[i] = Math.round((rgba[p + 2] * 299 + rgba[p + 1] * 587 + rgba[p] * 114) / 1000);
  return o;
}

// --- PIL-compatible resampling (ImagingResample: separable, support scaled when downsampling) ---

const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
const FILTERS = {
  bilinear: { s: 1, f: (x) => (x < 0 && (x = -x), x < 1 ? 1 - x : 0) },
  bicubic: {
    s: 2,
    f: (x) => {
      const a = -0.5;
      if (x < 0) x = -x;
      if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
      if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
      return 0;
    },
  },
  lanczos: { s: 3, f: (x) => (x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0) },
};

function coeffs(inSize, outSize, filter) {
  const scale = inSize / outSize;
  const fs = Math.max(scale, 1);
  const support = filter.s * fs;
  const ss = 1 / fs;
  const out = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const k = new Float32Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) ww += k[x] = filter.f((x + xmin - center + 0.5) * ss);
    if (ww) for (let x = 0; x < xmax; x++) k[x] /= ww;
    out.push([xmin, k]);
  }
  return out;
}

const clamp8 = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

// Resize an n-channel interleaved uint8-scale Float32Array. PIL rounds to 8 bits between passes.
export function resampleN(src, w, h, n, ow, oh, kind = "bicubic", round = true) {
  const f = FILTERS[kind];
  const R = round ? clamp8 : (v) => v;
  const cx = coeffs(w, ow, f), cy = coeffs(h, oh, f);
  const tmp = new Float32Array(ow * h * n);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < ow; x++) {
      const [x0, k] = cx[x];
      for (let c = 0; c < n; c++) {
        let s = 0;
        for (let i = 0; i < k.length; i++) s += src[(y * w + x0 + i) * n + c] * k[i];
        tmp[(y * ow + x) * n + c] = R(s);
      }
    }
  const out = new Float32Array(ow * oh * n);
  for (let y = 0; y < oh; y++) {
    const [y0, k] = cy[y];
    for (let x = 0; x < ow; x++)
      for (let c = 0; c < n; c++) {
        let s = 0;
        for (let i = 0; i < k.length; i++) s += tmp[((y0 + i) * ow + x) * n + c] * k[i];
        out[(y * ow + x) * n + c] = R(s);
      }
  }
  return out;
}

export const resample = (im, ow, oh, kind = "bicubic") => img(ow, oh, resampleN(im.d, im.w, im.h, 1, ow, oh, kind));

export function rgbaToRGB(rgba) {
  const o = new Float32Array((rgba.length / 4) * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { o[j] = rgba[i]; o[j + 1] = rgba[i + 1]; o[j + 2] = rgba[i + 2]; }
  return o;
}

// --- convolution ---------------------------------------------------------------------------

// 3x3 correlation. border: "zero" (torch padding=1) | "reflect101" (OpenCV default) | "none" (leave 0)
// | "copy" (PIL ImageFilter.Kernel: outermost pixels are copied from the input).
export function conv3(im, k, border = "zero") {
  const { w, h, d } = im, o = img(w, h);
  const at = border === "reflect101"
    ? (x, y) => {
        x = x < 0 ? -x : x >= w ? 2 * w - 2 - x : x;
        y = y < 0 ? -y : y >= h ? 2 * h - 2 - y : y;
        return d[y * w + x];
      }
    : (x, y) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : d[y * w + x]);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if ((border === "none" || border === "copy") && (x === 0 || y === 0 || x === w - 1 || y === h - 1)) {
        if (border === "copy") o.d[y * w + x] = d[y * w + x];
        continue;
      }
      let s = 0;
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) s += at(x + i, y + j) * k[(j + 1) * 3 + i + 1];
      o.d[y * w + x] = s;
    }
  return o;
}

// PIL ImageFilter.GaussianBlur(radius) on an 8-bit image: PIL approximates it with 3 extended box blurs.
export function gaussianPIL(im, radius) {
  // Extended box blur (Gwosdek et al.), as in PIL's BoxBlur.c with 3 passes.
  const passes = 3;
  const sigma2 = (radius * radius) / passes;
  const L = Math.sqrt(12 * sigma2 + 1);
  const l = Math.floor((L - 1) / 2);
  const a = (2 * l + 1) * (l * (l + 1) - 3 * sigma2) / (6 * (sigma2 - (l + 1) * (l + 1)));
  const r = l + a;
  let cur = Float32Array.from(im.d);
  const { w, h } = im;
  const line = (src, dst, n, stride, off) => {
    const ri = Math.floor(r), frac = r - ri, ww = 1 / (2 * r + 1);
    const g = (i) => src[off + Math.min(Math.max(i, 0), n - 1) * stride];
    for (let x = 0; x < n; x++) {
      let s = 0;
      for (let i = -ri; i <= ri; i++) s += g(x + i);
      s += frac * (g(x - ri - 1) + g(x + ri + 1));
      dst[off + x * stride] = s * ww;
    }
  };
  // PIL keeps the image 8-bit, so every pass is rounded.
  for (let p = 0; p < passes; p++) {
    const t = new Float32Array(w * h);
    for (let y = 0; y < h; y++) line(cur, t, w, 1, y * w);
    for (let i = 0; i < t.length; i++) t[i] = clamp8(t[i]);
    cur = t;
  }
  for (let p = 0; p < passes; p++) {
    const t = new Float32Array(w * h);
    for (let x = 0; x < w; x++) line(cur, t, h, w, x);
    for (let i = 0; i < t.length; i++) t[i] = clamp8(t[i]);
    cur = t;
  }
  return img(w, h, cur);
}

// --- edge detectors ------------------------------------------------------------------------

// (row, col) offsets in the order ASCIIv2 visits them
const NEIGH8 = [[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]];
const SOBEL_X = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
const SOBEL_Y = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

// canny_edge_detection_pitur.DetectEdges (ASCIIv2 default, non --accelerated). Returns 0/255.
export function cannyClassic(rgba, w, h, low, high) {
  // cv2.GaussianBlur((3,3), 0) on each BGR channel (kernel 1/4,1/2,1/4, reflect101, rounded), then BGR2GRAY.
  const ch = [0, 1, 2].map((c) => {
    const m = img(w, h);
    for (let i = 0; i < w * h; i++) m.d[i] = rgba[i * 4 + c];
    const b = conv3(m, [1, 2, 1, 2, 4, 2, 1, 2, 1].map((v) => v / 16), "reflect101");
    for (let i = 0; i < b.d.length; i++) b.d[i] = Math.round(b.d[i]);
    return b;
  });
  const g = img(w, h);
  for (let i = 0; i < w * h; i++) g.d[i] = Math.round(0.299 * ch[0].d[i] + 0.587 * ch[1].d[i] + 0.114 * ch[2].d[i]);

  // Sobel on interior pixels only, magnitude scaled to 255 and truncated to uint8.
  const gx = conv3(g, SOBEL_X, "none"), gy = conv3(g, SOBEL_Y, "none");
  const n = w * h, mag = new Float32Array(n), ang = new Float32Array(n);
  let mx = 0;
  for (let i = 0; i < n; i++) {
    mag[i] = Math.hypot(gx.d[i], gy.d[i]);
    if (mag[i] > mx) mx = mag[i];
    let a = (Math.atan2(gy.d[i], gx.d[i]) * 180) / Math.PI;
    ang[i] = a < 0 ? a + 180 : a;
  }
  for (let i = 0; i < n; i++) mag[i] = mx ? Math.trunc(mag[i] * (255 / mx)) & 255 : 0;

  // Non-maximum suppression, then rescale to 255.
  const sup = new Float32Array(n);
  let smx = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, a = ang[i];
      let q;
      if ((a >= 0 && a < 22.5) || (a >= 157.5 && a <= 180)) q = Math.max(mag[i - 1], mag[i + 1]);
      else if (a >= 22.5 && a < 67.5) q = Math.max(mag[i - w - 1], mag[i + w + 1]);
      else if (a >= 67.5 && a < 112.5) q = Math.max(mag[i - w], mag[i + w]);
      else q = Math.max(mag[i + w - 1], mag[i - w + 1]);
      if (mag[i] >= q) { sup[i] = mag[i]; if (sup[i] > smx) smx = sup[i]; }
    }
  if (smx) for (let i = 0; i < n; i++) sup[i] *= 255 / smx;

  // Double threshold + ASCIIv2's hysteresis, reproduced exactly:
  //  - weak is (low, high] and is assigned after strong, so a pixel exactly == high starts weak;
  //  - only the original strong pixels are visited (np.append's result is discarded, so the queue never grows);
  //  - the bounds check `new_x >= 0 & new_x < size[0] & ...` parses as `new_x >= 0 and (height & new_y) > 0`,
  //    so a weak neighbour is promoted only when (image height & its column) != 0.
  const WEAK = 50, STRONG = 255;
  const res = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (sup[i] >= high) res[i] = STRONG;
    if (sup[i] > low && sup[i] <= high) res[i] = WEAK;
  }
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      if (sup[y * w + x] < high) continue;
      for (const [dy, dx] of NEIGH8) {
        const yy = y + dy, xx = x + dx;
        if ((h & xx) !== 0 && res[yy * w + xx] === WEAK) res[yy * w + xx] = STRONG;
      }
    }
  const out = img(w, h);
  for (let i = 0; i < n; i++) if (res[i] === STRONG) out.d[i] = 255;
  return out;
}

// --- misc ----------------------------------------------------------------------------------

// PIL convert("1") from RGB: Pillow's integer Floyd-Steinberg (Convert.c tobilevel, RGB branch).
// rgb: interleaved RGB (0..255). Returns Uint8Array, 1 = white.
export function ditherPIL(rgb, w, h) {
  const o = new Uint8Array(w * h), errors = new Int32Array(w + 1);
  const div = (a, b) => Math.trunc(a / b); // C integer division
  for (let y = 0; y < h; y++) {
    let l = 0, l0 = 0, l1 = 0, x = 0;
    for (; x < w; x++) {
      const i = (y * w + x) * 3;
      const L = div(rgb[i] * 299 + rgb[i + 1] * 587 + rgb[i + 2] * 114, 1000);
      l = Math.max(0, Math.min(255, L + div(l + errors[x + 1], 16)));
      const out = l > 128 ? 255 : 0;
      o[y * w + x] = out ? 1 : 0;
      l -= out;
      const l2 = l, d2 = l + l;
      l += d2;
      errors[x] = l + l0;
      l += d2;
      l0 = l + l1;
      l1 = l2;
      l += d2;
    }
    errors[x] = l0;
  }
  return o;
}

export function maxOf(a) { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; }
