import { CurvePoint, EditState, HistogramData } from '../types/darkroom';
import { CROP_RATIOS, HSL_BAND_CENTERS_DEG, HSL_BANDS } from './presets';

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * Monotone cubic Hermite (Fritsch-Carlson) interpolation mirroring SciPy's PchipInterpolator.
 */
export function buildCurveLut(points: CurvePoint[], lutSize = 256): Float32Array {
  const cleaned = points
    .map(([x, y]): [number, number] => [Math.max(0, Math.min(255, x)), Math.max(0, Math.min(255, y))])
    .sort((a, b) => a[0] - b[0]);

  const xs: number[] = [];
  const ys: number[] = [];
  for (const [x, y] of cleaned) {
    if (xs.length === 0 || x > xs[xs.length - 1] + 0.01) {
      xs.push(x);
      ys.push(y);
    } else {
      ys[ys.length - 1] = y;
    }
  }

  if (xs.length === 0) {
    const lin = new Float32Array(lutSize);
    for (let i = 0; i < lutSize; i++) lin[i] = i / (lutSize - 1);
    return lin;
  }

  if (xs[0] > 0) {
    xs.unshift(0);
    ys.unshift(ys[0]);
  }
  if (xs[xs.length - 1] < 255) {
    xs.push(255);
    ys.push(ys[ys.length - 1]);
  }

  const n = xs.length;
  const lut = new Float32Array(lutSize);

  if (n < 3) {
    for (let i = 0; i < lutSize; i++) {
      const x = (i / (lutSize - 1)) * 255;
      const t = (x - xs[0]) / Math.max(xs[1] - xs[0], 1e-5);
      lut[i] = clamp01((ys[0] + t * (ys[1] - ys[0])) / 255);
    }
    return lut;
  }

  // Compute secant slopes
  const h: number[] = [];
  const delta: number[] = [];
  for (let k = 0; k < n - 1; k++) {
    const hk = Math.max(xs[k + 1] - xs[k], 1e-5);
    h.push(hk);
    delta.push((ys[k + 1] - ys[k]) / hk);
  }

  // Compute PCHIP tangents
  const m = new Array<number>(n).fill(0);
  m[0] = delta[0];
  m[n - 1] = delta[n - 2];
  for (let k = 1; k < n - 1; k++) {
    if (delta[k - 1] * delta[k] <= 0) {
      m[k] = 0;
    } else {
      const w1 = 2 * h[k] + h[k - 1];
      const w2 = h[k] + 2 * h[k - 1];
      m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
    }
  }

  let seg = 0;
  for (let i = 0; i < lutSize; i++) {
    const x = (i / (lutSize - 1)) * 255;
    while (seg < n - 2 && x > xs[seg + 1]) {
      seg++;
    }
    const t = (x - xs[seg]) / h[seg];
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    const val = h00 * ys[seg] + h10 * h[seg] * m[seg] + h01 * ys[seg + 1] + h11 * h[seg] * m[seg + 1];
    lut[i] = clamp01(val / 255);
  }
  return lut;
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
    else if (max === g) h = ((b - r) / d + 2) * 60;
    else h = ((r - g) / d + 4) * 60;
  }
  const s = max > 1e-6 ? d / max : 0;
  return [h, s, max];
}

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const hh = ((h % 360) + 360) % 360;
  const c = v * s;
  const x = c * (1 - Math.abs(((hh / 60) % 2) - 1));
  const m = v - c;
  let rp = 0;
  let gp = 0;
  let bp = 0;
  if (hh < 60) [rp, gp, bp] = [c, x, 0];
  else if (hh < 120) [rp, gp, bp] = [x, c, 0];
  else if (hh < 180) [rp, gp, bp] = [0, c, x];
  else if (hh < 240) [rp, gp, bp] = [0, x, c];
  else if (hh < 300) [rp, gp, bp] = [x, 0, c];
  else [rp, gp, bp] = [c, 0, x];
  return [rp + m, gp + m, bp + m];
}

function hueToTintVector(hueDeg: number): [number, number, number] {
  const [r, g, b] = hsvToRgb(hueDeg, 1, 1);
  const mean = (r + g + b) / 3;
  return [r - mean, g - mean, b - mean];
}

export function applyGeometryToCanvas(
  source: HTMLImageElement | HTMLCanvasElement,
  geometry: EditState['geometry'],
  maxEdge?: number,
): HTMLCanvasElement {
  const srcW = source instanceof HTMLImageElement ? source.naturalWidth : source.width;
  const srcH = source instanceof HTMLImageElement ? source.naturalHeight : source.height;

  const rot = ((geometry.rotate_90 % 360) + 360) % 360;
  const swapped = rot === 90 || rot === 270;
  const rotW = swapped ? srcH : srcW;
  const rotH = swapped ? srcW : srcH;

  let scale = 1;
  if (maxEdge && Math.max(rotW, rotH) > maxEdge) {
    scale = maxEdge / Math.max(rotW, rotH);
  }

  const workW = Math.max(1, Math.round(rotW * scale));
  const workH = Math.max(1, Math.round(rotH * scale));

  // Step 1: Rotate 90s, flip, and straighten
  const rotCanvas = document.createElement('canvas');
  rotCanvas.width = workW;
  rotCanvas.height = workH;
  const rctx = rotCanvas.getContext('2d', { willReadFrequently: true })!;
  rctx.imageSmoothingEnabled = true;
  rctx.imageSmoothingQuality = 'high';

  rctx.save();
  rctx.translate(workW / 2, workH / 2);

  if (Math.abs(geometry.straighten) > 0.05) {
    const rad = (Math.abs(geometry.straighten) * Math.PI) / 180;
    const cosA = Math.cos(rad);
    const sinA = Math.sin(rad);
    const zoom = Math.max((workW * cosA + workH * sinA) / workW, (workH * cosA + workW * sinA) / workH);
    rctx.rotate((geometry.straighten * Math.PI) / 180);
    rctx.scale(zoom, zoom);
  }

  rctx.scale(geometry.flip_h ? -1 : 1, geometry.flip_v ? -1 : 1);
  rctx.rotate((rot * Math.PI) / 180);

  const drawW = swapped ? workH : workW;
  const drawH = swapped ? workW : workH;
  rctx.drawImage(source, -drawW / 2, -drawH / 2, drawW, drawH);
  rctx.restore();

  // Step 2: Aspect Crop
  const ratio = CROP_RATIOS[geometry.crop_ratio];
  if (!ratio) return rotCanvas;

  const [rw, rh] = ratio;
  const targetAspect = rw / rh;
  const currentAspect = workW / workH;
  let cropW = workW;
  let cropH = workH;
  let sx = 0;
  let sy = 0;

  if (currentAspect > targetAspect) {
    cropW = Math.max(1, Math.round(workH * targetAspect));
    sx = Math.floor((workW - cropW) / 2);
  } else if (currentAspect < targetAspect) {
    cropH = Math.max(1, Math.round(workW / targetAspect));
    sy = Math.floor((workH - cropH) / 2);
  }

  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = cropW;
  cropCanvas.height = cropH;
  const cctx = cropCanvas.getContext('2d', { willReadFrequently: true })!;
  cctx.drawImage(rotCanvas, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
  return cropCanvas;
}

export function processImageData(imageData: ImageData, state: EditState): ImageData {
  const { width, height, data } = imageData;
  const pixelCount = width * height;
  const work = new Float32Array(pixelCount * 3);

  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    work[j] = data[i] / 255;
    work[j + 1] = data[i + 1] / 255;
    work[j + 2] = data[i + 2] / 255;
  }

  const { light, color, tone_curve, color_grading, detail } = state;

  // Precompute parameters
  const ev = light.exposure;
  const gain = Math.pow(2, ev);
  const invGamma = 1 / Math.max(0.15, Math.min(4, light.gamma));
  const doGamma = Math.abs(light.gamma - 1) > 1e-3;
  const whites = light.whites / 100;
  const blacks = light.blacks / 100;
  const blackPt = -blacks * 0.14;
  const whitePt = 1 - whites * 0.16;
  const wbDenom = Math.max(whitePt - blackPt, 0.1);
  const doWBPoints = Math.abs(whites) > 1e-4 || Math.abs(blacks) > 1e-4;
  const shadows = light.shadows / 100;
  const highlights = light.highlights / 100;
  const doShadowHi = Math.abs(shadows) > 1e-4 || Math.abs(highlights) > 1e-4;
  const contrast = light.contrast / 100;
  const contrastFactor = contrast >= 0 ? 1 + contrast * 0.65 : 1 / (1 - contrast * 0.85);
  const doContrast = Math.abs(contrast) > 1e-4;

  // White balance gains
  const temp = color.temperature / 100;
  const tint = color.tint / 100;
  const doWB = Math.abs(temp) > 1e-4 || Math.abs(tint) > 1e-4;
  let rGain = 1 + temp * 0.24 + tint * 0.08;
  let gGain = 1 - tint * 0.16;
  let bGain = 1 - temp * 0.24 + tint * 0.08;
  const lumNorm = Math.max(0.2126 * rGain + 0.7152 * gGain + 0.0722 * bGain, 1e-4);
  rGain /= lumNorm;
  gGain /= lumNorm;
  bGain /= lumNorm;

  const vibrance = color.vibrance / 100;
  const saturation = color.saturation / 100;
  const doVibSat = Math.abs(vibrance) > 1e-4 || Math.abs(saturation) > 1e-4;

  // HSL active bands
  const activeHsl = HSL_BANDS.map((band) => ({
    center: HSL_BAND_CENTERS_DEG[band],
    dh: color.hsl[band]?.hue ?? 0,
    ds: color.hsl[band]?.saturation ?? 0,
    dl: color.hsl[band]?.luminance ?? 0,
  })).filter((b) => Math.abs(b.dh) > 0.1 || Math.abs(b.ds) > 0.1 || Math.abs(b.dl) > 0.1);

  // Tone Curve LUTs
  const lutSize = 512;
  const maxLut = lutSize - 1;
  const isLinear = (pts: CurvePoint[]) =>
    pts.length === 5 &&
    pts[0][0] === 0 && pts[0][1] === 0 &&
    pts[1][0] === 64 && pts[1][1] === 64 &&
    pts[2][0] === 128 && pts[2][1] === 128 &&
    pts[3][0] === 192 && pts[3][1] === 192 &&
    pts[4][0] === 255 && pts[4][1] === 255;

  const rgbLut = isLinear(tone_curve.rgb) ? null : buildCurveLut(tone_curve.rgb, lutSize);
  const redLut = isLinear(tone_curve.red) ? null : buildCurveLut(tone_curve.red, lutSize);
  const greenLut = isLinear(tone_curve.green) ? null : buildCurveLut(tone_curve.green, lutSize);
  const blueLut = isLinear(tone_curve.blue) ? null : buildCurveLut(tone_curve.blue, lutSize);

  // Color Grading
  const cgActive =
    color_grading.shadows.saturation > 0.1 ||
    Math.abs(color_grading.shadows.luminance) > 0.1 ||
    color_grading.midtones.saturation > 0.1 ||
    Math.abs(color_grading.midtones.luminance) > 0.1 ||
    color_grading.highlights.saturation > 0.1 ||
    Math.abs(color_grading.highlights.luminance) > 0.1;
  const cgPivot = clamp01(0.5 - (color_grading.balance / 100) * 0.22);
  const cgWidth = 0.25 + (color_grading.blending / 100) * 0.35;
  const shTint = hueToTintVector(color_grading.shadows.hue);
  const mdTint = hueToTintVector(color_grading.midtones.hue);
  const hiTint = hueToTintVector(color_grading.highlights.hue);
  const shSat = (color_grading.shadows.saturation / 100) * 0.28;
  const mdSat = (color_grading.midtones.saturation / 100) * 0.28;
  const hiSat = (color_grading.highlights.saturation / 100) * 0.28;
  const shLum = (color_grading.shadows.luminance / 100) * 0.2;
  const mdLum = (color_grading.midtones.luminance / 100) * 0.2;
  const hiLum = (color_grading.highlights.luminance / 100) * 0.2;

  // Per-pixel pipeline (Light + WB + Vib/Sat + HSL + Curves + Color Grading)
  for (let p = 0, j = 0; p < pixelCount; p++, j += 3) {
    let r = work[j];
    let g = work[j + 1];
    let b = work[j + 2];

    // 1. Exposure
    if (Math.abs(ev) > 1e-4) {
      r *= gain;
      g *= gain;
      b *= gain;
      if (gain > 1) {
        if (r > 0.85) r = 0.85 + (r - 0.85) / (1 + (r - 0.85) * 1.4);
        if (g > 0.85) g = 0.85 + (g - 0.85) / (1 + (g - 0.85) * 1.4);
        if (b > 0.85) b = 0.85 + (b - 0.85) / (1 + (b - 0.85) * 1.4);
      }
      r = clamp01(r);
      g = clamp01(g);
      b = clamp01(b);
    }

    // 2. Gamma
    if (doGamma) {
      r = Math.pow(r, invGamma);
      g = Math.pow(g, invGamma);
      b = Math.pow(b, invGamma);
    }

    // 3. Blacks & Whites
    if (doWBPoints) {
      r = clamp01((r - blackPt) / wbDenom);
      g = clamp01((g - blackPt) / wbDenom);
      b = clamp01((b - blackPt) / wbDenom);
    }

    // 4. Highlights & Shadows
    if (doShadowHi) {
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const shMask = Math.pow(clamp01(1 - lum), 2.2);
      const hiMask = Math.pow(clamp01(lum), 2.2);
      const delta = shadows * 0.42 * shMask + highlights * 0.42 * hiMask;
      if (lum < 0.02) {
        r = clamp01(r + delta);
        g = clamp01(g + delta);
        b = clamp01(b + delta);
      } else {
        const ratio = Math.min(4, Math.max(0, (lum + delta) / lum));
        r = clamp01(r * ratio);
        g = clamp01(g * ratio);
        b = clamp01(b * ratio);
      }
    }

    // 5. Contrast
    if (doContrast) {
      r = clamp01((r - 0.5) * contrastFactor + 0.5);
      g = clamp01((g - 0.5) * contrastFactor + 0.5);
      b = clamp01((b - 0.5) * contrastFactor + 0.5);
    }

    // 6. White Balance
    if (doWB) {
      r = clamp01(r * rGain);
      g = clamp01(g * gGain);
      b = clamp01(b * bGain);
    }

    // 7. Vibrance & Saturation
    if (doVibSat) {
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const satEst = maxC > 1e-5 ? (maxC - minC) / (maxC + 1e-5) : 0;
      const skinMask =
        clamp01((r - b) * 1.8) * Math.max(0.3, Math.min(1, 1 - Math.abs(g - (r + b) * 0.5) * 2));
      const vibWeight = (1 - satEst) * (vibrance > 0 ? 1 - 0.45 * skinMask : 1);
      const scale = Math.max(0, Math.min(2.5, 1 + saturation + vibrance * vibWeight * 0.85));
      r = clamp01(lum + (r - lum) * scale);
      g = clamp01(lum + (g - lum) * scale);
      b = clamp01(lum + (b - lum) * scale);
    }

    // 8. HSL Color Mixer
    if (activeHsl.length > 0) {
      const [hDeg, s, v] = rgbToHsv(r, g, b);
      const chromaMask = clamp01((s - 0.03) / 0.12);
      if (chromaMask > 0) {
        let dH = 0;
        let dS = 0;
        let dL = 0;
        for (let k = 0; k < activeHsl.length; k++) {
          const band = activeHsl[k];
          const dist = Math.abs((((hDeg - band.center + 180) % 360) + 360) % 360 - 180);
          if (dist < 42) {
            const w0 = 1 - dist / 42;
            const w = w0 * w0 * (3 - 2 * w0);
            dH += w * (band.dh * 0.36);
            dS += w * (band.ds / 100);
            dL += w * (band.dl / 100) * 0.45;
          }
        }
        const nh = hDeg + dH * chromaMask;
        const ns = clamp01(s * (1 + dS * chromaMask));
        const nv = clamp01(v + dL * chromaMask * Math.max(0.15, Math.min(1, v * 1.4)));
        [r, g, b] = hsvToRgb(nh, ns, nv);
      }
    }

    // 9. Tone Curves
    if (rgbLut) {
      r = rgbLut[Math.round(r * maxLut)];
      g = rgbLut[Math.round(g * maxLut)];
      b = rgbLut[Math.round(b * maxLut)];
    }
    if (redLut) r = redLut[Math.round(r * maxLut)];
    if (greenLut) g = greenLut[Math.round(g * maxLut)];
    if (blueLut) b = blueLut[Math.round(b * maxLut)];

    // 10. 3-Way Color Grading
    if (cgActive) {
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      let wSh = clamp01((cgPivot - lum) / cgWidth + 0.5);
      let wHi = clamp01((lum - cgPivot) / cgWidth + 0.5);
      let wMid = clamp01(1 - Math.abs(lum - cgPivot) / cgWidth);
      const tot = Math.max(wSh + wMid + wHi, 1e-4);
      wSh /= tot;
      wMid /= tot;
      wHi /= tot;

      r = clamp01(r + wSh * (shTint[0] * shSat + shLum) + wMid * (mdTint[0] * mdSat + mdLum) + wHi * (hiTint[0] * hiSat + hiLum));
      g = clamp01(g + wSh * (shTint[1] * shSat + shLum) + wMid * (mdTint[1] * mdSat + mdLum) + wHi * (hiTint[1] * hiSat + hiLum));
      b = clamp01(b + wSh * (shTint[2] * shSat + shLum) + wMid * (mdTint[2] * mdSat + mdLum) + wHi * (hiTint[2] * hiSat + hiLum));
    }

    work[j] = r;
    work[j + 1] = g;
    work[j + 2] = b;
  }

  // 11. Spatial Detail: Denoise (edge-preserving 3x3 bilateral approximation)
  if (detail.denoise > 0.5) {
    const alpha = clamp01(detail.denoise / 100);
    const sigmaC = 0.05 + alpha * 0.16;
    const invTwoSig2 = 1 / (2 * sigmaC * sigmaC);
    const copy = new Float32Array(work);

    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const cIdx = (y * width + x) * 3;
        const cr = copy[cIdx];
        const cg = copy[cIdx + 1];
        const cb = copy[cIdx + 2];
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let sumW = 0;

        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nIdx = ((y + dy) * width + (x + dx)) * 3;
            const nr = copy[nIdx];
            const ng = copy[nIdx + 1];
            const nb = copy[nIdx + 2];
            const diff2 = (nr - cr) ** 2 + (ng - cg) ** 2 + (nb - cb) ** 2;
            const w = Math.exp(-diff2 * invTwoSig2);
            sumR += nr * w;
            sumG += ng * w;
            sumB += nb * w;
            sumW += w;
          }
        }
        work[cIdx] = cr * (1 - alpha) + (sumR / sumW) * alpha;
        work[cIdx + 1] = cg * (1 - alpha) + (sumG / sumW) * alpha;
        work[cIdx + 2] = cb * (1 - alpha) + (sumB / sumW) * alpha;
      }
    }
  }

  // 12. Sharpening (fast separable 3x3/5x5 unsharp mask)
  if (detail.sharpen_amount > 0.5) {
    const amount = detail.sharpen_amount / 60;
    const copy = new Float32Array(work);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = (y * width + x) * 3;
        const up = ((y - 1) * width + x) * 3;
        const dn = ((y + 1) * width + x) * 3;
        const lf = (y * width + (x - 1)) * 3;
        const rt = (y * width + (x + 1)) * 3;
        for (let c = 0; c < 3; c++) {
          const blur = (copy[idx + c] * 4 + copy[up + c] + copy[dn + c] + copy[lf + c] + copy[rt + c]) / 8;
          work[idx + c] = clamp01(copy[idx + c] + (copy[idx + c] - blur) * amount);
        }
      }
    }
  }

  // 13. Vignette & Film Grain
  const vigAmt = detail.vignette_amount / 100;
  const doVig = Math.abs(vigAmt) > 1e-4;
  const vigMid = detail.vignette_midpoint / 100;
  const vigRound = detail.vignette_roundness / 100;
  const inner = Math.max(0.05, Math.min(0.9, vigMid * 0.85));
  const aspect = width / Math.max(height, 1);

  const grainAmt = detail.grain_amount;
  const doGrain = grainAmt > 0.5;
  const grainStrength = (grainAmt / 100) * 0.12;
  const grainStep = Math.max(1, detail.grain_size);

  const out = new ImageData(width, height);
  const outData = out.data;

  for (let y = 0; y < height; y++) {
    const yn = height > 1 ? (y / (height - 1)) * 2 - 1 : 0;
    const gy = Math.floor(y / grainStep);

    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const j = p * 3;
      let r = work[j];
      let g = work[j + 1];
      let b = work[j + 2];

      if (doVig) {
        const xn = width > 1 ? (x / (width - 1)) * 2 - 1 : 0;
        const xs = vigRound > 0 ? xn * (1 + vigRound * (aspect - 1)) : xn;
        const ys = vigRound < 0 ? yn * (1 + Math.abs(vigRound) * 0.35) : yn;
        const dist = Math.sqrt(xs * xs + ys * ys) / Math.SQRT2;
        const f0 = Math.max(0, Math.min(1.4, (dist - inner) / Math.max(1 - inner, 0.15)));
        const falloff = f0 * f0;
        if (vigAmt < 0) {
          const factor = clamp01(1 + vigAmt * falloff * 0.9);
          r *= factor;
          g *= factor;
          b *= factor;
        } else {
          const lift = vigAmt * falloff * 0.75;
          r = clamp01(r + lift);
          g = clamp01(g + lift);
          b = clamp01(b + lift);
        }
      }

      if (doGrain) {
        const gx = Math.floor(x / grainStep);
        // Deterministic spatial hash noise in [-1, 1]
        let h = (gx * 374761393 + gy * 668265263) ^ 0x5bf03635;
        h = (h ^ (h >> 13)) * 1274126177;
        const n = ((h ^ (h >> 16)) & 0xffff) / 32768 - 1;
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const midW = 1 - 0.55 * Math.abs(lum - 0.5) * 2;
        const delta = n * grainStrength * midW;
        r = clamp01(r + delta);
        g = clamp01(g + delta);
        b = clamp01(b + delta);
      }

      const o = p * 4;
      outData[o] = Math.round(r * 255);
      outData[o + 1] = Math.round(g * 255);
      outData[o + 2] = Math.round(b * 255);
      outData[o + 3] = 255;
    }
  }

  return out;
}

export function computeHistogramFromImageData(imageData: ImageData): HistogramData {
  const bins = 128;
  const rBins = new Float32Array(bins);
  const gBins = new Float32Array(bins);
  const bBins = new Float32Array(bins);
  const lBins = new Float32Array(bins);

  const data = imageData.data;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const l = Math.min(255, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));
    rBins[r >> 1]++;
    gBins[g >> 1]++;
    bBins[b >> 1]++;
    lBins[l >> 1]++;
  }

  let peak = 1;
  for (let i = 2; i < bins - 2; i++) {
    if (rBins[i] > peak) peak = rBins[i];
    if (gBins[i] > peak) peak = gBins[i];
    if (bBins[i] > peak) peak = bBins[i];
    if (lBins[i] > peak) peak = lBins[i];
  }

  return {
    r: Array.from(rBins, (v) => Math.min(1, v / peak)),
    g: Array.from(gBins, (v) => Math.min(1, v / peak)),
    b: Array.from(bBins, (v) => Math.min(1, v / peak)),
    l: Array.from(lBins, (v) => Math.min(1, v / peak)),
  };
}
