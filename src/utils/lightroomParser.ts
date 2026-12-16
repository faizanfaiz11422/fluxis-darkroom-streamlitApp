import { CurvePoint, EditState, HslBand } from '../types/darkroom';
import { CURVE_PRESETS, HSL_BANDS, cloneValue, getDefaultEditState } from './presets';

export interface LightroomPresetMeta {
  name: string;
  mappedCount: number;
  skippedFeatures: string[];
}

const clamp = (val: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, val));

export function isAppleDoubleFilename(filename: string): boolean {
  const base = filename.replace(/\\/g, '/').split('/').pop() ?? '';
  return base.startsWith('._') || base === '.DS_Store';
}

export function decodePresetBuffer(buffer: ArrayBuffer, filename: string): string {
  const bytes = new Uint8Array(buffer);
  const base = filename.replace(/\\/g, '/').split('/').pop() ?? filename;

  if (
    base.startsWith('._') ||
    (bytes.length >= 4 &&
      bytes[0] === 0x00 &&
      bytes[1] === 0x05 &&
      bytes[2] === 0x16 &&
      bytes[3] === 0x07)
  ) {
    throw new Error(
      `Skipped macOS AppleDouble metadata file "${base}". Please select the actual preset file without the "._" prefix.`,
    );
  }

  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
    return new TextDecoder('utf-16le').decode(bytes.subarray(2)).replace(/\u0000/g, '');
  }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    return new TextDecoder('utf-16be').decode(bytes.subarray(2)).replace(/\u0000/g, '');
  }
  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    return new TextDecoder('utf-8').decode(bytes.subarray(3)).replace(/\u0000/g, '');
  }

  // Detect UTF-16LE without BOM
  let nullCount = 0;
  const sampleLen = Math.min(bytes.length, 100);
  for (let i = 0; i < sampleLen; i++) {
    if (bytes[i] === 0) nullCount++;
  }
  if (sampleLen >= 8 && nullCount > 10) {
    return new TextDecoder('utf-16le').decode(bytes).replace(/\u0000/g, '');
  }

  return new TextDecoder('utf-8').decode(bytes).replace(/\u0000/g, '');
}

function parseCurveStrings(items: string[]): CurvePoint[] {
  const pts: CurvePoint[] = [];
  for (const item of items) {
    const parts = item.split(',').map((s) => s.trim());
    if (parts.length >= 2) {
      const x = Number(parts[0]);
      const y = Number(parts[1]);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        pts.push([Math.round(clamp(x, 0, 255)), Math.round(clamp(y, 0, 255))]);
      }
    }
  }
  return pts;
}

function sanitizeXmpText(rawText: string): string {
  let text = rawText.replace(/^\uFEFF/, '').trim();
  for (const [startTag, endTag] of [
    ['<x:xmpmeta', '</x:xmpmeta>'],
    ['<rdf:RDF', '</rdf:RDF>'],
  ] as const) {
    const sIdx = text.indexOf(startTag);
    const eIdx = text.lastIndexOf(endTag);
    if (sIdx !== -1 && eIdx !== -1 && eIdx > sIdx) {
      text = text.slice(sIdx, eIdx + endTag.length);
      break;
    }
  }
  return text.replace(/&(?!amp;|lt;|gt;|quot;|apos;|#)/g, '&amp;');
}

function extractXmpRegexFallback(rawText: string): {
  name: string;
  values: Record<string, unknown>;
  skipped: string[];
} {
  const values: Record<string, unknown> = {};
  const skipped: string[] = [];
  const nameMatch = rawText.match(/crs:Name="([^"]+)"/);
  const name = nameMatch ? nameMatch[1] : '';

  const attrRe = /(?:crs:|aux:)?([A-Za-z0-9_]+)\s*=\s*"([^"]*)"/g;
  let m: RegExpExecArray | null;
  while ((m = attrRe.exec(rawText)) !== null) {
    values[m[1]] = m[2];
  }

  const curveBlockRe =
    /<crs:(ToneCurvePV2012(?:Red|Green|Blue)?|ToneCurve(?:Red|Green|Blue)?)\b[^>]*>([\s\S]*?)<\/crs:\1>/g;
  while ((m = curveBlockRe.exec(rawText)) !== null) {
    const key = m[1];
    const items: string[] = [];
    const liRe = /<rdf:li[^>]*>([^<]+)<\/rdf:li>/g;
    let lm: RegExpExecArray | null;
    while ((lm = liRe.exec(m[2])) !== null) {
      items.push(lm[1].trim());
    }
    const pts = parseCurveStrings(items);
    if (pts.length >= 2) values[key] = pts;
  }

  for (const tag of ['Look', 'CameraProfile', 'MaskGroupBasedCorrections', 'RetouchAreas']) {
    if (rawText.includes(`<crs:${tag}`) || rawText.includes(`${tag}=`)) {
      skipped.push(tag);
    }
  }

  return { name, values, skipped };
}

function extractXmpRaw(rawText: string): {
  name: string;
  values: Record<string, unknown>;
  skipped: string[];
} {
  const sanitized = sanitizeXmpText(rawText);
  const parser = new DOMParser();
  const doc = parser.parseFromString(sanitized, 'application/xml');
  if (doc.querySelector('parsererror')) {
    return extractXmpRegexFallback(sanitized);
  }

  const values: Record<string, unknown> = {};
  let name = '';
  const skipped: string[] = [];

  const allNodes = doc.getElementsByTagName('*');
  for (let i = 0; i < allNodes.length; i++) {
    const el = allNodes[i];
    const localTag = el.localName || el.nodeName.split(':').pop() || '';

    for (let a = 0; a < el.attributes.length; a++) {
      const attr = el.attributes[a];
      const localAttr = attr.localName || attr.name.split(':').pop() || '';
      if (localAttr === 'Name' && !name) {
        name = attr.value;
      } else if (attr.name.startsWith('crs:') || attr.namespaceURI?.includes('camera-raw-settings')) {
        values[localAttr] = attr.value;
      }
    }

    if (
      localTag === 'ToneCurvePV2012' ||
      localTag === 'ToneCurvePV2012Red' ||
      localTag === 'ToneCurvePV2012Green' ||
      localTag === 'ToneCurvePV2012Blue' ||
      localTag === 'ToneCurve' ||
      localTag === 'ToneCurveRed' ||
      localTag === 'ToneCurveGreen' ||
      localTag === 'ToneCurveBlue'
    ) {
      const liNodes = el.getElementsByTagNameNS('*', 'li');
      const items: string[] = [];
      for (let j = 0; j < liNodes.length; j++) {
        const txt = liNodes[j].textContent?.trim();
        if (txt) items.push(txt);
      }
      const pts = parseCurveStrings(items);
      if (pts.length >= 2) {
        values[localTag] = pts;
      }
    } else if (localTag === 'Name' && !name) {
      const liNodes = el.getElementsByTagNameNS('*', 'li');
      if (liNodes.length > 0 && liNodes[0].textContent?.trim()) {
        name = liNodes[0].textContent.trim();
      } else if (el.textContent?.trim()) {
        name = el.textContent.trim();
      }
    } else if (
      (localTag === 'Look' ||
        localTag === 'CameraProfile' ||
        localTag === 'MaskGroupBasedCorrections' ||
        localTag === 'RetouchAreas') &&
      !skipped.includes(localTag)
    ) {
      skipped.push(localTag);
    }
  }

  return { name, values, skipped };
}

function extractLrTemplateRaw(rawText: string): {
  name: string;
  values: Record<string, unknown>;
  skipped: string[];
} {
  const values: Record<string, unknown> = {};
  const skipped: string[] = [];

  const titleMatch = rawText.match(/title\s*=\s*"([^"]+)"/);
  const name = titleMatch ? titleMatch[1] : '';

  const scalarRe = /([A-Za-z0-9_]+)\s*=\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|true|false|"[^"]*")/g;
  let m: RegExpExecArray | null;
  while ((m = scalarRe.exec(rawText)) !== null) {
    const key = m[1];
    const rawVal = m[2].trim();
    if (rawVal.startsWith('"') && rawVal.endsWith('"')) {
      values[key] = rawVal.slice(1, -1);
    } else if (rawVal === 'true' || rawVal === 'false') {
      values[key] = rawVal === 'true';
    } else {
      const num = Number(rawVal);
      if (Number.isFinite(num)) values[key] = num;
    }
  }

  const curveRe = /(ToneCurvePV2012(?:Red|Green|Blue)?|ToneCurve(?:Red|Green|Blue)?)\s*=\s*\{([^}]+)\}/g;
  while ((m = curveRe.exec(rawText)) !== null) {
    const key = m[1];
    const nums = (m[2].match(/[+-]?(?:\d+\.?\d*|\.\d+)/g) ?? []).map(Number);
    const pts: CurvePoint[] = [];
    for (let i = 0; i < nums.length - 1; i += 2) {
      pts.push([Math.round(clamp(nums[i], 0, 255)), Math.round(clamp(nums[i + 1], 0, 255))]);
    }
    if (pts.length >= 2) values[key] = pts;
  }

  for (const prop of ['Clarity2012', 'Clarity', 'Dehaze', 'Texture', 'CameraProfile']) {
    const v = values[prop];
    if (v !== undefined && (typeof v !== 'number' || Math.abs(v) > 0.5) && !skipped.includes(prop)) {
      skipped.push(prop);
    }
  }

  return { name, values, skipped };
}

function readNum(values: Record<string, unknown>, ...keys: string[]): number | null {
  for (const k of keys) {
    if (k in values) {
      const n = Number(values[k]);
      if (Number.isFinite(n)) return n;
    }
  }
  return null;
}

export function parseLightroomPreset(
  rawInput: string | ArrayBuffer,
  filename: string,
  preserveGeometry = true,
  currentState?: EditState,
): { state: EditState; meta: LightroomPresetMeta } {
  const baseName = filename.replace(/\\/g, '/').split('/').pop() ?? filename;
  if (baseName.startsWith('._')) {
    throw new Error(
      `Skipped macOS AppleDouble metadata file "${baseName}". Please select the actual preset file without the "._" prefix.`,
    );
  }

  const ext = filename.toLowerCase().split('.').pop() ?? '';
  if (ext === 'dng') {
    throw new Error('Binary .dng files are not supported directly; export the preset as .xmp or .lrtemplate.');
  }

  const rawText =
    typeof rawInput === 'string'
      ? rawInput.replace(/^\uFEFF/, '').replace(/\u0000/g, '')
      : decodePresetBuffer(rawInput, filename);

  const isLrTemplate =
    ext === 'lrtemplate' ||
    (rawText.includes('value') &&
      rawText.includes('{') &&
      !rawText.includes('<x:xmpmeta') &&
      !rawText.includes('<rdf:RDF'));

  const { name: parsedName, values, skipped } = isLrTemplate
    ? extractLrTemplateRaw(rawText)
    : extractXmpRaw(rawText);

  const state = getDefaultEditState();
  if (preserveGeometry && currentState) {
    state.geometry = cloneValue(currentState.geometry);
  }

  let mapped = 0;

  // Light (PV2012 + legacy PV2010 fallback)
  const exp = readNum(values, 'Exposure2012', 'Exposure');
  if (exp !== null) {
    state.light.exposure = Number(clamp(exp, -5, 5).toFixed(2));
    mapped++;
  } else if ('Brightness' in values) {
    const br = readNum(values, 'Brightness');
    if (br !== null) {
      state.light.exposure = Number(clamp((br - 50) / 80, -2, 2).toFixed(2));
      mapped++;
    }
  }

  const con2012 = readNum(values, 'Contrast2012');
  const conLeg = readNum(values, 'Contrast');
  if (con2012 !== null) {
    state.light.contrast = Math.round(clamp(con2012, -100, 100));
    mapped++;
  } else if (conLeg !== null) {
    state.light.contrast = Math.round(clamp(conLeg - 25, -100, 100));
    mapped++;
  }

  const hi = readNum(values, 'Highlights2012');
  if (hi !== null) {
    state.light.highlights = Math.round(clamp(hi, -100, 100));
    mapped++;
  } else {
    const rec = readNum(values, 'HighlightRecovery', 'Recovery');
    if (rec !== null) {
      state.light.highlights = Math.round(clamp(-rec, -100, 0));
      mapped++;
    }
  }

  const sh = readNum(values, 'Shadows2012');
  if (sh !== null) {
    state.light.shadows = Math.round(clamp(sh, -100, 100));
    mapped++;
  } else {
    const fill = readNum(values, 'FillLight');
    if (fill !== null) {
      state.light.shadows = Math.round(clamp(fill, 0, 100));
      mapped++;
    }
  }

  const wh = readNum(values, 'Whites2012');
  if (wh !== null) {
    state.light.whites = Math.round(clamp(wh, -100, 100));
    mapped++;
  }

  const bl = readNum(values, 'Blacks2012');
  if (bl !== null) {
    state.light.blacks = Math.round(clamp(bl, -100, 100));
    mapped++;
  } else {
    const legBlk = readNum(values, 'Shadows');
    if (legBlk !== null) {
      state.light.blacks = Math.round(clamp(-legBlk * 1.5, -100, 0));
      mapped++;
    }
  }

  // Color & WB
  const wbMode = String(values.WhiteBalance ?? '');
  const incTemp = readNum(values, 'IncrementalTemperature');
  const absTemp = readNum(values, 'Temperature');
  if (incTemp !== null) {
    state.color.temperature = Math.round(clamp(incTemp, -100, 100));
    mapped++;
  } else if (absTemp !== null && wbMode !== 'As Shot') {
    state.color.temperature = Math.round(clamp((absTemp - 5500) / 45, -100, 100));
    mapped++;
  }

  const incTint = readNum(values, 'IncrementalTint');
  const absTint = readNum(values, 'Tint');
  if (incTint !== null) {
    state.color.tint = Math.round(clamp(incTint, -100, 100));
    mapped++;
  } else if (absTint !== null && wbMode !== 'As Shot') {
    state.color.tint = Math.round(clamp(absTint * 0.67, -100, 100));
    mapped++;
  }

  const vib = readNum(values, 'Vibrance');
  if (vib !== null) {
    state.color.vibrance = Math.round(clamp(vib, -100, 100));
    mapped++;
  }
  const sat = readNum(values, 'Saturation');
  if (sat !== null) {
    state.color.saturation = Math.round(clamp(sat, -100, 100));
    mapped++;
  }

  if (
    values.ConvertToGrayscale === true ||
    values.ConvertToGrayscale === 'True' ||
    values.ConvertToGrayscale === 'true' ||
    values.Treatment === 'Black & White'
  ) {
    state.color.saturation = -100;
    mapped++;
  }

  // 8-Band HSL
  for (const band of HSL_BANDS as HslBand[]) {
    const dh = readNum(values, `HueAdjustment${band}`);
    const ds = readNum(values, `SaturationAdjustment${band}`);
    const dl = readNum(values, `LuminanceAdjustment${band}`);
    if (dh !== null) {
      state.color.hsl[band].hue = Math.round(clamp(dh * 0.5, -50, 50));
      mapped++;
    }
    if (ds !== null) {
      state.color.hsl[band].saturation = Math.round(clamp(ds, -100, 100));
      mapped++;
    }
    if (dl !== null) {
      state.color.hsl[band].luminance = Math.round(clamp(dl, -100, 100));
      mapped++;
    }
  }

  // Camera Calibration gentle HSL approximation
  const calibPairs: Array<[HslBand, string, string]> = [
    ['Red', 'RedHue', 'RedSaturation'],
    ['Green', 'GreenHue', 'GreenSaturation'],
    ['Blue', 'BlueHue', 'BlueSaturation'],
  ];
  for (const [band, hk, sk] of calibPairs) {
    const ch = readNum(values, hk);
    const cs = readNum(values, sk);
    if (ch !== null && Math.abs(ch) > 0.5) {
      state.color.hsl[band].hue = Math.round(clamp(state.color.hsl[band].hue + ch * 0.35, -50, 50));
      mapped++;
    }
    if (cs !== null && Math.abs(cs) > 0.5) {
      state.color.hsl[band].saturation = Math.round(
        clamp(state.color.hsl[band].saturation + cs * 0.6, -100, 100),
      );
      mapped++;
    }
  }

  // Tone Curves (Point Curve + Parametric Curve + Named Curve)
  const curveMap: Array<[keyof Pick<EditState['tone_curve'], 'rgb' | 'red' | 'green' | 'blue'>, string[]]> = [
    ['rgb', ['ToneCurvePV2012', 'ToneCurve']],
    ['red', ['ToneCurvePV2012Red', 'ToneCurveRed']],
    ['green', ['ToneCurvePV2012Green', 'ToneCurveGreen']],
    ['blue', ['ToneCurvePV2012Blue', 'ToneCurveBlue']],
  ];
  let hasExplicitRgbCurve = false;
  for (const [ch, keys] of curveMap) {
    for (const k of keys) {
      const pts = values[k];
      if (Array.isArray(pts) && pts.length >= 2) {
        state.tone_curve[ch] = pts as CurvePoint[];
        state.tone_curve.preset = 'Lightroom Curve';
        mapped++;
        if (ch === 'rgb') hasExplicitRgbCurve = true;
        break;
      }
    }
  }

  if (!hasExplicitRgbCurve) {
    const tcName = String(values.ToneCurveName2012 ?? values.ToneCurveName ?? '');
    if (tcName in CURVE_PRESETS && tcName !== 'Linear') {
      state.tone_curve.rgb = cloneValue(CURVE_PRESETS[tcName]);
      state.tone_curve.preset = tcName;
      mapped++;
    }
  }

  const pSh = readNum(values, 'ParametricShadows') ?? 0;
  const pDk = readNum(values, 'ParametricDarks') ?? 0;
  const pLt = readNum(values, 'ParametricLights') ?? 0;
  const pHi = readNum(values, 'ParametricHighlights') ?? 0;
  if (Math.abs(pSh) > 0.5 || Math.abs(pDk) > 0.5 || Math.abs(pLt) > 0.5 || Math.abs(pHi) > 0.5) {
    const pts = state.tone_curve.rgb;
    if (pts.length === 5) {
      pts[1][1] = Math.round(clamp(pts[1][1] + pDk * 0.28 + pSh * 0.18, 0, 255));
      pts[2][1] = Math.round(clamp(pts[2][1] + (pDk + pLt) * 0.12, 0, 255));
      pts[3][1] = Math.round(clamp(pts[3][1] + pLt * 0.28 + pHi * 0.18, 0, 255));
      state.tone_curve.preset = 'Lightroom Parametric';
    }
    mapped++;
  }

  // Color Grading / Split Toning
  const cgZones: Array<['shadows' | 'midtones' | 'highlights', string, string, string]> = [
    ['shadows', 'ColorGradeShadowHue', 'ColorGradeShadowSat', 'ColorGradeShadowLum'],
    ['midtones', 'ColorGradeMidtoneHue', 'ColorGradeMidtoneSat', 'ColorGradeMidtoneLum'],
    ['highlights', 'ColorGradeHighlightHue', 'ColorGradeHighlightSat', 'ColorGradeHighlightLum'],
  ];
  let usedCg = false;
  for (const [zone, hk, sk, lk] of cgZones) {
    const hv = readNum(values, hk);
    const sv = readNum(values, sk);
    const lv = readNum(values, lk);
    if (hv !== null) {
      state.color_grading[zone].hue = ((Math.round(hv) % 360) + 360) % 360;
      usedCg = true;
      mapped++;
    }
    if (sv !== null) {
      state.color_grading[zone].saturation = Math.round(clamp(sv, 0, 100));
      usedCg = true;
      mapped++;
    }
    if (lv !== null) {
      state.color_grading[zone].luminance = Math.round(clamp(lv * 0.5, -50, 50));
      usedCg = true;
      mapped++;
    }
  }

  if (!usedCg) {
    const stZones: Array<['shadows' | 'highlights', string, string]> = [
      ['shadows', 'SplitToningShadowHue', 'SplitToningShadowSaturation'],
      ['highlights', 'SplitToningHighlightHue', 'SplitToningHighlightSaturation'],
    ];
    for (const [zone, hk, sk] of stZones) {
      const hv = readNum(values, hk);
      const sv = readNum(values, sk);
      if (hv !== null) {
        state.color_grading[zone].hue = ((Math.round(hv) % 360) + 360) % 360;
        mapped++;
      }
      if (sv !== null) {
        state.color_grading[zone].saturation = Math.round(clamp(sv, 0, 100));
        mapped++;
      }
    }
  }

  const blend = readNum(values, 'ColorGradeBlending');
  if (blend !== null) {
    state.color_grading.blending = Math.round(clamp(blend, 0, 100));
    mapped++;
  }
  const bal = readNum(values, 'ColorGradeBalance', 'SplitToningBalance');
  if (bal !== null) {
    state.color_grading.balance = Math.round(clamp(bal, -100, 100));
    mapped++;
  }

  // Detail & Optics
  const sharp = readNum(values, 'Sharpness');
  if (sharp !== null) {
    state.detail.sharpen_amount = Math.round(clamp(sharp, 0, 150));
    mapped++;
  }
  const srad = readNum(values, 'SharpenRadius');
  if (srad !== null) {
    state.detail.sharpen_radius = Number(clamp(srad, 0.5, 3.0).toFixed(1));
    mapped++;
  }
  const denoise = readNum(values, 'LuminanceSmoothing');
  if (denoise !== null) {
    state.detail.denoise = Math.round(clamp(denoise, 0, 100));
    mapped++;
  }
  const vAmt = readNum(values, 'PostCropVignetteAmount', 'VignetteAmount');
  if (vAmt !== null) {
    state.detail.vignette_amount = Math.round(clamp(vAmt, -100, 100));
    mapped++;
  }
  const vMid = readNum(values, 'PostCropVignetteMidpoint', 'VignetteMidpoint');
  if (vMid !== null) {
    state.detail.vignette_midpoint = Math.round(clamp(vMid, 0, 100));
    mapped++;
  }
  const vRnd = readNum(values, 'PostCropVignetteRoundness');
  if (vRnd !== null) {
    state.detail.vignette_roundness = Math.round(clamp(vRnd, -100, 100));
    mapped++;
  }
  const gAmt = readNum(values, 'GrainAmount');
  if (gAmt !== null) {
    state.detail.grain_amount = Math.round(clamp(gAmt, 0, 100));
    mapped++;
  }
  const gSz = readNum(values, 'GrainSize');
  if (gSz !== null) {
    state.detail.grain_size = Number(clamp(1 + (gSz / 100) * 2, 1.0, 3.0).toFixed(1));
    mapped++;
  }

  for (const prop of ['Clarity2012', 'Clarity', 'Texture', 'Dehaze']) {
    const val = readNum(values, prop);
    if (val !== null && Math.abs(val) > 0.5 && !skipped.includes(prop)) {
      skipped.push(prop);
    }
  }

  const fallbackName = baseName.replace(/\.[^.]+$/, '');
  return {
    state,
    meta: {
      name: parsedName || fallbackName || 'Imported Preset',
      mappedCount: mapped,
      skippedFeatures: skipped,
    },
  };
}
