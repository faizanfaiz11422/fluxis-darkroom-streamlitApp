import { CurvePoint, EditState, HslBand, SamplePhoto } from '../types/darkroom';

export const HSL_BANDS: HslBand[] = [
  'Red',
  'Orange',
  'Yellow',
  'Green',
  'Aqua',
  'Blue',
  'Purple',
  'Magenta',
];

export const HSL_BAND_CENTERS_DEG: Record<HslBand, number> = {
  Red: 0,
  Orange: 30,
  Yellow: 60,
  Green: 120,
  Aqua: 180,
  Blue: 240,
  Purple: 275,
  Magenta: 320,
};

export const HSL_BAND_SWATCH: Record<HslBand, string> = {
  Red: '#EF4444',
  Orange: '#F97316',
  Yellow: '#EAB308',
  Green: '#22C55E',
  Aqua: '#06B6D4',
  Blue: '#3B82F6',
  Purple: '#A855F7',
  Magenta: '#EC4899',
};

export const CROP_RATIOS: Record<string, [number, number] | null> = {
  Original: null,
  '1:1 (Square)': [1, 1],
  '4:5 (Portrait)': [4, 5],
  '3:4 (Classic)': [3, 4],
  '4:3 (Four Thirds)': [4, 3],
  '3:2 (35mm Full Frame)': [3, 2],
  '16:9 (Widescreen)': [16, 9],
  '2.39:1 (Anamorphic)': [239, 100],
};

export const CURVE_PRESETS: Record<string, CurvePoint[]> = {
  Linear: [
    [0, 0],
    [64, 64],
    [128, 128],
    [192, 192],
    [255, 255],
  ],
  'Medium Contrast': [
    [0, 0],
    [64, 54],
    [128, 128],
    [192, 204],
    [255, 255],
  ],
  'Strong Contrast': [
    [0, 0],
    [64, 42],
    [128, 128],
    [192, 214],
    [255, 255],
  ],
  'S-Curve': [
    [0, 0],
    [58, 44],
    [128, 130],
    [198, 212],
    [255, 255],
  ],
  'Faded Matte': [
    [0, 22],
    [64, 70],
    [128, 130],
    [192, 194],
    [255, 240],
  ],
  'High Key': [
    [0, 12],
    [64, 88],
    [128, 152],
    [192, 214],
    [255, 255],
  ],
  'Low Key': [
    [0, 0],
    [64, 40],
    [128, 102],
    [192, 174],
    [255, 242],
  ],
};

export const SAMPLE_PHOTOS: SamplePhoto[] = [
  {
    id: 'alpine',
    title: 'Dolomites Dawn',
    category: 'Landscape',
    url: '/src/assets/images/sample_alpine_landscape_1797407940898.jpg',
  },
  {
    id: 'portrait',
    title: 'Window Study',
    category: 'Portrait',
    url: '/src/assets/images/sample_studio_portrait_1797407940962.jpg',
  },
  {
    id: 'dusk',
    title: 'Blue Hour Cobblestone',
    category: 'Street',
    url: '/src/assets/images/sample_urban_dusk_1797407961433.jpg',
  },
];

export function cloneValue<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export function getDefaultEditState(): EditState {
  const hsl = {} as EditState['color']['hsl'];
  for (const band of HSL_BANDS) {
    hsl[band] = { hue: 0, saturation: 0, luminance: 0 };
  }
  return {
    light: {
      exposure: 0,
      contrast: 0,
      highlights: 0,
      shadows: 0,
      whites: 0,
      blacks: 0,
      gamma: 1.0,
    },
    color: {
      temperature: 0,
      tint: 0,
      vibrance: 0,
      saturation: 0,
      hsl,
    },
    tone_curve: {
      preset: 'Linear',
      rgb: cloneValue(CURVE_PRESETS.Linear),
      red: cloneValue(CURVE_PRESETS.Linear),
      green: cloneValue(CURVE_PRESETS.Linear),
      blue: cloneValue(CURVE_PRESETS.Linear),
    },
    color_grading: {
      shadows: { hue: 220, saturation: 0, luminance: 0 },
      midtones: { hue: 40, saturation: 0, luminance: 0 },
      highlights: { hue: 45, saturation: 0, luminance: 0 },
      blending: 50,
      balance: 0,
    },
    detail: {
      sharpen_amount: 0,
      sharpen_radius: 1.2,
      denoise: 0,
      vignette_amount: 0,
      vignette_midpoint: 50,
      vignette_roundness: 0,
      grain_amount: 0,
      grain_size: 1.4,
    },
    geometry: {
      rotate_90: 0,
      straighten: 0,
      flip_h: false,
      flip_v: false,
      crop_ratio: 'Original',
    },
  };
}

type DeepPartial<T> = {
  [P in keyof T]?: T[P] extends Array<infer U>
    ? Array<U>
    : T[P] extends object
      ? DeepPartial<T[P]>
      : T[P];
};

function mergeDeep<T extends Record<string, unknown>>(base: T, override: Record<string, unknown>): T {
  const out = cloneValue(base);
  for (const [key, val] of Object.entries(override)) {
    if (
      key in out &&
      val !== null &&
      typeof val === 'object' &&
      !Array.isArray(val) &&
      typeof out[key] === 'object' &&
      !Array.isArray(out[key])
    ) {
      (out as Record<string, unknown>)[key] = mergeDeep(
        out[key] as Record<string, unknown>,
        val as Record<string, unknown>,
      );
    } else if (key in out && val !== undefined) {
      (out as Record<string, unknown>)[key] = cloneValue(val);
    }
  }
  return out;
}

export const FILM_PRESETS: Record<string, DeepPartial<EditState>> = {
  'Default (Reset)': {},
  'Crisp Landscape': {
    light: {
      exposure: 0.15,
      contrast: 18,
      highlights: -32,
      shadows: 28,
      whites: 18,
      blacks: -14,
      gamma: 1.0,
    },
    color: {
      temperature: 6,
      tint: -2,
      vibrance: 28,
      saturation: 8,
      hsl: {
        Blue: { hue: -6, saturation: 18, luminance: -14 },
        Green: { hue: 8, saturation: 12, luminance: 6 },
        Orange: { hue: 0, saturation: 15, luminance: 5 },
      },
    },
    tone_curve: {
      preset: 'Medium Contrast',
      rgb: cloneValue(CURVE_PRESETS['Medium Contrast']),
    },
    detail: {
      sharpen_amount: 38,
      sharpen_radius: 1.1,
      vignette_amount: -12,
      vignette_midpoint: 55,
    },
  },
  'Warm Portrait': {
    light: {
      exposure: 0.25,
      contrast: -6,
      highlights: -22,
      shadows: 24,
      whites: 8,
      blacks: 6,
      gamma: 1.05,
    },
    color: {
      temperature: 18,
      tint: 4,
      vibrance: 14,
      saturation: -4,
      hsl: {
        Orange: { hue: 4, saturation: -8, luminance: 14 },
        Red: { hue: 6, saturation: -6, luminance: 8 },
        Yellow: { hue: -8, saturation: -12, luminance: 6 },
      },
    },
    tone_curve: {
      preset: 'S-Curve',
      rgb: [
        [0, 8],
        [64, 58],
        [128, 132],
        [192, 202],
        [255, 250],
      ],
    },
    color_grading: {
      shadows: { hue: 205, saturation: 10, luminance: 0 },
      midtones: { hue: 35, saturation: 12, luminance: 4 },
      highlights: { hue: 42, saturation: 16, luminance: 2 },
      blending: 65,
      balance: 15,
    },
    detail: {
      sharpen_amount: 18,
      denoise: 14,
      vignette_amount: -16,
      vignette_midpoint: 50,
      grain_amount: 10,
      grain_size: 1.2,
    },
  },
  'Moody Film': {
    light: {
      exposure: -0.2,
      contrast: 14,
      highlights: -38,
      shadows: 16,
      whites: -16,
      blacks: 12,
      gamma: 0.94,
    },
    color: {
      temperature: -8,
      tint: 6,
      vibrance: -10,
      saturation: -18,
      hsl: {
        Green: { hue: 22, saturation: -32, luminance: -16 },
        Yellow: { hue: -12, saturation: -24, luminance: -8 },
        Blue: { hue: -8, saturation: -12, luminance: -12 },
      },
    },
    tone_curve: {
      preset: 'Faded Matte',
      rgb: cloneValue(CURVE_PRESETS['Faded Matte']),
      blue: [
        [0, 8],
        [64, 62],
        [128, 128],
        [192, 190],
        [255, 244],
      ],
    },
    color_grading: {
      shadows: { hue: 195, saturation: 22, luminance: -4 },
      midtones: { hue: 38, saturation: 8, luminance: 0 },
      highlights: { hue: 46, saturation: 18, luminance: -2 },
      blending: 60,
      balance: -10,
    },
    detail: {
      sharpen_amount: 22,
      vignette_amount: -28,
      vignette_midpoint: 44,
      grain_amount: 26,
      grain_size: 1.6,
    },
  },
  'B&W Silver': {
    light: {
      exposure: 0.1,
      contrast: 34,
      highlights: -24,
      shadows: 18,
      whites: 24,
      blacks: -22,
      gamma: 0.98,
    },
    color: {
      temperature: 0,
      tint: 0,
      vibrance: 0,
      saturation: -100,
      hsl: {
        Red: { hue: 0, saturation: 0, luminance: 12 },
        Orange: { hue: 0, saturation: 0, luminance: 16 },
        Blue: { hue: 0, saturation: 0, luminance: -26 },
        Aqua: { hue: 0, saturation: 0, luminance: -18 },
      },
    },
    tone_curve: {
      preset: 'Strong Contrast',
      rgb: cloneValue(CURVE_PRESETS['Strong Contrast']),
    },
    color_grading: {
      shadows: { hue: 220, saturation: 4, luminance: -2 },
      highlights: { hue: 44, saturation: 5, luminance: 2 },
      blending: 55,
      balance: 0,
    },
    detail: {
      sharpen_amount: 42,
      sharpen_radius: 1.1,
      vignette_amount: -22,
      vignette_midpoint: 48,
      grain_amount: 32,
      grain_size: 1.5,
    },
  },
  'Cinestill Dusk': {
    light: {
      exposure: 0.0,
      contrast: 20,
      highlights: -28,
      shadows: 22,
      whites: 10,
      blacks: -8,
      gamma: 1.0,
    },
    color: {
      temperature: -14,
      tint: 10,
      vibrance: 18,
      saturation: 4,
      hsl: {
        Aqua: { hue: 10, saturation: 22, luminance: -6 },
        Blue: { hue: -12, saturation: 20, luminance: -10 },
        Red: { hue: 6, saturation: 16, luminance: 6 },
        Orange: { hue: -4, saturation: 14, luminance: 4 },
      },
    },
    tone_curve: {
      preset: 'S-Curve',
      rgb: cloneValue(CURVE_PRESETS['S-Curve']),
    },
    color_grading: {
      shadows: { hue: 190, saturation: 28, luminance: -2 },
      highlights: { hue: 28, saturation: 20, luminance: 0 },
      blending: 60,
      balance: -15,
    },
    detail: {
      sharpen_amount: 24,
      vignette_amount: -20,
      grain_amount: 22,
      grain_size: 1.4,
    },
  },
};

export function applyPreset(
  presetName: string,
  preserveGeometry = true,
  currentState?: EditState,
): EditState {
  const base = getDefaultEditState();
  if (preserveGeometry && currentState) {
    base.geometry = cloneValue(currentState.geometry);
  }
  const patch = FILM_PRESETS[presetName] ?? {};
  return mergeDeep(base as unknown as Record<string, unknown>, patch as Record<string, unknown>) as unknown as EditState;
}

export function recipeToJson(state: EditState, presetName = 'Custom'): string {
  return JSON.stringify(
    {
      schema: 'fluxis-darkroom-recipe/v1',
      preset: presetName,
      adjustments: state,
    },
    null,
    2,
  );
}

export function recipeFromJson(rawJson: string): EditState {
  const parsed = JSON.parse(rawJson) as Record<string, unknown>;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Recipe JSON must be an object.');
  }
  const adjustments = (parsed.adjustments ?? parsed) as Record<string, unknown>;
  if (!adjustments || typeof adjustments !== 'object' || Array.isArray(adjustments)) {
    throw new Error('Recipe adjustments payload must be an object.');
  }
  return mergeDeep(getDefaultEditState() as unknown as Record<string, unknown>, adjustments) as unknown as EditState;
}
