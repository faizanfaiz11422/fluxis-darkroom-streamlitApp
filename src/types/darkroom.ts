export type HslBand =
  | 'Red'
  | 'Orange'
  | 'Yellow'
  | 'Green'
  | 'Aqua'
  | 'Blue'
  | 'Purple'
  | 'Magenta';

export type CurveChannel = 'rgb' | 'red' | 'green' | 'blue';

export type CompareMode = 'edited' | 'split' | 'side-by-side' | 'original';

export type ControlTab =
  | 'light'
  | 'color'
  | 'curve'
  | 'grading'
  | 'detail'
  | 'geometry'
  | 'presets';

export type CurvePoint = [number, number];

export interface HslBandAdjustment {
  hue: number;
  saturation: number;
  luminance: number;
}

export interface ColorWheelGrade {
  hue: number;
  saturation: number;
  luminance: number;
}

export interface EditState {
  light: {
    exposure: number;
    contrast: number;
    highlights: number;
    shadows: number;
    whites: number;
    blacks: number;
    gamma: number;
  };
  color: {
    temperature: number;
    tint: number;
    vibrance: number;
    saturation: number;
    hsl: Record<HslBand, HslBandAdjustment>;
  };
  tone_curve: {
    preset: string;
    rgb: CurvePoint[];
    red: CurvePoint[];
    green: CurvePoint[];
    blue: CurvePoint[];
  };
  color_grading: {
    shadows: ColorWheelGrade;
    midtones: ColorWheelGrade;
    highlights: ColorWheelGrade;
    blending: number;
    balance: number;
  };
  detail: {
    sharpen_amount: number;
    sharpen_radius: number;
    denoise: number;
    vignette_amount: number;
    vignette_midpoint: number;
    vignette_roundness: number;
    grain_amount: number;
    grain_size: number;
  };
  geometry: {
    rotate_90: number;
    straighten: number;
    flip_h: boolean;
    flip_v: boolean;
    crop_ratio: string;
  };
}

export interface HistogramData {
  r: number[];
  g: number[];
  b: number[];
  l: number[];
}

export interface SamplePhoto {
  id: string;
  title: string;
  category: string;
  url: string;
}
