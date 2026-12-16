import React from 'react';
import { RotateCcw } from 'lucide-react';
import { ColorWheelGrade, EditState } from '../types/darkroom';
import { SliderControl } from './SliderControl';

interface ColorGradingControlProps {
  grading: EditState['color_grading'];
  onChange: (next: EditState['color_grading']) => void;
}

function hslToCss(hue: number, sat: number): string {
  return `hsl(${hue}, ${Math.min(100, Math.max(15, sat))}%, 52%)`;
}

export const ColorGradingControl: React.FC<ColorGradingControlProps> = ({ grading, onChange }) => {
  const zones: Array<{ key: 'shadows' | 'midtones' | 'highlights'; label: string; defHue: number }> = [
    { key: 'shadows', label: 'Shadows', defHue: 220 },
    { key: 'midtones', label: 'Midtones', defHue: 40 },
    { key: 'highlights', label: 'Highlights', defHue: 45 },
  ];

  const updateZone = (zoneKey: 'shadows' | 'midtones' | 'highlights', patch: Partial<ColorWheelGrade>) => {
    onChange({
      ...grading,
      [zoneKey]: {
        ...grading[zoneKey],
        ...patch,
      },
    });
  };

  return (
    <div className="space-y-5">
      {zones.map(({ key, label, defHue }) => {
        const z = grading[key];
        const isActive = z.saturation > 0 || z.luminance !== 0;

        return (
          <div key={key} className="pb-4 border-b border-[#20232C] space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <span
                  className="w-4 h-4 rounded-full border border-white/20 shrink-0"
                  style={{
                    background:
                      z.saturation > 0 ? hslToCss(z.hue, z.saturation) : 'rgba(255,255,255,0.08)',
                  }}
                />
                <span className="text-xs font-semibold text-[#ECEDEF]">{label}</span>
              </div>
              <button
                type="button"
                disabled={!isActive}
                onClick={() => updateZone(key, { hue: defHue, saturation: 0, luminance: 0 })}
                className={`inline-flex items-center gap-1 text-[11px] transition-colors ${
                  isActive ? 'text-[#9BA1AE] hover:text-white' : 'text-[#3B404D] cursor-default'
                }`}
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>

            <SliderControl
              label="Hue"
              value={z.hue}
              min={0}
              max={360}
              step={1}
              defaultValue={defHue}
              formatValue={(v) => `${v}°`}
              onChange={(v) => updateZone(key, { hue: v })}
            />
            <SliderControl
              label="Saturation"
              value={z.saturation}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v) => updateZone(key, { saturation: v })}
            />
            <SliderControl
              label="Luminance"
              value={z.luminance}
              min={-50}
              max={50}
              step={1}
              defaultValue={0}
              onChange={(v) => updateZone(key, { luminance: v })}
            />
          </div>
        );
      })}

      <div className="space-y-3">
        <SliderControl
          label="Blending"
          value={grading.blending}
          min={0}
          max={100}
          step={1}
          defaultValue={50}
          onChange={(v) => onChange({ ...grading, blending: v })}
        />
        <SliderControl
          label="Balance"
          value={grading.balance}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => onChange({ ...grading, balance: v })}
        />
      </div>
    </div>
  );
};
