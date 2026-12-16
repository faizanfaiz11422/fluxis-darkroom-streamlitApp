import React from 'react';
import { RotateCcw } from 'lucide-react';

interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  formatValue?: (v: number) => string;
  onChange: (val: number) => void;
}

export const SliderControl: React.FC<SliderControlProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  formatValue,
  onChange,
}) => {
  const isModified = Math.abs(value - defaultValue) > 1e-4;
  const display = formatValue ? formatValue(value) : String(value);

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <label className="text-xs text-[#C6CBD4] select-none">{label}</label>
        <div className="flex items-center gap-2">
          <span
            className={`text-xs font-mono tabular-nums ${
              isModified ? 'text-[#E5A93C]' : 'text-[#7F8694]'
            }`}
          >
            {display}
          </span>
          <button
            type="button"
            onClick={() => onChange(defaultValue)}
            disabled={!isModified}
            title={`Reset ${label}`}
            className={`p-1 rounded transition-colors ${
              isModified
                ? 'text-[#A3A9B5] hover:text-white hover:bg-[#232630]'
                : 'text-[#393E4B] cursor-default'
            }`}
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        onDoubleClick={() => onChange(defaultValue)}
        className="darkroom-slider"
      />
    </div>
  );
};
