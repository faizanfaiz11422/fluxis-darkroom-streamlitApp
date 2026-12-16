import React, { useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { CurveChannel, CurvePoint } from '../types/darkroom';
import { buildCurveLut } from '../utils/imageEngine';
import { CURVE_PRESETS, cloneValue } from '../utils/presets';

interface ToneCurveEditorProps {
  channel: CurveChannel;
  onChannelChange: (ch: CurveChannel) => void;
  points: CurvePoint[];
  onPointsChange: (pts: CurvePoint[], presetLabel?: string) => void;
}

const CHANNEL_META: Record<CurveChannel, { label: string; stroke: string }> = {
  rgb: { label: 'RGB', stroke: '#ECEDEF' },
  red: { label: 'Red', stroke: '#F87171' },
  green: { label: 'Green', stroke: '#4ADE80' },
  blue: { label: 'Blue', stroke: '#60A5FA' },
};

const NODE_LABELS = ['Black', 'Shadows', 'Midtones', 'Highlights', 'White'];

export const ToneCurveEditor: React.FC<ToneCurveEditorProps> = ({
  channel,
  onChannelChange,
  points,
  onPointsChange,
}) => {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const size = 220;

  const lut = useMemo(() => buildCurveLut(points, 256), [points]);
  const stroke = CHANNEL_META[channel].stroke;

  const polylinePoints = useMemo(() => {
    const out: string[] = [];
    for (let i = 0; i < 256; i += 4) {
      const x = (i / 255) * size;
      const y = (1 - lut[i]) * size;
      out.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    out.push(`${size},${((1 - lut[255]) * size).toFixed(1)}`);
    return out.join(' ');
  }, [lut]);

  const updatePointFromPointer = (idx: number, clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const relY = Math.max(0, Math.min(1, 1 - (clientY - rect.top) / rect.height));
    const next = cloneValue(points);
    const minX = idx === 0 ? 0 : next[idx - 1][0] + 6;
    const maxX = idx === next.length - 1 ? 255 : next[idx + 1][0] - 6;
    const newX = idx === 0 ? 0 : idx === next.length - 1 ? 255 : Math.round(Math.max(minX, Math.min(maxX, relX * 255)));
    const newY = Math.round(relY * 255);
    next[idx] = [newX, newY];
    onPointsChange(next, 'Custom');
  };

  return (
    <div className="space-y-4">
      {/* Channel Selector */}
      <div className="grid grid-cols-4 gap-1 p-1 bg-[#0B0C0F] border border-[#232630] rounded-lg">
        {(['rgb', 'red', 'green', 'blue'] as CurveChannel[]).map((ch) => (
          <button
            key={ch}
            type="button"
            onClick={() => onChannelChange(ch)}
            className={`py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
              channel === ch
                ? 'bg-[#20242E] text-white'
                : 'text-[#8C93A1] hover:text-white'
            }`}
          >
            {CHANNEL_META[ch].label}
          </button>
        ))}
      </div>

      {/* Curve Shape Presets */}
      <div className="flex items-center gap-2">
        <select
          aria-label="Curve Shape Preset"
          onChange={(e) => {
            const preset = CURVE_PRESETS[e.target.value];
            if (preset) onPointsChange(cloneValue(preset), e.target.value);
          }}
          defaultValue=""
          className="flex-1 bg-[#0B0C0F] border border-[#232630] rounded-lg px-3 py-2 text-xs text-[#ECEDEF] focus:outline-none focus:border-[#E5A93C]"
        >
          <option value="" disabled>
            Apply curve shape...
          </option>
          {Object.keys(CURVE_PRESETS).map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => onPointsChange(cloneValue(CURVE_PRESETS.Linear), 'Linear')}
          className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#C6CBD4] bg-[#0B0C0F] border border-[#232630] rounded-lg hover:text-white hover:border-[#373C4B] transition-colors whitespace-nowrap"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset
        </button>
      </div>

      {/* Interactive SVG Curve Canvas */}
      <div className="bg-[#090A0D] border border-[#232630] rounded-lg p-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${size} ${size}`}
          className="w-full h-52 select-none touch-none block cursor-crosshair"
          onPointerMove={(e) => {
            if (draggingIdx !== null) {
              updatePointFromPointer(draggingIdx, e.clientX, e.clientY);
            }
          }}
          onPointerUp={() => setDraggingIdx(null)}
          onPointerLeave={() => setDraggingIdx(null)}
        >
          {[0.25, 0.5, 0.75].map((f) => (
            <React.Fragment key={f}>
              <line x1={size * f} y1={0} x2={size * f} y2={size} stroke="#1B1E26" strokeWidth="1" />
              <line x1={0} y1={size * f} x2={size} y2={size * f} stroke="#1B1E26" strokeWidth="1" />
            </React.Fragment>
          ))}
          <line x1={0} y1={size} x2={size} y2={0} stroke="#2C313E" strokeWidth="1" strokeDasharray="4,4" />
          <polyline points={polylinePoints} fill="none" stroke={stroke} strokeWidth="2" />
          {points.map((pt, idx) => {
            const cx = (pt[0] / 255) * size;
            const cy = (1 - pt[1] / 255) * size;
            return (
              <circle
                key={idx}
                cx={cx}
                cy={cy}
                r={draggingIdx === idx ? 6.5 : 5}
                fill={stroke}
                stroke="#090A0D"
                strokeWidth="2"
                className="cursor-grab active:cursor-grabbing"
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingIdx(idx);
                }}
              />
            );
          })}
        </svg>
        <p className="mt-2 text-[11px] text-[#7E8594]">
          Drag control nodes directly on the grid or fine-tune output levels below.
        </p>
      </div>

      {/* Numeric Node Fine-Tuning */}
      <div className="space-y-2.5">
        {points.map((pt, idx) => (
          <div key={idx} className="flex items-center gap-3">
            <span className="w-16 text-[11px] text-[#9BA1AE] shrink-0">
              {NODE_LABELS[idx] ?? `Node ${idx + 1}`}
            </span>
            <input
              type="range"
              min={0}
              max={255}
              value={pt[1]}
              onChange={(e) => {
                const next = cloneValue(points);
                next[idx] = [pt[0], Number(e.target.value)];
                onPointsChange(next, 'Custom');
              }}
              className="darkroom-slider flex-1"
            />
            <span className="w-16 text-right text-[11px] font-mono tabular-nums text-[#8C93A1]">
              {pt[0]}→{pt[1]}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};
