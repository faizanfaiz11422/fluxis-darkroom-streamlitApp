import React from 'react';
import { HistogramData } from '../types/darkroom';

interface HistogramProps {
  data: HistogramData;
}

function buildPoints(values: number[], width: number, height: number, closed: boolean): string {
  const n = values.length;
  if (n === 0) return '';
  const pts = values.map((v, i) => {
    const x = (i / Math.max(n - 1, 1)) * width;
    const y = height - v * (height - 8);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  if (closed) {
    return `0,${height} ${pts.join(' ')} ${width},${height}`;
  }
  return pts.join(' ');
}

export const Histogram: React.FC<HistogramProps> = ({ data }) => {
  const width = 320;
  const height = 96;

  return (
    <div className="bg-[#090A0D] border border-[#232630] rounded-lg p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-medium text-[#A3A9B5]">RGB / Luminance Histogram</span>
        <span className="text-[11px] font-mono tabular-nums text-[#6E7585]">R · G · B · L</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-24 block"
        preserveAspectRatio="none"
        aria-label="Live RGB and Luminance Histogram"
      >
        <line x1={width * 0.25} y1="0" x2={width * 0.25} y2={height} stroke="#1B1E26" strokeWidth="1" />
        <line x1={width * 0.5} y1="0" x2={width * 0.5} y2={height} stroke="#1B1E26" strokeWidth="1" />
        <line x1={width * 0.75} y1="0" x2={width * 0.75} y2={height} stroke="#1B1E26" strokeWidth="1" />
        <polygon
          points={buildPoints(data.r, width, height, true)}
          fill="rgba(239, 68, 68, 0.28)"
          stroke="rgba(248, 113, 113, 0.85)"
          strokeWidth="1"
        />
        <polygon
          points={buildPoints(data.g, width, height, true)}
          fill="rgba(34, 197, 94, 0.24)"
          stroke="rgba(74, 222, 128, 0.8)"
          strokeWidth="1"
        />
        <polygon
          points={buildPoints(data.b, width, height, true)}
          fill="rgba(59, 130, 246, 0.28)"
          stroke="rgba(96, 165, 250, 0.85)"
          strokeWidth="1"
        />
        <polyline
          points={buildPoints(data.l, width, height, false)}
          fill="none"
          stroke="rgba(236, 237, 239, 0.78)"
          strokeWidth="1.25"
        />
      </svg>
    </div>
  );
};
