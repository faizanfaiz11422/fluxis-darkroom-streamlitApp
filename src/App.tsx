import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Code2,
  Copy,
  Download,
  FlipHorizontal2,
  FlipVertical2,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  RotateCw,
  Upload,
} from 'lucide-react';
import {
  CompareMode,
  ControlTab,
  CurveChannel,
  EditState,
  HistogramData,
  HslBand,
} from './types/darkroom';
import {
  CROP_RATIOS,
  FILM_PRESETS,
  HSL_BANDS,
  HSL_BAND_SWATCH,
  SAMPLE_PHOTOS,
  applyPreset,
  cloneValue,
  getDefaultEditState,
  recipeFromJson,
  recipeToJson,
} from './utils/presets';
import {
  applyGeometryToCanvas,
  computeHistogramFromImageData,
  processImageData,
} from './utils/imageEngine';
import {
  LightroomPresetMeta,
  isAppleDoubleFilename,
  parseLightroomPreset,
} from './utils/lightroomParser';
import { Histogram } from './components/Histogram';
import { SliderControl } from './components/SliderControl';
import { ToneCurveEditor } from './components/ToneCurveEditor';
import { ColorGradingControl } from './components/ColorGradingControl';
import { StreamlitCodeModal } from './components/StreamlitCodeModal';

const EMPTY_HISTOGRAM: HistogramData = {
  r: new Array(128).fill(0),
  g: new Array(128).fill(0),
  b: new Array(128).fill(0),
  l: new Array(128).fill(0),
};

const TABS: Array<{ id: ControlTab; label: string }> = [
  { id: 'light', label: 'Light' },
  { id: 'color', label: 'Color' },
  { id: 'curve', label: 'Curve' },
  { id: 'grading', label: 'Grading' },
  { id: 'detail', label: 'Detail' },
  { id: 'geometry', label: 'Geometry' },
  { id: 'presets', label: 'Presets' },
];

export default function App() {
  const [editState, setEditState] = useState<EditState>(() => getDefaultEditState());
  const [activePreset, setActivePreset] = useState<string>('Default (Reset)');
  const [activeTab, setActiveTab] = useState<ControlTab>('light');
  const [activeHslBand, setActiveHslBand] = useState<HslBand>('Red');
  const [activeCurveChannel, setActiveCurveChannel] = useState<CurveChannel>('rgb');

  const [compareMode, setCompareMode] = useState<CompareMode>('edited');
  const [splitPercent, setSplitPercent] = useState<number>(50);
  const [panelOpen, setPanelOpen] = useState<boolean>(true);
  const [exportOpen, setExportOpen] = useState<boolean>(false);
  const [codeModalOpen, setCodeModalOpen] = useState<boolean>(false);

  const [sourceUrl, setSourceUrl] = useState<string>(SAMPLE_PHOTOS[0].url);
  const [sourceName, setSourceName] = useState<string>('dolomites_dawn');
  const [nativeDims, setNativeDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [proxyDims, setProxyDims] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [imageLoaded, setImageLoaded] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [histogram, setHistogram] = useState<HistogramData>(EMPTY_HISTOGRAM);
  const [originalPreviewUrl, setOriginalPreviewUrl] = useState<string>('');
  const [editedPreviewUrl, setEditedPreviewUrl] = useState<string>('');

  const [exportFormat, setExportFormat] = useState<'image/jpeg' | 'image/png' | 'image/webp'>('image/jpeg');
  const [exportQuality, setExportQuality] = useState<number>(92);
  const [isExporting, setIsExporting] = useState<boolean>(false);

  const [recipeInput, setRecipeInput] = useState<string>('');
  const [recipeError, setRecipeError] = useState<string | null>(null);
  const [recipeCopied, setRecipeCopied] = useState<boolean>(false);
  const [customPresets, setCustomPresets] = useState<Record<string, EditState>>({});
  const [presetImportMeta, setPresetImportMeta] = useState<LightroomPresetMeta | null>(null);
  const [presetImportError, setPresetImportError] = useState<string | null>(null);

  const sourceImgRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const lrPresetInputRef = useRef<HTMLInputElement | null>(null);
  const splitContainerRef = useRef<HTMLDivElement | null>(null);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);

  const defaults = useMemo(() => getDefaultEditState(), []);

  // Load source photograph into offscreen HTMLImageElement
  useEffect(() => {
    let cancelled = false;
    setImageLoaded(false);
    setLoadError(null);

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      sourceImgRef.current = img;
      setNativeDims({ w: img.naturalWidth, h: img.naturalHeight });
      setImageLoaded(true);
    };
    img.onerror = () => {
      if (cancelled) return;
      setLoadError('Could not decode the selected image file.');
    };
    img.src = sourceUrl;

    return () => {
      cancelled = true;
    };
  }, [sourceUrl]);

  // Process working proxy canvas whenever image or editState updates
  useEffect(() => {
    if (!imageLoaded || !sourceImgRef.current) return;

    const handle = requestAnimationFrame(() => {
      const img = sourceImgRef.current;
      if (!img) return;

      const geomCanvas = applyGeometryToCanvas(img, editState.geometry, 1080);
      setProxyDims({ w: geomCanvas.width, h: geomCanvas.height });

      const ctx = geomCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      setOriginalPreviewUrl(geomCanvas.toDataURL('image/jpeg', 0.92));

      const rawData = ctx.getImageData(0, 0, geomCanvas.width, geomCanvas.height);
      const processed = processImageData(rawData, editState);
      ctx.putImageData(processed, 0, 0);

      setEditedPreviewUrl(geomCanvas.toDataURL('image/jpeg', 0.94));
      setHistogram(computeHistogramFromImageData(processed));
    });

    return () => cancelAnimationFrame(handle);
  }, [imageLoaded, editState]);

  const handleUploadFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const objectUrl = URL.createObjectURL(file);
    setSourceUrl(objectUrl);
    setSourceName(file.name.replace(/\.[^.]+$/, ''));
  };

  const handleResetAll = useCallback(() => {
    setEditState(getDefaultEditState());
    setActivePreset('Default (Reset)');
  }, []);

  const handleExportFullRes = () => {
    const img = sourceImgRef.current;
    if (!img) return;
    setIsExporting(true);

    setTimeout(() => {
      try {
        const fullCanvas = applyGeometryToCanvas(img, editState.geometry);
        const ctx = fullCanvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        const rawData = ctx.getImageData(0, 0, fullCanvas.width, fullCanvas.height);
        const processed = processImageData(rawData, editState);
        ctx.putImageData(processed, 0, 0);

        const ext = exportFormat === 'image/png' ? 'png' : exportFormat === 'image/webp' ? 'webp' : 'jpg';
        fullCanvas.toBlob(
          (blob) => {
            if (!blob) return;
            const url = URL.createObjectURL(blob);
            const link = document.createElement('a');
            link.href = url;
            link.download = `${sourceName}_edited.${ext}`;
            link.click();
            URL.revokeObjectURL(url);
            setIsExporting(false);
            setExportOpen(false);
          },
          exportFormat,
          exportQuality / 100,
        );
      } catch {
        setIsExporting(false);
      }
    }, 30);
  };

  const recipeJson = useMemo(() => recipeToJson(editState, activePreset), [editState, activePreset]);

  const handleCopyRecipe = async () => {
    await navigator.clipboard.writeText(recipeJson);
    setRecipeCopied(true);
    setTimeout(() => setRecipeCopied(false), 1800);
  };

  const handleApplyRecipeText = () => {
    if (!recipeInput.trim()) return;
    try {
      const next = recipeFromJson(recipeInput);
      setEditState(next);
      setActivePreset('Imported Recipe');
      setRecipeError(null);
    } catch (err) {
      setRecipeError(err instanceof Error ? err.message : 'Invalid recipe JSON');
    }
  };

  const updateSplitFromPointer = (clientX: number) => {
    const el = splitContainerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
    setSplitPercent(Math.max(4, Math.min(96, Math.round(pct))));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#0B0C0F] text-[#ECEDEF]">
      {/* Top Bar Contract: Brand Wordmark — 4-5 Concise Nav Links — 1 Primary Action */}
      <header className="h-14 px-6 border-b border-[#1E212B] bg-[#0F1116] flex items-center justify-between gap-8 shrink-0">
        <a
          href="#top"
          className="font-display text-base font-semibold tracking-tight text-white whitespace-nowrap shrink-0"
        >
          FLüXiS Darkroom
        </a>

        <nav className="hidden md:flex items-center gap-6 text-sm text-[#9BA1AE]">
          <button
            type="button"
            onClick={() => {
              setActiveTab('light');
              setPanelOpen(true);
            }}
            className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Tone & Light
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveTab('color');
              setPanelOpen(true);
            }}
            className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Color Mixer
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveTab('curve');
              setPanelOpen(true);
            }}
            className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Tone Curve
          </button>
          <button
            type="button"
            onClick={() => {
              setActiveTab('presets');
              setPanelOpen(true);
            }}
            className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Presets & Recipe
          </button>
          <button
            type="button"
            onClick={() => setCodeModalOpen(true)}
            className="inline-flex items-center gap-1.5 text-[#E5A93C] hover:text-[#F2BE5E] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Code2 className="w-3.5 h-3.5" />
            Streamlit Source
          </button>
        </nav>

        <div className="relative shrink-0">
          <button
            type="button"
            onClick={() => setExportOpen((v) => !v)}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-[#0B0C0F] bg-[#E5A93C] rounded-lg hover:bg-[#EEB752] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export Image
          </button>

          {exportOpen && (
            <div className="absolute right-0 mt-2 w-72 bg-[#14161B] border border-[#282C37] rounded-xl p-4 shadow-2xl z-40 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-white">Full-Resolution Export</span>
                <span className="text-[11px] font-mono tabular-nums text-[#8C93A1]">
                  {nativeDims.w} × {nativeDims.h}
                </span>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-[#9BA1AE]">Format</label>
                <select
                  value={exportFormat}
                  onChange={(e) => setExportFormat(e.target.value as 'image/jpeg' | 'image/png' | 'image/webp')}
                  className="w-full bg-[#0B0C0F] border border-[#232630] rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-[#E5A93C]"
                >
                  <option value="image/jpeg">JPEG (.jpg)</option>
                  <option value="image/png">PNG Lossless (.png)</option>
                  <option value="image/webp">WEBP (.webp)</option>
                </select>
              </div>

              {exportFormat !== 'image/png' && (
                <SliderControl
                  label="Export Quality"
                  value={exportQuality}
                  min={50}
                  max={100}
                  step={1}
                  defaultValue={92}
                  formatValue={(v) => `${v}%`}
                  onChange={setExportQuality}
                />
              )}

              <button
                type="button"
                onClick={handleExportFullRes}
                disabled={isExporting || !imageLoaded}
                className="w-full py-2 px-4 text-xs font-semibold text-[#0B0C0F] bg-[#E5A93C] rounded-lg hover:bg-[#EEB752] disabled:opacity-50 transition-colors cursor-pointer"
              >
                {isExporting ? 'Rendering Full Resolution...' : 'Download Full Resolution'}
              </button>
            </div>
          )}
        </div>
      </header>

      {/* Workspace Toolbar */}
      <div className="px-6 py-2.5 border-b border-[#1A1D26] bg-[#0D0E12] flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 flex-wrap">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp,image/tiff"
            onChange={handleUploadFile}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-[#ECEDEF] bg-[#161920] border border-[#252934] rounded-lg hover:border-[#3A4052] transition-colors whitespace-nowrap cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 text-[#E5A93C]" />
            Upload Photo
          </button>

          <div className="flex items-center gap-1.5">
            <span className="text-xs text-[#6E7585] hidden sm:inline">Sample:</span>
            <select
              aria-label="Select Sample Photograph"
              value={SAMPLE_PHOTOS.some((s) => s.url === sourceUrl) ? sourceUrl : ''}
              onChange={(e) => {
                const chosen = SAMPLE_PHOTOS.find((s) => s.url === e.target.value);
                if (chosen) {
                  setSourceUrl(chosen.url);
                  setSourceName(chosen.title.toLowerCase().replace(/\s+/g, '_'));
                }
              }}
              className="bg-[#161920] border border-[#252934] rounded-lg px-2.5 py-1.5 text-xs text-[#ECEDEF] focus:outline-none focus:border-[#E5A93C]"
            >
              <option value="" disabled>
                Custom Upload
              </option>
              {SAMPLE_PHOTOS.map((s) => (
                <option key={s.id} value={s.url}>
                  {s.title} · {s.category}
                </option>
              ))}
            </select>
          </div>

          {nativeDims.w > 0 && (
            <span className="text-xs font-mono tabular-nums text-[#7E8594] hidden lg:inline">
              {nativeDims.w} × {nativeDims.h} px · Proxy {proxyDims.w} × {proxyDims.h} px
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          {/* Comparison Mode Segmented Buttons */}
          <div className="flex items-center gap-1 p-1 bg-[#14161B] border border-[#232630] rounded-lg">
            {(
              [
                ['edited', 'Edited'],
                ['split', 'Split Wipe'],
                ['side-by-side', 'Side-by-Side'],
                ['original', 'Original'],
              ] as Array<[CompareMode, string]>
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setCompareMode(mode)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  compareMode === mode
                    ? 'bg-[#252934] text-white'
                    : 'text-[#8C93A1] hover:text-white'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleResetAll}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#C6CBD4] bg-[#161920] border border-[#252934] rounded-lg hover:text-white hover:border-[#3A4052] transition-colors whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset All
          </button>

          <button
            type="button"
            onClick={() => setCodeModalOpen(true)}
            className="md:hidden inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#E5A93C] bg-[#161920] border border-[#252934] rounded-lg whitespace-nowrap"
          >
            <Code2 className="w-3.5 h-3.5" />
            Code
          </button>

          <button
            type="button"
            onClick={() => setPanelOpen((v) => !v)}
            title={panelOpen ? 'Collapse editing panel' : 'Expand editing panel'}
            className="p-1.5 text-[#9BA1AE] hover:text-white bg-[#161920] border border-[#252934] rounded-lg transition-colors cursor-pointer"
          >
            {panelOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Main Darkroom Workspace */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row">
        {/* Prominent Central Canvas */}
        <main className="flex-1 min-w-0 bg-[#08090C] flex items-center justify-center p-4 lg:p-6 overflow-hidden">
          {loadError ? (
            <div className="text-center space-y-2 max-w-sm">
              <p className="text-sm font-medium text-red-400">{loadError}</p>
              <button
                type="button"
                onClick={() => setSourceUrl(SAMPLE_PHOTOS[0].url)}
                className="px-4 py-2 text-xs font-medium bg-[#1A1D26] rounded-lg text-white"
              >
                Load Default Sample
              </button>
            </div>
          ) : !imageLoaded || !editedPreviewUrl ? (
            <div className="w-full max-w-3xl aspect-[3/2] bg-[#12141A] border border-[#1E212B] rounded-lg flex items-center justify-center">
              <span className="text-xs text-[#7E8594]">Decoding darkroom buffer...</span>
            </div>
          ) : compareMode === 'side-by-side' ? (
            <div className="w-full h-full grid grid-cols-1 md:grid-cols-2 gap-4 items-center">
              <figure className="flex flex-col items-center gap-2 max-h-[75vh]">
                <img
                  src={originalPreviewUrl}
                  alt="Original photograph"
                  referrerPolicy="no-referrer"
                  className="max-h-[70vh] w-auto object-contain rounded border border-[#1E212B]"
                />
                <figcaption className="text-xs text-[#8C93A1]">Original</figcaption>
              </figure>
              <figure className="flex flex-col items-center gap-2 max-h-[75vh]">
                <img
                  src={editedPreviewUrl}
                  alt="Edited photograph"
                  referrerPolicy="no-referrer"
                  className="max-h-[70vh] w-auto object-contain rounded border border-[#1E212B]"
                />
                <figcaption className="text-xs text-[#E5A93C]">Edited · {activePreset}</figcaption>
              </figure>
            </div>
          ) : compareMode === 'split' ? (
            <div
              ref={splitContainerRef}
              onPointerDown={(e) => {
                setIsDraggingSplit(true);
                updateSplitFromPointer(e.clientX);
              }}
              onPointerMove={(e) => {
                if (isDraggingSplit) updateSplitFromPointer(e.clientX);
              }}
              onPointerUp={() => setIsDraggingSplit(false)}
              onPointerLeave={() => setIsDraggingSplit(false)}
              className="relative inline-block max-w-full max-h-[76vh] select-none cursor-ew-resize touch-none rounded overflow-hidden border border-[#1E212B]"
            >
              <img
                src={editedPreviewUrl}
                alt="Edited photograph"
                referrerPolicy="no-referrer"
                className="block max-h-[76vh] max-w-full object-contain pointer-events-none"
              />
              <div
                className="absolute inset-0 pointer-events-none"
                style={{ clipPath: `inset(0 ${100 - splitPercent}% 0 0)` }}
              >
                <img
                  src={originalPreviewUrl}
                  alt="Original photograph"
                  referrerPolicy="no-referrer"
                  className="block w-full h-full object-contain"
                />
              </div>
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-[#E5A93C] pointer-events-none"
                style={{ left: `${splitPercent}%` }}
              >
                <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full bg-[#E5A93C] text-[#0B0C0F] flex items-center justify-center text-[10px] font-bold shadow">
                  ↔
                </div>
              </div>
              <div className="absolute bottom-3 left-3 text-[11px] font-medium text-white bg-black/65 px-2 py-0.5 rounded pointer-events-none">
                Original · {splitPercent}%
              </div>
              <div className="absolute bottom-3 right-3 text-[11px] font-medium text-[#E5A93C] bg-black/65 px-2 py-0.5 rounded pointer-events-none">
                Edited
              </div>
            </div>
          ) : (
            <img
              src={compareMode === 'original' ? originalPreviewUrl : editedPreviewUrl}
              alt={compareMode === 'original' ? 'Original photograph' : 'Edited photograph'}
              referrerPolicy="no-referrer"
              className="max-h-[76vh] max-w-full object-contain rounded border border-[#1E212B]"
            />
          )}
        </main>

        {/* Collapsible Darkroom Control Rail */}
        {panelOpen && (
          <aside className="w-full lg:w-[390px] xl:w-[410px] shrink-0 border-t lg:border-t-0 lg:border-l border-[#1E212B] bg-[#12141A] flex flex-col max-h-[calc(100vh-7rem)]">
            <div className="p-4 border-b border-[#1E212B]">
              <Histogram data={histogram} />
            </div>

            {/* Control Module Tabs */}
            <div className="px-4 pt-3 pb-2 border-b border-[#1E212B] flex items-center gap-1 overflow-x-auto">
              {TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeTab === tab.id
                      ? 'bg-[#20242E] text-[#E5A93C]'
                      : 'text-[#8C93A1] hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* Active Control Panel Body */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {activeTab === 'light' && (
                <div className="space-y-4">
                  <SliderControl
                    label="Exposure (EV)"
                    value={editState.light.exposure}
                    min={-5}
                    max={5}
                    step={0.05}
                    defaultValue={defaults.light.exposure}
                    formatValue={(v) => `${v > 0 ? '+' : ''}${v.toFixed(2)}`}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, exposure: v } }))
                    }
                  />
                  <SliderControl
                    label="Contrast"
                    value={editState.light.contrast}
                    min={-100}
                    max={100}
                    step={1}
                    defaultValue={defaults.light.contrast}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, contrast: v } }))
                    }
                  />
                  <SliderControl
                    label="Highlights"
                    value={editState.light.highlights}
                    min={-100}
                    max={100}
                    step={1}
                    defaultValue={defaults.light.highlights}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, highlights: v } }))
                    }
                  />
                  <SliderControl
                    label="Shadows"
                    value={editState.light.shadows}
                    min={-100}
                    max={100}
                    step={1}
                    defaultValue={defaults.light.shadows}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, shadows: v } }))
                    }
                  />
                  <SliderControl
                    label="Whites"
                    value={editState.light.whites}
                    min={-100}
                    max={100}
                    step={1}
                    defaultValue={defaults.light.whites}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, whites: v } }))
                    }
                  />
                  <SliderControl
                    label="Blacks"
                    value={editState.light.blacks}
                    min={-100}
                    max={100}
                    step={1}
                    defaultValue={defaults.light.blacks}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, blacks: v } }))
                    }
                  />
                  <SliderControl
                    label="Gamma"
                    value={editState.light.gamma}
                    min={0.25}
                    max={2.5}
                    step={0.02}
                    defaultValue={defaults.light.gamma}
                    formatValue={(v) => v.toFixed(2)}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, light: { ...s.light, gamma: v } }))
                    }
                  />
                </div>
              )}

              {activeTab === 'color' && (
                <div className="space-y-5">
                  <div className="space-y-4 pb-4 border-b border-[#20232C]">
                    <SliderControl
                      label="Temperature"
                      value={editState.color.temperature}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, color: { ...s.color, temperature: v } }))
                      }
                    />
                    <SliderControl
                      label="Tint"
                      value={editState.color.tint}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, color: { ...s.color, tint: v } }))
                      }
                    />
                    <SliderControl
                      label="Vibrance"
                      value={editState.color.vibrance}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, color: { ...s.color, vibrance: v } }))
                      }
                    />
                    <SliderControl
                      label="Saturation"
                      value={editState.color.saturation}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, color: { ...s.color, saturation: v } }))
                      }
                    />
                  </div>

                  {/* 8-Band Color Mixer (HSL) */}
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-white">Color Mixer (HSL)</span>
                      <button
                        type="button"
                        onClick={() =>
                          setEditState((s) => ({
                            ...s,
                            color: {
                              ...s.color,
                              hsl: {
                                ...s.color.hsl,
                                [activeHslBand]: { hue: 0, saturation: 0, luminance: 0 },
                              },
                            },
                          }))
                        }
                        className="text-[11px] text-[#8C93A1] hover:text-white transition-colors"
                      >
                        Reset {activeHslBand}
                      </button>
                    </div>

                    <div className="grid grid-cols-4 gap-1.5">
                      {HSL_BANDS.map((band) => {
                        const bCfg = editState.color.hsl[band];
                        const modified = bCfg.hue !== 0 || bCfg.saturation !== 0 || bCfg.luminance !== 0;
                        return (
                          <button
                            key={band}
                            type="button"
                            onClick={() => setActiveHslBand(band)}
                            className={`flex items-center gap-1.5 px-2 py-1.5 rounded-md text-[11px] font-medium border transition-colors cursor-pointer ${
                              activeHslBand === band
                                ? 'bg-[#20242E] border-[#E5A93C] text-white'
                                : 'bg-[#0B0C0F] border-[#232630] text-[#9BA1AE] hover:text-white'
                            }`}
                          >
                            <span
                              className="w-2.5 h-2.5 rounded-full shrink-0"
                              style={{ backgroundColor: HSL_BAND_SWATCH[band] }}
                            />
                            <span className="truncate">{band}</span>
                            {modified && <span className="ml-auto text-[#E5A93C]">*</span>}
                          </button>
                        );
                      })}
                    </div>

                    <div className="space-y-3 pt-1">
                      <SliderControl
                        label={`${activeHslBand} Hue`}
                        value={editState.color.hsl[activeHslBand].hue}
                        min={-50}
                        max={50}
                        step={1}
                        defaultValue={0}
                        onChange={(v) =>
                          setEditState((s) => ({
                            ...s,
                            color: {
                              ...s.color,
                              hsl: {
                                ...s.color.hsl,
                                [activeHslBand]: { ...s.color.hsl[activeHslBand], hue: v },
                              },
                            },
                          }))
                        }
                      />
                      <SliderControl
                        label={`${activeHslBand} Saturation`}
                        value={editState.color.hsl[activeHslBand].saturation}
                        min={-100}
                        max={100}
                        step={1}
                        defaultValue={0}
                        onChange={(v) =>
                          setEditState((s) => ({
                            ...s,
                            color: {
                              ...s.color,
                              hsl: {
                                ...s.color.hsl,
                                [activeHslBand]: { ...s.color.hsl[activeHslBand], saturation: v },
                              },
                            },
                          }))
                        }
                      />
                      <SliderControl
                        label={`${activeHslBand} Luminance`}
                        value={editState.color.hsl[activeHslBand].luminance}
                        min={-100}
                        max={100}
                        step={1}
                        defaultValue={0}
                        onChange={(v) =>
                          setEditState((s) => ({
                            ...s,
                            color: {
                              ...s.color,
                              hsl: {
                                ...s.color.hsl,
                                [activeHslBand]: { ...s.color.hsl[activeHslBand], luminance: v },
                              },
                            },
                          }))
                        }
                      />
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'curve' && (
                <ToneCurveEditor
                  channel={activeCurveChannel}
                  onChannelChange={setActiveCurveChannel}
                  points={editState.tone_curve[activeCurveChannel]}
                  onPointsChange={(pts, presetLabel) =>
                    setEditState((s) => ({
                      ...s,
                      tone_curve: {
                        ...s.tone_curve,
                        preset: presetLabel ?? s.tone_curve.preset,
                        [activeCurveChannel]: pts,
                      },
                    }))
                  }
                />
              )}

              {activeTab === 'grading' && (
                <ColorGradingControl
                  grading={editState.color_grading}
                  onChange={(next) => setEditState((s) => ({ ...s, color_grading: next }))}
                />
              )}

              {activeTab === 'detail' && (
                <div className="space-y-4">
                  <div className="space-y-3 pb-4 border-b border-[#20232C]">
                    <SliderControl
                      label="Sharpening Amount"
                      value={editState.detail.sharpen_amount}
                      min={0}
                      max={150}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, sharpen_amount: v } }))
                      }
                    />
                    <SliderControl
                      label="Sharpening Radius"
                      value={editState.detail.sharpen_radius}
                      min={0.5}
                      max={3.0}
                      step={0.1}
                      defaultValue={1.2}
                      formatValue={(v) => v.toFixed(1)}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, sharpen_radius: v } }))
                      }
                    />
                    <SliderControl
                      label="Denoise / Smooth"
                      value={editState.detail.denoise}
                      min={0}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, denoise: v } }))
                      }
                    />
                  </div>

                  <div className="space-y-3 pb-4 border-b border-[#20232C]">
                    <SliderControl
                      label="Vignette Amount"
                      value={editState.detail.vignette_amount}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, vignette_amount: v } }))
                      }
                    />
                    <SliderControl
                      label="Vignette Midpoint"
                      value={editState.detail.vignette_midpoint}
                      min={0}
                      max={100}
                      step={1}
                      defaultValue={50}
                      onChange={(v) =>
                        setEditState((s) => ({
                          ...s,
                          detail: { ...s.detail, vignette_midpoint: v },
                        }))
                      }
                    />
                    <SliderControl
                      label="Vignette Roundness"
                      value={editState.detail.vignette_roundness}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({
                          ...s,
                          detail: { ...s.detail, vignette_roundness: v },
                        }))
                      }
                    />
                  </div>

                  <div className="space-y-3">
                    <SliderControl
                      label="Film Grain Amount"
                      value={editState.detail.grain_amount}
                      min={0}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, grain_amount: v } }))
                      }
                    />
                    <SliderControl
                      label="Grain Size"
                      value={editState.detail.grain_size}
                      min={1.0}
                      max={3.0}
                      step={0.1}
                      defaultValue={1.4}
                      formatValue={(v) => v.toFixed(1)}
                      onChange={(v) =>
                        setEditState((s) => ({ ...s, detail: { ...s.detail, grain_size: v } }))
                      }
                    />
                  </div>
                </div>
              )}

              {activeTab === 'geometry' && (
                <div className="space-y-5">
                  <div className="grid grid-cols-4 gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        setEditState((s) => ({
                          ...s,
                          geometry: { ...s.geometry, rotate_90: (s.geometry.rotate_90 + 270) % 360 },
                        }))
                      }
                      className="flex flex-col items-center gap-1 py-2.5 bg-[#0B0C0F] border border-[#232630] rounded-lg text-xs text-[#C6CBD4] hover:text-white hover:border-[#373C4B] transition-colors cursor-pointer"
                    >
                      <RotateCcw className="w-4 h-4" />
                      -90°
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setEditState((s) => ({
                          ...s,
                          geometry: { ...s.geometry, rotate_90: (s.geometry.rotate_90 + 90) % 360 },
                        }))
                      }
                      className="flex flex-col items-center gap-1 py-2.5 bg-[#0B0C0F] border border-[#232630] rounded-lg text-xs text-[#C6CBD4] hover:text-white hover:border-[#373C4B] transition-colors cursor-pointer"
                    >
                      <RotateCw className="w-4 h-4" />
                      +90°
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setEditState((s) => ({
                          ...s,
                          geometry: { ...s.geometry, flip_h: !s.geometry.flip_h },
                        }))
                      }
                      className={`flex flex-col items-center gap-1 py-2.5 border rounded-lg text-xs transition-colors cursor-pointer ${
                        editState.geometry.flip_h
                          ? 'bg-[#20242E] border-[#E5A93C] text-white'
                          : 'bg-[#0B0C0F] border-[#232630] text-[#C6CBD4] hover:text-white'
                      }`}
                    >
                      <FlipHorizontal2 className="w-4 h-4" />
                      Flip H
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setEditState((s) => ({
                          ...s,
                          geometry: { ...s.geometry, flip_v: !s.geometry.flip_v },
                        }))
                      }
                      className={`flex flex-col items-center gap-1 py-2.5 border rounded-lg text-xs transition-colors cursor-pointer ${
                        editState.geometry.flip_v
                          ? 'bg-[#20242E] border-[#E5A93C] text-white'
                          : 'bg-[#0B0C0F] border-[#232630] text-[#C6CBD4] hover:text-white'
                      }`}
                    >
                      <FlipVertical2 className="w-4 h-4" />
                      Flip V
                    </button>
                  </div>

                  <SliderControl
                    label="Straighten"
                    value={editState.geometry.straighten}
                    min={-45}
                    max={45}
                    step={0.5}
                    defaultValue={0}
                    formatValue={(v) => `${v.toFixed(1)}°`}
                    onChange={(v) =>
                      setEditState((s) => ({ ...s, geometry: { ...s.geometry, straighten: v } }))
                    }
                  />

                  <div className="space-y-1.5">
                    <label className="text-xs text-[#C6CBD4]">Crop Aspect Ratio</label>
                    <select
                      value={editState.geometry.crop_ratio}
                      onChange={(e) =>
                        setEditState((s) => ({
                          ...s,
                          geometry: { ...s.geometry, crop_ratio: e.target.value },
                        }))
                      }
                      className="w-full bg-[#0B0C0F] border border-[#232630] rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-[#E5A93C]"
                    >
                      {Object.keys(CROP_RATIOS).map((ratioName) => (
                        <option key={ratioName} value={ratioName}>
                          {ratioName}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              )}

              {activeTab === 'presets' && (
                <div className="space-y-5">
                  {/* Upload Adobe Lightroom Presets */}
                  <div className="space-y-2.5 pb-4 border-b border-[#20232C]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-white">Lightroom Presets</span>
                      <span className="text-[11px] font-mono text-[#7E8594]">.xmp · .lrtemplate</span>
                    </div>
                    <input
                      ref={lrPresetInputRef}
                      type="file"
                      accept=".xmp,.lrtemplate"
                      multiple
                      onChange={async (e) => {
                        const files = Array.from(e.target.files ?? []);
                        if (files.length === 0) return;
                        setPresetImportError(null);
                        let lastMeta: LightroomPresetMeta | null = null;
                        let lastState: EditState | null = null;
                        const importedBatch: Record<string, EditState> = {};
                        const skippedMacMeta: string[] = [];
                        const errors: string[] = [];

                        for (const f of files) {
                          if (isAppleDoubleFilename(f.name)) {
                            skippedMacMeta.push(f.name);
                            continue;
                          }
                          try {
                            const buffer = await f.arrayBuffer();
                            const { state: parsed, meta } = parseLightroomPreset(
                              buffer,
                              f.name,
                              true,
                              editState,
                            );
                            if (meta.mappedCount === 0) {
                              errors.push(
                                `${f.name}: 0 supported develop sliders found (may rely only on an embedded Adobe Camera Profile / LUT).`,
                              );
                            } else {
                              importedBatch[meta.name] = parsed;
                              lastMeta = meta;
                              lastState = parsed;
                            }
                          } catch (err) {
                            errors.push(
                              `${f.name}: ${err instanceof Error ? err.message : 'Invalid file'}`,
                            );
                          }
                        }

                        if (lastState && lastMeta) {
                          setCustomPresets((prev) => ({ ...prev, ...importedBatch }));
                          setEditState(cloneValue(lastState));
                          setActivePreset(lastMeta.name);
                          setPresetImportMeta(lastMeta);
                          if (errors.length > 0) {
                            setPresetImportError(errors.join(' '));
                          }
                        } else if (errors.length > 0) {
                          setPresetImportError(errors.join(' '));
                        } else if (skippedMacMeta.length > 0) {
                          setPresetImportError(
                            `Skipped macOS metadata file (${skippedMacMeta[0]}). Please select the preset file without the "._" prefix.`,
                          );
                        }
                        e.target.value = '';
                      }}
                      className="hidden"
                    />
                    <button
                      type="button"
                      onClick={() => lrPresetInputRef.current?.click()}
                      className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-[#ECEDEF] bg-[#161920] border border-[#2A2F3D] rounded-lg hover:border-[#E5A93C] hover:text-white transition-colors cursor-pointer"
                    >
                      <Upload className="w-3.5 h-3.5 text-[#E5A93C]" />
                      Upload Lightroom Preset (.xmp / .lrtemplate)
                    </button>

                    {presetImportError && (
                      <p className="text-[11px] text-red-400">{presetImportError}</p>
                    )}

                    {presetImportMeta && (
                      <p className="text-[11px] leading-relaxed text-[#9BA1AE]">
                        Applied <span className="text-white font-medium">{presetImportMeta.name}</span> ·{' '}
                        <span className="font-mono tabular-nums text-[#E5A93C]">
                          {presetImportMeta.mappedCount}
                        </span>{' '}
                        adjustments mapped
                        {presetImportMeta.skippedFeatures.length > 0
                          ? ` · Skipped Adobe-only tags: ${presetImportMeta.skippedFeatures.join(', ')}`
                          : '.'}
                      </p>
                    )}

                    {Object.keys(customPresets).length > 0 && (
                      <div className="grid grid-cols-2 gap-2 pt-1">
                        {Object.entries(customPresets).map(([name, presetState]) => (
                          <button
                            key={name}
                            type="button"
                            onClick={() => {
                              setEditState((prev) => ({
                                ...cloneValue(presetState),
                                geometry: cloneValue(prev.geometry),
                              }));
                              setActivePreset(name);
                            }}
                            className={`px-3 py-2 text-left text-xs font-medium rounded-lg border truncate transition-colors cursor-pointer ${
                              activePreset === name
                                ? 'bg-[#20242E] border-[#E5A93C] text-white'
                                : 'bg-[#0B0C0F] border-[#232630] text-[#C6CBD4] hover:border-[#373C4B] hover:text-white'
                            }`}
                            title={name}
                          >
                            {name}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="space-y-2.5">
                    <span className="text-xs font-semibold text-white block">Film & Look Presets</span>
                    <div className="grid grid-cols-2 gap-2">
                      {Object.keys(FILM_PRESETS).map((presetName) => (
                        <button
                          key={presetName}
                          type="button"
                          onClick={() => {
                            setEditState((prev) => applyPreset(presetName, true, prev));
                            setActivePreset(presetName);
                          }}
                          className={`px-3 py-2.5 text-left text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                            activePreset === presetName
                              ? 'bg-[#20242E] border-[#E5A93C] text-white'
                              : 'bg-[#0B0C0F] border-[#232630] text-[#C6CBD4] hover:border-[#373C4B] hover:text-white'
                          }`}
                        >
                          {presetName}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="pt-4 border-t border-[#20232C] space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-white">Edit Recipe (JSON)</span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={handleCopyRecipe}
                          className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-[#ECEDEF] bg-[#1A1D26] border border-[#2A2F3D] rounded-md hover:bg-[#242834] cursor-pointer"
                        >
                          {recipeCopied ? (
                            <Check className="w-3 h-3 text-emerald-400" />
                          ) : (
                            <Copy className="w-3 h-3" />
                          )}
                          {recipeCopied ? 'Copied' : 'Copy'}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const blob = new Blob([recipeJson], { type: 'application/json' });
                            const url = URL.createObjectURL(blob);
                            const a = document.createElement('a');
                            a.href = url;
                            a.download = `${sourceName}_recipe.json`;
                            a.click();
                            URL.revokeObjectURL(url);
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium text-[#0B0C0F] bg-[#E5A93C] rounded-md hover:bg-[#EEB752] cursor-pointer"
                        >
                          <Download className="w-3 h-3" />
                          Save
                        </button>
                      </div>
                    </div>

                    <textarea
                      value={recipeInput}
                      onChange={(e) => setRecipeInput(e.target.value)}
                      placeholder="Paste a FLüXiS JSON edit recipe here to apply..."
                      rows={5}
                      className="w-full bg-[#0B0C0F] border border-[#232630] rounded-lg p-2.5 text-[11px] font-mono text-[#D6DBE3] placeholder-[#5B6270] focus:outline-none focus:border-[#E5A93C]"
                    />
                    {recipeError && <p className="text-[11px] text-red-400">{recipeError}</p>}
                    <button
                      type="button"
                      onClick={handleApplyRecipeText}
                      disabled={!recipeInput.trim()}
                      className="w-full py-2 text-xs font-medium text-[#ECEDEF] bg-[#1D212B] border border-[#2D3240] rounded-lg hover:bg-[#252A36] disabled:opacity-45 transition-colors cursor-pointer"
                    >
                      Load Recipe JSON
                    </button>
                  </div>
                </div>
              )}
            </div>
          </aside>
        )}
      </div>

      <StreamlitCodeModal open={codeModalOpen} onClose={() => setCodeModalOpen(false)} />
    </div>
  );
}
