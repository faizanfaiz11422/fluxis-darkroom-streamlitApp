import React, { useState } from 'react';
import { Check, Copy, Download, X } from 'lucide-react';
import streamlitAppPy from '../../streamlit_app.py?raw';
import appPy from '../../app.py?raw';
import imageEnginePy from '../../image_engine.py?raw';
import presetsPy from '../../presets.py?raw';
import requirementsTxt from '../../requirements.txt?raw';
import readmeMd from '../../README.md?raw';
import streamlitConfig from '../../.streamlit/config.toml?raw';

interface StreamlitCodeModalProps {
  open: boolean;
  onClose: () => void;
}

const FILES = [
  { name: 'streamlit_app.py', content: streamlitAppPy, desc: 'Streamlit Community Cloud default entrypoint delegating to app.py' },
  { name: 'app.py', content: appPy, desc: 'Streamlit darkroom UI, @st.cache_data proxy pipeline & live SVG histogram' },
  { name: 'image_engine.py', content: imageEnginePy, desc: 'Vectorized NumPy/OpenCV/SciPy pipeline & full-resolution export' },
  { name: 'presets.py', content: presetsPy, desc: 'Canonical edit schema, 8-band HSL, curve presets & JSON recipe helpers' },
  { name: 'requirements.txt', content: requirementsTxt, desc: 'Streamlit Cloud dependencies pinning opencv-python-headless' },
  { name: '.streamlit/config.toml', content: streamlitConfig, desc: 'Darkroom Streamlit theme configuration' },
  { name: 'README.md', content: readmeMd, desc: 'Architecture overview & Streamlit Community Cloud deployment guide' },
];

export const StreamlitCodeModal: React.FC<StreamlitCodeModalProps> = ({ open, onClose }) => {
  const [selectedName, setSelectedName] = useState(FILES[0].name);
  const [copied, setCopied] = useState(false);

  if (!open) return null;

  const activeFile = FILES.find((f) => f.name === selectedName) ?? FILES[0];

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = (fileName: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName.split('/').pop() ?? fileName;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Streamlit Python Source Code"
    >
      <div className="w-full max-w-5xl max-h-[86vh] flex flex-col bg-[#14161B] border border-[#282C37] rounded-xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#232630]">
          <div>
            <h2 className="text-sm font-semibold text-white">Python & Streamlit Cloud Codebase</h2>
            <p className="text-xs text-[#8C93A1]">
              Modular project files ready for GitHub and Streamlit Community Cloud deployment
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 text-[#9BA1AE] hover:text-white rounded-lg hover:bg-[#20242E] transition-colors"
            aria-label="Close source viewer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-[240px_1fr]">
          <div className="border-b md:border-b-0 md:border-r border-[#232630] p-3 space-y-1 overflow-y-auto bg-[#101216]">
            {FILES.map((file) => (
              <button
                key={file.name}
                type="button"
                onClick={() => setSelectedName(file.name)}
                className={`w-full text-left px-3 py-2 rounded-lg text-xs transition-colors ${
                  file.name === activeFile.name
                    ? 'bg-[#20242E] text-[#E5A93C] font-medium'
                    : 'text-[#A3A9B5] hover:bg-[#191C23] hover:text-white'
                }`}
              >
                <div className="font-mono truncate">{file.name}</div>
              </button>
            ))}
          </div>

          <div className="flex flex-col min-h-0">
            <div className="flex items-center justify-between gap-4 px-4 py-2.5 border-b border-[#232630] bg-[#12141A]">
              <span className="text-xs text-[#9BA1AE] truncate">{activeFile.desc}</span>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#ECEDEF] bg-[#1E222B] border border-[#2D3240] rounded-lg hover:bg-[#272C37] transition-colors whitespace-nowrap"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button
                  type="button"
                  onClick={() => handleDownload(activeFile.name, activeFile.content)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#0B0C0F] bg-[#E5A93C] rounded-lg hover:bg-[#EEB752] transition-colors whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download
                </button>
              </div>
            </div>
            <pre className="flex-1 overflow-auto p-4 text-xs leading-relaxed font-mono text-[#D6DBE3] bg-[#0B0C0F]">
              <code>{activeFile.content}</code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
};
