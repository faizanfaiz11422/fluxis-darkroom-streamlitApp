"""FLüXiS Darkroom — Lightroom-inspired photo editor in Streamlit."""

from __future__ import annotations

import copy
import gc
import glob
import hashlib
import io
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import streamlit as st
from PIL import Image

from image_engine import (
    apply_color_and_grading,
    apply_detail_and_geometry,
    apply_geometry,
    apply_light_and_curves,
    build_curve_lut,
    compute_histogram,
    decode_image_float32,
    decode_preview_float32,
    encode_export_image,
    float32_to_uint8,
    get_image_dimensions,
    make_split_comparison,
    process_image_float32_lowmem,
)
from presets import (
    CROP_RATIOS,
    CURVE_PRESETS,
    FILM_PRESETS,
    HSL_BANDS,
    apply_preset,
    get_default_edit_state,
    parse_lightroom_preset,
    recipe_from_json,
    recipe_to_json,
)

PREVIEW_MAX_EDGE = 1280
PANEL_NAMES: Tuple[str, ...] = ("Light", "Color", "Curve", "Grading", "Detail", "Geometry", "Presets")


def _inject_darkroom_css() -> None:
    """Apply distraction-free darkroom styling with top header clearance, non-scrollable desktop canvas, and sticky mobile preview."""
    st.markdown(
        """
        <style>
        html, body, .stApp, section[data-testid="stMain"], .block-container {
            background-color: #0d0e11;
            color: #ecedef;
            overflow-x: clip;
            overflow-anchor: none !important;
        }
        header[data-testid="stHeader"] {
            background-color: rgba(13, 14, 17, 0.92);
            backdrop-filter: blur(6px);
        }
        section[data-testid="stSidebar"] {
            background-color: #13151a;
            border-right: 1px solid #23262f;
        }
        .block-container {
            padding-top: 5rem;
            padding-bottom: 0.75rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
            max-width: 100%;
        }
        div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child,
        section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:first-child {
            position: sticky;
            top: 5rem;
            align-self: flex-start;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            flex-wrap: wrap;
            gap: 0.25rem 0.65rem;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stDownloadButton"] > button {
            width: 100%;
        }
        div[data-testid="stImage"] {
            width: 100%;
            height: clamp(340px, calc(100vh - 14rem), 620px);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            overflow: hidden !important;
            background: #090a0d;
            border: 1px solid #242731;
            border-radius: 8px;
            padding: 0.4rem;
            box-sizing: border-box;
        }
        div[data-testid="stImageContainer"] {
            flex: 1 1 auto;
            min-height: 0;
            width: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden !important;
        }
        div[data-testid="stImage"] img {
            max-height: 100% !important;
            max-width: 100% !important;
            width: auto !important;
            height: auto !important;
            object-fit: contain !important;
            display: block;
            margin: 0 auto;
        }
        div[data-testid="stImage"] > img {
            max-height: calc(100% - 1.75rem) !important;
        }
        div[data-testid="stImageCaption"] {
            flex: 0 0 auto;
            margin-top: 0.25rem;
            font-size: 0.78rem;
            color: #8f96a3;
        }
        .histogram-box {
            background: #090a0d;
            border: 1px solid #242731;
            border-radius: 6px;
            padding: 0.5rem 0.65rem 0.35rem 0.65rem;
            margin-bottom: 0.5rem;
            height: 118px;
            box-sizing: border-box;
        }
        .meta-line {
            font-size: 0.78rem;
            color: #8f96a3;
            font-variant-numeric: tabular-nums;
            line-height: 1.45;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 3.75rem;
                padding-bottom: 1.5rem;
                padding-left: 0.75rem;
                padding-right: 0.75rem;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child,
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:first-child {
                position: sticky;
                top: 3.25rem;
                z-index: 20;
                background-color: #0d0e11;
                padding-top: 0.25rem;
                padding-bottom: 0.45rem;
                border-bottom: 1px solid #23262f;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child div[data-testid="stHorizontalBlock"],
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:first-child div[data-testid="stHorizontalBlock"] {
                flex-wrap: nowrap !important;
                gap: 0.4rem !important;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:first-child div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                min-width: 0 !important;
                width: auto !important;
            }
            div[data-testid="stImage"] {
                height: 36vh !important;
                min-height: 190px;
                max-height: 38vh !important;
                padding: 0.25rem;
            }
            div[data-testid="stImage"] > img {
                max-height: calc(100% - 1.4rem) !important;
            }
            .histogram-box {
                height: 98px;
                padding: 0.4rem 0.55rem 0.25rem 0.55rem;
            }
            div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:nth-child(2) div[style*="height: 440px"],
            div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:nth-child(2) div[style*="height:440px"],
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:nth-child(2) div[style*="height: 440px"],
            section[data-testid="stMain"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="column"]:nth-child(2) div[style*="height:440px"] {
                height: auto !important;
                max-height: none !important;
                overflow: visible !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _freeze(obj: Any) -> Any:
    """Convert nested dicts/lists into canonical sorted hashable tuples for lightweight stage keys."""
    if isinstance(obj, dict):
        return tuple((k, _freeze(v)) for k, v in sorted(obj.items()))
    if isinstance(obj, list):
        return tuple(_freeze(v) for v in obj)
    return obj


@st.cache_data(max_entries=64, show_spinner=False)
def cached_curve_lut(points_key: Tuple[Tuple[int, int], ...]) -> np.ndarray:
    """Cache lightweight smooth PCHIP tone-curve LUT generation."""
    return build_curve_lut([list(pt) for pt in points_key], lut_size=256)


def _generate_fallback_sample_bytes() -> bytes:
    """Create a synthetic test chart if no sample photographs are bundled."""
    w, h = 1200, 800
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    r = np.clip(0.85 * (1.0 - y) + 0.35 * np.sin(x * 5.0), 0.0, 1.0)
    g = np.clip(0.55 * (1.0 - 0.6 * y) + 0.25 * np.cos(x * 3.5), 0.0, 1.0)
    b = np.clip(0.25 + 0.65 * y * (1.0 - 0.4 * x), 0.0, 1.0)
    arr = (np.stack([r, g, b], axis=2) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _discover_samples() -> Dict[str, str]:
    """Locate bundled sample images if present in src/assets/images or samples/."""
    samples: Dict[str, str] = {}
    for pattern in ("src/assets/images/*.jpg", "samples/*.jpg", "samples/*.png"):
        for path in sorted(glob.glob(pattern)):
            label = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
            samples[label] = path
    return samples


def _init_session_state() -> None:
    """Initialize session state keys."""
    if "edit_state" not in st.session_state:
        st.session_state.edit_state = get_default_edit_state()
    if "widget_version" not in st.session_state:
        st.session_state.widget_version = 0
    if "active_preset" not in st.session_state:
        st.session_state.active_preset = "Default (Reset)"
    if "active_panel" not in st.session_state:
        st.session_state.active_panel = "Light"
    if "compare_mode" not in st.session_state:
        st.session_state.compare_mode = "Edited"
    if "split_pos" not in st.session_state:
        st.session_state.split_pos = 50
    if "active_hsl_band" not in st.session_state:
        st.session_state.active_hsl_band = "Red"
    if "active_curve_channel" not in st.session_state:
        st.session_state.active_curve_channel = "rgb"
    if "custom_presets" not in st.session_state:
        st.session_state.custom_presets = {}
    if "preset_import_note" not in st.session_state:
        st.session_state.preset_import_note = None
    if "preview_stage_cache" not in st.session_state:
        st.session_state.preview_stage_cache = {}


def _bump_widgets() -> None:
    """Force Streamlit sliders to re-sync from canonical edit_state."""
    st.session_state.widget_version += 1


def _reset_all() -> None:
    """Reset all adjustments to canonical defaults."""
    st.session_state.edit_state = get_default_edit_state()
    st.session_state.active_preset = "Default (Reset)"
    _bump_widgets()


def _run_preview_staged(
    state: Dict[str, Any],
    need_orig_aligned: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray | None]:
    """Run incremental staged processing strictly on the 1280px preview stored in session_state."""
    preview_base: np.ndarray = st.session_state["preview_base"]
    cache: Dict[str, Any] = st.session_state.setdefault("preview_stage_cache", {})

    k1 = (_freeze(state.get("light", {})), _freeze(state.get("tone_curve", {})))
    if cache.get("k1") != k1:
        cache["s1"] = apply_light_and_curves(
            preview_base,
            state.get("light", {}),
            state.get("tone_curve", {}),
        )
        cache["k1"] = k1
        cache["k2"] = None
        cache["k3"] = None

    k2 = (k1, _freeze(state.get("color", {})), _freeze(state.get("color_grading", {})))
    if cache.get("k2") != k2:
        cache["s2"] = apply_color_and_grading(
            cache["s1"],
            state.get("color", {}),
            state.get("color_grading", {}),
        )
        cache["k2"] = k2
        cache["k3"] = None

    k3 = (k2, _freeze(state.get("detail", {})), _freeze(state.get("geometry", {})))
    if cache.get("k3") != k3:
        edited_flt = apply_detail_and_geometry(
            cache["s2"],
            state.get("detail", {}),
            state.get("geometry", {}),
        )
        edited_u8 = float32_to_uint8(edited_flt)
        del edited_flt
        cache["edited_u8"] = edited_u8
        cache["hist"] = compute_histogram(edited_u8, bins=256)
        cache["k3"] = k3

    orig_geom_u8: np.ndarray | None = None
    if need_orig_aligned:
        kg = _freeze(state.get("geometry", {}))
        if cache.get("kg") != kg:
            cache["orig_geom_u8"] = float32_to_uint8(
                apply_geometry(preview_base, state.get("geometry", {}))
            )
            cache["kg"] = kg
        orig_geom_u8 = cache["orig_geom_u8"]

    return cache["edited_u8"], cache["hist"], orig_geom_u8


def _render_histogram_svg(hist: Dict[str, np.ndarray]) -> str:
    """Render a compact, crisp SVG RGB + Luminance histogram."""
    width, height = 320, 84
    r_vals = ((hist["r"][0::2] + hist["r"][1::2]) * 0.5).tolist()
    g_vals = ((hist["g"][0::2] + hist["g"][1::2]) * 0.5).tolist()
    b_vals = ((hist["b"][0::2] + hist["b"][1::2]) * 0.5).tolist()
    l_vals = ((hist["l"][0::2] + hist["l"][1::2]) * 0.5).tolist()
    n = len(l_vals)

    def _poly(vals: List[float], closed: bool = True) -> str:
        pts = [f"{(i / max(n - 1, 1)) * width:.1f},{height - v * (height - 8):.1f}" for i, v in enumerate(vals)]
        if closed:
            return f"0,{height} " + " ".join(pts) + f" {width},{height}"
        return " ".join(pts)

    return f"""
    <div class="histogram-box">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <span style="font-size:11px;font-weight:600;color:#9ba1ae;letter-spacing:0.04em;">RGB / Luminance Histogram</span>
        <span style="font-size:10px;color:#6e7585;">R · G · B · L</span>
      </div>
      <svg viewBox="0 0 {width} {height}" width="100%" height="84" preserveAspectRatio="none" style="display:block;">
        <line x1="80" y1="0" x2="80" y2="{height}" stroke="#1f232c" stroke-width="1"/>
        <line x1="160" y1="0" x2="160" y2="{height}" stroke="#1f232c" stroke-width="1"/>
        <line x1="240" y1="0" x2="240" y2="{height}" stroke="#1f232c" stroke-width="1"/>
        <polygon points="{_poly(r_vals)}" fill="rgba(239, 68, 68, 0.28)" stroke="rgba(248, 113, 113, 0.85)" stroke-width="1"/>
        <polygon points="{_poly(g_vals)}" fill="rgba(34, 197, 94, 0.25)" stroke="rgba(74, 222, 128, 0.8)" stroke-width="1"/>
        <polygon points="{_poly(b_vals)}" fill="rgba(59, 130, 246, 0.28)" stroke="rgba(96, 165, 250, 0.85)" stroke-width="1"/>
        <polyline points="{_poly(l_vals, closed=False)}" fill="none" stroke="rgba(236, 237, 239, 0.78)" stroke-width="1.3"/>
      </svg>
    </div>
    """


def _render_curve_svg(points: List[List[int]], channel: str) -> str:
    """Render an SVG plot of the smooth PCHIP tone curve and control points."""
    pts_key = tuple((int(pt[0]), int(pt[1])) for pt in points)
    lut = cached_curve_lut(pts_key)
    size = 200
    stroke_map = {
        "rgb": "#ecedef",
        "red": "#f87171",
        "green": "#4ade80",
        "blue": "#60a5fa",
    }
    stroke = stroke_map.get(channel, "#ecedef")
    step = 4
    poly_pts = " ".join(
        f"{(i / 255.0) * size:.1f},{(1.0 - float(lut[i])) * size:.1f}"
        for i in range(0, 256, step)
    ) + f" {size:.1f},{(1.0 - float(lut[255])) * size:.1f}"

    circles = "\n".join(
        f'<circle cx="{(pt[0] / 255.0) * size:.1f}" cy="{(1.0 - pt[1] / 255.0) * size:.1f}" r="4" fill="{stroke}" stroke="#0d0e11" stroke-width="1.5"/>'
        for pt in points
    )

    return f"""
    <div style="background:#090a0d;border:1px solid #242731;border-radius:6px;padding:8px;margin-bottom:8px;">
      <svg viewBox="0 0 {size} {size}" width="100%" height="170" style="display:block;">
        <line x1="50" y1="0" x2="50" y2="{size}" stroke="#1c2029" stroke-width="1"/>
        <line x1="100" y1="0" x2="100" y2="{size}" stroke="#1c2029" stroke-width="1"/>
        <line x1="150" y1="0" x2="150" y2="{size}" stroke="#1c2029" stroke-width="1"/>
        <line x1="0" y1="50" x2="{size}" y2="50" stroke="#1c2029" stroke-width="1"/>
        <line x1="0" y1="100" x2="{size}" y2="100" stroke="#1c2029" stroke-width="1"/>
        <line x1="0" y1="150" x2="{size}" y2="150" stroke="#1c2029" stroke-width="1"/>
        <line x1="0" y1="{size}" x2="{size}" y2="0" stroke="#2d3240" stroke-width="1" stroke-dasharray="3,3"/>
        <polyline points="{poly_pts}" fill="none" stroke="{stroke}" stroke-width="2"/>
        {circles}
      </svg>
    </div>
    """


def _slider_with_reset(
    label: str,
    section: str,
    field: str,
    min_val: float,
    max_val: float,
    default_val: float,
    step: float,
    fmt: str | None = None,
) -> None:
    """Render a slider paired with a cleanly aligned per-slider reset button."""
    ver = st.session_state.widget_version
    current = st.session_state.edit_state[section][field]
    c1, c2 = st.columns([0.82, 0.18], vertical_alignment="bottom")
    with c1:
        val = st.slider(
            label,
            min_value=min_val,
            max_value=max_val,
            value=type(min_val)(current),
            step=step,
            format=fmt,
            key=f"{section}_{field}_{ver}",
        )
        st.session_state.edit_state[section][field] = val
    with c2:
        if st.button("↺", key=f"rst_{section}_{field}_{ver}", help=f"Reset {label}"):
            st.session_state.edit_state[section][field] = default_val
            _bump_widgets()
            st.rerun(scope="fragment")


def _render_active_panel(active_panel: str, state: Dict[str, Any], source_name: str) -> None:
    """Render only the selected editing panel so inactive panels impose zero rerun overhead."""
    defaults = get_default_edit_state()
    ver = st.session_state.widget_version

    if active_panel == "Light":
        _slider_with_reset("Exposure (EV)", "light", "exposure", -5.0, 5.0, defaults["light"]["exposure"], 0.05, "%.2f")
        _slider_with_reset("Contrast", "light", "contrast", -100, 100, defaults["light"]["contrast"], 1)
        _slider_with_reset("Highlights", "light", "highlights", -100, 100, defaults["light"]["highlights"], 1)
        _slider_with_reset("Shadows", "light", "shadows", -100, 100, defaults["light"]["shadows"], 1)
        _slider_with_reset("Whites", "light", "whites", -100, 100, defaults["light"]["whites"], 1)
        _slider_with_reset("Blacks", "light", "blacks", -100, 100, defaults["light"]["blacks"], 1)
        _slider_with_reset("Gamma", "light", "gamma", 0.25, 2.50, defaults["light"]["gamma"], 0.02, "%.2f")

    elif active_panel == "Color":
        _slider_with_reset("Temperature", "color", "temperature", -100, 100, defaults["color"]["temperature"], 1)
        _slider_with_reset("Tint", "color", "tint", -100, 100, defaults["color"]["tint"], 1)
        _slider_with_reset("Vibrance", "color", "vibrance", -100, 100, defaults["color"]["vibrance"], 1)
        _slider_with_reset("Saturation", "color", "saturation", -100, 100, defaults["color"]["saturation"], 1)

        st.markdown("---")
        st.markdown("**Color Mixer (HSL)**")
        band = st.selectbox(
            "Target Color Band",
            list(HSL_BANDS),
            index=list(HSL_BANDS).index(st.session_state.active_hsl_band),
            key=f"hsl_band_sel_{ver}",
        )
        st.session_state.active_hsl_band = band

        band_cfg = state["color"]["hsl"][band]
        band_cfg["hue"] = st.slider(
            f"{band} Hue",
            -50,
            50,
            int(band_cfg["hue"]),
            key=f"hsl_{band}_h_{ver}",
        )
        band_cfg["saturation"] = st.slider(
            f"{band} Saturation",
            -100,
            100,
            int(band_cfg["saturation"]),
            key=f"hsl_{band}_s_{ver}",
        )
        band_cfg["luminance"] = st.slider(
            f"{band} Luminance",
            -100,
            100,
            int(band_cfg["luminance"]),
            key=f"hsl_{band}_l_{ver}",
        )
        if st.button(f"Reset {band} Band", key=f"rst_band_{band}_{ver}"):
            state["color"]["hsl"][band] = {"hue": 0, "saturation": 0, "luminance": 0}
            _bump_widgets()
            st.rerun(scope="fragment")

    elif active_panel == "Curve":
        channels = ["rgb", "red", "green", "blue"]
        ch = st.radio(
            "Channel",
            channels,
            index=channels.index(st.session_state.active_curve_channel),
            format_func=lambda c: {"rgb": "RGB", "red": "Red", "green": "Green", "blue": "Blue"}[c],
            horizontal=True,
            key=f"curve_ch_{ver}",
        )
        st.session_state.active_curve_channel = ch

        preset_shape = st.selectbox(
            "Curve Shape Preset",
            ["Custom"] + list(CURVE_PRESETS.keys()),
            index=0,
            key=f"curve_shape_{ch}_{ver}",
        )
        if preset_shape != "Custom":
            state["tone_curve"][ch] = copy.deepcopy(CURVE_PRESETS[preset_shape])
            state["tone_curve"]["preset"] = preset_shape
            _bump_widgets()
            st.rerun(scope="fragment")

        pts = state["tone_curve"][ch]
        st.markdown(_render_curve_svg(pts, ch), unsafe_allow_html=True)

        default_labels = ["Black Pt", "Shadows", "Midtones", "Highlights", "White Pt"]
        for idx, pt in enumerate(pts):
            lbl = (
                f"{default_labels[idx]} (x={pt[0]})"
                if len(pts) == 5
                else f"Node {idx + 1} (x={pt[0]})"
            )
            pt[1] = st.slider(
                lbl,
                min_value=0,
                max_value=255,
                value=int(pt[1]),
                key=f"curve_pt_{ch}_{idx}_{ver}",
            )

        if st.button(f"Reset {ch.upper()} Curve", key=f"rst_curve_{ch}_{ver}"):
            state["tone_curve"][ch] = copy.deepcopy(CURVE_PRESETS["Linear"])
            _bump_widgets()
            st.rerun(scope="fragment")

    elif active_panel == "Grading":
        for zone_key, zone_label in (("shadows", "Shadows"), ("midtones", "Midtones"), ("highlights", "Highlights")):
            with st.expander(zone_label, expanded=(zone_key == "shadows")):
                z = state["color_grading"][zone_key]
                z["hue"] = st.slider("Hue (°)", 0, 360, int(z["hue"]), key=f"cg_{zone_key}_h_{ver}")
                z["saturation"] = st.slider("Saturation", 0, 100, int(z["saturation"]), key=f"cg_{zone_key}_s_{ver}")
                z["luminance"] = st.slider("Luminance", -50, 50, int(z["luminance"]), key=f"cg_{zone_key}_l_{ver}")

        state["color_grading"]["blending"] = st.slider(
            "Blending", 0, 100, int(state["color_grading"]["blending"]), key=f"cg_blend_{ver}"
        )
        state["color_grading"]["balance"] = st.slider(
            "Balance (Shadows ↔ Highlights)", -100, 100, int(state["color_grading"]["balance"]), key=f"cg_bal_{ver}"
        )

    elif active_panel == "Detail":
        _slider_with_reset("Sharpening Amount", "detail", "sharpen_amount", 0, 150, 0, 1)
        _slider_with_reset("Sharpening Radius", "detail", "sharpen_radius", 0.5, 3.0, 1.2, 0.1, "%.1f")
        _slider_with_reset("Denoise / Smooth", "detail", "denoise", 0, 100, 0, 1)
        st.markdown("---")
        _slider_with_reset("Vignette Amount", "detail", "vignette_amount", -100, 100, 0, 1)
        _slider_with_reset("Vignette Midpoint", "detail", "vignette_midpoint", 0, 100, 50, 1)
        _slider_with_reset("Vignette Roundness", "detail", "vignette_roundness", -100, 100, 0, 1)
        st.markdown("---")
        _slider_with_reset("Film Grain Amount", "detail", "grain_amount", 0, 100, 0, 1)
        _slider_with_reset("Grain Size", "detail", "grain_size", 1.0, 3.0, 1.4, 0.1, "%.1f")

    elif active_panel == "Geometry":
        g = state["geometry"]
        rot_c1, rot_c2, flip_c1, flip_c2 = st.columns(4)
        with rot_c1:
            if st.button("⟲ 90°"):
                g["rotate_90"] = (g["rotate_90"] - 90) % 360
                st.rerun(scope="fragment")
        with rot_c2:
            if st.button("⟳ 90°"):
                g["rotate_90"] = (g["rotate_90"] + 90) % 360
                st.rerun(scope="fragment")
        with flip_c1:
            if st.button("Flip H"):
                g["flip_h"] = not g["flip_h"]
                st.rerun(scope="fragment")
        with flip_c2:
            if st.button("Flip V"):
                g["flip_v"] = not g["flip_v"]
                st.rerun(scope="fragment")

        _slider_with_reset("Straighten (°)", "geometry", "straighten", -45.0, 45.0, 0.0, 0.5, "%.1f°")

        crop_options = list(CROP_RATIOS.keys())
        g["crop_ratio"] = st.selectbox(
            "Aspect Crop",
            crop_options,
            index=crop_options.index(g.get("crop_ratio", "Original")),
            key=f"geom_crop_{ver}",
        )

    elif active_panel == "Presets":
        st.markdown("**Upload Lightroom Preset (.xmp / .lrtemplate)**")
        uploaded_lr_presets = st.file_uploader(
            "Import Adobe Lightroom Preset(s)",
            type=["xmp", "lrtemplate"],
            accept_multiple_files=True,
            key="lr_preset_uploader",
            help="Supports Lightroom .xmp and legacy .lrtemplate develop presets.",
        )
        if uploaded_lr_presets:
            for lr_file in uploaded_lr_presets:
                file_sig = f"{lr_file.name}:{lr_file.size}"
                if file_sig not in st.session_state.get("processed_lr_files", set()):
                    try:
                        parsed_state, meta = parse_lightroom_preset(
                            lr_file.getvalue(),
                            filename=lr_file.name,
                            preserve_geometry=True,
                            current_state=state,
                        )
                        processed_set = st.session_state.get("processed_lr_files", set())
                        processed_set.add(file_sig)
                        st.session_state["processed_lr_files"] = processed_set
                        if meta["mapped_count"] == 0:
                            st.warning(
                                f"{lr_file.name} had 0 supported Lightroom develop adjustments "
                                "(it may rely only on a proprietary Camera Profile / LUT)."
                            )
                        else:
                            p_label = meta["name"]
                            st.session_state.custom_presets[p_label] = parsed_state
                            st.session_state.edit_state = copy.deepcopy(parsed_state)
                            st.session_state.active_preset = p_label
                            st.session_state.preset_import_note = meta
                            _bump_widgets()
                            st.rerun(scope="fragment")
                    except Exception as exc:
                        st.error(f"Could not parse {lr_file.name}: {exc}")

        if st.session_state.preset_import_note:
            note = st.session_state.preset_import_note
            msg = f"Applied **{note['name']}** ({note['mapped_count']} Lightroom adjustments mapped)."
            if note["skipped_features"]:
                msg += f" Skipped Adobe-only tags: {', '.join(note['skipped_features'])}."
            st.caption(msg)

        if st.session_state.custom_presets:
            st.markdown("**Imported Lightroom Presets**")
            for c_name in list(st.session_state.custom_presets.keys()):
                if st.button(c_name, key=f"custom_lr_btn_{c_name}"):
                    chosen = copy.deepcopy(st.session_state.custom_presets[c_name])
                    chosen["geometry"] = copy.deepcopy(state["geometry"])
                    st.session_state.edit_state = chosen
                    st.session_state.active_preset = c_name
                    _bump_widgets()
                    st.rerun(scope="fragment")

        st.markdown("---")
        st.markdown("**Film & Look Presets**")
        preset_names = list(FILM_PRESETS.keys())
        for i in range(0, len(preset_names), 2):
            p_cols = st.columns(2)
            for j, p_name in enumerate(preset_names[i : i + 2]):
                with p_cols[j]:
                    if st.button(p_name, key=f"preset_btn_{p_name}"):
                        st.session_state.edit_state = apply_preset(p_name, preserve_geometry=True, current_state=state)
                        st.session_state.active_preset = p_name
                        _bump_widgets()
                        st.rerun(scope="fragment")

        st.markdown("---")
        st.markdown("**Edit Recipe (JSON)**")
        recipe_str = recipe_to_json(state, st.session_state.active_preset)
        st.download_button(
            "Export Recipe (.json)",
            data=recipe_str,
            file_name=f"{source_name}_recipe.json",
            mime="application/json",
        )
        with st.expander("View / Copy / Load Recipe JSON"):
            st.code(recipe_str, language="json")
            uploaded_recipe = st.file_uploader("Upload Recipe JSON", type=["json"], key="recipe_upload")
            pasted_recipe = st.text_area("Or paste Recipe JSON", height=120, key="recipe_paste")
            if st.button("Apply Recipe"):
                raw_text = (
                    uploaded_recipe.getvalue().decode("utf-8")
                    if uploaded_recipe is not None
                    else pasted_recipe
                )
                if raw_text.strip():
                    try:
                        st.session_state.edit_state = recipe_from_json(raw_text)
                        st.session_state.active_preset = "Imported Recipe"
                        _bump_widgets()
                        st.rerun(scope="fragment")
                    except Exception as exc:
                        st.error(f"Invalid recipe JSON: {exc}")


def _sync_widgets_to_state() -> None:
    """Sync live widget values from st.session_state before rendering so previews update without st.empty flicker."""
    ss = st.session_state
    state = ss.edit_state
    ver = ss.widget_version

    if "active_panel_radio" in ss:
        ss.active_panel = ss["active_panel_radio"]
    if "compare_mode_radio" in ss:
        ss.compare_mode = ss["compare_mode_radio"]
    if "split_pos_slider" in ss:
        ss.split_pos = int(ss["split_pos_slider"])

    for field in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "gamma"):
        k = f"light_{field}_{ver}"
        if k in ss:
            state["light"][field] = ss[k]

    for field in ("temperature", "tint", "vibrance", "saturation"):
        k = f"color_{field}_{ver}"
        if k in ss:
            state["color"][field] = ss[k]

    if f"hsl_band_sel_{ver}" in ss:
        ss.active_hsl_band = ss[f"hsl_band_sel_{ver}"]
    for band in HSL_BANDS:
        for short_k, full_k in (("h", "hue"), ("s", "saturation"), ("l", "luminance")):
            k = f"hsl_{band}_{short_k}_{ver}"
            if k in ss:
                state["color"]["hsl"][band][full_k] = ss[k]

    if f"curve_ch_{ver}" in ss:
        ss.active_curve_channel = ss[f"curve_ch_{ver}"]
    for ch in ("rgb", "red", "green", "blue"):
        pts = state["tone_curve"][ch]
        for idx, pt in enumerate(pts):
            k = f"curve_pt_{ch}_{idx}_{ver}"
            if k in ss:
                pt[1] = int(ss[k])

    for zone_key in ("shadows", "midtones", "highlights"):
        for short_k, full_k in (("h", "hue"), ("s", "saturation"), ("l", "luminance")):
            k = f"cg_{zone_key}_{short_k}_{ver}"
            if k in ss:
                state["color_grading"][zone_key][full_k] = ss[k]
    if f"cg_blend_{ver}" in ss:
        state["color_grading"]["blending"] = ss[f"cg_blend_{ver}"]
    if f"cg_bal_{ver}" in ss:
        state["color_grading"]["balance"] = ss[f"cg_bal_{ver}"]

    for field in (
        "sharpen_amount",
        "sharpen_radius",
        "denoise",
        "vignette_amount",
        "vignette_midpoint",
        "vignette_roundness",
        "grain_amount",
        "grain_size",
    ):
        k = f"detail_{field}_{ver}"
        if k in ss:
            state["detail"][field] = ss[k]

    if f"geometry_straighten_{ver}" in ss:
        state["geometry"]["straighten"] = ss[f"geometry_straighten_{ver}"]
    if f"geom_crop_{ver}" in ss:
        state["geometry"]["crop_ratio"] = ss[f"geom_crop_{ver}"]


@st.fragment
def _darkroom_workspace() -> None:
    """Isolated fragment: syncs slider inputs first, then renders non-scrolling canvas & controls."""
    _sync_widgets_to_state()
    state = st.session_state.edit_state
    source_name: str = st.session_state.get("active_source_name", "sample_image")
    mode = st.session_state.compare_mode

    edited_u8, hist_data, orig_geom_u8 = _run_preview_staged(
        state,
        need_orig_aligned=(mode != "Edited"),
    )

    canvas_col, ctrl_col = st.columns([1.4, 1], gap="large")

    with canvas_col:
        bar_l, bar_r = st.columns([0.78, 0.22], vertical_alignment="center")
        with bar_l:
            modes = ["Edited", "Split Wipe", "Side-by-Side", "Original"]
            st.radio(
                "View Mode",
                modes,
                horizontal=True,
                label_visibility="collapsed",
                index=modes.index(mode),
                key="compare_mode_radio",
            )
        with bar_r:
            if st.button("Reset All"):
                _reset_all()
                st.rerun(scope="fragment")

        if mode == "Original":
            st.image(orig_geom_u8, channels="RGB", caption="Original (Preview)")
        elif mode == "Side-by-Side":
            c_left, c_right = st.columns(2)
            with c_left:
                st.image(orig_geom_u8, channels="RGB", caption="Original")
            with c_right:
                st.image(edited_u8, channels="RGB", caption="Edited")
        elif mode == "Split Wipe":
            split_img = make_split_comparison(
                st.session_state["preview_base"],
                edited_u8,
                state,
                float(st.session_state.split_pos),
                orig_aligned=orig_geom_u8,
            )
            st.image(
                split_img,
                channels="RGB",
                caption=f"Original ({st.session_state.split_pos}%) | Edited",
            )
            st.session_state.split_pos = st.slider(
                "Split Position (%)",
                min_value=5,
                max_value=95,
                value=int(st.session_state.split_pos),
                key="split_pos_slider",
            )
        else:
            st.image(edited_u8, channels="RGB")

    with ctrl_col:
        st.markdown(_render_histogram_svg(hist_data), unsafe_allow_html=True)

        active_panel = st.radio(
            "Editing Panel",
            list(PANEL_NAMES),
            horizontal=True,
            label_visibility="collapsed",
            index=list(PANEL_NAMES).index(st.session_state.active_panel),
            key="active_panel_radio",
        )
        st.session_state.active_panel = active_panel

        with st.container(height=440, border=False):
            _render_active_panel(active_panel, state, source_name)


def main() -> None:
    """Render the FLüXiS Darkroom Streamlit application."""
    st.set_page_config(
        page_title="FLüXiS Darkroom",
        page_icon="◐",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_darkroom_css()
    _init_session_state()

    # --- Sidebar: Source Image & On-Demand Full-Res Export (outside fragment) ---
    with st.sidebar:
        st.markdown("### FLüXiS Darkroom")
        st.caption("Dual-resolution darkroom: 1280px live preview · full-res export")

        uploaded = st.file_uploader(
            "Upload photograph",
            type=["jpg", "jpeg", "png", "webp", "tiff", "tif"],
            help="Edits run in real time on a 1280px preview; exports render at original resolution.",
        )

        samples = _discover_samples()
        selected_bytes: bytes
        source_name = "sample_image"

        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            source_name = os.path.splitext(uploaded.name)[0]
        elif samples:
            sample_choice = st.selectbox("Sample photograph", list(samples.keys()))
            with open(samples[sample_choice], "rb") as fh:
                selected_bytes = fh.read()
            source_name = sample_choice.lower().replace(" ", "_")
        else:
            selected_bytes = _generate_fallback_sample_bytes()

        digest = hashlib.blake2b(selected_bytes, digest_size=16).hexdigest()
        image_sig = f"{source_name}:{len(selected_bytes)}:{digest}"

        if st.session_state.get("active_image_sig") != image_sig:
            orig_w, orig_h = get_image_dimensions(selected_bytes)
            preview_base = decode_preview_float32(selected_bytes, max_edge=PREVIEW_MAX_EDGE)
            st.session_state["active_image_sig"] = image_sig
            st.session_state["active_image_bytes"] = selected_bytes
            st.session_state["active_source_name"] = source_name
            st.session_state["orig_dims"] = (orig_w, orig_h)
            st.session_state["preview_base"] = preview_base
            st.session_state["preview_stage_cache"] = {}
            st.session_state.pop("export_ready", None)
            gc.collect()

        orig_w, orig_h = st.session_state["orig_dims"]
        ph, pw = st.session_state["preview_base"].shape[:2]
        st.markdown(
            f'<div class="meta-line">Original: {orig_w} × {orig_h} px<br/>Live Preview: {pw} × {ph} px</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### Export Full Resolution")
        exp_fmt = st.selectbox("Format", ["JPEG", "PNG", "WEBP", "TIFF"])
        exp_quality = st.slider("Quality", 50, 100, 92, disabled=(exp_fmt in ("PNG", "TIFF")))

        current_state_sig = (_freeze(st.session_state.edit_state), exp_fmt, exp_quality, image_sig)
        if st.button("Prepare Full-Res Export", type="primary"):
            with st.spinner(f"Rendering {orig_w} × {orig_h} px full-resolution export..."):
                full_base = decode_image_float32(st.session_state["active_image_bytes"])
                rendered_full = process_image_float32_lowmem(full_base, st.session_state.edit_state)
                del full_base
                payload, mime, ext = encode_export_image(rendered_full, fmt=exp_fmt, quality=exp_quality)
                del rendered_full
                gc.collect()
                st.session_state["export_ready"] = (
                    current_state_sig,
                    payload,
                    mime,
                    f"{source_name}_edited.{ext}",
                )

        if "export_ready" in st.session_state:
            exp_sig, payload, mime, filename = st.session_state["export_ready"]
            if exp_sig != current_state_sig:
                st.caption("Adjustments changed since last export render — click **Prepare Full-Res Export** to update.")
            st.download_button(
                label=f"Download {filename}",
                data=payload,
                file_name=filename,
                mime=mime,
            )

    _darkroom_workspace()


if __name__ == "__main__":
    main()
