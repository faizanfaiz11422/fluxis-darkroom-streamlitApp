"""FLüXiS Darkroom — Lightroom-inspired non-destructive photo editor in Streamlit."""

from __future__ import annotations

import copy
import glob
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
    encode_export_image,
    float32_to_uint8,
    make_split_comparison,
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


def _inject_darkroom_css() -> None:
    """Apply distraction-free darkroom styling without clipping labels or causing horizontal overflow."""
    st.markdown(
        """
        <style>
        html, body, .stApp {
            background-color: #0d0e11;
            color: #ecedef;
            overflow-x: hidden;
        }
        section[data-testid="stSidebar"] {
            background-color: #13151a;
            border-right: 1px solid #23262f;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
            max-width: 100%;
        }
        div[data-baseweb="tab-list"] {
            flex-wrap: wrap;
            gap: 0.35rem;
        }
        div[data-baseweb="tab-list"] button {
            padding-left: 0.45rem;
            padding-right: 0.45rem;
            font-size: 0.82rem;
        }
        .histogram-box {
            background: #090a0d;
            border: 1px solid #242731;
            border-radius: 6px;
            padding: 0.5rem 0.65rem 0.35rem 0.65rem;
            margin-bottom: 0.5rem;
        }
        .meta-line {
            font-size: 0.78rem;
            color: #8f96a3;
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _freeze(obj: Any) -> Any:
    """Convert nested dicts/lists into canonical sorted hashable tuples for @st.cache_data."""
    if isinstance(obj, dict):
        return tuple((k, _freeze(v)) for k, v in sorted(obj.items()))
    if isinstance(obj, list):
        return tuple(_freeze(v) for v in obj)
    return obj


def _unfreeze(obj: Any) -> Any:
    """Convert canonical frozen tuples back into plain dicts/lists for image_engine stages."""
    if isinstance(obj, dict):
        return {k: _unfreeze(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        if obj and all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in obj):
            return {k: _unfreeze(v) for k, v in obj}
        return [_unfreeze(v) for v in obj]
    return obj


@st.cache_data(max_entries=16, show_spinner=False)
def decode_image_cached(file_bytes: bytes) -> np.ndarray:
    """Decode raw bytes once into a full-resolution float32 (H, W, 3) RGB array in [0, 1]."""
    return decode_image_float32(file_bytes)


@st.cache_data(max_entries=16, show_spinner=False)
def apply_light_and_curves_cached(
    arr: np.ndarray,
    light_params: Any,
    curve_params: Any,
) -> np.ndarray:
    """Cached Stage 1: Full-resolution Light and Tone Curve processing."""
    return apply_light_and_curves(arr, _unfreeze(light_params), _unfreeze(curve_params))


@st.cache_data(max_entries=16, show_spinner=False)
def apply_color_and_grading_cached(
    arr: np.ndarray,
    color_params: Any,
    grading_params: Any,
) -> np.ndarray:
    """Cached Stage 2: Full-resolution White Balance, Saturation, HSL Mixer, and Color Grading."""
    return apply_color_and_grading(arr, _unfreeze(color_params), _unfreeze(grading_params))


@st.cache_data(max_entries=16, show_spinner=False)
def apply_detail_and_geometry_cached(
    arr: np.ndarray,
    detail_params: Any,
    geometry_params: Any,
) -> np.ndarray:
    """Cached Stage 3: Full-resolution Geometry and Detail & Optics processing."""
    return apply_detail_and_geometry(arr, _unfreeze(detail_params), _unfreeze(geometry_params))


@st.cache_data(max_entries=16, show_spinner=False)
def apply_geometry_cached(arr: np.ndarray, geometry_params: Any) -> np.ndarray:
    """Cached geometry-only pass for aligned Original / Split comparisons."""
    return apply_geometry(arr, _unfreeze(geometry_params))


@st.cache_data(max_entries=16, show_spinner=False)
def cached_curve_lut(points_key: Tuple[Tuple[int, int], ...]) -> np.ndarray:
    """Cache smooth PCHIP tone-curve LUT generation."""
    return build_curve_lut([list(pt) for pt in points_key], lut_size=256)


def _generate_fallback_sample_bytes() -> bytes:
    """Create a rich synthetic test chart if no sample photographs are bundled."""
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
    """Initialize non-destructive session state keys."""
    if "edit_state" not in st.session_state:
        st.session_state.edit_state = get_default_edit_state()
    if "widget_version" not in st.session_state:
        st.session_state.widget_version = 0
    if "active_preset" not in st.session_state:
        st.session_state.active_preset = "Default (Reset)"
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


def _bump_widgets() -> None:
    """Force Streamlit sliders to re-sync from canonical edit_state."""
    st.session_state.widget_version += 1


def _reset_all() -> None:
    """Reset all adjustments to canonical defaults."""
    st.session_state.edit_state = get_default_edit_state()
    st.session_state.active_preset = "Default (Reset)"
    _bump_widgets()


def _run_staged_pipeline(image_bytes: bytes, state: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Run the full-resolution 4-stage cached pipeline and return (base_float, edited_float)."""
    base_float = decode_image_cached(image_bytes)
    stage1 = apply_light_and_curves_cached(
        base_float,
        _freeze(state.get("light", {})),
        _freeze(state.get("tone_curve", {})),
    )
    stage2 = apply_color_and_grading_cached(
        stage1,
        _freeze(state.get("color", {})),
        _freeze(state.get("color_grading", {})),
    )
    edited_float = apply_detail_and_geometry_cached(
        stage2,
        _freeze(state.get("detail", {})),
        _freeze(state.get("geometry", {})),
    )
    return base_float, edited_float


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
        if st.button("↺", key=f"rst_{section}_{field}_{ver}", help=f"Reset {label}", use_container_width=True):
            st.session_state.edit_state[section][field] = default_val
            _bump_widgets()
            st.rerun(scope="fragment")


@st.fragment
def _darkroom_workspace(image_bytes: bytes, source_name: str) -> None:
    """Isolated fragment for preview, live histogram, and scrollable editing controls."""
    defaults = get_default_edit_state()
    state = st.session_state.edit_state
    ver = st.session_state.widget_version

    base_float, edited_float = _run_staged_pipeline(image_bytes, state)
    edited_u8 = float32_to_uint8(edited_float)
    hist_data = compute_histogram(edited_u8, bins=256)

    # --- Two-Column Main Workspace: Stationary Canvas (Left) + Scrollable Controls (Right) ---
    canvas_col, ctrl_col = st.columns([1.4, 1], gap="large")

    with canvas_col:
        bar_l, bar_r = st.columns([0.78, 0.22], vertical_alignment="center")
        with bar_l:
            modes = ["Edited", "Split Wipe", "Side-by-Side", "Original"]
            st.session_state.compare_mode = st.radio(
                "View Mode",
                modes,
                horizontal=True,
                label_visibility="collapsed",
                index=modes.index(st.session_state.compare_mode),
            )
        with bar_r:
            if st.button("Reset All", use_container_width=True):
                _reset_all()
                st.rerun(scope="fragment")

        if st.session_state.compare_mode == "Split Wipe":
            st.session_state.split_pos = st.slider(
                "Split Position (%)",
                min_value=5,
                max_value=95,
                value=st.session_state.split_pos,
            )

        mode = st.session_state.compare_mode
        if mode == "Original":
            orig_u8 = float32_to_uint8(apply_geometry_cached(base_float, _freeze(state.get("geometry", {}))))
            st.image(orig_u8, channels="RGB", use_container_width=True, caption="Original (Full Resolution)")
        elif mode == "Side-by-Side":
            orig_u8 = float32_to_uint8(apply_geometry_cached(base_float, _freeze(state.get("geometry", {}))))
            c_left, c_right = st.columns(2)
            with c_left:
                st.image(orig_u8, channels="RGB", use_container_width=True, caption="Original")
            with c_right:
                st.image(edited_u8, channels="RGB", use_container_width=True, caption="Edited")
        elif mode == "Split Wipe":
            split_img = make_split_comparison(base_float, edited_u8, state, float(st.session_state.split_pos))
            st.image(
                split_img,
                channels="RGB",
                use_container_width=True,
                caption=f"Original ({st.session_state.split_pos}%) | Edited",
            )
        else:
            st.image(edited_u8, channels="RGB", use_container_width=True)

    with ctrl_col:
        st.markdown(_render_histogram_svg(hist_data), unsafe_allow_html=True)

        # Scrollable controls container keeps the left photo stationary while scrolling sliders
        with st.container(height=600, border=False):
            tabs = st.tabs(["Light", "Color", "Curve", "Grading", "Detail", "Geometry", "Presets"])

            # 1. LIGHT
            with tabs[0]:
                _slider_with_reset("Exposure (EV)", "light", "exposure", -5.0, 5.0, defaults["light"]["exposure"], 0.05, "%.2f")
                _slider_with_reset("Contrast", "light", "contrast", -100, 100, defaults["light"]["contrast"], 1)
                _slider_with_reset("Highlights", "light", "highlights", -100, 100, defaults["light"]["highlights"], 1)
                _slider_with_reset("Shadows", "light", "shadows", -100, 100, defaults["light"]["shadows"], 1)
                _slider_with_reset("Whites", "light", "whites", -100, 100, defaults["light"]["whites"], 1)
                _slider_with_reset("Blacks", "light", "blacks", -100, 100, defaults["light"]["blacks"], 1)
                _slider_with_reset("Gamma", "light", "gamma", 0.25, 2.50, defaults["light"]["gamma"], 0.02, "%.2f")

            # 2. COLOR & HSL MIXER
            with tabs[1]:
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

            # 3. TONE CURVE
            with tabs[2]:
                ch = st.radio(
                    "Channel",
                    ["rgb", "red", "green", "blue"],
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

            # 4. COLOR GRADING (3-WAY)
            with tabs[3]:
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

            # 5. DETAIL & OPTICS
            with tabs[4]:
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

            # 6. GEOMETRY
            with tabs[5]:
                g = state["geometry"]
                rot_c1, rot_c2, flip_c1, flip_c2 = st.columns(4)
                with rot_c1:
                    if st.button("⟲ 90°", use_container_width=True):
                        g["rotate_90"] = (g["rotate_90"] - 90) % 360
                        st.rerun(scope="fragment")
                with rot_c2:
                    if st.button("⟳ 90°", use_container_width=True):
                        g["rotate_90"] = (g["rotate_90"] + 90) % 360
                        st.rerun(scope="fragment")
                with flip_c1:
                    if st.button("Flip H", use_container_width=True):
                        g["flip_h"] = not g["flip_h"]
                        st.rerun(scope="fragment")
                with flip_c2:
                    if st.button("Flip V", use_container_width=True):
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

            # 7. PRESETS & RECIPE (JSON)
            with tabs[6]:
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
                        if st.button(c_name, use_container_width=True, key=f"custom_lr_btn_{c_name}"):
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
                            if st.button(p_name, use_container_width=True, key=f"preset_btn_{p_name}"):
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
                    use_container_width=True,
                )
                with st.expander("View / Copy / Load Recipe JSON"):
                    st.code(recipe_str, language="json")
                    uploaded_recipe = st.file_uploader("Upload Recipe JSON", type=["json"], key="recipe_upload")
                    pasted_recipe = st.text_area("Or paste Recipe JSON", height=120, key="recipe_paste")
                    if st.button("Apply Recipe", use_container_width=True):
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

    # --- Sidebar: Source Image & Export (outside fragment so slider edits don't re-decode) ---
    with st.sidebar:
        st.markdown("### FLüXiS Darkroom")
        st.caption("Full-resolution non-destructive darkroom pipeline")

        uploaded = st.file_uploader(
            "Upload photograph",
            type=["jpg", "jpeg", "png", "webp", "tiff", "tif"],
            help="Full-resolution staged caching avoids redundant recomputation on slider changes.",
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

        image_sig = f"{source_name}:{len(selected_bytes)}"
        if st.session_state.get("active_image_sig") != image_sig:
            st.session_state["active_image_sig"] = image_sig
            st.session_state.pop("export_ready", None)

        full_float = decode_image_cached(selected_bytes)
        fh, fw = full_float.shape[:2]
        st.markdown(
            f'<div class="meta-line">Full Resolution: {fw} × {fh} px</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### Export Full Resolution")
        exp_fmt = st.selectbox("Format", ["JPEG", "PNG", "WEBP", "TIFF"])
        exp_quality = st.slider("Quality", 50, 100, 92, disabled=(exp_fmt in ("PNG", "TIFF")))

        if st.button("Prepare Full-Res Export", type="primary", use_container_width=True):
            with st.spinner("Encoding full-resolution export..."):
                _, rendered_float = _run_staged_pipeline(selected_bytes, st.session_state.edit_state)
                payload, mime, ext = encode_export_image(rendered_float, fmt=exp_fmt, quality=exp_quality)
                st.session_state["export_ready"] = (payload, mime, f"{source_name}_edited.{ext}")

        if "export_ready" in st.session_state:
            payload, mime, filename = st.session_state["export_ready"]
            st.download_button(
                label=f"Download {filename}",
                data=payload,
                file_name=filename,
                mime=mime,
                use_container_width=True,
            )

    _darkroom_workspace(selected_bytes, source_name)


if __name__ == "__main__":
    main()
