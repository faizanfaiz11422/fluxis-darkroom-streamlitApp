"""Preset definitions, default edit state, tone curves, and JSON recipe helpers."""

from __future__ import annotations

import copy
import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Tuple

HSL_BANDS: Tuple[str, ...] = (
    "Red",
    "Orange",
    "Yellow",
    "Green",
    "Aqua",
    "Blue",
    "Purple",
    "Magenta",
)

# Center hue in OpenCV [0, 180) scale (0-360 mapped to 0-180) and band half-width
HSL_BAND_CENTERS_DEG: Dict[str, float] = {
    "Red": 0.0,
    "Orange": 30.0,
    "Yellow": 60.0,
    "Green": 120.0,
    "Aqua": 180.0,
    "Blue": 240.0,
    "Purple": 275.0,
    "Magenta": 320.0,
}

CROP_RATIOS: Dict[str, Tuple[int, int] | None] = {
    "Original": None,
    "1:1 (Square)": (1, 1),
    "4:5 (Portrait)": (4, 5),
    "3:4 (Classic)": (3, 4),
    "4:3 (Four Thirds)": (4, 3),
    "3:2 (35mm Full Frame)": (3, 2),
    "16:9 (Widescreen)": (16, 9),
    "2.39:1 (Anamorphic)": (239, 100),
}

CURVE_PRESETS: Dict[str, List[List[int]]] = {
    "Linear": [[0, 0], [64, 64], [128, 128], [192, 192], [255, 255]],
    "Medium Contrast": [[0, 0], [64, 54], [128, 128], [192, 204], [255, 255]],
    "Strong Contrast": [[0, 0], [64, 42], [128, 128], [192, 214], [255, 255]],
    "S-Curve": [[0, 0], [58, 44], [128, 130], [198, 212], [255, 255]],
    "Faded Matte": [[0, 22], [64, 70], [128, 130], [192, 194], [255, 240]],
    "High Key": [[0, 12], [64, 88], [128, 152], [192, 214], [255, 255]],
    "Low Key": [[0, 0], [64, 40], [128, 102], [192, 174], [255, 242]],
}


def get_default_edit_state() -> Dict[str, Any]:
    """Return a fresh copy of the canonical non-destructive edit state."""
    return {
        "light": {
            "exposure": 0.0,       # -5.0 to +5.0 EV
            "contrast": 0,         # -100 to +100
            "highlights": 0,       # -100 to +100
            "shadows": 0,          # -100 to +100
            "whites": 0,           # -100 to +100
            "blacks": 0,           # -100 to +100
            "gamma": 1.0,          # 0.25 to 2.50
        },
        "color": {
            "temperature": 0,      # -100 to +100
            "tint": 0,             # -100 to +100
            "vibrance": 0,         # -100 to +100
            "saturation": 0,       # -100 to +100
            "hsl": {
                band: {"hue": 0, "saturation": 0, "luminance": 0}
                for band in HSL_BANDS
            },
        },
        "tone_curve": {
            "preset": "Linear",
            "rgb": copy.deepcopy(CURVE_PRESETS["Linear"]),
            "red": copy.deepcopy(CURVE_PRESETS["Linear"]),
            "green": copy.deepcopy(CURVE_PRESETS["Linear"]),
            "blue": copy.deepcopy(CURVE_PRESETS["Linear"]),
        },
        "color_grading": {
            "shadows": {"hue": 220, "saturation": 0, "luminance": 0},
            "midtones": {"hue": 40, "saturation": 0, "luminance": 0},
            "highlights": {"hue": 45, "saturation": 0, "luminance": 0},
            "blending": 50,        # 0 to 100
            "balance": 0,          # -100 to +100
        },
        "detail": {
            "sharpen_amount": 0,   # 0 to 150
            "sharpen_radius": 1.2, # 0.5 to 3.0
            "denoise": 0,          # 0 to 100
            "vignette_amount": 0,  # -100 to +100
            "vignette_midpoint": 50,   # 0 to 100
            "vignette_roundness": 0,   # -100 to +100
            "grain_amount": 0,     # 0 to 100
            "grain_size": 1.4,     # 1.0 to 3.0
        },
        "geometry": {
            "rotate_90": 0,        # 0, 90, 180, 270
            "straighten": 0.0,     # -45.0 to +45.0
            "flip_h": False,
            "flip_v": False,
            "crop_ratio": "Original",
        },
    }


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge partial preset/recipe dictionaries onto defaults."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _merge_dict(result[key], val)
        elif key in result:
            result[key] = copy.deepcopy(val)
    return result


FILM_PRESETS: Dict[str, Dict[str, Any]] = {
    "Default (Reset)": {},
    "Crisp Landscape": {
        "light": {
            "exposure": 0.15,
            "contrast": 18,
            "highlights": -32,
            "shadows": 28,
            "whites": 18,
            "blacks": -14,
            "gamma": 1.0,
        },
        "color": {
            "temperature": 6,
            "tint": -2,
            "vibrance": 28,
            "saturation": 8,
            "hsl": {
                "Blue": {"hue": -6, "saturation": 18, "luminance": -14},
                "Green": {"hue": 8, "saturation": 12, "luminance": 6},
                "Orange": {"hue": 0, "saturation": 15, "luminance": 5},
            },
        },
        "tone_curve": {
            "preset": "Medium Contrast",
            "rgb": copy.deepcopy(CURVE_PRESETS["Medium Contrast"]),
        },
        "detail": {
            "sharpen_amount": 38,
            "sharpen_radius": 1.1,
            "vignette_amount": -12,
            "vignette_midpoint": 55,
        },
    },
    "Warm Portrait": {
        "light": {
            "exposure": 0.25,
            "contrast": -6,
            "highlights": -22,
            "shadows": 24,
            "whites": 8,
            "blacks": 6,
            "gamma": 1.05,
        },
        "color": {
            "temperature": 18,
            "tint": 4,
            "vibrance": 14,
            "saturation": -4,
            "hsl": {
                "Orange": {"hue": 4, "saturation": -8, "luminance": 14},
                "Red": {"hue": 6, "saturation": -6, "luminance": 8},
                "Yellow": {"hue": -8, "saturation": -12, "luminance": 6},
            },
        },
        "tone_curve": {
            "preset": "S-Curve",
            "rgb": [[0, 8], [64, 58], [128, 132], [192, 202], [255, 250]],
        },
        "color_grading": {
            "shadows": {"hue": 205, "saturation": 10, "luminance": 0},
            "midtones": {"hue": 35, "saturation": 12, "luminance": 4},
            "highlights": {"hue": 42, "saturation": 16, "luminance": 2},
            "blending": 65,
            "balance": 15,
        },
        "detail": {
            "sharpen_amount": 18,
            "denoise": 14,
            "vignette_amount": -16,
            "vignette_midpoint": 50,
            "grain_amount": 10,
            "grain_size": 1.2,
        },
    },
    "Moody Film": {
        "light": {
            "exposure": -0.2,
            "contrast": 14,
            "highlights": -38,
            "shadows": 16,
            "whites": -16,
            "blacks": 12,
            "gamma": 0.94,
        },
        "color": {
            "temperature": -8,
            "tint": 6,
            "vibrance": -10,
            "saturation": -18,
            "hsl": {
                "Green": {"hue": 22, "saturation": -32, "luminance": -16},
                "Yellow": {"hue": -12, "saturation": -24, "luminance": -8},
                "Blue": {"hue": -8, "saturation": -12, "luminance": -12},
            },
        },
        "tone_curve": {
            "preset": "Faded Matte",
            "rgb": copy.deepcopy(CURVE_PRESETS["Faded Matte"]),
            "blue": [[0, 8], [64, 62], [128, 128], [192, 190], [255, 244]],
        },
        "color_grading": {
            "shadows": {"hue": 195, "saturation": 22, "luminance": -4},
            "midtones": {"hue": 38, "saturation": 8, "luminance": 0},
            "highlights": {"hue": 46, "saturation": 18, "luminance": -2},
            "blending": 60,
            "balance": -10,
        },
        "detail": {
            "sharpen_amount": 22,
            "vignette_amount": -28,
            "vignette_midpoint": 44,
            "grain_amount": 26,
            "grain_size": 1.6,
        },
    },
    "B&W Silver": {
        "light": {
            "exposure": 0.1,
            "contrast": 34,
            "highlights": -24,
            "shadows": 18,
            "whites": 24,
            "blacks": -22,
            "gamma": 0.98,
        },
        "color": {
            "temperature": 0,
            "tint": 0,
            "vibrance": 0,
            "saturation": -100,
            "hsl": {
                "Red": {"hue": 0, "saturation": 0, "luminance": 12},
                "Orange": {"hue": 0, "saturation": 0, "luminance": 16},
                "Blue": {"hue": 0, "saturation": 0, "luminance": -26},
                "Aqua": {"hue": 0, "saturation": 0, "luminance": -18},
            },
        },
        "tone_curve": {
            "preset": "Strong Contrast",
            "rgb": copy.deepcopy(CURVE_PRESETS["Strong Contrast"]),
        },
        "color_grading": {
            "shadows": {"hue": 220, "saturation": 4, "luminance": -2},
            "highlights": {"hue": 44, "saturation": 5, "luminance": 2},
            "blending": 55,
            "balance": 0,
        },
        "detail": {
            "sharpen_amount": 42,
            "sharpen_radius": 1.1,
            "vignette_amount": -22,
            "vignette_midpoint": 48,
            "grain_amount": 32,
            "grain_size": 1.5,
        },
    },
    "Cinestill Dusk": {
        "light": {
            "exposure": 0.0,
            "contrast": 20,
            "highlights": -28,
            "shadows": 22,
            "whites": 10,
            "blacks": -8,
            "gamma": 1.0,
        },
        "color": {
            "temperature": -14,
            "tint": 10,
            "vibrance": 18,
            "saturation": 4,
            "hsl": {
                "Aqua": {"hue": 10, "saturation": 22, "luminance": -6},
                "Blue": {"hue": -12, "saturation": 20, "luminance": -10},
                "Red": {"hue": 6, "saturation": 16, "luminance": 6},
                "Orange": {"hue": -4, "saturation": 14, "luminance": 4},
            },
        },
        "tone_curve": {
            "preset": "S-Curve",
            "rgb": copy.deepcopy(CURVE_PRESETS["S-Curve"]),
        },
        "color_grading": {
            "shadows": {"hue": 190, "saturation": 28, "luminance": -2},
            "highlights": {"hue": 28, "saturation": 20, "luminance": 0},
            "blending": 60,
            "balance": -15,
        },
        "detail": {
            "sharpen_amount": 24,
            "vignette_amount": -20,
            "grain_amount": 22,
            "grain_size": 1.4,
        },
    },
}


def apply_preset(preset_name: str, preserve_geometry: bool = True, current_state: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build a complete edit state dictionary for the named preset."""
    base = get_default_edit_state()
    if preserve_geometry and current_state and "geometry" in current_state:
        base["geometry"] = copy.deepcopy(current_state["geometry"])
    preset_patch = FILM_PRESETS.get(preset_name, {})
    return _merge_dict(base, preset_patch)


def recipe_to_json(state: Dict[str, Any], preset_name: str = "Custom") -> str:
    """Serialize an edit state into a formatted Lightroom-style JSON recipe."""
    payload = {
        "schema": "fluxis-darkroom-recipe/v1",
        "preset": preset_name,
        "adjustments": state,
    }
    return json.dumps(payload, indent=2)


def recipe_from_json(raw_json: str) -> Dict[str, Any]:
    """Validate and merge an imported JSON recipe onto the canonical schema."""
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("Recipe JSON must be an object.")
    adjustments = parsed.get("adjustments", parsed)
    if not isinstance(adjustments, dict):
        raise ValueError("Recipe 'adjustments' payload must be an object.")
    return _merge_dict(get_default_edit_state(), adjustments)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _parse_curve_point_strings(items: List[str]) -> List[List[int]]:
    pts: List[List[int]] = []
    for item in items:
        parts = [p.strip() for p in item.split(",")]
        if len(parts) >= 2:
            try:
                x = int(round(_clamp(float(parts[0]), 0, 255)))
                y = int(round(_clamp(float(parts[1]), 0, 255)))
                pts.append([x, y])
            except ValueError:
                continue
    return pts


def decode_preset_bytes(raw_bytes: bytes, filename: str = "") -> str:
    """Decode preset bytes handling UTF-8/UTF-16 BOMs and rejecting macOS AppleDouble files."""
    base_name = filename.replace("\\", "/").split("/")[-1]
    if base_name.startswith("._") or raw_bytes.startswith(b"\x00\x05\x16\x07"):
        raise ValueError(
            f"'{base_name or 'This file'}' is a macOS metadata (AppleDouble) file, not a preset. "
            "Upload the main .xmp or .lrtemplate file without the '._' prefix."
        )
    if raw_bytes.startswith(b"\xff\xfe") or raw_bytes.startswith(b"\xfe\xff"):
        return raw_bytes.decode("utf-16", errors="replace").replace("\x00", "")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes[3:].decode("utf-8", errors="replace")
    # Detect UTF-16 without BOM (frequent null bytes)
    if len(raw_bytes) >= 8 and raw_bytes[:100].count(b"\x00") > 10:
        try:
            return raw_bytes.decode("utf-16-le", errors="replace").replace("\x00", "")
        except Exception:
            pass
    return raw_bytes.decode("utf-8", errors="replace").replace("\x00", "")


def _sanitize_xmp_text(raw_text: str) -> str:
    """Strip xpacket wrappers and stray text around XMP/RDF XML, escaping bare ampersands."""
    text = raw_text.lstrip("\ufeff \t\r\n")
    for start_tag, end_tag in (
        ("<x:xmpmeta", "</x:xmpmeta>"),
        ("<rdf:RDF", "</rdf:RDF>"),
    ):
        s_idx = text.find(start_tag)
        e_idx = text.rfind(end_tag)
        if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
            text = text[s_idx : e_idx + len(end_tag)]
            break
    # Escape stray '&' that are not valid XML entities
    text = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", text)
    return text


def _extract_xmp_regex_fallback(raw_text: str) -> Tuple[str, Dict[str, Any], List[str]]:
    """Regex fallback if XMP XML has non-standard tags or unclosed headers."""
    crs_vals: Dict[str, Any] = {}
    skipped: List[str] = []
    name_match = re.search(r'crs:Name="([^"]+)"', raw_text)
    preset_name = name_match.group(1) if name_match else ""

    for m in re.finditer(r'(?:crs:|aux:)?([A-Za-z0-9_]+)\s*=\s*"([^"]*)"', raw_text):
        key, val = m.group(1), m.group(2)
        crs_vals[key] = val

    for m in re.finditer(
        r'<crs:(ToneCurvePV2012(?:Red|Green|Blue)?|ToneCurve(?:Red|Green|Blue)?)\b[^>]*>(.*?)</crs:\1>',
        raw_text,
        re.DOTALL,
    ):
        key = m.group(1)
        items = re.findall(r'<rdf:li[^>]*>([^<]+)</rdf:li>', m.group(2))
        pts = _parse_curve_point_strings(items)
        if len(pts) >= 2:
            crs_vals[key] = pts

    for tag in ("Look", "CameraProfile", "MaskGroupBasedCorrections", "RetouchAreas"):
        if f"<crs:{tag}" in raw_text or f"{tag}=" in raw_text:
            skipped.append(tag)

    return preset_name, crs_vals, skipped


def _extract_xmp_raw(raw_text: str) -> Tuple[str, Dict[str, Any], List[str]]:
    """Extract Adobe Camera Raw / Lightroom crs:* attributes and sequences from .xmp XML."""
    sanitized = _sanitize_xmp_text(raw_text)
    try:
        root = ET.fromstring(sanitized)
    except ET.ParseError:
        return _extract_xmp_regex_fallback(sanitized)

    crs_vals: Dict[str, Any] = {}
    preset_name = ""
    skipped: List[str] = []

    for elem in root.iter():
        for attr_key, attr_val in elem.attrib.items():
            local = attr_key.split("}")[-1]
            if local == "Name" and not preset_name:
                preset_name = attr_val
            elif "camera-raw-settings" in attr_key or local in (
                "Exposure2012", "Exposure", "Brightness", "Contrast2012", "Contrast",
                "Highlights2012", "HighlightRecovery", "Recovery",
                "Shadows2012", "FillLight", "Whites2012", "Blacks2012", "Shadows",
                "Temperature", "Tint", "IncrementalTemperature", "IncrementalTint", "WhiteBalance",
                "Vibrance", "Saturation", "Sharpness", "SharpenRadius",
                "LuminanceSmoothing", "PostCropVignetteAmount",
                "PostCropVignetteMidpoint", "PostCropVignetteRoundness",
                "GrainAmount", "GrainSize", "ConvertToGrayscale", "Treatment",
                "Clarity2012", "Clarity", "Texture", "Dehaze",
                "ParametricShadows", "ParametricDarks", "ParametricLights", "ParametricHighlights",
                "ToneCurveName2012", "ToneCurveName",
                "SplitToningShadowHue", "SplitToningShadowSaturation",
                "SplitToningHighlightHue", "SplitToningHighlightSaturation",
                "SplitToningBalance",
                "ColorGradeShadowHue", "ColorGradeShadowSat", "ColorGradeShadowLum",
                "ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum",
                "ColorGradeHighlightHue", "ColorGradeHighlightSat", "ColorGradeHighlightLum",
                "ColorGradeBlending", "ColorGradeBalance",
                "RedHue", "RedSaturation", "GreenHue", "GreenSaturation",
                "BlueHue", "BlueSaturation", "ShadowTint",
            ) or local.startswith(("HueAdjustment", "SaturationAdjustment", "LuminanceAdjustment")):
                crs_vals[local] = attr_val

        local_tag = elem.tag.split("}")[-1]
        if local_tag in (
            "ToneCurvePV2012", "ToneCurvePV2012Red", "ToneCurvePV2012Green", "ToneCurvePV2012Blue",
            "ToneCurve", "ToneCurveRed", "ToneCurveGreen", "ToneCurveBlue",
        ):
            items = [li.text.strip() for li in elem.iter() if li.tag.endswith("li") and li.text]
            pts = _parse_curve_point_strings(items)
            if len(pts) >= 2:
                crs_vals[local_tag] = pts
        elif local_tag == "Name" and not preset_name:
            li_texts = [li.text.strip() for li in elem.iter() if li.tag.endswith("li") and li.text]
            if li_texts:
                preset_name = li_texts[0]
            elif elem.text and elem.text.strip():
                preset_name = elem.text.strip()
        elif local_tag in ("Look", "CameraProfile", "MaskGroupBasedCorrections", "RetouchAreas"):
            if local_tag not in skipped:
                skipped.append(local_tag)

    return preset_name, crs_vals, skipped


def _extract_lrtemplate_raw(raw_text: str) -> Tuple[str, Dict[str, Any], List[str]]:
    """Extract Lightroom develop settings from a legacy .lrtemplate Lua-table file."""
    crs_vals: Dict[str, Any] = {}
    skipped: List[str] = []

    title_match = re.search(r'title\s*=\s*"([^"]+)"', raw_text)
    preset_name = title_match.group(1) if title_match else ""

    # Parse numeric (including +/.25/scientific), boolean, and string scalar assignments
    for m in re.finditer(
        r'([A-Za-z0-9_]+)\s*=\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|true|false|"[^"]*")',
        raw_text,
    ):
        key, val_raw = m.group(1), m.group(2).strip()
        if val_raw.startswith('"') and val_raw.endswith('"'):
            crs_vals[key] = val_raw[1:-1]
        elif val_raw in ("true", "false"):
            crs_vals[key] = val_raw == "true"
        else:
            try:
                crs_vals[key] = float(val_raw)
            except ValueError:
                pass

    # Parse ToneCurve arrays: ToneCurvePV2012 = { 0, 0, 64, 54, ... },
    for m in re.finditer(
        r'(ToneCurvePV2012(?:Red|Green|Blue)?|ToneCurve(?:Red|Green|Blue)?)\s*=\s*\{([^\}]+)\}',
        raw_text,
        re.DOTALL,
    ):
        key = m.group(1)
        nums = [float(x) for x in re.findall(r'[+-]?(?:\d+\.?\d*|\.\d+)', m.group(2))]
        pts = [
            [int(round(_clamp(nums[i], 0, 255))), int(round(_clamp(nums[i + 1], 0, 255)))]
            for i in range(0, len(nums) - 1, 2)
        ]
        if len(pts) >= 2:
            crs_vals[key] = pts

    for prop_key in ("Clarity2012", "Clarity", "Dehaze", "Texture", "CameraProfile"):
        val = crs_vals.get(prop_key)
        if val is not None and (not isinstance(val, (int, float)) or abs(float(val)) > 0.5):
            if prop_key not in skipped:
                skipped.append(prop_key)

    return preset_name, crs_vals, skipped


def _num(vals: Dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in vals:
            try:
                return float(vals[k])
            except (TypeError, ValueError):
                continue
    return None


def parse_lightroom_preset(
    raw_input: str | bytes,
    filename: str = "preset.xmp",
    preserve_geometry: bool = True,
    current_state: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Parse an Adobe Lightroom .xmp or .lrtemplate preset into a FLüXiS EditState.

    Returns (edit_state, metadata) where metadata includes 'name', 'mapped_count',
    and 'skipped_features' for transparent feedback on proprietary Adobe settings.
    """
    raw_text = (
        decode_preset_bytes(raw_input, filename)
        if isinstance(raw_input, (bytes, bytearray))
        else raw_input.lstrip("\ufeff").replace("\x00", "")
    )
    base_name = filename.replace("\\", "/").split("/")[-1]
    if base_name.startswith("._"):
        raise ValueError(
            f"'{base_name}' is a macOS AppleDouble metadata file. Upload the preset without the '._' prefix."
        )

    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "dng":
        raise ValueError("Binary .dng files are not supported directly; export the preset as .xmp or .lrtemplate.")

    if ext == "lrtemplate" or ("value" in raw_text and "{" in raw_text and "<x:xmpmeta" not in raw_text and "<rdf:RDF" not in raw_text):
        parsed_name, raw_vals, skipped = _extract_lrtemplate_raw(raw_text)
    else:
        parsed_name, raw_vals, skipped = _extract_xmp_raw(raw_text)

    state = get_default_edit_state()
    if preserve_geometry and current_state and "geometry" in current_state:
        state["geometry"] = copy.deepcopy(current_state["geometry"])

    mapped = 0

    # --- Light (PV2012 + legacy PV2010 fallback) ---
    exp = _num(raw_vals, "Exposure2012", "Exposure")
    if exp is not None:
        state["light"]["exposure"] = round(_clamp(exp, -5.0, 5.0), 2)
        mapped += 1
    elif "Brightness" in raw_vals:
        br = _num(raw_vals, "Brightness")
        if br is not None:
            state["light"]["exposure"] = round(_clamp((br - 50.0) / 80.0, -2.0, 2.0), 2)
            mapped += 1

    con2012 = _num(raw_vals, "Contrast2012")
    con_leg = _num(raw_vals, "Contrast")
    if con2012 is not None:
        state["light"]["contrast"] = int(round(_clamp(con2012, -100, 100)))
        mapped += 1
    elif con_leg is not None:
        state["light"]["contrast"] = int(round(_clamp(con_leg - 25.0, -100, 100)))
        mapped += 1

    hi = _num(raw_vals, "Highlights2012")
    if hi is not None:
        state["light"]["highlights"] = int(round(_clamp(hi, -100, 100)))
        mapped += 1
    else:
        rec = _num(raw_vals, "HighlightRecovery", "Recovery")
        if rec is not None:
            state["light"]["highlights"] = int(round(_clamp(-rec, -100, 0)))
            mapped += 1

    sh = _num(raw_vals, "Shadows2012")
    if sh is not None:
        state["light"]["shadows"] = int(round(_clamp(sh, -100, 100)))
        mapped += 1
    else:
        fill = _num(raw_vals, "FillLight")
        if fill is not None:
            state["light"]["shadows"] = int(round(_clamp(fill, 0, 100)))
            mapped += 1

    wh = _num(raw_vals, "Whites2012")
    if wh is not None:
        state["light"]["whites"] = int(round(_clamp(wh, -100, 100)))
        mapped += 1

    bl = _num(raw_vals, "Blacks2012")
    if bl is not None:
        state["light"]["blacks"] = int(round(_clamp(bl, -100, 100)))
        mapped += 1
    else:
        leg_blk = _num(raw_vals, "Shadows")
        if leg_blk is not None:
            state["light"]["blacks"] = int(round(_clamp(-leg_blk * 1.5, -100, 0)))
            mapped += 1

    # --- Color & White Balance ---
    wb_mode = str(raw_vals.get("WhiteBalance", ""))
    inc_temp = _num(raw_vals, "IncrementalTemperature")
    abs_temp = _num(raw_vals, "Temperature")
    if inc_temp is not None:
        state["color"]["temperature"] = int(round(_clamp(inc_temp, -100, 100)))
        mapped += 1
    elif abs_temp is not None and wb_mode != "As Shot":
        state["color"]["temperature"] = int(round(_clamp((abs_temp - 5500.0) / 45.0, -100, 100)))
        mapped += 1

    inc_tint = _num(raw_vals, "IncrementalTint")
    abs_tint = _num(raw_vals, "Tint")
    if inc_tint is not None:
        state["color"]["tint"] = int(round(_clamp(inc_tint, -100, 100)))
        mapped += 1
    elif abs_tint is not None and wb_mode != "As Shot":
        state["color"]["tint"] = int(round(_clamp(abs_tint * 0.67, -100, 100)))
        mapped += 1

    vib = _num(raw_vals, "Vibrance")
    if vib is not None:
        state["color"]["vibrance"] = int(round(_clamp(vib, -100, 100)))
        mapped += 1

    sat = _num(raw_vals, "Saturation")
    if sat is not None:
        state["color"]["saturation"] = int(round(_clamp(sat, -100, 100)))
        mapped += 1

    if raw_vals.get("ConvertToGrayscale") in (True, "True", "true") or raw_vals.get("Treatment") == "Black & White":
        state["color"]["saturation"] = -100
        mapped += 1

    # --- 8-Band HSL Color Mixer ---
    for band in HSL_BANDS:
        dh = _num(raw_vals, f"HueAdjustment{band}")
        ds = _num(raw_vals, f"SaturationAdjustment{band}")
        dl = _num(raw_vals, f"LuminanceAdjustment{band}")
        if dh is not None:
            state["color"]["hsl"][band]["hue"] = int(round(_clamp(dh * 0.5, -50, 50)))
            mapped += 1
        if ds is not None:
            state["color"]["hsl"][band]["saturation"] = int(round(_clamp(ds, -100, 100)))
            mapped += 1
        if dl is not None:
            state["color"]["hsl"][band]["luminance"] = int(round(_clamp(dl, -100, 100)))
            mapped += 1

    # --- Camera Calibration gentle HSL approximation ---
    for band, h_key, s_key in (
        ("Red", "RedHue", "RedSaturation"),
        ("Green", "GreenHue", "GreenSaturation"),
        ("Blue", "BlueHue", "BlueSaturation"),
    ):
        ch_v = _num(raw_vals, h_key)
        cs_v = _num(raw_vals, s_key)
        if ch_v is not None and abs(ch_v) > 0.5:
            state["color"]["hsl"][band]["hue"] = int(round(_clamp(state["color"]["hsl"][band]["hue"] + ch_v * 0.35, -50, 50)))
            mapped += 1
        if cs_v is not None and abs(cs_v) > 0.5:
            state["color"]["hsl"][band]["saturation"] = int(round(_clamp(state["color"]["hsl"][band]["saturation"] + cs_v * 0.6, -100, 100)))
            mapped += 1

    # --- Tone Curves (Point Curve + Parametric Curve + Named Curve) ---
    has_explicit_rgb_curve = False
    for target_ch, keys in (
        ("rgb", ("ToneCurvePV2012", "ToneCurve")),
        ("red", ("ToneCurvePV2012Red", "ToneCurveRed")),
        ("green", ("ToneCurvePV2012Green", "ToneCurveGreen")),
        ("blue", ("ToneCurvePV2012Blue", "ToneCurveBlue")),
    ):
        for k in keys:
            pts = raw_vals.get(k)
            if isinstance(pts, list) and len(pts) >= 2:
                state["tone_curve"][target_ch] = pts
                state["tone_curve"]["preset"] = "Lightroom Curve"
                mapped += 1
                if target_ch == "rgb":
                    has_explicit_rgb_curve = True
                break

    if not has_explicit_rgb_curve:
        tc_name = str(raw_vals.get("ToneCurveName2012") or raw_vals.get("ToneCurveName") or "")
        if tc_name in CURVE_PRESETS and tc_name != "Linear":
            state["tone_curve"]["rgb"] = copy.deepcopy(CURVE_PRESETS[tc_name])
            state["tone_curve"]["preset"] = tc_name
            mapped += 1

    p_sh = _num(raw_vals, "ParametricShadows") or 0.0
    p_dk = _num(raw_vals, "ParametricDarks") or 0.0
    p_lt = _num(raw_vals, "ParametricLights") or 0.0
    p_hi = _num(raw_vals, "ParametricHighlights") or 0.0
    if any(abs(v) > 0.5 for v in (p_sh, p_dk, p_lt, p_hi)):
        # Fold parametric curve offsets onto a 5-point RGB curve
        pts = state["tone_curve"]["rgb"]
        if len(pts) == 5:
            pts[1][1] = int(round(_clamp(pts[1][1] + p_dk * 0.28 + p_sh * 0.18, 0, 255)))
            pts[2][1] = int(round(_clamp(pts[2][1] + (p_dk + p_lt) * 0.12, 0, 255)))
            pts[3][1] = int(round(_clamp(pts[3][1] + p_lt * 0.28 + p_hi * 0.18, 0, 255)))
            state["tone_curve"]["preset"] = "Lightroom Parametric"
        mapped += 1

    # --- 3-Way Color Grading / Split Toning ---
    cg_keys = [
        ("shadows", "ColorGradeShadowHue", "ColorGradeShadowSat", "ColorGradeShadowLum"),
        ("midtones", "ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum"),
        ("highlights", "ColorGradeHighlightHue", "ColorGradeHighlightSat", "ColorGradeHighlightLum"),
    ]
    used_cg = False
    for zone, hk, sk, lk in cg_keys:
        hv, sv, lv = _num(raw_vals, hk), _num(raw_vals, sk), _num(raw_vals, lk)
        if hv is not None:
            state["color_grading"][zone]["hue"] = int(round(hv)) % 360
            used_cg = True
            mapped += 1
        if sv is not None:
            state["color_grading"][zone]["saturation"] = int(round(_clamp(sv, 0, 100)))
            used_cg = True
            mapped += 1
        if lv is not None:
            state["color_grading"][zone]["luminance"] = int(round(_clamp(lv * 0.5, -50, 50)))
            used_cg = True
            mapped += 1

    if not used_cg:
        for zone, hk, sk in (
            ("shadows", "SplitToningShadowHue", "SplitToningShadowSaturation"),
            ("highlights", "SplitToningHighlightHue", "SplitToningHighlightSaturation"),
        ):
            hv, sv = _num(raw_vals, hk), _num(raw_vals, sk)
            if hv is not None:
                state["color_grading"][zone]["hue"] = int(round(hv)) % 360
                mapped += 1
            if sv is not None:
                state["color_grading"][zone]["saturation"] = int(round(_clamp(sv, 0, 100)))
                mapped += 1

    blend = _num(raw_vals, "ColorGradeBlending")
    if blend is not None:
        state["color_grading"]["blending"] = int(round(_clamp(blend, 0, 100)))
        mapped += 1
    bal = _num(raw_vals, "ColorGradeBalance", "SplitToningBalance")
    if bal is not None:
        state["color_grading"]["balance"] = int(round(_clamp(bal, -100, 100)))
        mapped += 1

    # --- Detail & Optics ---
    sharp = _num(raw_vals, "Sharpness")
    if sharp is not None:
        state["detail"]["sharpen_amount"] = int(round(_clamp(sharp, 0, 150)))
        mapped += 1
    srad = _num(raw_vals, "SharpenRadius")
    if srad is not None:
        state["detail"]["sharpen_radius"] = round(_clamp(srad, 0.5, 3.0), 1)
        mapped += 1
    denoise = _num(raw_vals, "LuminanceSmoothing")
    if denoise is not None:
        state["detail"]["denoise"] = int(round(_clamp(denoise, 0, 100)))
        mapped += 1
    v_amt = _num(raw_vals, "PostCropVignetteAmount", "VignetteAmount")
    if v_amt is not None:
        state["detail"]["vignette_amount"] = int(round(_clamp(v_amt, -100, 100)))
        mapped += 1
    v_mid = _num(raw_vals, "PostCropVignetteMidpoint", "VignetteMidpoint")
    if v_mid is not None:
        state["detail"]["vignette_midpoint"] = int(round(_clamp(v_mid, 0, 100)))
        mapped += 1
    v_rnd = _num(raw_vals, "PostCropVignetteRoundness")
    if v_rnd is not None:
        state["detail"]["vignette_roundness"] = int(round(_clamp(v_rnd, -100, 100)))
        mapped += 1
    g_amt = _num(raw_vals, "GrainAmount")
    if g_amt is not None:
        state["detail"]["grain_amount"] = int(round(_clamp(g_amt, 0, 100)))
        mapped += 1
    g_sz = _num(raw_vals, "GrainSize")
    if g_sz is not None:
        state["detail"]["grain_size"] = round(_clamp(1.0 + (g_sz / 100.0) * 2.0, 1.0, 3.0), 1)
        mapped += 1

    for proprietary in ("Clarity2012", "Clarity", "Texture", "Dehaze"):
        val = _num(raw_vals, proprietary)
        if val is not None and abs(val) > 0.5 and proprietary not in skipped:
            skipped.append(proprietary)

    fallback_name = base_name.rsplit(".", 1)[0] if "." in base_name else base_name
    meta = {
        "name": parsed_name or fallback_name or "Imported Preset",
        "mapped_count": mapped,
        "skipped_features": skipped,
    }
    return state, meta


