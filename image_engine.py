"""Vectorized non-destructive image processing pipeline for FLüXiS Darkroom."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from scipy.interpolate import PchipInterpolator

from presets import CROP_RATIOS, HSL_BAND_CENTERS_DEG, HSL_BANDS

FloatImage = NDArray[np.float32]
UInt8Image = NDArray[np.uint8]


def decode_image_bytes(image_bytes: bytes) -> UInt8Image:
    """Decode raw uploaded image bytes into an RGB uint8 NumPy array with EXIF orientation applied."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def create_proxy_image(rgb_image: UInt8Image, max_edge: int = 1280) -> UInt8Image:
    """Downscale an RGB image so its longest edge does not exceed max_edge for fast previews."""
    h, w = rgb_image.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return rgb_image
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def build_curve_lut(points: Sequence[Sequence[int]], lut_size: int = 256) -> NDArray[np.float32]:
    """Generate a smooth monotonic-preserving LUT in [0, 1] from control points in [0, 255]."""
    cleaned: List[Tuple[float, float]] = []
    for pt in points:
        if len(pt) >= 2:
            x = float(np.clip(pt[0], 0, 255))
            y = float(np.clip(pt[1], 0, 255))
            cleaned.append((x, y))

    if len(cleaned) < 2:
        return np.linspace(0.0, 1.0, lut_size, dtype=np.float32)

    cleaned.sort(key=lambda pair: pair[0])
    # Deduplicate strictly increasing X coordinates required by PchipInterpolator
    xs: List[float] = []
    ys: List[float] = []
    for x, y in cleaned:
        if not xs or x > xs[-1] + 1e-4:
            xs.append(x)
            ys.append(y)
        else:
            ys[-1] = y

    if xs[0] > 0.0:
        xs.insert(0, 0.0)
        ys.insert(0, ys[0])
    if xs[-1] < 255.0:
        xs.append(255.0)
        ys.append(ys[-1])

    grid = np.linspace(0.0, 255.0, lut_size, dtype=np.float64)
    if len(xs) >= 3:
        interp = PchipInterpolator(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
        mapped = interp(grid)
    else:
        mapped = np.interp(grid, xs, ys)

    return np.clip(mapped / 255.0, 0.0, 1.0).astype(np.float32)


def _apply_geometry(img: UInt8Image, geom: Dict[str, Any]) -> UInt8Image:
    """Apply 90-degree rotation, flips, aspect crop, and fine straightening."""
    out = img

    rot90 = int(geom.get("rotate_90", 0)) % 360
    if rot90 == 90:
        out = np.rot90(out, k=3)
    elif rot90 == 180:
        out = np.rot90(out, k=2)
    elif rot90 == 270:
        out = np.rot90(out, k=1)

    if geom.get("flip_h", False):
        out = np.fliplr(out)
    if geom.get("flip_v", False):
        out = np.flipud(out)

    straighten = float(geom.get("straighten", 0.0))
    if abs(straighten) > 0.05:
        h, w = out.shape[:2]
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, -straighten, 1.0)
        # Zoom slightly to avoid dark corner triangles during small straighten angles
        rad = np.deg2rad(abs(straighten))
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        if w > 0 and h > 0:
            scale_x = (w * cos_a + h * sin_a) / w
            scale_y = (h * cos_a + w * sin_a) / h
            zoom = max(scale_x, scale_y)
            mat = cv2.getRotationMatrix2D(center, -straighten, zoom)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    ratio_key = geom.get("crop_ratio", "Original")
    ratio = CROP_RATIOS.get(ratio_key)
    if ratio is not None:
        rw, rh = ratio
        h, w = out.shape[:2]
        target_aspect = rw / float(rh)
        current_aspect = w / float(h)
        if current_aspect > target_aspect:
            new_w = max(1, int(round(h * target_aspect)))
            x0 = (w - new_w) // 2
            out = out[:, x0 : x0 + new_w]
        elif current_aspect < target_aspect:
            new_h = max(1, int(round(w / target_aspect)))
            y0 = (h - new_h) // 2
            out = out[y0 : y0 + new_h, :]

    return np.ascontiguousarray(out)


def _compute_luminance(img: FloatImage) -> FloatImage:
    """Compute Rec.709 relative luminance for an RGB float32 image in [0, 1]."""
    return (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).astype(np.float32)


def _apply_light(img: FloatImage, light: Dict[str, Any]) -> FloatImage:
    """Apply Exposure, Gamma, Blacks/Whites, Highlights/Shadows, and Contrast."""
    out = img.copy()

    # 1. Exposure in EV stops with smooth highlight shoulder
    ev = float(light.get("exposure", 0.0))
    if abs(ev) > 1e-4:
        gain = float(2.0 ** ev)
        scaled = out * gain
        if gain > 1.0:
            # Soft filmic highlight compression above 0.85 to preserve bright detail
            over = np.maximum(scaled - 0.85, 0.0)
            out = np.where(scaled > 0.85, 0.85 + over / (1.0 + over * 1.4), scaled)
        else:
            out = scaled
        out = np.clip(out, 0.0, 1.0)

    # 2. Gamma
    gamma = float(light.get("gamma", 1.0))
    if abs(gamma - 1.0) > 1e-3:
        inv_gamma = 1.0 / np.clip(gamma, 0.15, 4.0)
        out = np.power(np.clip(out, 0.0, 1.0), inv_gamma, dtype=np.float32)

    # 3. Whites & Blacks (endpoint stretch)
    whites = float(light.get("whites", 0.0)) / 100.0
    blacks = float(light.get("blacks", 0.0)) / 100.0
    if abs(whites) > 1e-4 or abs(blacks) > 1e-4:
        black_pt = -blacks * 0.14
        white_pt = 1.0 - whites * 0.16
        denom = max(white_pt - black_pt, 0.1)
        out = np.clip((out - black_pt) / denom, 0.0, 1.0)

    # 4. Shadows lift & Highlights recovery via smooth luminance masks
    shadows = float(light.get("shadows", 0.0)) / 100.0
    highlights = float(light.get("highlights", 0.0)) / 100.0
    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        lum = _compute_luminance(out)
        shadow_mask = np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2)
        highlight_mask = np.power(np.clip(lum, 0.0, 1.0), 2.2)

        delta = shadows * 0.42 * shadow_mask + highlights * 0.42 * highlight_mask
        lum_safe = np.maximum(lum, 1e-4)
        ratio = np.clip((lum + delta) / lum_safe, 0.0, 4.0)
        # Preserve chroma proportionally while blending gently near pure black
        blend_ratio = np.where(lum < 0.02, 1.0, ratio)
        out = np.clip(out * blend_ratio[:, :, None] + np.where(lum < 0.02, delta[:, :, None], 0.0), 0.0, 1.0)

    # 5. Contrast around mid-gray pivot (0.5)
    contrast = float(light.get("contrast", 0.0)) / 100.0
    if abs(contrast) > 1e-4:
        factor = 1.0 + contrast * 0.65 if contrast >= 0 else 1.0 / (1.0 - contrast * 0.85)
        out = np.clip((out - 0.5) * factor + 0.5, 0.0, 1.0)

    return out


def _apply_white_balance_and_saturation(img: FloatImage, color: Dict[str, Any]) -> FloatImage:
    """Apply White Balance (Temperature & Tint), Vibrance, and Saturation."""
    out = img.copy()

    temp = float(color.get("temperature", 0.0)) / 100.0
    tint = float(color.get("tint", 0.0)) / 100.0
    if abs(temp) > 1e-4 or abs(tint) > 1e-4:
        r_mult = 1.0 + temp * 0.24 + tint * 0.08
        g_mult = 1.0 - tint * 0.16
        b_mult = 1.0 - temp * 0.24 + tint * 0.08
        gains = np.array([r_mult, g_mult, b_mult], dtype=np.float32)
        # Normalize gains by luminance energy so white balance does not shift exposure harshly
        lum_norm = 0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2]
        gains = gains / max(lum_norm, 1e-4)
        out = np.clip(out * gains[None, None, :], 0.0, 1.0)

    vibrance = float(color.get("vibrance", 0.0)) / 100.0
    saturation = float(color.get("saturation", 0.0)) / 100.0
    if abs(vibrance) > 1e-4 or abs(saturation) > 1e-4:
        lum = _compute_luminance(out)
        max_c = np.max(out, axis=2)
        min_c = np.min(out, axis=2)
        sat_est = np.where(max_c > 1e-5, (max_c - min_c) / (max_c + 1e-5), 0.0)

        # Skin-tone protection factor for positive vibrance (warm orange-red hues)
        r, g, b = out[:, :, 0], out[:, :, 1], out[:, :, 2]
        skin_mask = np.clip((r - b) * 1.8, 0.0, 1.0) * np.clip(1.0 - np.abs(g - (r + b) * 0.5) * 2.0, 0.3, 1.0)
        vib_weight = (1.0 - sat_est) * (1.0 - 0.45 * skin_mask if vibrance > 0 else 1.0)

        sat_scale = np.clip(1.0 + saturation + vibrance * vib_weight * 0.85, 0.0, 2.5)
        out = np.clip(lum[:, :, None] + (out - lum[:, :, None]) * sat_scale[:, :, None], 0.0, 1.0)

    return out


def _apply_hsl_mixer(img: FloatImage, hsl_cfg: Dict[str, Dict[str, float]]) -> FloatImage:
    """Apply 8-band Color Mixer (Hue, Saturation, Luminance) using smooth angular weights."""
    has_changes = any(
        abs(float(hsl_cfg.get(b, {}).get("hue", 0))) > 0.1
        or abs(float(hsl_cfg.get(b, {}).get("saturation", 0))) > 0.1
        or abs(float(hsl_cfg.get(b, {}).get("luminance", 0))) > 0.1
        for b in HSL_BANDS
    )
    if not has_changes:
        return img

    hsv = cv2.cvtColor(np.clip(img, 0.0, 1.0), cv2.COLOR_RGB2HSV)
    h_deg = hsv[:, :, 0]  # In float32 RGB2HSV, OpenCV returns Hue in [0, 360)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Only modulate chromatic pixels to prevent neutral gray color noise
    chroma_mask = np.clip((s - 0.03) / 0.12, 0.0, 1.0)

    hue_delta = np.zeros_like(h_deg)
    sat_delta = np.zeros_like(s)
    lum_delta = np.zeros_like(v)

    band_width = 42.0
    for band in HSL_BANDS:
        vals = hsl_cfg.get(band, {})
        dh = float(vals.get("hue", 0.0))
        ds = float(vals.get("saturation", 0.0))
        dl = float(vals.get("luminance", 0.0))
        if abs(dh) < 0.1 and abs(ds) < 0.1 and abs(dl) < 0.1:
            continue

        center = HSL_BAND_CENTERS_DEG[band]
        dist = np.abs(((h_deg - center + 180.0) % 360.0) - 180.0)
        weight = np.clip(1.0 - dist / band_width, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)  # Smoothstep feathering

        hue_delta += weight * (dh * 0.36)      # ±50 -> ±18 deg shift
        sat_delta += weight * (ds / 100.0)
        lum_delta += weight * (dl / 100.0) * 0.45

    hsv[:, :, 0] = (h_deg + hue_delta * chroma_mask) % 360.0
    hsv[:, :, 1] = np.clip(s * (1.0 + sat_delta * chroma_mask), 0.0, 1.0)
    hsv[:, :, 2] = np.clip(v + lum_delta * chroma_mask * np.clip(v * 1.4, 0.15, 1.0), 0.0, 1.0)

    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def _apply_tone_curve(img: FloatImage, curve_cfg: Dict[str, Any]) -> FloatImage:
    """Apply smooth PCHIP Tone Curve LUTs for Master RGB and individual R, G, B channels."""
    out = img.copy()
    lut_size = 1024
    max_idx = lut_size - 1

    # Master RGB curve
    rgb_pts = curve_cfg.get("rgb", [[0, 0], [255, 255]])
    if rgb_pts != [[0, 0], [64, 64], [128, 128], [192, 192], [255, 255]]:
        master_lut = build_curve_lut(rgb_pts, lut_size=lut_size)
        idx = np.clip(np.round(out * max_idx).astype(np.int32), 0, max_idx)
        out = master_lut[idx]

    # Per-channel curves
    for ch_idx, key in enumerate(("red", "green", "blue")):
        pts = curve_cfg.get(key, [[0, 0], [255, 255]])
        if pts != [[0, 0], [64, 64], [128, 128], [192, 192], [255, 255]]:
            ch_lut = build_curve_lut(pts, lut_size=lut_size)
            idx = np.clip(np.round(out[:, :, ch_idx] * max_idx).astype(np.int32), 0, max_idx)
            out[:, :, ch_idx] = ch_lut[idx]

    return np.clip(out, 0.0, 1.0)


def _hue_to_rgb_vec(hue_deg: float) -> NDArray[np.float32]:
    """Convert a hue angle in [0, 360) to a normalized RGB tint vector centered around gray."""
    h = (hue_deg % 360.0) / 60.0
    x = 1.0 - abs(h % 2.0 - 1.0)
    if h < 1:
        rgb = (1.0, x, 0.0)
    elif h < 2:
        rgb = (x, 1.0, 0.0)
    elif h < 3:
        rgb = (0.0, 1.0, x)
    elif h < 4:
        rgb = (0.0, x, 1.0)
    elif h < 5:
        rgb = (x, 0.0, 1.0)
    else:
        rgb = (1.0, 0.0, x)
    arr = np.array(rgb, dtype=np.float32)
    return arr - np.mean(arr)


def _apply_color_grading(img: FloatImage, grading: Dict[str, Any]) -> FloatImage:
    """Apply 3-way color grading (Shadows, Midtones, Highlights) with blending and balance."""
    sh = grading.get("shadows", {})
    md = grading.get("midtones", {})
    hi = grading.get("highlights", {})

    active = any(
        float(w.get("saturation", 0)) > 0.1 or abs(float(w.get("luminance", 0))) > 0.1
        for w in (sh, md, hi)
    )
    if not active:
        return img

    lum = _compute_luminance(img)
    balance = float(grading.get("balance", 0.0)) / 100.0
    blending = float(grading.get("blending", 50.0)) / 100.0
    pivot = np.clip(0.5 - balance * 0.22, 0.2, 0.8)
    width = 0.25 + blending * 0.35

    w_sh = np.clip((pivot - lum) / width + 0.5, 0.0, 1.0)
    w_hi = np.clip((lum - pivot) / width + 0.5, 0.0, 1.0)
    w_mid = np.clip(1.0 - np.abs(lum - pivot) / width, 0.0, 1.0)

    total = np.maximum(w_sh + w_mid + w_hi, 1e-4)
    w_sh /= total
    w_mid /= total
    w_hi /= total

    out = img.copy()
    for mask, wheel in ((w_sh, sh), (w_mid, md), (w_hi, hi)):
        sat = float(wheel.get("saturation", 0.0)) / 100.0
        l_shift = float(wheel.get("luminance", 0.0)) / 100.0 * 0.20
        if sat > 1e-4:
            tint_vec = _hue_to_rgb_vec(float(wheel.get("hue", 0.0)))
            out += mask[:, :, None] * tint_vec[None, None, :] * (sat * 0.28)
        if abs(l_shift) > 1e-4:
            out += mask[:, :, None] * l_shift

    return np.clip(out, 0.0, 1.0)


def _apply_detail_and_optics(img: FloatImage, detail: Dict[str, Any]) -> FloatImage:
    """Apply Denoise, Sharpening, Vignette, and Film Grain."""
    out = img

    # 1. Denoise / Smoothing (edge-preserving bilateral filter)
    denoise = float(detail.get("denoise", 0.0))
    if denoise > 0.5:
        sigma_color = 0.03 + (denoise / 100.0) * 0.14
        sigma_space = 2.0 + (denoise / 100.0) * 6.0
        smoothed = cv2.bilateralFilter(out, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        alpha = np.clip(denoise / 100.0, 0.0, 1.0)
        out = np.clip(out * (1.0 - alpha) + smoothed * alpha, 0.0, 1.0)

    # 2. Sharpening (unsharp mask)
    sharpen_amt = float(detail.get("sharpen_amount", 0.0))
    if sharpen_amt > 0.5:
        radius = float(detail.get("sharpen_radius", 1.2))
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=radius, sigmaY=radius)
        amount = sharpen_amt / 60.0
        out = np.clip(out + (out - blurred) * amount, 0.0, 1.0)

    # 3. Vignette (amount, midpoint, roundness)
    vig_amt = float(detail.get("vignette_amount", 0.0)) / 100.0
    if abs(vig_amt) > 1e-4:
        h, w = out.shape[:2]
        midpoint = float(detail.get("vignette_midpoint", 50.0)) / 100.0
        roundness = float(detail.get("vignette_roundness", 0.0)) / 100.0

        y_norm = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

        aspect = w / float(max(h, 1))
        if roundness > 0:
            x_scaled = x_norm * (1.0 + roundness * (aspect - 1.0))
            y_scaled = y_norm
        else:
            x_scaled = x_norm
            y_scaled = y_norm * (1.0 + abs(roundness) * 0.35)

        dist = np.sqrt(x_scaled * x_scaled + y_scaled * y_scaled) / np.sqrt(2.0)
        inner = np.clip(midpoint * 0.85, 0.05, 0.9)
        falloff = np.clip((dist - inner) / max(1.0 - inner, 0.15), 0.0, 1.4)
        falloff = falloff * falloff

        if vig_amt < 0:
            factor = np.clip(1.0 + vig_amt * falloff * 0.9, 0.0, 1.0)
            out = out * factor[:, :, None]
        else:
            out = np.clip(out + vig_amt * falloff[:, :, None] * 0.75, 0.0, 1.0)

    # 4. Film Grain (monochrome organic grain scaled by grain_size)
    grain_amt = float(detail.get("grain_amount", 0.0))
    if grain_amt > 0.5:
        h, w = out.shape[:2]
        grain_size = float(detail.get("grain_size", 1.4))
        rng = np.random.default_rng(42)
        gh = max(1, int(round(h / grain_size)))
        gw = max(1, int(round(w / grain_size)))
        noise_small = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_LINEAR)
        strength = (grain_amt / 100.0) * 0.12
        # Film grain is naturally slightly stronger in midtones
        lum = _compute_luminance(out)
        mid_weight = 1.0 - 0.55 * np.abs(lum - 0.5) * 2.0
        out = np.clip(out + (noise * strength * mid_weight)[:, :, None], 0.0, 1.0)

    return out


def process_image(rgb_image: UInt8Image, state: Dict[str, Any]) -> UInt8Image:
    """Execute the full non-destructive darkroom pipeline on an RGB uint8 image."""
    geom_img = _apply_geometry(rgb_image, state.get("geometry", {}))
    working = geom_img.astype(np.float32) / 255.0

    working = _apply_light(working, state.get("light", {}))
    working = _apply_white_balance_and_saturation(working, state.get("color", {}))
    working = _apply_hsl_mixer(working, state.get("color", {}).get("hsl", {}))
    working = _apply_tone_curve(working, state.get("tone_curve", {}))
    working = _apply_color_grading(working, state.get("color_grading", {}))
    working = _apply_detail_and_optics(working, state.get("detail", {}))

    return np.clip(np.round(working * 255.0), 0, 255).astype(np.uint8)


def compute_histogram(rgb_image: UInt8Image, bins: int = 256) -> Dict[str, NDArray[np.float32]]:
    """Compute normalized R, G, B, and Rec.709 Luminance histograms for display."""
    r_hist = np.bincount(rgb_image[:, :, 0].ravel(), minlength=bins).astype(np.float32)
    g_hist = np.bincount(rgb_image[:, :, 1].ravel(), minlength=bins).astype(np.float32)
    b_hist = np.bincount(rgb_image[:, :, 2].ravel(), minlength=bins).astype(np.float32)

    lum = np.clip(
        np.round(
            0.2126 * rgb_image[:, :, 0]
            + 0.7152 * rgb_image[:, :, 1]
            + 0.0722 * rgb_image[:, :, 2]
        ),
        0,
        255,
    ).astype(np.uint8)
    l_hist = np.bincount(lum.ravel(), minlength=bins).astype(np.float32)

    peak = max(
        float(np.percentile(r_hist[1:-1], 99.5)) if bins > 4 else 1.0,
        float(np.percentile(g_hist[1:-1], 99.5)) if bins > 4 else 1.0,
        float(np.percentile(b_hist[1:-1], 99.5)) if bins > 4 else 1.0,
        float(np.percentile(l_hist[1:-1], 99.5)) if bins > 4 else 1.0,
        1.0,
    )

    return {
        "r": np.clip(r_hist / peak, 0.0, 1.0),
        "g": np.clip(g_hist / peak, 0.0, 1.0),
        "b": np.clip(b_hist / peak, 0.0, 1.0),
        "l": np.clip(l_hist / peak, 0.0, 1.0),
    }


def make_split_comparison(
    original_full: UInt8Image,
    edited: UInt8Image,
    state: Dict[str, Any],
    split_percent: float = 50.0,
) -> UInt8Image:
    """Create a split wipe image comparing geometry-matched Original (left) vs Edited (right)."""
    orig_geom = _apply_geometry(original_full, state.get("geometry", {}))
    if orig_geom.shape != edited.shape:
        orig_geom = cv2.resize(orig_geom, (edited.shape[1], edited.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = edited.shape[:2]
    split_x = int(np.clip(round(w * (split_percent / 100.0)), 1, max(w - 1, 1)))

    composite = edited.copy()
    composite[:, :split_x] = orig_geom[:, :split_x]
    # Crisp 2px darkroom divider line
    line_start = max(0, split_x - 1)
    line_end = min(w, split_x + 1)
    composite[:, line_start:line_end] = np.array([229, 169, 60], dtype=np.uint8)
    return composite


def encode_export_image(
    rgb_image: UInt8Image,
    fmt: str = "JPEG",
    quality: int = 92,
) -> Tuple[bytes, str, str]:
    """Encode an RGB uint8 image into downloadable bytes, MIME type, and file extension."""
    pil_img = Image.fromarray(rgb_image, mode="RGB")
    buf = io.BytesIO()
    fmt_upper = fmt.upper()

    if fmt_upper == "PNG":
        pil_img.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png", "png"
    if fmt_upper == "WEBP":
        pil_img.save(buf, format="WEBP", quality=int(quality), method=4)
        return buf.getvalue(), "image/webp", "webp"
    if fmt_upper == "TIFF":
        pil_img.save(buf, format="TIFF", compression="tiff_deflate")
        return buf.getvalue(), "image/tiff", "tiff"

    pil_img.save(buf, format="JPEG", quality=int(quality), subsampling=0)
    return buf.getvalue(), "image/jpeg", "jpg"
