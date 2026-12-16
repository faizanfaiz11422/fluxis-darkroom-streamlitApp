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


def ensure_rgb_float32(arr: np.ndarray) -> FloatImage:
    """Normalize any image array into a contiguous float32 RGB array of shape (H, W, 3) in [0.0, 1.0]."""
    data = np.asarray(arr)
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=2)
    elif data.ndim == 3:
        if data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        elif data.shape[2] >= 4:
            data = data[:, :, :3]
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {data.shape}.")

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        out = data.astype(np.float32) / max(max_val, 1.0)
    else:
        out = data.astype(np.float32, copy=False)
        if out.size > 0 and float(np.nanmax(out)) > 1.0 + 1e-3:
            out = out / 255.0

    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def float32_to_uint8(arr: np.ndarray) -> UInt8Image:
    """Convert an RGB float32 [0, 1] or integer array into contiguous uint8 (H, W, 3)."""
    data = np.asarray(arr)
    if data.dtype == np.uint8 and data.ndim == 3 and data.shape[2] == 3:
        return np.ascontiguousarray(data)
    flt = ensure_rgb_float32(data)
    return np.ascontiguousarray(np.clip(np.rint(flt * 255.0), 0.0, 255.0).astype(np.uint8))


def decode_image_float32(image_bytes: bytes) -> FloatImage:
    """Decode raw image bytes with EXIF orientation into a full-resolution float32 (H, W, 3) array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        uint8_arr = np.asarray(rgb, dtype=np.uint8)
        return np.ascontiguousarray(uint8_arr.astype(np.float32) / 255.0, dtype=np.float32)


def decode_image_bytes(image_bytes: bytes) -> UInt8Image:
    """Decode raw uploaded image bytes into an RGB uint8 NumPy array with EXIF orientation applied."""
    return float32_to_uint8(decode_image_float32(image_bytes))


def create_proxy_image(rgb_image: UInt8Image, max_edge: int = 1280) -> UInt8Image:
    """Downscale an RGB image so its longest edge does not exceed max_edge."""
    h, w = rgb_image.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return rgb_image
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def build_curve_lut(points: Sequence[Sequence[int | float]], lut_size: int = 256) -> NDArray[np.float32]:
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


def _is_identity_curve(points: Sequence[Sequence[int | float]]) -> bool:
    """Return True if all control points sit directly on the y = x identity diagonal."""
    if not points:
        return True
    return all(len(pt) >= 2 and abs(float(pt[0]) - float(pt[1])) < 1e-3 for pt in points)


def _compute_luminance(img: FloatImage) -> FloatImage:
    """Compute Rec.709 relative luminance as a strictly 2D (H, W) float32 array in [0, 1]."""
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    lum_2d = np.squeeze(lum)
    if lum_2d.ndim != 2:
        lum_2d = lum.reshape(img.shape[0], img.shape[1])
    return np.clip(lum_2d, 0.0, 1.0).astype(np.float32)


def apply_geometry(img: np.ndarray, geom: Dict[str, Any]) -> FloatImage:
    """Apply 90-degree rotation, flips, fine straightening, and aspect crop on float32 (H, W, 3)."""
    out = ensure_rgb_float32(img)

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
        if w > 1 and h > 1:
            center = (w / 2.0, h / 2.0)
            rad = np.deg2rad(abs(straighten))
            cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
            scale_x = (w * cos_a + h * sin_a) / float(w)
            scale_y = (h * cos_a + w * sin_a) / float(h)
            zoom = max(scale_x, scale_y)
            mat = cv2.getRotationMatrix2D(center, -straighten, zoom)
            out = cv2.warpAffine(
                np.ascontiguousarray(out, dtype=np.float32),
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )

    ratio_key = str(geom.get("crop_ratio", "Original"))
    ratio = CROP_RATIOS.get(ratio_key)
    if ratio is not None:
        rw, rh = ratio
        h, w = out.shape[:2]
        target_aspect = rw / float(max(rh, 1))
        current_aspect = w / float(max(h, 1))
        if current_aspect > target_aspect:
            new_w = max(1, int(round(h * target_aspect)))
            x0 = max(0, (w - new_w) // 2)
            out = out[:, x0 : x0 + new_w]
        elif current_aspect < target_aspect:
            new_h = max(1, int(round(w / target_aspect)))
            y0 = max(0, (h - new_h) // 2)
            out = out[y0 : y0 + new_h, :]

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def _apply_light(img: FloatImage, light: Dict[str, Any]) -> FloatImage:
    """Apply Exposure, Gamma, Blacks/Whites, Highlights/Shadows, and Contrast cleanly in float32."""
    out = ensure_rgb_float32(img)

    # 1. Exposure in EV stops with smooth filmic highlight shoulder
    ev = float(light.get("exposure", 0.0))
    if abs(ev) > 1e-4:
        gain = float(2.0 ** ev)
        scaled = out * gain
        if gain > 1.0:
            over = np.maximum(scaled - 0.85, 0.0)
            out = np.where(scaled > 0.85, 0.85 + over / (1.0 + over * 1.4), scaled)
        else:
            out = scaled
        out = np.clip(out, 0.0, 1.0).astype(np.float32)

    # 2. Gamma
    gamma = float(light.get("gamma", 1.0))
    if abs(gamma - 1.0) > 1e-3:
        inv_gamma = float(1.0 / np.clip(gamma, 0.15, 4.0))
        out = np.power(np.clip(out, 0.0, 1.0), inv_gamma, dtype=np.float32)

    # 3. Whites & Blacks (endpoint stretch)
    whites = float(light.get("whites", 0.0)) / 100.0
    blacks = float(light.get("blacks", 0.0)) / 100.0
    if abs(whites) > 1e-4 or abs(blacks) > 1e-4:
        black_pt = -blacks * 0.14
        white_pt = 1.0 - whites * 0.16
        denom = max(white_pt - black_pt, 0.1)
        out = np.clip((out - black_pt) / denom, 0.0, 1.0).astype(np.float32)

    # 4. Shadows lift & Highlights recovery via strictly 2D (H, W) luminance masks
    shadows = float(light.get("shadows", 0.0)) / 100.0
    highlights = float(light.get("highlights", 0.0)) / 100.0
    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        lum = _compute_luminance(out)  # (H, W)
        shadow_mask = np.power(np.clip(1.0 - lum, 0.0, 1.0), 2.2, dtype=np.float32)
        highlight_mask = np.power(np.clip(lum, 0.0, 1.0), 2.2, dtype=np.float32)

        delta = (shadows * 0.42 * shadow_mask + highlights * 0.42 * highlight_mask).astype(np.float32)
        lum_safe = np.maximum(lum, 1e-4).astype(np.float32)
        ratio = np.clip((lum + delta) / lum_safe, 0.0, 4.0).astype(np.float32)

        near_black = lum < 0.02  # (H, W)
        blend_ratio = np.where(near_black, 1.0, ratio).astype(np.float32)  # (H, W)
        shadow_lift = np.where(near_black, delta, 0.0).astype(np.float32)  # (H, W)
        out = np.clip(
            out * blend_ratio[:, :, None] + shadow_lift[:, :, None],
            0.0,
            1.0,
        ).astype(np.float32)

    # 5. Contrast around mid-gray pivot (0.5)
    contrast = float(light.get("contrast", 0.0)) / 100.0
    if abs(contrast) > 1e-4:
        factor = 1.0 + contrast * 0.65 if contrast >= 0 else 1.0 / max(1.0 - contrast * 0.85, 0.1)
        out = np.clip((out - 0.5) * factor + 0.5, 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(out, dtype=np.float32)


def _apply_tone_curve(img: FloatImage, curve_cfg: Dict[str, Any]) -> FloatImage:
    """Apply smooth PCHIP Tone Curve LUTs for Master RGB and individual R, G, B channels."""
    out = ensure_rgb_float32(img).copy()
    lut_size = 1024
    max_idx = lut_size - 1

    rgb_pts = curve_cfg.get("rgb", [[0, 0], [255, 255]])
    if not _is_identity_curve(rgb_pts):
        master_lut = build_curve_lut(rgb_pts, lut_size=lut_size)
        idx = np.clip(np.rint(out * max_idx).astype(np.int32), 0, max_idx)
        out = master_lut[idx]

    for ch_idx, key in enumerate(("red", "green", "blue")):
        pts = curve_cfg.get(key, [[0, 0], [255, 255]])
        if not _is_identity_curve(pts):
            ch_lut = build_curve_lut(pts, lut_size=lut_size)
            idx = np.clip(np.rint(out[:, :, ch_idx] * max_idx).astype(np.int32), 0, max_idx)
            out[:, :, ch_idx] = ch_lut[idx]

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def _apply_white_balance_and_saturation(img: FloatImage, color: Dict[str, Any]) -> FloatImage:
    """Apply White Balance (Temperature & Tint), Vibrance, and Saturation."""
    out = ensure_rgb_float32(img).copy()

    temp = float(color.get("temperature", 0.0)) / 100.0
    tint = float(color.get("tint", 0.0)) / 100.0
    if abs(temp) > 1e-4 or abs(tint) > 1e-4:
        r_mult = 1.0 + temp * 0.24 + tint * 0.08
        g_mult = 1.0 - tint * 0.16
        b_mult = 1.0 - temp * 0.24 + tint * 0.08
        gains = np.array([r_mult, g_mult, b_mult], dtype=np.float32)
        lum_norm = float(0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2])
        gains = gains / max(lum_norm, 1e-4)
        out = np.clip(out * gains[None, None, :], 0.0, 1.0).astype(np.float32)

    vibrance = float(color.get("vibrance", 0.0)) / 100.0
    saturation = float(color.get("saturation", 0.0)) / 100.0
    if abs(vibrance) > 1e-4 or abs(saturation) > 1e-4:
        lum = _compute_luminance(out)  # (H, W)
        max_c = np.max(out, axis=2)    # (H, W)
        min_c = np.min(out, axis=2)    # (H, W)
        safe_max = np.maximum(max_c, 1e-5)
        sat_est = np.where(max_c > 1e-5, (max_c - min_c) / safe_max, 0.0).astype(np.float32)

        r, g, b = out[:, :, 0], out[:, :, 1], out[:, :, 2]
        skin_mask = (
            np.clip((r - b) * 1.8, 0.0, 1.0)
            * np.clip(1.0 - np.abs(g - (r + b) * 0.5) * 2.0, 0.3, 1.0)
        ).astype(np.float32)
        vib_weight = (1.0 - sat_est) * (1.0 - 0.45 * skin_mask if vibrance > 0 else 1.0)

        sat_scale = np.clip(1.0 + saturation + vibrance * vib_weight * 0.85, 0.0, 2.5).astype(np.float32)
        out = np.clip(
            lum[:, :, None] + (out - lum[:, :, None]) * sat_scale[:, :, None],
            0.0,
            1.0,
        ).astype(np.float32)

    return np.ascontiguousarray(out, dtype=np.float32)


def _apply_hsl_mixer(img: FloatImage, hsl_cfg: Dict[str, Dict[str, float]]) -> FloatImage:
    """Apply 8-band Color Mixer (Hue, Saturation, Luminance) using smooth angular weights."""
    has_changes = any(
        abs(float(hsl_cfg.get(b, {}).get("hue", 0))) > 0.1
        or abs(float(hsl_cfg.get(b, {}).get("saturation", 0))) > 0.1
        or abs(float(hsl_cfg.get(b, {}).get("luminance", 0))) > 0.1
        for b in HSL_BANDS
    )
    if not has_changes:
        return ensure_rgb_float32(img)

    rgb_in = ensure_rgb_float32(img)
    hsv = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2HSV)
    h_deg = hsv[:, :, 0]  # [0, 360) for float32 RGB2HSV
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    chroma_mask = np.clip((s - 0.03) / 0.12, 0.0, 1.0).astype(np.float32)
    hue_delta = np.zeros_like(h_deg, dtype=np.float32)
    sat_delta = np.zeros_like(s, dtype=np.float32)
    lum_delta = np.zeros_like(v, dtype=np.float32)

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
        weight = np.clip(1.0 - dist / band_width, 0.0, 1.0).astype(np.float32)
        weight = weight * weight * (3.0 - 2.0 * weight)

        hue_delta += weight * (dh * 0.36)
        sat_delta += weight * (ds / 100.0)
        lum_delta += weight * (dl / 100.0) * 0.45

    hsv[:, :, 0] = np.mod(h_deg + hue_delta * chroma_mask, 360.0)
    hsv[:, :, 1] = np.clip(s * (1.0 + sat_delta * chroma_mask), 0.0, 1.0)
    hsv[:, :, 2] = np.clip(v + lum_delta * chroma_mask * np.clip(v * 1.4, 0.15, 1.0), 0.0, 1.0)

    rgb_out = cv2.cvtColor(np.ascontiguousarray(hsv, dtype=np.float32), cv2.COLOR_HSV2RGB)
    return np.ascontiguousarray(np.clip(rgb_out, 0.0, 1.0), dtype=np.float32)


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
    return (arr - np.mean(arr)).astype(np.float32)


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
        return ensure_rgb_float32(img)

    out = ensure_rgb_float32(img).copy()
    lum = _compute_luminance(out)  # (H, W)
    balance = float(grading.get("balance", 0.0)) / 100.0
    blending = float(grading.get("blending", 50.0)) / 100.0
    pivot = float(np.clip(0.5 - balance * 0.22, 0.2, 0.8))
    width = max(0.25 + blending * 0.35, 1e-4)

    w_sh = np.clip((pivot - lum) / width + 0.5, 0.0, 1.0).astype(np.float32)
    w_hi = np.clip((lum - pivot) / width + 0.5, 0.0, 1.0).astype(np.float32)
    w_mid = np.clip(1.0 - np.abs(lum - pivot) / width, 0.0, 1.0).astype(np.float32)

    total = np.maximum(w_sh + w_mid + w_hi, 1e-4).astype(np.float32)
    w_sh = w_sh / total
    w_mid = w_mid / total
    w_hi = w_hi / total

    for mask, wheel in ((w_sh, sh), (w_mid, md), (w_hi, hi)):
        sat = float(wheel.get("saturation", 0.0)) / 100.0
        l_shift = float(wheel.get("luminance", 0.0)) / 100.0 * 0.20
        if sat > 1e-4:
            tint_vec = _hue_to_rgb_vec(float(wheel.get("hue", 0.0)))
            out += mask[:, :, None] * tint_vec[None, None, :] * float(sat * 0.28)
        if abs(l_shift) > 1e-4:
            out += mask[:, :, None] * float(l_shift)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def _apply_detail_and_optics(img: FloatImage, detail: Dict[str, Any]) -> FloatImage:
    """Apply Denoise, Sharpening, Vignette, and Film Grain on float32 (H, W, 3)."""
    out = ensure_rgb_float32(img)

    # 1. Denoise / Smoothing (edge-preserving bilateral filter)
    denoise = float(detail.get("denoise", 0.0))
    if denoise > 0.5:
        sigma_color = float(0.03 + (denoise / 100.0) * 0.14)
        sigma_space = float(2.0 + (denoise / 100.0) * 6.0)
        smoothed = cv2.bilateralFilter(
            np.ascontiguousarray(out, dtype=np.float32),
            d=5,
            sigmaColor=sigma_color,
            sigmaSpace=sigma_space,
        )
        alpha = float(np.clip(denoise / 100.0, 0.0, 1.0))
        out = np.clip(out * (1.0 - alpha) + smoothed * alpha, 0.0, 1.0).astype(np.float32)

    # 2. Sharpening (unsharp mask)
    sharpen_amt = float(detail.get("sharpen_amount", 0.0))
    if sharpen_amt > 0.5:
        radius = float(np.clip(detail.get("sharpen_radius", 1.2), 0.1, 10.0))
        blurred = cv2.GaussianBlur(
            np.ascontiguousarray(out, dtype=np.float32),
            (0, 0),
            sigmaX=radius,
            sigmaY=radius,
        )
        amount = float(sharpen_amt / 60.0)
        out = np.clip(out + (out - blurred) * amount, 0.0, 1.0).astype(np.float32)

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

        dist = (np.sqrt(x_scaled * x_scaled + y_scaled * y_scaled) / np.sqrt(2.0)).astype(np.float32)
        inner = float(np.clip(midpoint * 0.85, 0.05, 0.9))
        falloff = np.clip((dist - inner) / max(1.0 - inner, 0.15), 0.0, 1.4).astype(np.float32)
        falloff = (falloff * falloff).reshape(h, w)

        if vig_amt < 0:
            factor = np.clip(1.0 + vig_amt * falloff * 0.9, 0.0, 1.0).astype(np.float32)
            out = (out * factor[:, :, None]).astype(np.float32)
        else:
            out = np.clip(out + vig_amt * falloff[:, :, None] * 0.75, 0.0, 1.0).astype(np.float32)

    # 4. Film Grain (monochrome organic grain scaled by grain_size)
    grain_amt = float(detail.get("grain_amount", 0.0))
    if grain_amt > 0.5:
        h, w = out.shape[:2]
        grain_size = max(float(detail.get("grain_size", 1.4)), 0.5)
        rng = np.random.default_rng(42)
        gh = max(1, int(round(h / grain_size)))
        gw = max(1, int(round(w / grain_size)))
        noise_small = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_LINEAR)
        noise_2d = np.asarray(noise, dtype=np.float32).reshape(h, w)
        strength = float((grain_amt / 100.0) * 0.12)
        lum = _compute_luminance(out)  # (H, W)
        mid_weight = (1.0 - 0.55 * np.abs(lum - 0.5) * 2.0).astype(np.float32)
        grain_layer = (noise_2d * strength * mid_weight).astype(np.float32)
        out = np.clip(out + grain_layer[:, :, None], 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def apply_light_and_curves(
    arr: FloatImage,
    light_params: Dict[str, Any],
    curve_params: Dict[str, Any],
) -> FloatImage:
    """Stage 1: Pure vectorized Light + Tone Curve pass on float32 (H, W, 3)."""
    working = _apply_light(arr, light_params)
    return _apply_tone_curve(working, curve_params)


def apply_color_and_grading(
    arr: FloatImage,
    color_params: Dict[str, Any],
    grading_params: Dict[str, Any],
) -> FloatImage:
    """Stage 2: Pure vectorized White Balance, Saturation, HSL Mixer, and 3-Way Grading pass."""
    working = _apply_white_balance_and_saturation(arr, color_params)
    working = _apply_hsl_mixer(working, color_params.get("hsl", {}))
    return _apply_color_grading(working, grading_params)


def apply_detail_and_geometry(
    arr: FloatImage,
    detail_params: Dict[str, Any],
    geometry_params: Dict[str, Any],
) -> FloatImage:
    """Stage 3: Pure vectorized Geometry (rotate/flip/crop) followed by Detail & Optics pass."""
    working = apply_geometry(arr, geometry_params)
    return _apply_detail_and_optics(working, detail_params)


def process_image(rgb_image: np.ndarray, state: Dict[str, Any]) -> UInt8Image:
    """Execute the full non-destructive darkroom pipeline and return uint8 (H, W, 3)."""
    base = ensure_rgb_float32(rgb_image)
    stage1 = apply_light_and_curves(base, state.get("light", {}), state.get("tone_curve", {}))
    stage2 = apply_color_and_grading(stage1, state.get("color", {}), state.get("color_grading", {}))
    stage3 = apply_detail_and_geometry(stage2, state.get("detail", {}), state.get("geometry", {}))
    return float32_to_uint8(stage3)


def compute_histogram(rgb_image: np.ndarray, bins: int = 256) -> Dict[str, NDArray[np.float32]]:
    """Compute normalized R, G, B, and Rec.709 Luminance histograms for uint8 or float32 RGB arrays."""
    u8 = float32_to_uint8(rgb_image)
    safe_bins = max(int(bins), 256)

    r_hist = np.bincount(u8[:, :, 0].ravel(), minlength=safe_bins)[:safe_bins].astype(np.float32)
    g_hist = np.bincount(u8[:, :, 1].ravel(), minlength=safe_bins)[:safe_bins].astype(np.float32)
    b_hist = np.bincount(u8[:, :, 2].ravel(), minlength=safe_bins)[:safe_bins].astype(np.float32)

    lum = np.clip(
        np.rint(
            0.2126 * u8[:, :, 0].astype(np.float32)
            + 0.7152 * u8[:, :, 1].astype(np.float32)
            + 0.0722 * u8[:, :, 2].astype(np.float32)
        ),
        0,
        255,
    ).astype(np.uint8)
    l_hist = np.bincount(lum.ravel(), minlength=safe_bins)[:safe_bins].astype(np.float32)

    if safe_bins > 4:
        peak = max(
            float(np.percentile(r_hist[1:-1], 99.5)),
            float(np.percentile(g_hist[1:-1], 99.5)),
            float(np.percentile(b_hist[1:-1], 99.5)),
            float(np.percentile(l_hist[1:-1], 99.5)),
            1.0,
        )
    else:
        peak = 1.0

    return {
        "r": np.clip(r_hist / peak, 0.0, 1.0).astype(np.float32),
        "g": np.clip(g_hist / peak, 0.0, 1.0).astype(np.float32),
        "b": np.clip(b_hist / peak, 0.0, 1.0).astype(np.float32),
        "l": np.clip(l_hist / peak, 0.0, 1.0).astype(np.float32),
    }


def make_split_comparison(
    original_img: np.ndarray,
    edited_img: np.ndarray,
    state: Dict[str, Any],
    split_percent: float = 50.0,
) -> UInt8Image:
    """Create a split wipe uint8 image comparing geometry-matched Original (left) vs Edited (right)."""
    edited_u8 = float32_to_uint8(edited_img)
    orig_geom = float32_to_uint8(apply_geometry(original_img, state.get("geometry", {})))
    if orig_geom.shape != edited_u8.shape:
        orig_geom = cv2.resize(
            orig_geom,
            (edited_u8.shape[1], edited_u8.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    h, w = edited_u8.shape[:2]
    split_x = int(np.clip(round(w * (split_percent / 100.0)), 1, max(w - 1, 1)))

    composite = edited_u8.copy()
    composite[:, :split_x] = orig_geom[:, :split_x]
    line_start = max(0, split_x - 1)
    line_end = min(w, split_x + 1)
    composite[:, line_start:line_end] = np.array([229, 169, 60], dtype=np.uint8)
    return composite


def encode_export_image(
    rgb_image: np.ndarray,
    fmt: str = "JPEG",
    quality: int = 92,
) -> Tuple[bytes, str, str]:
    """Encode a float32 [0, 1] or uint8 RGB image into downloadable bytes, MIME type, and extension."""
    u8 = float32_to_uint8(rgb_image)
    pil_img = Image.fromarray(u8, mode="RGB")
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
