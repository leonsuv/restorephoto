"""Stage 1 (CPU): Auto-border crop, color-state triage, adaptive de-JPEG, tonal mastering, and zero-crop padding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from restorephoto.color_math import (
    gray_srgb_to_oklab_L,
    linear_to_srgb,
    srgb_to_linear,
    srgb_u8_to_oklab,
)


@dataclass
class BorderCrop:
    top: int
    bottom: int
    left: int
    right: int
    orig_h: int
    orig_w: int

    @property
    def cropped_h(self) -> int:
        return self.orig_h - self.top - self.bottom

    @property
    def cropped_w(self) -> int:
        return self.orig_w - self.left - self.right

    @property
    def any_cropped(self) -> bool:
        return (self.top + self.bottom + self.left + self.right) > 0


@dataclass
class DitPadInfo:
    scaled_w: int
    scaled_h: int
    dit_w: int
    dit_h: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


@dataclass
class PrepResult:
    color_state: str
    residual_hue_summary: str
    jpeg_blockiness: float
    jpeg_grid_offset: tuple[int, int]
    halftone_score: float
    shadow_p05: float
    highlight_p995: float
    border: BorderCrop
    dit_pad: DitPadInfo
    clean_gray_path: Path
    mastered_gray_path: Path
    ref_padded_path: Path
    orig_cropped_rgb_path: Path

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
        return d


def _detect_single_edge_border(strip: np.ndarray, max_depth: int) -> int:
    """Detect uniform bright paper or dark scanner border depth along top edge of `strip` (depth x length).

    Requires high pixel uniformity along each border line, low tangential high-frequency texture,
    and a clear inward intensity jump into real image content so bright overcast skies or dark ground
    are never mistakenly cropped.
    """
    if max_depth < 2 or strip.shape[0] <= max_depth + 8:
        return 0

    rows = strip[: max_depth + 6].astype(np.float32)
    # Tangential local difference along the edge direction
    tangential_grad = np.mean(np.abs(np.diff(rows, axis=1)), axis=1)
    bright_frac = np.mean(rows >= 218.0, axis=1)
    dark_frac = np.mean(rows <= 28.0, axis=1)
    row_med = np.median(rows, axis=1)

    # Check bright paper border
    if bright_frac[0] >= 0.80 and tangential_grad[0] <= 7.5:
        last_border = -1
        for i in range(max_depth):
            if bright_frac[i] >= 0.78 and tangential_grad[i] <= 8.5 and row_med[i] >= 220.0:
                last_border = i
            else:
                break
        if last_border >= 0:
            # Verify there is genuine darker image content immediately inward
            interior_med = float(np.median(rows[last_border + 1 : min(rows.shape[0], last_border + 6)]))
            interior_bright = float(np.mean(rows[last_border + 1 : min(rows.shape[0], last_border + 6)] >= 218.0))
            if (row_med[last_border] - interior_med) >= 18.0 or interior_bright <= 0.58:
                return last_border + 1

    # Check dark scanner border
    if dark_frac[0] >= 0.85 and tangential_grad[0] <= 6.5:
        last_border = -1
        for i in range(max_depth):
            if dark_frac[i] >= 0.82 and tangential_grad[i] <= 7.5 and row_med[i] <= 26.0:
                last_border = i
            else:
                break
        if last_border >= 0:
            interior_med = float(np.median(rows[last_border + 1 : min(rows.shape[0], last_border + 6)]))
            if (interior_med - row_med[last_border]) >= 18.0:
                return last_border + 1

    return 0


def detect_border_crop(rgb_u8: np.ndarray, max_ratio: float = 0.06) -> BorderCrop:
    """Detect outer scan/paper borders on all 4 sides without touching sky or foreground."""
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)

    max_y = max(2, int(round(h * max_ratio)))
    max_x = max(2, int(round(w * max_ratio)))

    top = _detect_single_edge_border(gray, max_y)
    bottom = _detect_single_edge_border(gray[::-1, :], max_y)
    left = _detect_single_edge_border(gray.T, max_x)
    right = _detect_single_edge_border(gray[:, ::-1].T, max_x)

    # Safety guard: never crop more than 12% combined
    if (top + bottom) > int(0.12 * h):
        top = bottom = 0
    if (left + right) > int(0.12 * w):
        left = right = 0

    return BorderCrop(top=top, bottom=bottom, left=left, right=right, orig_h=h, orig_w=w)


def classify_color_state(rgb_u8: np.ndarray) -> tuple[str, str]:
    """Classify input into `grayscale`, `monochrome_tinted` (sepia/cast), or `faded_polychrome`."""
    L, a, b = srgb_u8_to_oklab(rgb_u8)
    chroma = np.hypot(a, b)
    mid = (L > 0.16) & (L < 0.90)
    if not np.any(mid):
        mid = np.ones_like(L, dtype=bool)

    c_mid = chroma[mid]
    p95_c = float(np.percentile(c_mid, 95))
    if p95_c < 0.012:
        return "grayscale", "none"

    a_mid = a[mid]
    b_mid = b[mid]
    # Eigenvalue analysis of centered (a, b) distribution
    pts = np.stack([a_mid - np.mean(a_mid), b_mid - np.mean(b_mid)], axis=0)
    cov = (pts @ pts.T) / max(pts.shape[1], 1)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eig_ratio = float(eigvals[1] / max(eigvals[0], 1e-9))

    # Check multi-quadrant polychrome presence (e.g. distinct cool blue/cyan AND warm tones)
    cool_frac = float(np.mean((b_mid < -0.018) & (c_mid > 0.020)))
    green_frac = float(np.mean((a_mid < -0.018) & (c_mid > 0.020)))
    warm_frac = float(np.mean((b_mid > 0.018) & (c_mid > 0.020)))
    active_quadrants = sum(x >= 0.025 for x in (cool_frac, green_frac, warm_frac))

    if active_quadrants < 2 or (eig_ratio < 0.15 and float(np.sqrt(eigvals[1])) < 0.008):
        return "monochrome_tinted", "sepia_or_uniform_cast_discarded"

    hints: list[str] = []
    if cool_frac >= 0.025:
        hints.append(f"cool_blue_regions({cool_frac:.1%})")
    if green_frac >= 0.025:
        hints.append(f"green_foliage_or_paint({green_frac:.1%})")
    if warm_frac >= 0.025:
        hints.append(f"warm_earth_or_skin({warm_frac:.1%})")
    return "faded_polychrome", ", ".join(hints)


def measure_jpeg_and_halftone(gray_f32: np.ndarray) -> tuple[float, tuple[int, int], float]:
    """Measure shift-invariant 8x8 JPEG blockiness (for cropped/WhatsApp double-JPEGs) and 2D-FFT halftone peaks."""
    h, w = gray_f32.shape
    dx = np.abs(gray_f32[:, 1:] - gray_f32[:, :-1])
    dy = np.abs(gray_f32[1:, :] - gray_f32[:-1, :])

    # Focus on smooth/moderate gradient areas so true object edges don't skew block estimation
    dx_smooth = np.minimum(dx, 0.08)
    dy_smooth = np.minimum(dy, 0.08)

    col_means = np.mean(dx_smooth, axis=0)
    row_means = np.mean(dy_smooth, axis=1)

    x_scores = [float(np.mean(col_means[ox::8])) for ox in range(min(8, len(col_means)))]
    y_scores = [float(np.mean(row_means[oy::8])) for oy in range(min(8, len(row_means)))]

    best_ox = int(np.argmax(x_scores))
    best_oy = int(np.argmax(y_scores))
    med_x = float(np.median(x_scores)) + 1e-6
    med_y = float(np.median(y_scores)) + 1e-6

    ratio_x = x_scores[best_ox] / med_x
    ratio_y = y_scores[best_oy] / med_y
    blockiness = max(0.0, 0.5 * (ratio_x + ratio_y) - 1.0)

    # Check off-axis periodic halftone peaks in central 512x512 crop
    ch = min(512, h)
    cw = min(512, w)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    patch = gray_f32[y0 : y0 + ch, x0 : x0 + cw] - float(np.mean(gray_f32[y0 : y0 + ch, x0 : x0 + cw]))
    win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(patch * win))))

    cy, cx = ch // 2, cw // 2
    yy, xx = np.ogrid[:ch, :cw]
    rad = np.hypot(yy - cy, xx - cx)
    # Exclude DC center AND horizontal/vertical axes (where 8x8 JPEG grid spikes live!)
    off_axis = (rad > min(ch, cw) * 0.12) & (rad < min(ch, cw) * 0.45) & (np.abs(yy - cy) > 6) & (np.abs(xx - cx) > 6)
    if np.any(off_axis):
        vals = spec[off_axis]
        p999 = float(np.percentile(vals, 99.95))
        med = float(np.median(vals))
        std = float(np.std(vals)) + 1e-6
        halftone_score = max(0.0, (p999 - med) / std - 5.5)
    else:
        halftone_score = 0.0

    return round(blockiness, 4), (best_ox, best_oy), round(halftone_score, 4)


def adaptive_dejpeg_luminance(
    gray_f32: np.ndarray,
    blockiness: float,
    grid_offset: tuple[int, int],
) -> np.ndarray:
    """Remove 8x8 JPEG block steps and mosquito noise on luminance while preserving pores, wood, and film grain."""
    out = gray_f32.astype(np.float32).copy()
    if blockiness < 0.025:
        return out

    ox, oy = grid_offset
    # 1. Sub-band boundary step relaxation strictly on low-contrast 8x8 seams
    strength = float(np.clip(blockiness * 2.2, 0.10, 0.42))
    step_thresh = float(np.clip(0.025 + 0.08 * blockiness, 0.025, 0.065))

    # Vertical seams between column c and c+1
    h, w = out.shape
    cols = np.arange(ox, w - 1, 8)
    cols = cols[(cols >= 1) & (cols < w - 2)]
    if len(cols) > 0:
        d_seam = out[:, cols + 1] - out[:, cols]
        d_left = out[:, cols] - out[:, cols - 1]
        d_right = out[:, cols + 2] - out[:, cols + 1]
        flat_interior = (np.abs(d_left) < step_thresh * 0.8) & (np.abs(d_right) < step_thresh * 0.8)
        small_step = np.abs(d_seam) < step_thresh
        mask = flat_interior & small_step
        corr = np.where(mask, strength * d_seam, 0.0).astype(np.float32)
        out[:, cols] += 0.5 * corr
        out[:, cols + 1] -= 0.5 * corr

    # Horizontal seams between row r and r+1
    rows = np.arange(oy, h - 1, 8)
    rows = rows[(rows >= 1) & (rows < h - 2)]
    if len(rows) > 0:
        d_seam = out[rows + 1, :] - out[rows, :]
        d_up = out[rows, :] - out[rows - 1, :]
        d_dn = out[rows + 2, :] - out[rows + 1, :]
        flat_interior = (np.abs(d_up) < step_thresh * 0.8) & (np.abs(d_dn) < step_thresh * 0.8)
        small_step = np.abs(d_seam) < step_thresh
        mask = flat_interior & small_step
        corr = np.where(mask, strength * d_seam, 0.0).astype(np.float32)
        out[rows, :] += 0.5 * corr
        out[rows + 1, :] -= 0.5 * corr

    # 2. Edge-preserving micro-mosquito cleanup proportional to measured blockiness,
    #    blended so fine texture (pores, eyelashes, grain) stays intact.
    sigma_color = float(np.clip(0.018 + 0.045 * blockiness, 0.018, 0.040))
    bilateral = cv2.bilateralFilter(out, d=5, sigmaColor=sigma_color, sigmaSpace=2.0)
    # Only apply mosquito smoothing near high-gradient edges or low-variance flat blocks, keeping mid-texture crisp
    gx = cv2.Sobel(out, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(out, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)
    edge_halo_zone = cv2.dilate((edge_mag > 0.16).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    edge_halo_zone = cv2.GaussianBlur(edge_halo_zone, (5, 5), 1.0) * (edge_mag < 0.12).astype(np.float32)
    blend_w = np.clip(0.25 + 0.45 * edge_halo_zone, 0.0, 0.65) * float(np.clip(blockiness * 3.0, 0.25, 0.85))

    cleaned = out * (1.0 - blend_w) + bilateral * blend_w
    return np.clip(cleaned, 0.0, 1.0).astype(np.float32)


def master_luminance_for_gamut(clean_srgb_gray: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Anchor milky shadows gently at p0.5 and roll off blown highlights (L > 0.87) with micro-contrast preservation."""
    L = np.clip(clean_srgb_gray.astype(np.float32), 0.0, 1.0)
    p05 = float(np.percentile(L, 0.5))
    p995 = float(np.percentile(L, 99.5))

    # 1. Gentle black-point anchor (never crushes dark detail, lifts no more than 0.065)
    black_anchor = min(max(p05 - 0.018, 0.0), 0.065)
    if black_anchor > 0.002:
        # Smooth toe anchor that fades out smoothly by L = 0.55 so midtones/faces don't shift starkly
        toe_weight = np.clip(1.0 - L / 0.55, 0.0, 1.0) ** 1.5
        L_anchored = np.clip(L - black_anchor * toe_weight, 0.0, 1.0)
    else:
        L_anchored = L.copy()

    # 2. C1-continuous highlight shoulder roll-off above knee = 0.865 -> asymptote ~0.928
    #    At sRGB ~0.925 (236/255), snow still looks crisp bright white while pale daylight sky blue
    #    (e.g. RGB [214, 234, 251]) fits physically inside the sRGB gamut cube without white-clipping!
    knee = np.float32(0.865)
    headroom = np.float32(0.063)  # 0.865 + 0.063 = 0.928 max base
    over = np.maximum(L_anchored - knee, np.float32(0.0))
    rolled = np.where(
        L_anchored > knee,
        knee + headroom * np.tanh(over / np.float32(0.085)),
        L_anchored,
    ).astype(np.float32)

    # Preserve local micro-detail (clouds, fence pickets, snow texture) inside rolled highlights
    hi_mask = np.clip((L_anchored - knee) / np.float32(0.135), 0.0, 1.0)
    local_detail = L_anchored - cv2.GaussianBlur(L_anchored, (0, 0), 2.5)
    mastered = np.clip(rolled + np.float32(0.65) * hi_mask * local_detail, 0.0, 0.948).astype(np.float32)

    return mastered, round(p05, 4), round(p995, 4)


def build_zero_crop_dit_reference(
    mastered_gray_f32: np.ndarray,
    target_pixels: int = 360_000,
    multiple: int = 16,
) -> tuple[np.ndarray, DitPadInfo]:
    """Scale aspect-preserving to ~1.0 MP with INTER_AREA and reflect-pad to exact multiples of 16."""
    h, w = mastered_gray_f32.shape
    scale = float(np.sqrt(target_pixels / max(h * w, 1)))
    # Don't upscale tiny images unnecessarily past 1.25x for the 1MP chroma pass
    scale = min(scale, 1.25)

    scaled_w = max(multiple, int(round(w * scale)))
    scaled_h = max(multiple, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(mastered_gray_f32, (scaled_w, scaled_h), interpolation=interp)

    dit_w = ((scaled_w + multiple - 1) // multiple) * multiple
    dit_h = ((scaled_h + multiple - 1) // multiple) * multiple

    pad_w = dit_w - scaled_w
    pad_h = dit_h - scaled_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_REFLECT_101,
    )
    padded_u8 = np.clip(np.round(padded * 255.0), 0, 255).astype(np.uint8)
    padded_rgb = np.stack([padded_u8, padded_u8, padded_u8], axis=-1)

    info = DitPadInfo(
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        dit_w=dit_w,
        dit_h=dit_h,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )
    return padded_rgb, info


def strip_dit_padding_and_resize(
    gen_rgb_u8: np.ndarray,
    pad: DitPadInfo,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Strip exact reflect-pad border from sd-cli output and resize bicubically to full L_clean crop resolution."""
    h, w = gen_rgb_u8.shape[:2]
    if (w, h) != (pad.dit_w, pad.dit_h):
        gen_rgb_u8 = cv2.resize(gen_rgb_u8, (pad.dit_w, pad.dit_h), interpolation=cv2.INTER_CUBIC)

    y1 = pad.pad_top
    y2 = pad.dit_h - pad.pad_bottom
    x1 = pad.pad_left
    x2 = pad.dit_w - pad.pad_right
    unpadded = gen_rgb_u8[y1:y2, x1:x2]

    if (unpadded.shape[1], unpadded.shape[0]) != (target_w, target_h):
        return cv2.resize(unpadded, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return unpadded


def reattach_cleaned_border(
    restored_cropped_rgb_u8: np.ndarray,
    orig_full_rgb_u8: np.ndarray,
    border: BorderCrop,
    scale: int = 1,
) -> np.ndarray:
    """Optionally re-attach desaturated neutral scan/paper border when `--keep-border` is passed."""
    if not border.any_cropped:
        return restored_cropped_rgb_u8

    full_gray = cv2.cvtColor(orig_full_rgb_u8, cv2.COLOR_RGB2GRAY)
    if scale > 1:
        full_gray = cv2.resize(
            full_gray,
            (border.orig_w * scale, border.orig_h * scale),
            interpolation=cv2.INTER_CUBIC,
        )
    canvas = np.stack([full_gray, full_gray, full_gray], axis=-1)
    y1 = border.top * scale
    y2 = (border.orig_h - border.bottom) * scale
    x1 = border.left * scale
    x2 = (border.orig_w - border.right) * scale
    canvas[y1:y2, x1:x2] = restored_cropped_rgb_u8
    return canvas


def run_stage1_prep(input_path: Path, work_dir: Path, target_pixels: int = 360_000) -> PrepResult:
    """Execute Stage 1 end-to-end on CPU and persist lossless 16-bit / 8-bit PNG artifacts."""
    work_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode input image: {input_path}")
    rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    border = detect_border_crop(rgb_full)
    y1 = border.top
    y2 = border.orig_h - border.bottom
    x1 = border.left
    x2 = border.orig_w - border.right
    rgb_cropped = rgb_full[y1:y2, x1:x2]

    color_state, residual_hints = classify_color_state(rgb_cropped)

    # True perceptual luminance discarding sepia/yellow tint
    rgb_lin = srgb_to_linear(rgb_cropped.astype(np.float32) / 255.0)
    lum_lin = (
        np.float32(0.2126) * rgb_lin[..., 0]
        + np.float32(0.7152) * rgb_lin[..., 1]
        + np.float32(0.0722) * rgb_lin[..., 2]
    )
    gray_srgb = linear_to_srgb(lum_lin)

    blockiness, offset, halftone_score = measure_jpeg_and_halftone(gray_srgb)
    clean_gray = adaptive_dejpeg_luminance(gray_srgb, blockiness=blockiness, grid_offset=offset)
    mastered_gray, p05, p995 = master_luminance_for_gamut(clean_gray)

    padded_ref_rgb, pad_info = build_zero_crop_dit_reference(mastered_gray, target_pixels=target_pixels)

    clean_path = work_dir / "L_clean_16bit.png"
    mastered_path = work_dir / "L_mastered_16bit.png"
    ref_padded_path = work_dir / "ref_padded.png"
    orig_cropped_path = work_dir / "orig_cropped.png"

    cv2.imwrite(str(clean_path), np.clip(np.round(clean_gray * 65535.0), 0, 65535).astype(np.uint16))
    cv2.imwrite(str(mastered_path), np.clip(np.round(mastered_gray * 65535.0), 0, 65535).astype(np.uint16))
    cv2.imwrite(str(ref_padded_path), cv2.cvtColor(padded_ref_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(orig_cropped_path), cv2.cvtColor(rgb_cropped, cv2.COLOR_RGB2BGR))

    # Sanity-touch gray_srgb_to_oklab_L to ensure import stays active
    _ = gray_srgb_to_oklab_L(mastered_gray[:2, :2])

    return PrepResult(
        color_state=color_state,
        residual_hue_summary=residual_hints,
        jpeg_blockiness=blockiness,
        jpeg_grid_offset=offset,
        halftone_score=halftone_score,
        shadow_p05=p05,
        highlight_p995=p995,
        border=border,
        dit_pad=pad_info,
        clean_gray_path=clean_path,
        mastered_gray_path=mastered_path,
        ref_padded_path=ref_padded_path,
        orig_cropped_rgb_path=orig_cropped_path,
    )
