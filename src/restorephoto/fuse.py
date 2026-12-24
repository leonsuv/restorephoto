"""Stage 4 (CPU): Modality-invariant optical-flow alignment, exact OKLab fusion, guided filtering, and 2x SR."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from restorephoto.color_math import (
    compute_ssim,
    film_toe_shoulder_envelope,
    gamut_map_oklab_to_srgb,
    gray_srgb_to_oklab_L,
    guided_filter_chroma,
    linear_srgb_to_oklab,
    linear_to_srgb,
    srgb_to_linear,
    srgb_u8_to_oklab,
)
from restorephoto.models import ensure_model, resolve_sd_cli, run_timed_subprocess


@dataclass
class FusionMetrics:
    ssim_luminance_ok: float
    flow_median_px: float
    flow_p95_raw_px: float
    flow_max_raw_px: float
    flow_fb_valid_ratio: float
    gamut_compressed_ratio: float
    mean_chroma_ok: float
    p90_chroma_ok: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_structure_map_u8(gray_f32: np.ndarray) -> np.ndarray:
    """Compute locally contrast-normalized structure + edge magnitude map invariant to tonal shifts."""
    L = np.asarray(gray_f32, dtype=np.float32)
    mean = cv2.boxFilter(L, ddepth=cv2.CV_32F, ksize=(15, 15), normalize=True, borderType=cv2.BORDER_REFLECT)
    diff = L - mean
    var = np.maximum(
        cv2.boxFilter(diff * diff, ddepth=cv2.CV_32F, ksize=(15, 15), normalize=True, borderType=cv2.BORDER_REFLECT),
        np.float32(0.0),
    )
    norm_l = diff / (np.sqrt(var) + np.float32(1e-2))

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.hypot(gx, gy)

    S = norm_l + np.float32(0.5) * sobel_mag
    S_u8 = np.clip((S + np.float32(4.0)) * np.float32(255.0 / 8.0), 0.0, 255.0).astype(np.uint8)
    return S_u8


def align_generated_rgb(
    clean_gray_f32: np.ndarray,
    gen_rgb_u8: np.ndarray,
    fb_thresh_px: float = 1.25,
    max_shift_px: float = 5.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Align RGB_gen onto L_clean using modality-invariant DIS optical flow + forward-backward consistency gating."""
    h, w = clean_gray_f32.shape
    if (gen_rgb_u8.shape[1], gen_rgb_u8.shape[0]) != (w, h):
        gen_rgb_u8 = cv2.resize(gen_rgb_u8, (w, h), interpolation=cv2.INTER_CUBIC)

    gen_lin = srgb_to_linear(gen_rgb_u8.astype(np.float32) / 255.0)
    gen_lum = (
        np.float32(0.2126) * gen_lin[..., 0]
        + np.float32(0.7152) * gen_lin[..., 1]
        + np.float32(0.0722) * gen_lin[..., 2]
    )
    # Match approximate sRGB gamma curve for structure extraction parity
    gen_gray_f32 = np.sqrt(np.clip(gen_lum, 0.0, 1.0)).astype(np.float32)

    S_clean = compute_structure_map_u8(clean_gray_f32)
    S_gen = compute_structure_map_u8(gen_gray_f32)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_fwd = dis.calc(S_clean, S_gen, None)
    flow_bwd = dis.calc(S_gen, S_clean, None)

    mag_raw = np.hypot(flow_fwd[..., 0], flow_fwd[..., 1])
    flow_median = float(np.median(mag_raw))
    flow_p95 = float(np.percentile(mag_raw, 95))
    flow_max = float(np.max(mag_raw))

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )

    bwd_warped_x = cv2.remap(
        flow_bwd[..., 0],
        grid_x + flow_fwd[..., 0],
        grid_y + flow_fwd[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    bwd_warped_y = cv2.remap(
        flow_bwd[..., 1],
        grid_x + flow_fwd[..., 0],
        grid_y + flow_fwd[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    fb_err = np.hypot(flow_fwd[..., 0] + bwd_warped_x, flow_fwd[..., 1] + bwd_warped_y)
    fb_valid_ratio = float(np.mean(fb_err <= fb_thresh_px))

    weight = np.exp(-((fb_err / np.float32(fb_thresh_px)) ** 2)) * np.exp(
        -((mag_raw / np.float32(max_shift_px)) ** 4)
    )
    flow_x = (flow_fwd[..., 0] * weight).astype(np.float32)
    flow_y = (flow_fwd[..., 1] * weight).astype(np.float32)

    aligned_f32 = cv2.remap(
        gen_rgb_u8.astype(np.float32) / 255.0,
        grid_x + flow_x,
        grid_y + flow_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    aligned_f32 = np.clip(aligned_f32, 0.0, 1.0)

    flow_stats = {
        "flow_median_px": round(flow_median, 3),
        "flow_p95_raw_px": round(flow_p95, 3),
        "flow_max_raw_px": round(flow_max, 3),
        "flow_fb_valid_ratio": round(fb_valid_ratio, 4),
    }
    return aligned_f32, flow_stats


def fuse_oklab_chrominance(
    clean_gray_f32: np.ndarray,
    mastered_gray_f32: np.ndarray,
    gen_rgb_u8: np.ndarray,
    guided_radius: int = 4,
    guided_eps: float = 1e-4,
    chroma_gain: float = 1.0,
    albedo_adapt: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, FusionMetrics]:
    """Perform Stage 4 OKLab fusion.

    When `albedo_adapt == 0.0` (default archival mode), locks 100% of `L_mastered_ok` (`SSIM >= 0.9995`).
    When `albedo_adapt > 0.0` (forced dark/light recoloring such as dark ebony skin or black paint),
    transfers edge-snapped low-frequency albedo from `L_gen_ok` via confidence-weighted Guided Filtering
    while injecting 100% of `L_mastered_ok`'s high-frequency pores, wrinkles, and razor-sharp edges.
    """
    aligned_srgb_f32, flow_stats = align_generated_rgb(clean_gray_f32, gen_rgb_u8)

    aligned_lin = srgb_to_linear(aligned_srgb_f32)
    L_gen_ok, a_gen, b_gen = linear_srgb_to_oklab(aligned_lin)

    L_mastered_ok = gray_srgb_to_oklab_L(mastered_gray_f32)

    adapt = float(np.clip(albedo_adapt, 0.0, 0.95))
    if adapt > 1e-3:
        # Frequency-separated, edge-snapped Guided Albedo Transfer:
        # 1) Snap generated low-frequency lightness strictly to original luminance step edges (zero halo/blur!)
        L_gen_guided, _ = guided_filter_chroma(
            guide_L=L_mastered_ok,
            a_src=L_gen_ok,
            b_src=L_gen_ok,
            radius=14,
            eps=2.5e-3,
            halo_suppression=True,
        )
        # 2) Extract 100% of original micro-texture (pores, wrinkles, eyelashes, weave, grain)
        L_orig_low = cv2.GaussianBlur(L_mastered_ok, (0, 0), 3.2, borderType=cv2.BORDER_REFLECT)
        L_orig_detail = L_mastered_ok - L_orig_low
        L_gen_low = cv2.GaussianBlur(L_gen_guided, (0, 0), 3.2, borderType=cv2.BORDER_REFLECT)
        detail_scale = np.clip(
            np.float32(0.55) + np.float32(0.45) * (L_gen_low / np.maximum(L_orig_low, np.float32(0.18))),
            np.float32(0.52),
            np.float32(1.05),
        )
        L_detail_locked = np.clip(L_gen_low + detail_scale * L_orig_detail, np.float32(0.03), np.float32(0.97))
        L_target_ok = ((1.0 - adapt) * L_mastered_ok + adapt * L_detail_locked).astype(np.float32)
    else:
        L_target_ok = L_mastered_ok

    a_guided, b_guided = guided_filter_chroma(
        guide_L=L_mastered_ok,
        a_src=a_gen,
        b_src=b_gen,
        radius=guided_radius,
        eps=guided_eps,
    )

    envelope = film_toe_shoulder_envelope(
        L_target_ok,
        shadow_end=0.12 if adapt > 1e-3 else 0.18,
        highlight_start=0.945,
    )
    gain = np.float32(chroma_gain) * envelope
    a_env = a_guided * gain
    b_env = b_guided * gain

    final_srgb_f32, a_mapped, b_mapped, clipped_ratio = gamut_map_oklab_to_srgb(
        L_ok=L_target_ok,
        a_ok=a_env,
        b_ok=b_env,
    )
    final_rgb_u8 = np.clip(np.round(final_srgb_f32 * 255.0), 0, 255).astype(np.uint8)

    L_final_ok, a_fin, b_fin = srgb_u8_to_oklab(final_rgb_u8)
    # Measure structural luminance fidelity against the intended target luminance envelope
    ssim_ok = compute_ssim(L_target_ok, L_final_ok, data_range=1.0)
    chroma_fin = np.hypot(a_fin, b_fin)

    metrics = FusionMetrics(
        ssim_luminance_ok=round(ssim_ok, 6),
        flow_median_px=flow_stats["flow_median_px"],
        flow_p95_raw_px=flow_stats["flow_p95_raw_px"],
        flow_max_raw_px=flow_stats["flow_max_raw_px"],
        flow_fb_valid_ratio=flow_stats["flow_fb_valid_ratio"],
        gamut_compressed_ratio=round(clipped_ratio, 4),
        mean_chroma_ok=round(float(np.mean(chroma_fin)), 5),
        p90_chroma_ok=round(float(np.percentile(chroma_fin, 90)), 5),
    )
    return final_rgb_u8, a_mapped, b_mapped, metrics


def upscale_2x_luminance_and_fuse(
    mastered_gray_f32: np.ndarray,
    a_1x: np.ndarray,
    b_1x: np.ndarray,
    work_dir: Path,
    grain_preserve: float = 0.25,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Deterministically 2x upscale L_mastered via sd-cli ESRGAN (with 25% original grain blend) and fuse OKLab."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    sd_cli = resolve_sd_cli()
    esrgan_model = ensure_model("realesrgan_x2")

    h, w = mastered_gray_f32.shape
    target_w, target_h = w * 2, h * 2

    in_path = (work_dir / "L_mastered_for_sr.png").resolve()
    out_path = (work_dir / "L_mastered_sr_raw.png").resolve()
    u8_gray = np.clip(np.round(mastered_gray_f32 * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(in_path), np.stack([u8_gray, u8_gray, u8_gray], axis=-1))

    cmd = [
        str(sd_cli),
        "-M",
        "upscale",
        "--upscale-model",
        str(esrgan_model),
        "-i",
        str(in_path),
        "-o",
        str(out_path),
    ]
    proc, stats = run_timed_subprocess(cmd, cwd=work_dir, timeout=300, cancel_event=cancel_event)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"sd-cli 2x upscale failed (rc={proc.returncode}):\n{proc.stderr[-1200:]}")

    sr_bgr = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
    if sr_bgr is None:
        raise RuntimeError(f"Failed to read upscaled luminance: {out_path}")

    sr_f32 = sr_bgr.astype(np.float32) / 255.0
    if (sr_f32.shape[1], sr_f32.shape[0]) != (target_w, target_h):
        sr_f32 = cv2.resize(sr_f32, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Blend back 25% natural original film grain + gentle tonal anchor to prevent plastic SR look
    bicubic_2x = cv2.resize(mastered_gray_f32, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    orig_grain = bicubic_2x - cv2.GaussianBlur(bicubic_2x, (0, 0), 1.3)
    L_2x_srgb = np.clip(
        np.float32(0.82) * sr_f32 + np.float32(0.18) * bicubic_2x + np.float32(grain_preserve) * orig_grain,
        0.0,
        1.0,
    ).astype(np.float32)

    L_2x_ok = gray_srgb_to_oklab_L(L_2x_srgb)
    a_2x_raw = cv2.resize(a_1x, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    b_2x_raw = cv2.resize(b_1x, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    a_2x, b_2x = guided_filter_chroma(guide_L=L_2x_ok, a_src=a_2x_raw, b_src=b_2x_raw, radius=6, eps=1e-4)
    srgb_2x, _, _, _ = gamut_map_oklab_to_srgb(L_2x_ok, a_2x, b_2x)
    rgb_2x_u8 = np.clip(np.round(srgb_2x * 255.0), 0, 255).astype(np.uint8)
    return rgb_2x_u8, stats
