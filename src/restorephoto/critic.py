"""Autonomous Critic-Improver loop, quantitative OKLab gates, and 300%-zoom multimodal audit."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from restorephoto.color_math import srgb_u8_to_oklab
from restorephoto.describe import _extract_json_object, run_llama_mtmd
from restorephoto.fuse import FusionMetrics
from restorephoto.models import ensure_model


@dataclass
class CriticVerdict:
    passed: bool
    quality_score: float
    ssim_gate: bool
    drift_gate: bool
    anti_sepia_gate: bool
    bg_coverage_gate: bool
    vlm_zoom_gate: bool
    ab_ortho_spread: float
    sepia_wedge_ratio: float
    bg_colored_ratio: float
    undercolored_regions: list[str] = field(default_factory=list)
    vlm_issues: list[str] = field(default_factory=list)
    vlm_summary: str = ""
    recommended_feedback: str = ""
    recommended_chroma_gain: float = 1.0
    recommended_guided_radius: int = 4
    vlm_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_300pct_zoom_rois(clean_gray_f32: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Select 3 non-overlapping high-information ROIs (focal subject, hard edges/trim, background/sky transition)."""
    h, w = clean_gray_f32.shape
    box_w = max(96, min(w // 4, 240))
    box_h = max(80, min(h // 4, 180))

    gx = cv2.Sobel(clean_gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clean_gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    edge_density = cv2.boxFilter(np.hypot(gx, gy), ddepth=cv2.CV_32F, ksize=(31, 31), normalize=True)

    # Try multiple Haar face cascades (frontal + alt2) with hat-tolerant sensitivity so Crop 1 locks onto faces
    gray_u8 = np.clip(np.round(clean_gray_f32 * 255.0), 0, 255).astype(np.uint8)
    rois: list[tuple[str, tuple[int, int, int, int]]] = []

    for xml_name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        cascade_path = Path(cv2.data.haarcascades) / xml_name
        if cascade_path.is_file():
            detector = cv2.CascadeClassifier(str(cascade_path))
            faces = detector.detectMultiScale(gray_u8, scaleFactor=1.05, minNeighbors=3, minSize=(26, 26))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                cx, cy = fx + fw // 2, fy + fh // 2
                x0 = int(np.clip(cx - box_w // 2, 0, max(0, w - box_w)))
                y0 = int(np.clip(cy - box_h // 2, 0, max(0, h - box_h)))
                rois.append(("Crop 1: Subject / Face & Garment (300%)", (x0, y0, box_w, box_h)))
                break

    def _overlaps(x0: int, y0: int) -> bool:
        for _, (rx, ry, rw, rh) in rois:
            ix = max(0, min(x0 + box_w, rx + rw) - max(x0, rx))
            iy = max(0, min(y0 + box_h, ry + rh) - max(y0, ry))
            if (ix * iy) > 0.25 * (box_w * box_h):
                return True
        return False

    def _best_in_band(y_min: int, y_max: int, x_min: int, x_max: int) -> tuple[int, int]:
        best_score = -1.0
        best_xy = (max(0, min(x_min, w - box_w)), max(0, min(y_min, h - box_h)))
        step_x = max(16, box_w // 4)
        step_y = max(16, box_h // 4)
        for yy in range(max(0, y_min), max(1, min(y_max, h - box_h + 1)), step_y):
            for xx in range(max(0, x_min), max(1, min(x_max, w - box_w + 1)), step_x):
                if _overlaps(xx, yy):
                    continue
                sc = float(np.mean(edge_density[yy : yy + box_h, xx : xx + box_w]))
                if sc > best_score:
                    best_score = sc
                    best_xy = (xx, yy)
        return best_xy

    if not rois:
        x0, y0 = _best_in_band(int(0.12 * h), int(0.65 * h), int(0.15 * w), int(0.85 * w))
        rois.append(("Crop 1: Primary Focal Detail (300%)", (x0, y0, box_w, box_h)))

    x1, y1 = _best_in_band(int(0.35 * h), h - box_h, 0, w - box_w)
    rois.append(("Crop 2: Hard Object Edges & Foreground (300%)", (x1, y1, box_w, box_h)))

    x2, y2 = _best_in_band(0, max(1, int(0.38 * h)), 0, w - box_w)
    rois.append(("Crop 3: Background & Sky/Horizon Transition (300%)", (x2, y2, box_w, box_h)))

    return rois


def render_diagnostic_sheet(
    orig_rgb_u8: np.ndarray,
    clean_gray_f32: np.ndarray,
    final_rgb_u8: np.ndarray,
    metrics: FusionMetrics,
    title: str,
    out_path: Path,
    extra_subtitle: str = "",
) -> Path:
    """Render a high-resolution before/after + 300% zoom diagnostic sheet for VLM Critic and user report."""
    h, w = clean_gray_f32.shape
    clean_u8 = np.clip(np.round(clean_gray_f32 * 255.0), 0, 255).astype(np.uint8)
    clean_rgb = np.stack([clean_u8, clean_u8, clean_u8], axis=-1)

    if (orig_rgb_u8.shape[1], orig_rgb_u8.shape[0]) != (w, h):
        orig_disp = cv2.resize(orig_rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
    else:
        orig_disp = orig_rgb_u8

    panel_w = 460
    panel_h = max(240, int(round(panel_w * h / max(w, 1))))
    p_orig = cv2.resize(orig_disp, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    p_clean = cv2.resize(clean_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    p_final = cv2.resize(final_rgb_u8, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    rois = select_300pct_zoom_rois(clean_gray_f32)
    # Draw subtle ROI indicator rectangles on a copy of p_final
    sx = panel_w / max(w, 1)
    sy = panel_h / max(h, 1)
    p_final_marked = p_final.copy()
    roi_colors = [(80, 220, 255), (120, 255, 140), (255, 190, 90)]
    for idx, (_, (rx, ry, rw, rh)) in enumerate(rois):
        c = roi_colors[idx % len(roi_colors)]
        cv2.rectangle(
            p_final_marked,
            (int(rx * sx), int(ry * sy)),
            (int((rx + rw) * sx), int((ry + rh) * sy)),
            c,
            2,
        )

    pad = 16
    header_h = 74
    label_h = 28
    canvas_w = pad * 4 + panel_w * 3

    # Build 300% zoom crop strips (3 columns, one per ROI; top=L_clean 300%, bottom=Final 300%)
    zoom_h = 270
    zoom_pairs: list[np.ndarray] = []
    for idx, (label, (rx, ry, rw, rh)) in enumerate(rois):
        c_crop = clean_rgb[ry : ry + rh, rx : rx + rw]
        f_crop = final_rgb_u8[ry : ry + rh, rx : rx + rw]
        # True 300% zoom (3x pixel magnification), then center-fitted into panel_w x zoom_h
        z_clean = cv2.resize(c_crop, (rw * 3, rh * 3), interpolation=cv2.INTER_CUBIC)
        z_final = cv2.resize(f_crop, (rw * 3, rh * 3), interpolation=cv2.INTER_CUBIC)

        def _fit_tile(tile: np.ndarray, tw: int, th: int) -> np.ndarray:
            th_src, tw_src = tile.shape[:2]
            canvas = np.full((th, tw, 3), 24, dtype=np.uint8)
            y_src = max(0, (th_src - th) // 2)
            x_src = max(0, (tw_src - tw) // 2)
            sub = tile[y_src : y_src + th, x_src : x_src + tw]
            y_dst = (th - sub.shape[0]) // 2
            x_dst = (tw - sub.shape[1]) // 2
            canvas[y_dst : y_dst + sub.shape[0], x_dst : x_dst + sub.shape[1]] = sub
            return canvas

        half_w = (panel_w - 8) // 2
        t_left = _fit_tile(z_clean, half_w, zoom_h)
        t_right = _fit_tile(z_final, half_w, zoom_h)
        sep = np.full((zoom_h, panel_w - 2 * half_w, 3), 30, dtype=np.uint8)
        pair = np.concatenate([t_left, sep, t_right], axis=1)

        strip = np.full((zoom_h + 32, panel_w, 3), 22, dtype=np.uint8)
        strip[32:, :] = pair
        cv2.putText(
            strip,
            label,
            (6, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            roi_colors[idx % len(roi_colors)],
            1,
            cv2.LINE_AA,
        )
        zoom_pairs.append(strip)

    zoom_block_h = zoom_pairs[0].shape[0]
    canvas_h = header_h + label_h + panel_h + pad + zoom_block_h + pad
    sheet = np.full((canvas_h, canvas_w, 3), 18, dtype=np.uint8)

    cv2.putText(sheet, title, (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (242, 244, 248), 2, cv2.LINE_AA)
    sub = (
        f"SSIM(L_ok)={metrics.ssim_luminance_ok:.5f} | p95_flow={metrics.flow_p95_raw_px:.2f}px | "
        f"mean_C={metrics.mean_chroma_ok:.4f} | p90_C={metrics.p90_chroma_ok:.4f} | gamut_comp={metrics.gamut_compressed_ratio:.1%}"
    )
    if extra_subtitle:
        sub += f" | {extra_subtitle}"
    cv2.putText(sheet, sub, (pad, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 195, 210), 1, cv2.LINE_AA)

    top_panels = [
        ("Original Input", p_orig),
        ("Stage 1 Mastered Luminance (L*)", p_clean),
        ("Final OKLab Restored (ROI boxes)", p_final_marked),
    ]
    y_top = header_h + label_h
    for idx, (lbl, pnl) in enumerate(top_panels):
        x0 = pad + idx * (panel_w + pad)
        cv2.putText(sheet, lbl, (x0, header_h + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 224, 230), 1, cv2.LINE_AA)
        sheet[y_top : y_top + panel_h, x0 : x0 + panel_w] = pnl

    y_zoom = y_top + panel_h + pad
    for idx, zp in enumerate(zoom_pairs):
        x0 = pad + idx * (panel_w + pad)
        sheet[y_zoom : y_zoom + zoom_block_h, x0 : x0 + panel_w] = zp

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out_path


def evaluate_spatial_chroma_gates(final_rgb_u8: np.ndarray) -> tuple[bool, bool, float, float, float, list[str]]:
    """Evaluate spatial Anti-Sepia and Background-Coverage gates in OKLab."""
    L, a, b = srgb_u8_to_oklab(final_rgb_u8)
    chroma = np.hypot(a, b)

    # Midtone pixels where color is physically expressible (excludes deep black tires/shadows & bright snow/glare)
    mid = (L > 0.22) & (L < 0.88)
    colored = mid & (chroma >= 0.010)

    if np.sum(colored) < 100:
        return False, False, 0.0, 1.0, 0.0, ["entire_scene"]

    a_c = a[colored]
    b_c = b[colored]
    pts = np.stack([a_c - np.mean(a_c), b_c - np.mean(b_c)], axis=0)
    cov = (pts @ pts.T) / max(pts.shape[1], 1)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    ab_ortho_spread = float(np.sqrt(max(eigvals[1], 0.0)))

    # Sepia/amber wedge in OKLab: warm yellow-brown has b > 0.008 and hue angle between ~45 deg and ~98 deg
    hue_deg = np.degrees(np.arctan2(b_c, a_c)) % 360.0
    in_sepia_wedge = (hue_deg >= 42.0) & (hue_deg <= 98.0)
    has_cool_or_green = float(np.mean((b_c < -0.005) | (a_c < -0.006)))
    sepia_wedge_ratio = float(np.mean(in_sepia_wedge))

    # Passes anti-sepia if colors don't collapse onto a 1D yellow-brown line
    anti_sepia_ok = (ab_ortho_spread >= 0.0072) or (sepia_wedge_ratio <= 0.84) or (has_cool_or_green >= 0.08)

    # Spatial 6x4 grid background coverage check on outer perimeter cells
    h, w = L.shape
    rows, cols = 4, 6
    bh, bw = h // rows, w // cols
    outer_valid = 0
    outer_colored = 0
    region_buckets: dict[str, list[bool]] = {
        "upper background / sky & buildings": [],
        "left background": [],
        "right background": [],
    }

    for r in range(rows):
        for c in range(cols):
            is_outer = (r == 0) or (c == 0) or (c == cols - 1)
            if not is_outer:
                continue
            y0, y1 = r * bh, (r + 1) * bh if r < rows - 1 else h
            x0, x1 = c * bw, (c + 1) * bw if c < cols - 1 else w
            cell_mid = mid[y0:y1, x0:x1]
            # Skip cells that are mostly pure white snow/overcast glare or deep black shadow
            if float(np.mean(cell_mid)) < 0.25:
                continue
            outer_valid += 1
            med_c = float(np.percentile(chroma[y0:y1, x0:x1][cell_mid], 65))
            is_col = med_c >= 0.008
            if is_col:
                outer_colored += 1
            if r == 0:
                region_buckets["upper background / sky & buildings"].append(is_col)
            elif c == 0:
                region_buckets["left background"].append(is_col)
            elif c == cols - 1:
                region_buckets["right background"].append(is_col)

    bg_colored_ratio = float(outer_colored / outer_valid) if outer_valid > 0 else 1.0
    undercolored: list[str] = []
    for rname, flags in region_buckets.items():
        if flags and (sum(flags) / len(flags)) < 0.5:
            undercolored.append(rname)

    bg_coverage_ok = bg_colored_ratio >= 0.55
    return (
        anti_sepia_ok,
        bg_coverage_ok,
        round(ab_ortho_spread, 5),
        round(sepia_wedge_ratio, 4),
        round(bg_colored_ratio, 4),
        undercolored,
    )


VLM_CRITIC_SYSTEM_PROMPT = (
    "You are a strict historical photo restoration quality auditor. "
    "Inspect the diagnostic sheet (top: Original, Mastered Luminance, Final Restored; "
    "bottom: three 300% zoom pairs comparing monochrome luminance on the left vs restored color on the right) "
    "and output ONLY valid JSON."
)

VLM_CRITIC_USER_PROMPT = """Audit the restored colorization and the three 300% zoom pairs for severe visual defects:
1. Did strong paint color bleed onto transparent windshield/window glass, rubber tires, or eye sclera?
2. Are there unnatural blue/purple/green blotches on human faces or hands?
3. Were major non-snow background structures (buildings, trees, fences) left completely uncolored grey or covered in a uniform yellow sepia wash?
Note: subtle muted historical film colors and white winter snow are desirable and NOT defects.

Return ONLY valid JSON:
{
  "pass": true,
  "score_0_to_10": 8.8,
  "issues": [],
  "retry_prompt_addition": "",
  "summary": "one-sentence technical assessment"
}
/no_think"""


def audit_candidate(
    orig_rgb_u8: np.ndarray,
    clean_gray_f32: np.ndarray,
    final_rgb_u8: np.ndarray,
    fusion_metrics: FusionMetrics,
    diagnostic_path: Path,
    work_dir: Path,
    title: str,
    run_vlm_check: bool = True,
    cancel_event: threading.Event | None = None,
) -> CriticVerdict:
    """Run all 4 Spec-v4 Critic gates (SSIM, Flow Drift, Anti-Sepia/Coverage, and Multimodal 300%-Zoom VLM Audit)."""
    render_diagnostic_sheet(
        orig_rgb_u8=orig_rgb_u8,
        clean_gray_f32=clean_gray_f32,
        final_rgb_u8=final_rgb_u8,
        metrics=fusion_metrics,
        title=title,
        out_path=diagnostic_path,
    )

    ssim_ok = fusion_metrics.ssim_luminance_ok >= 0.995
    drift_ok = fusion_metrics.flow_p95_raw_px <= 6.5

    (
        anti_sepia_ok,
        bg_cov_ok,
        ab_ortho_spread,
        sepia_ratio,
        bg_ratio,
        undercolored,
    ) = evaluate_spatial_chroma_gates(final_rgb_u8)

    vlm_ok = True
    vlm_score = 8.5
    vlm_issues: list[str] = []
    vlm_summary = "Skipped VLM check"
    vlm_addition = ""
    vlm_stats: dict[str, float] = {}

    if run_vlm_check:
        vlm_model = ensure_model("qwen3vl_4b")
        vlm_mmproj = ensure_model("qwen3vl_4b_mmproj")
        raw_out, vlm_stats = run_llama_mtmd(
            model_path=vlm_model,
            mmproj_path=vlm_mmproj,
            image_path=diagnostic_path,
            user_prompt=VLM_CRITIC_USER_PROMPT,
            work_dir=work_dir,
            system_prompt=VLM_CRITIC_SYSTEM_PROMPT,
            max_tokens=500,
            temp=0.0,
            cancel_event=cancel_event,
        )
        try:
            parsed = _extract_json_object(raw_out)
            vlm_ok = bool(parsed.get("pass", True))
            vlm_score = float(parsed.get("score_0_to_10", 8.0))
            vlm_issues = [str(x) for x in parsed.get("issues", []) if x]
            vlm_summary = str(parsed.get("summary", ""))
            vlm_addition = str(parsed.get("retry_prompt_addition", ""))
        except Exception:
            vlm_summary = raw_out[:240]

    feedback_parts: list[str] = []
    rec_chroma_gain = 1.0
    rec_radius = 4

    if not drift_ok:
        feedback_parts.append(
            "Strictly preserve the exact silhouette, headwear shape, and contours of every object in the reference image without altering shapes."
        )
    if not anti_sepia_ok:
        feedback_parts.append(
            "Eliminate warm yellow/sepia tint completely; introduce distinct cool daylight sky hues, natural weathered grey-brown wood, and differentiated foreground vs background colors."
        )
    if not bg_cov_ok and undercolored:
        feedback_parts.append(
            f"Ensure full, realistic daylight color coverage across {', '.join(undercolored)} so no background structures remain uncolored grey."
        )
        rec_chroma_gain = 1.08
    if fusion_metrics.mean_chroma_ok < 0.012:
        rec_chroma_gain = 1.15
    elif fusion_metrics.p90_chroma_ok > 0.11:
        rec_chroma_gain = 0.88
    if any("bleed" in iss.lower() or "halo" in iss.lower() or "glass" in iss.lower() for iss in vlm_issues):
        rec_radius = 6
    if vlm_addition:
        feedback_parts.append(vlm_addition)

    passed = ssim_ok and drift_ok and anti_sepia_ok and bg_cov_ok and vlm_ok

    # Composite quality score for selecting the best candidate if max rounds reached
    score = (
        vlm_score
        + (2.0 if ssim_ok else -5.0)
        + (2.0 if drift_ok else -4.0)
        + (1.5 if anti_sepia_ok else -3.0)
        + (1.5 * bg_ratio)
        - 0.15 * fusion_metrics.flow_p95_raw_px
    )

    return CriticVerdict(
        passed=passed,
        quality_score=round(score, 3),
        ssim_gate=ssim_ok,
        drift_gate=drift_ok,
        anti_sepia_gate=anti_sepia_ok,
        bg_coverage_gate=bg_cov_ok,
        vlm_zoom_gate=vlm_ok,
        ab_ortho_spread=ab_ortho_spread,
        sepia_wedge_ratio=sepia_ratio,
        bg_colored_ratio=bg_ratio,
        undercolored_regions=undercolored,
        vlm_issues=vlm_issues,
        vlm_summary=vlm_summary,
        recommended_feedback=" ".join(feedback_parts),
        recommended_chroma_gain=rec_chroma_gain,
        recommended_guided_radius=rec_radius,
        vlm_stats=vlm_stats,
    )
