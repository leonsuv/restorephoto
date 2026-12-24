"""End-to-end 4-Stage Historical Photo Restoration & Autonomous Critic-Improver Orchestrator."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rich.console import Console

from restorephoto.color_math import linear_to_srgb, srgb_u8_to_oklab
from restorephoto.colorize import run_stage3_colorize
from restorephoto.critic import CriticVerdict, audit_candidate, render_diagnostic_sheet
from restorephoto.describe import (
    SceneSpec,
    VariantPalette,
    ZoneColor,
    analyze_scene_vlm,
    compile_edit_instruction,
    has_albedo_shift_keywords,
    upsample_prompt_flux3_pup,
)
from restorephoto.fuse import (
    FusionMetrics,
    fuse_oklab_chrominance,
    upscale_2x_luminance_and_fuse,
)
from restorephoto.models import JobCancelledError
from restorephoto.prep import PrepResult, reattach_cleaned_border, run_stage1_prep

console = Console()

ProgressCallback = Callable[[str, float, str], None]


@dataclass
class VariantDeliverable:
    variant_index: int
    variant_name: str
    variant_slug: str
    backend: str
    seed_used: int
    attempts_run: int
    output_1x_path: str
    output_2x_path: str | None
    diagnostic_path: str
    expanded_prompt: str
    fusion_metrics: dict[str, Any]
    critic_verdict: dict[str, Any]
    stage_timings_and_memory: dict[str, Any]


@dataclass
class PhotoRestorationReport:
    input_path: str
    stem: str
    total_wall_seconds: float
    prep: dict[str, Any]
    scene_spec: dict[str, Any]
    variants: list[VariantDeliverable] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_16bit_gray_f32(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Missing 16-bit luminance artifact: {path}")
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / np.float32(65535.0)
    return arr.astype(np.float32) / np.float32(255.0)


def restore_single_photo(
    input_path: Path,
    output_dir: Path,
    variants: int = 1,
    upscale: str | None = None,
    keep_border: bool = False,
    backend: str = "flux3",
    flux3_quant: str = "q6",
    use_pup: bool = True,
    base_seed: int = 42,
    max_critic_rounds: int = 3,
    chroma_gain_override: float | None = None,
    albedo_adapt: float | None = None,
    run_tag: str = "",
    force_refresh: bool = False,
    cache_root: Path | None = None,
    custom_scene_spec: SceneSpec | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PhotoRestorationReport:
    """Restore and colorize a single historical photograph with Stage caching, live progress, and Critic loop."""
    t_start = time.perf_counter()
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def _emit(stage_code: str, pct: float, msg: str) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Restaurierung wurde abgebrochen.")
        if progress_callback is not None:
            progress_callback(stage_code, round(max(0.0, min(100.0, pct)), 1), msg)

    file_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()[:10]
    stem = input_path.stem
    work_dir = (cache_root or (output_dir / ".stage_cache")) / f"{stem}_{file_hash}"
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold cyan]>>> Restoring[/bold cyan] [white]{input_path.name}[/white] -> [green]{output_dir}[/green]")
    _emit("stage1_prep", 4.0, "Stufe 1/4: Papierrand-Erkennung, De-JPEG & Tonwert-Mastering …")

    # --- STAGE 1: CPU Border-Crop, De-JPEG & Tonal Mastering ---
    t_s1 = time.perf_counter()
    prep: PrepResult = run_stage1_prep(input_path, work_dir)
    s1_sec = round(time.perf_counter() - t_s1, 3)
    console.print(
        f"  [bold]Stage 1 (Prep):[/bold] state=[yellow]{prep.color_state}[/yellow], "
        f"blockiness={prep.jpeg_blockiness:.3f}@{prep.jpeg_grid_offset}, "
        f"border=(T={prep.border.top},B={prep.border.bottom},L={prep.border.left},R={prep.border.right}), "
        f"DiT={prep.dit_pad.dit_w}x{prep.dit_pad.dit_h} ({s1_sec}s)"
    )

    orig_full_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if orig_full_bgr is None:
        raise ValueError(f"Unable to read original image: {input_path}")
    orig_full_rgb = cv2.cvtColor(orig_full_bgr, cv2.COLOR_BGR2RGB)
    orig_cropped_rgb = cv2.cvtColor(cv2.imread(str(prep.orig_cropped_rgb_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    clean_gray = _load_16bit_gray_f32(prep.clean_gray_path)
    mastered_gray = _load_16bit_gray_f32(prep.mastered_gray_path)
    target_h, target_w = clean_gray.shape

    # --- STAGE 2: VLM Scene Inventory (cached base spec; custom UI Zone Edits never overwrite base scene_spec.json!) ---
    _emit("stage2_vlm", 10.0, "Stufe 2/4: Szenen-KI analysiert Epoche, Licht & alle Bildzonen …")
    spec_cache = work_dir / "scene_spec.json"
    base_spec_for_diff: SceneSpec | None = None
    if spec_cache.is_file():
        try:
            bd = json.loads(spec_cache.read_text(encoding="utf-8"))
            base_spec_for_diff = SceneSpec(
                era_and_setting=bd["era_and_setting"],
                lighting_and_weather=bd["lighting_and_weather"],
                zones=[ZoneColor(**z) for z in bd["zones"]],
                achromatic_zones=[ZoneColor(**a) for a in bd["achromatic_zones"]],
                variants=[
                    VariantPalette(
                        name=v["name"],
                        slug=v["slug"],
                        hero_overrides=[ZoneColor(**o) for o in v.get("hero_overrides", [])],
                    )
                    for v in bd.get("variants", [])
                ],
                raw_vlm_stats=bd.get("raw_vlm_stats", {}),
            )
        except Exception:
            base_spec_for_diff = None

    modified_zone_indices: set[int] = set()
    auto_albedo_requested = False

    if custom_scene_spec is not None:
        spec = custom_scene_spec
        custom_tag = run_tag or "edit"
        (work_dir / f"scene_spec_custom_{custom_tag}.json").write_text(
            json.dumps(spec.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        for idx, z in enumerate(spec.zones):
            base_z = (
                base_spec_for_diff.zones[idx]
                if (base_spec_for_diff and idx < len(base_spec_for_diff.zones))
                else None
            )
            if base_z is None or z.color_description.strip() != base_z.color_description.strip():
                modified_zone_indices.add(idx)
                if has_albedo_shift_keywords(z.color_description):
                    auto_albedo_requested = True
        console.print(
            f"  [bold]Stage 2 (VLM):[/bold] using user-customized scene_spec "
            f"({len(spec.zones)} zones, {len(modified_zone_indices)} modified, albedo_shift={auto_albedo_requested})"
        )
    elif base_spec_for_diff is not None:
        spec = base_spec_for_diff
        console.print(f"  [bold]Stage 2 (VLM):[/bold] loaded cached scene_spec.json ({len(spec.zones)} zones)")
    else:
        spec = analyze_scene_vlm(
            prep.ref_padded_path,
            work_dir,
            residual_hint=prep.residual_hue_summary,
            cancel_event=cancel_event,
        )
        console.print(
            f"  [bold]Stage 2 (VLM):[/bold] {len(spec.zones)} zones + {len(spec.achromatic_zones)} neutral zones "
            f"({spec.raw_vlm_stats.get('wall_seconds', 0):.1f}s, peak={spec.raw_vlm_stats.get('peak_footprint_gb', 0):.2f} GB)"
        )

    num_variants = max(1, variants)
    deliverables: list[VariantDeliverable] = []
    span_per_variant = 78.0 / num_variants

    for v_idx in range(num_variants):
        v_base_pct = 16.0 + v_idx * span_per_variant
        v_prefix = f"[Variante {v_idx+1}/{num_variants}] " if num_variants > 1 else ""
        critic_feedback = ""
        default_cg = 1.10 if backend == "flux3" else 1.0
        chroma_gain = float(chroma_gain_override) if chroma_gain_override is not None else default_cg
        guided_radius = 4

        eff_albedo_adapt = (
            float(albedo_adapt)
            if albedo_adapt is not None
            else (0.85 if auto_albedo_requested else 0.0)
        )

        best_candidate: tuple[
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            FusionMetrics,
            CriticVerdict,
            str,
            int,
            dict[str, Any],
            str,
            str,
        ] | None = None

        round_idx = 1
        for round_idx in range(1, max_critic_rounds + 1):
            seed = base_seed + v_idx * 1000 + (round_idx - 1) * 137
            raw_inst, v_name, v_slug = compile_edit_instruction(
                spec,
                variant_index=v_idx,
                backend=backend,
                critic_feedback=critic_feedback,
                modified_zone_indices=modified_zone_indices,
            )
            if v_idx >= len(spec.variants) and v_idx > 0:
                v_slug = f"{v_slug}_seed{seed}"
                v_name = f"{v_name} (Seed {seed})"

            round_note = f" (Korrektur-Runde {round_idx})" if round_idx > 1 else ""
            pup_stats: dict[str, float] = {}
            if backend == "flux3" and use_pup:
                _emit(
                    "stage2b_pup",
                    v_base_pct + 0.05 * span_per_variant,
                    f"{v_prefix}Stufe 2b/4: Prompt-Upsampler (9B) detailliert Zonenfarben{round_note} …",
                )
                inst_hash = hashlib.sha256(raw_inst.encode("utf-8")).hexdigest()[:10]
                pup_cache = work_dir / f"pup_v{v_idx}_r{round_idx}_{inst_hash}.txt"
                legacy_pup_cache = work_dir / f"pup_v{v_idx}_r{round_idx}.txt"
                if pup_cache.is_file() and not force_refresh:
                    final_prompt = pup_cache.read_text(encoding="utf-8").strip()
                elif (
                    not force_refresh
                    and v_idx == 0
                    and not critic_feedback
                    and custom_scene_spec is None
                    and legacy_pup_cache.is_file()
                ):
                    final_prompt = legacy_pup_cache.read_text(encoding="utf-8").strip()
                else:
                    final_prompt, pup_stats = upsample_prompt_flux3_pup(
                        ref_padded_path=prep.ref_padded_path,
                        edit_instruction=raw_inst,
                        work_dir=work_dir,
                        cancel_event=cancel_event,
                    )
                    pup_cache.write_text(final_prompt, encoding="utf-8")
                    console.print(
                        f"  [bold]Stage 2b (PUP v{v_idx+1} r{round_idx}):[/bold] expanded prompt "
                        f"({pup_stats.get('wall_seconds', 0):.1f}s, peak={pup_stats.get('peak_footprint_gb', 0):.2f} GB)"
                    )
            else:
                final_prompt = raw_inst

            # --- STAGE 3: sd-cli Chrominance Synthesis ---
            _emit(
                "stage3_dit",
                v_base_pct + 0.16 * span_per_variant,
                f"{v_prefix}Stufe 3/4: Starte {backend.upper()} Farb-Synthese{round_note} …",
            )

            def _on_dit_step(cur_s: int, tot_s: int, detail: str) -> None:
                frac = cur_s / max(tot_s, 1)
                pct_now = v_base_pct + (0.16 + 0.64 * frac) * span_per_variant
                _emit("stage3_dit", pct_now, f"{v_prefix}Stufe 3/4: {detail}{round_note}")

            stage_tag = f"{run_tag}_v{v_idx+1}_r{round_idx}" if run_tag else f"v{v_idx+1}_r{round_idx}"
            gen_rgb, _, dit_stats = run_stage3_colorize(
                ref_padded_path=prep.ref_padded_path,
                pad_info=prep.dit_pad,
                target_w=target_w,
                target_h=target_h,
                prompt=final_prompt,
                work_dir=work_dir,
                backend=backend,
                flux3_quant=flux3_quant,
                seed=seed,
                tag=stage_tag,
                force_refresh=force_refresh,
                cancel_event=cancel_event,
                on_step_progress=_on_dit_step,
            )
            console.print(
                f"  [bold]Stage 3 ({backend} v{v_idx+1} r{round_idx}):[/bold] seed={seed} "
                f"({dit_stats.get('wall_seconds', 0):.1f}s, peak={dit_stats.get('peak_footprint_gb', 0):.2f} GB)"
            )

            # --- STAGE 4: Optical Flow Micro-Alignment & Exact OKLab Fusion ---
            _emit(
                "stage4_fuse",
                v_base_pct + 0.84 * span_per_variant,
                f"{v_prefix}Stufe 4/4: Optical-Flow-Registrierung & OKLab-Luminanz-Fusion …",
            )
            t_s4 = time.perf_counter()
            fused_rgb, a_1x, b_1x, f_metrics = fuse_oklab_chrominance(
                clean_gray_f32=clean_gray,
                mastered_gray_f32=mastered_gray,
                gen_rgb_u8=gen_rgb,
                guided_radius=guided_radius,
                chroma_gain=chroma_gain,
                albedo_adapt=eff_albedo_adapt,
            )
            eff_gray_1x = (
                linear_to_srgb(np.clip(srgb_u8_to_oklab(fused_rgb)[0], 0.0, 1.0) ** np.float32(3.0))
                if eff_albedo_adapt > 1e-3
                else mastered_gray
            )
            s4_sec = round(time.perf_counter() - t_s4, 3)

            # --- CRITIC AUDIT ---
            _emit(
                "stage4_critic",
                v_base_pct + 0.90 * span_per_variant,
                f"{v_prefix}Stufe 4/4: 300%-Zoom-Qualitätsprüfung (Critic-Loop) …",
            )
            round_diag_path = work_dir / f"diag_v{v_idx+1}_r{round_idx}.png"
            verdict = audit_candidate(
                orig_rgb_u8=orig_cropped_rgb,
                clean_gray_f32=clean_gray,
                final_rgb_u8=fused_rgb,
                fusion_metrics=f_metrics,
                diagnostic_path=round_diag_path,
                work_dir=work_dir,
                title=f"{stem} [{v_name}] — Round {round_idx} ({backend})",
                run_vlm_check=True,
                cancel_event=cancel_event,
            )
            console.print(
                f"  [bold]Critic (v{v_idx+1} r{round_idx}):[/bold] "
                f"passed={'[green]YES[/green]' if verdict.passed else '[yellow]RETRY[/yellow]'} "
                f"score={verdict.quality_score:.2f} | SSIM={f_metrics.ssim_luminance_ok:.5f} | "
                f"p95_flow={f_metrics.flow_p95_raw_px:.2f}px | bg_cov={verdict.bg_colored_ratio:.0%} | "
                f"ortho={verdict.ab_ortho_spread:.4f}"
            )

            stage_stats = {
                "stage1_prep_seconds": s1_sec,
                "stage2_vlm": spec.raw_vlm_stats,
                "stage2b_pup": pup_stats,
                "stage3_dit": dit_stats,
                "stage4_fuse_seconds": s4_sec,
                "critic_vlm": verdict.vlm_stats,
            }

            cand_tuple = (
                verdict.quality_score,
                fused_rgb,
                a_1x,
                b_1x,
                eff_gray_1x,
                f_metrics,
                verdict,
                final_prompt,
                seed,
                stage_stats,
                v_name,
                v_slug,
            )
            if best_candidate is None or cand_tuple[0] > best_candidate[0]:
                best_candidate = cand_tuple

            if verdict.passed:
                break

            critic_feedback = verdict.recommended_feedback
            if chroma_gain_override is None:
                chroma_gain = verdict.recommended_chroma_gain
            guided_radius = verdict.recommended_guided_radius

        assert best_candidate is not None
        (
            _,
            win_rgb,
            win_a,
            win_b,
            win_eff_gray,
            win_metrics,
            win_verdict,
            win_prompt,
            win_seed,
            win_stats,
            win_name,
            win_slug,
        ) = best_candidate

        tag_part = f"_{run_tag}" if run_tag else ""
        suffix = f"_{win_slug}" if num_variants > 1 else ""
        out_1x_img = (
            reattach_cleaned_border(win_rgb, orig_full_rgb, prep.border, scale=1)
            if keep_border
            else win_rgb
        )
        out_1x_path = output_dir / f"{stem}{tag_part}_restored_1x{suffix}.png"
        cv2.imwrite(str(out_1x_path), cv2.cvtColor(out_1x_img, cv2.COLOR_RGB2BGR))

        final_diag_path = output_dir / f"{stem}{tag_part}_diagnostic_300pct{suffix}.png"
        peak_gb = max(
            win_stats["stage2_vlm"].get("peak_footprint_gb", 0.0),
            win_stats["stage2b_pup"].get("peak_footprint_gb", 0.0),
            win_stats["stage3_dit"].get("peak_footprint_gb", 0.0),
        )
        render_diagnostic_sheet(
            orig_rgb_u8=orig_cropped_rgb,
            clean_gray_f32=clean_gray,
            final_rgb_u8=win_rgb,
            metrics=win_metrics,
            title=f"{stem} — {win_name} ({backend}, seed={win_seed})",
            out_path=final_diag_path,
            extra_subtitle=f"Peak RAM={peak_gb:.2f}GB",
        )

        out_2x_str: str | None = None
        if upscale and upscale.lower() == "2x":
            _emit(
                "stage4b_upscale",
                v_base_pct + 0.96 * span_per_variant,
                f"{v_prefix}Deterministisches 2×-Schärfe-Upscaling (mit 25 % Filmkorn-Erhalt) …",
            )
            console.print("  [bold]Stage 4b (2x Luminance Upscale):[/bold] running deterministic RealESRGAN_x2 + 25% grain...")
            rgb_2x, sr_stats = upscale_2x_luminance_and_fuse(
                mastered_gray_f32=win_eff_gray,
                a_1x=win_a,
                b_1x=win_b,
                work_dir=work_dir,
                cancel_event=cancel_event,
            )
            win_stats["stage4b_upscale_2x"] = sr_stats
            out_2x_img = (
                reattach_cleaned_border(rgb_2x, orig_full_rgb, prep.border, scale=2)
                if keep_border
                else rgb_2x
            )
            out_2x_path = output_dir / f"{stem}{tag_part}_restored_2x{suffix}.png"
            cv2.imwrite(str(out_2x_path), cv2.cvtColor(out_2x_img, cv2.COLOR_RGB2BGR))
            out_2x_str = str(out_2x_path)

        deliverables.append(
            VariantDeliverable(
                variant_index=v_idx + 1,
                variant_name=win_name,
                variant_slug=win_slug,
                backend=backend,
                seed_used=win_seed,
                attempts_run=round_idx,
                output_1x_path=str(out_1x_path),
                output_2x_path=out_2x_str,
                diagnostic_path=str(final_diag_path),
                expanded_prompt=win_prompt,
                fusion_metrics=win_metrics.to_dict(),
                critic_verdict=win_verdict.to_dict(),
                stage_timings_and_memory=win_stats,
            )
        )

    total_sec = round(time.perf_counter() - t_start, 2)
    report = PhotoRestorationReport(
        input_path=str(input_path),
        stem=stem,
        total_wall_seconds=total_sec,
        prep=prep.to_dict(),
        scene_spec=spec.to_dict(),
        variants=deliverables,
    )
    tag_part = f"_{run_tag}" if run_tag else ""
    report_path = output_dir / f"{stem}{tag_part}_metrics.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    _emit("completed", 100.0, "Restaurierung abgeschlossen ✓")
    console.print(f"[bold green]✓ Saved[/bold green] {deliverables[0].output_1x_path} & {report_path.name} in {total_sec:.1f}s")
    return report
