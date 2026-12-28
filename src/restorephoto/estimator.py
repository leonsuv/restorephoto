"""Cross-platform hardware runtime estimator, persistent local EMA self-calibration, and live step ETA."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass
class StageTimingProfile:
    """Per-stage single-pass execution durations in seconds + metadata."""

    profile_id: str
    source: str  # "calibrated" | "hardware_tier"
    samples_recorded: int
    stage1_prep: float
    stage2_vlm: float
    stage2b_pup: float
    stage3_flux3: float
    stage3_fibo2: float
    stage4_fuse: float
    stage4_critic: float
    stage4b_upscale: float
    overhead: float = 1.4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Empirically measured on Windows 11 + NVIDIA GeForce RTX 3060 Ti (8 GB GDDR6, CUDA 12) across 15 runs:
# - Cold FLUX.3 Q6 + 9B PUP + 2x SR: ~44.8s (1 pass) | Warm (scene cached): ~33.8s | Without PUP: ~25.6s
# - Warm Fibo 2.0 Turbo (4 steps) + 2x SR: ~18.5-20.5s | Cold: ~29.5s
ANCHOR_CUDA_RTX_3060_TI = StageTimingProfile(
    profile_id="cuda_rtx_3060_ti",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep=0.38,
    stage2_vlm=11.0,
    stage2b_pup=8.75,
    stage3_flux3=18.0,
    stage3_fibo2=11.6,
    stage4_fuse=0.75,
    stage4_critic=3.67,
    stage4b_upscale=0.61,
    overhead=1.4,
)

# Empirically measured on macOS Apple MacBook Air M4 (16 GB Unified Memory, Metal):
# - Stage 1: ~0.3s | Stage 2a: 38-55s (~46s) | Stage 2b PUP: 37-49s (~43s)
# - Stage 3 FLUX.3 Q6 (16 steps): 360-500s (~410s) | Stage 4 (Flow+OKLab+Critic): 18-22s (~20s)
# - Total FLUX.3 Q6: ~487-510s (~8.1 min) | Total Fibo 2.0 (4 steps): ~246-300s (~4.6-5.0 min) | 2x SR: ~8s
ANCHOR_METAL_M4_AIR = StageTimingProfile(
    profile_id="metal_m4_air",
    source="hardware_tier",
    samples_recorded=0,
    stage1_prep=0.30,
    stage2_vlm=46.0,
    stage2b_pup=43.0,
    stage3_flux3=410.0,
    stage3_fibo2=210.0,
    stage4_fuse=0.90,
    stage4_critic=19.1,
    stage4b_upscale=8.0,
    overhead=1.5,
)


def _scale_profile(base: StageTimingProfile, gpu_scale: float, cpu_scale: float, profile_id: str) -> StageTimingProfile:
    return StageTimingProfile(
        profile_id=profile_id,
        source="hardware_tier",
        samples_recorded=0,
        stage1_prep=round(base.stage1_prep * cpu_scale, 2),
        stage2_vlm=round(base.stage2_vlm * gpu_scale, 2),
        stage2b_pup=round(base.stage2b_pup * gpu_scale, 2),
        stage3_flux3=round(base.stage3_flux3 * gpu_scale, 2),
        stage3_fibo2=round(base.stage3_fibo2 * gpu_scale, 2),
        stage4_fuse=round(base.stage4_fuse * cpu_scale, 2),
        stage4_critic=round(base.stage4_critic * gpu_scale, 2),
        stage4b_upscale=round(base.stage4b_upscale * gpu_scale, 2),
        overhead=base.overhead,
    )


def estimate_hardware_baseline(gpu_backend: str, gpu_name: str, cpu_brand: str = "") -> StageTimingProfile:
    """Derive an accurate zero-shot StageTimingProfile for any CUDA, Metal, Vulkan, or CPU machine."""
    backend = (gpu_backend or "CPU").upper()
    g = (gpu_name or "").lower()
    c = (cpu_brand or "").lower()

    if backend == "CUDA":
        scale = 1.00
        if any(k in g for k in ("5090", "4090", "h100", "a100", "l40")):
            scale = 0.34
        elif any(k in g for k in ("5080", "4080", "4070 ti super")):
            scale = 0.48
        elif any(k in g for k in ("5070 ti", "5070", "4070 ti", "4070 super", "4070", "3090", "3080 ti", "3080")):
            scale = 0.68
        elif any(k in g for k in ("4060 ti", "3070 ti", "3070", "a4000")):
            scale = 0.86
        elif any(k in g for k in ("3060 ti", "4060", "2080 ti", "2080 super")):
            scale = 1.00
        elif any(k in g for k in ("3060", "2080", "2070", "2060 super")):
            scale = 1.24
        elif any(k in g for k in ("3050", "2060", "1660", "1650", "1080", "1070")):
            scale = 1.75
        return _scale_profile(ANCHOR_CUDA_RTX_3060_TI, gpu_scale=scale, cpu_scale=1.0, profile_id=f"cuda_tier_{scale:.2f}")

    if backend == "METAL":
        tag = f"{g} {c}"
        scale = 1.00
        if "ultra" in tag:
            scale = 0.25
        elif "max" in tag:
            scale = 0.38 if ("m4" in tag or "m3" in tag or "m5" in tag) else 0.50
        elif "pro" in tag:
            scale = 0.58 if ("m4" in tag or "m3" in tag or "m5" in tag) else 0.74
        elif "m5" in tag:
            scale = 0.85
        elif "m4" in tag:
            scale = 1.00
        elif "m3" in tag:
            scale = 1.15
        elif "m2" in tag:
            scale = 1.32
        elif "m1" in tag:
            scale = 1.55
        return _scale_profile(ANCHOR_METAL_M4_AIR, gpu_scale=scale, cpu_scale=1.0, profile_id=f"metal_tier_{scale:.2f}")

    if backend == "VULKAN":
        scale = 1.45
        if any(k in g for k in ("7900", "9070", "4080", "4090")):
            scale = 0.75
        elif any(k in g for k in ("7800", "6900", "6800", "3080")):
            scale = 1.05
        elif any(k in g for k in ("radeon(tm)", "iris", "uhd", "arc")):
            scale = 2.60
        return _scale_profile(ANCHOR_CUDA_RTX_3060_TI, gpu_scale=scale, cpu_scale=1.1, profile_id=f"vulkan_tier_{scale:.2f}")

    # CPU-only fallback scaled by physical core count
    cores = psutil.cpu_count(logical=False) or 4
    cpu_factor = max(0.65, min(2.0, 8.0 / max(cores, 2)))
    return _scale_profile(ANCHOR_METAL_M4_AIR, gpu_scale=5.2 * cpu_factor, cpu_scale=1.4 * cpu_factor, profile_id="cpu_fallback")


class TimingCalibrator:
    """Thread-safe self-calibrating stage duration tracker persisted per hardware signature."""

    def __init__(
        self,
        storage_path: Path,
        gpu_backend: str,
        gpu_name: str,
        cpu_brand: str,
        seed_outputs_dirs: list[Path] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._storage_path = storage_path
        self._hw_key = f"{gpu_backend}:{gpu_name}".strip()
        self._baseline = estimate_hardware_baseline(gpu_backend, gpu_name, cpu_brand)
        self._profile = StageTimingProfile(**self._baseline.to_dict())

        loaded = self._load_from_disk()
        if not loaded and seed_outputs_dirs:
            self._seed_from_existing_metrics(seed_outputs_dirs)

    def get_profile(self) -> StageTimingProfile:
        with self._lock:
            return StageTimingProfile(**self._profile.to_dict())

    def get_profile_dict(self) -> dict[str, Any]:
        return self.get_profile().to_dict()

    def _load_from_disk(self) -> bool:
        if not self._storage_path.is_file():
            return False
        try:
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
            entry = raw.get("profiles", {}).get(self._hw_key)
            if not entry:
                return False
            self._profile = StageTimingProfile(
                profile_id=str(entry.get("profile_id", self._baseline.profile_id)),
                source=str(entry.get("source", "calibrated")),
                samples_recorded=int(entry.get("samples_recorded", 1)),
                stage1_prep=float(entry.get("stage1_prep", self._baseline.stage1_prep)),
                stage2_vlm=float(entry.get("stage2_vlm", self._baseline.stage2_vlm)),
                stage2b_pup=float(entry.get("stage2b_pup", self._baseline.stage2b_pup)),
                stage3_flux3=float(entry.get("stage3_flux3", self._baseline.stage3_flux3)),
                stage3_fibo2=float(entry.get("stage3_fibo2", self._baseline.stage3_fibo2)),
                stage4_fuse=float(entry.get("stage4_fuse", self._baseline.stage4_fuse)),
                stage4_critic=float(entry.get("stage4_critic", self._baseline.stage4_critic)),
                stage4b_upscale=float(entry.get("stage4b_upscale", self._baseline.stage4b_upscale)),
                overhead=float(entry.get("overhead", self._baseline.overhead)),
            )
            return True
        except Exception:
            return False

    def _save_locked(self) -> None:
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            existing: dict[str, Any] = {"profiles": {}}
            if self._storage_path.is_file():
                try:
                    existing = json.loads(self._storage_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {"profiles": {}}
            existing.setdefault("profiles", {})[self._hw_key] = self._profile.to_dict()
            tmp = self._storage_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._storage_path)
        except Exception:
            pass

    @staticmethod
    def _ema(old: float, measured: float, alpha: float, baseline: float) -> float:
        # Guard against cached 0.0s runs or extreme system-sleep outliers (>6x baseline)
        if measured <= 0.05 or measured > baseline * 6.0:
            return old
        return round(alpha * measured + (1.0 - alpha) * old, 2)

    def _ingest_stage_dict_locked(self, backend: str, st: dict[str, Any], is_fresh_vlm: bool, alpha: float = 0.35) -> bool:
        p = self._profile
        b = self._baseline
        touched = False

        s1 = float(st.get("stage1_prep_seconds") or 0.0)
        if s1 > 0.03:
            p.stage1_prep = self._ema(p.stage1_prep, s1, alpha, b.stage1_prep)
            touched = True

        if is_fresh_vlm:
            s2 = float((st.get("stage2_vlm") or {}).get("wall_seconds") or 0.0)
            if s2 > 0.5:
                p.stage2_vlm = self._ema(p.stage2_vlm, s2, alpha, b.stage2_vlm)
                touched = True

        pup_d = st.get("stage2b_pup") or {}
        if not pup_d.get("cached"):
            pup = float(pup_d.get("wall_seconds") or 0.0)
            if pup > 0.5:
                p.stage2b_pup = self._ema(p.stage2b_pup, pup, alpha, b.stage2b_pup)
                touched = True

        dit_d = st.get("stage3_dit") or {}
        if not dit_d.get("cached"):
            dit = float(dit_d.get("wall_seconds") or 0.0)
            if dit > 0.5:
                if backend == "fibo2":
                    p.stage3_fibo2 = self._ema(p.stage3_fibo2, dit, alpha, b.stage3_fibo2)
                else:
                    p.stage3_flux3 = self._ema(p.stage3_flux3, dit, alpha, b.stage3_flux3)
                touched = True

        s4 = float(st.get("stage4_fuse_seconds") or 0.0)
        if s4 > 0.05:
            p.stage4_fuse = self._ema(p.stage4_fuse, s4, alpha, b.stage4_fuse)
            touched = True

        crit = float((st.get("critic_vlm") or {}).get("wall_seconds") or 0.0)
        if crit > 0.5:
            p.stage4_critic = self._ema(p.stage4_critic, crit, alpha, b.stage4_critic)
            touched = True

        sr = float((st.get("stage4b_upscale_2x") or {}).get("wall_seconds") or 0.0)
        if sr > 0.05:
            p.stage4b_upscale = self._ema(p.stage4b_upscale, sr, alpha, b.stage4b_upscale)
            touched = True

        if touched:
            p.samples_recorded += 1
            p.source = "calibrated"
        return touched

    def _seed_from_existing_metrics(self, dirs: list[Path]) -> None:
        with self._lock:
            any_seeded = False
            for d in dirs:
                if not d.is_dir():
                    continue
                for mf in sorted(d.glob("*_metrics.json")):
                    try:
                        data = json.loads(mf.read_text(encoding="utf-8"))
                        is_fresh_vlm = "_v" not in mf.name
                        for v in data.get("variants", []):
                            st = v.get("stage_timings_and_memory") or {}
                            b = str(v.get("backend", "flux3"))
                            if self._ingest_stage_dict_locked(b, st, is_fresh_vlm=is_fresh_vlm, alpha=0.30):
                                any_seeded = True
                    except Exception:
                        continue
            if any_seeded:
                self._save_locked()

    def record_completed_report(self, report_dict: dict[str, Any], had_cached_scene: bool) -> dict[str, Any]:
        with self._lock:
            changed = False
            for idx, v in enumerate(report_dict.get("variants", [])):
                st = v.get("stage_timings_and_memory") or {}
                b = str(v.get("backend", "flux3"))
                if self._ingest_stage_dict_locked(b, st, is_fresh_vlm=(not had_cached_scene and idx == 0), alpha=0.35):
                    changed = True
            if changed:
                self._save_locked()
            return self._profile.to_dict()


def estimate_run_seconds(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    has_cached_scene_spec: bool,
) -> float:
    """Estimate single-pass wall-clock duration in seconds for the given settings and photo cache state."""
    backend = str(settings.get("backend", "flux3"))
    use_pup = bool(settings.get("use_pup", True)) and backend == "flux3"
    upscale_2x = settings.get("upscale") == "2x"
    variants = max(1, int(settings.get("variants", 1)))

    t_once = profile.stage1_prep + (0.0 if has_cached_scene_spec else profile.stage2_vlm)
    t_per_var = (
        (profile.stage2b_pup if use_pup else 0.0)
        + (profile.stage3_fibo2 if backend == "fibo2" else profile.stage3_flux3)
        + profile.stage4_fuse
        + profile.stage4_critic
        + (profile.stage4b_upscale if upscale_2x else 0.0)
    )
    return round(max(2.0, t_once + variants * t_per_var + profile.overhead), 1)


def estimate_remaining_live_seconds(
    profile: StageTimingProfile,
    settings: dict[str, Any],
    has_cached_scene_spec: bool,
    stage_code: str,
    message: str,
    stage_started_at: float,
    now: float | None = None,
) -> float:
    """Compute live remaining ETA in seconds during an active run, incorporating real-time sd-cli step rates."""
    now_t = now if now is not None else time.time()
    stage_elapsed = max(0.0, now_t - stage_started_at)

    backend = str(settings.get("backend", "flux3"))
    use_pup = bool(settings.get("use_pup", True)) and backend == "flux3"
    upscale_2x = settings.get("upscale") == "2x"
    total_variants = max(1, int(settings.get("variants", 1)))

    # Detect current variant index from message prefix `[Variant 2/3]` if multi-variant
    cur_var_idx = 1
    m_var = re.search(r"\[(?:Variant|Variante)\s+(\d+)/(\d+)\]", message, re.IGNORECASE)
    if m_var:
        cur_var_idx = min(int(m_var.group(1)), total_variants)
    rem_full_variants = max(0, total_variants - cur_var_idx)

    t_pup = profile.stage2b_pup if use_pup else 0.0
    t_dit = profile.stage3_fibo2 if backend == "fibo2" else profile.stage3_flux3
    t_fuse = profile.stage4_fuse
    t_critic = profile.stage4_critic
    t_sr = profile.stage4b_upscale if upscale_2x else 0.0
    t_full_var = t_pup + t_dit + t_fuse + t_critic + t_sr

    # Remaining time inside current variant + one-time stages
    if stage_code == "stage1_prep":
        cur_rem = max(0.1, profile.stage1_prep - stage_elapsed) + (0.0 if has_cached_scene_spec else profile.stage2_vlm) + t_full_var
    elif stage_code == "stage2_vlm":
        vlm_rem = 0.0 if has_cached_scene_spec else max(1.0, profile.stage2_vlm - stage_elapsed)
        cur_rem = vlm_rem + t_full_var
    elif stage_code == "stage2b_pup":
        cur_rem = max(1.0, t_pup - stage_elapsed) + t_dit + t_fuse + t_critic + t_sr
    elif stage_code == "stage3_dit":
        # Check if sd-cli already emitted live step rate: `Step 7/16 (0.91s/it)` or `(1.12it/s)`
        m_step = re.search(r"(?:step|Step)\s+(\d+)/(\d+)\s*\(([0-9.]+)(s/it|it/s)\)", message)
        if m_step:
            cur_s, tot_s = int(m_step.group(1)), int(m_step.group(2))
            val, unit = float(m_step.group(3)), m_step.group(4)
            sec_per_step = val if unit == "s/it" else (1.0 / max(val, 1e-3))
            dit_rem = max(0.4, (tot_s - cur_s) * sec_per_step + 0.7)
        elif "VAE" in message:
            dit_rem = 0.6
        else:
            dit_rem = max(1.2, t_dit - stage_elapsed)
        cur_rem = dit_rem + t_fuse + t_critic + t_sr
    elif stage_code == "stage4_fuse":
        cur_rem = max(0.2, t_fuse - stage_elapsed) + t_critic + t_sr
    elif stage_code == "stage4_critic":
        cur_rem = max(0.8, t_critic - stage_elapsed) + t_sr
    elif stage_code == "stage4b_upscale":
        cur_rem = max(0.3, t_sr - stage_elapsed)
    elif stage_code == "completed":
        return 0.0
    else:
        cur_rem = (0.0 if has_cached_scene_spec else profile.stage2_vlm) + t_full_var

    return round(max(1.0, cur_rem + rem_full_variants * t_full_var), 1)
