"""Local FastAPI + SSE backend server powering the RestorePhoto Studio desktop app (macOS & Windows)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import queue
import shutil
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from restorephoto.describe import (
    SceneSpec,
    VariantPalette,
    ZoneColor,
    analyze_scene_vlm,
    refine_zones_vlm,
)
from restorephoto.downloader import ModelDownloadManager
from restorephoto.estimator import (
    TimingCalibrator,
    estimate_remaining_live_seconds,
    estimate_run_seconds,
)
from restorephoto.models import (
    JobCancelledError,
    PACK_DEFINITIONS,
    find_llama_mtmd_cli,
    find_sd_cli,
    is_model_installed,
    list_models_status,
)
from restorephoto.pipeline import restore_single_photo
from restorephoto.prep import run_stage1_prep
from restorephoto.platform_paths import (
    collect_system_info,
    get_app_data_dir,
    get_default_outputs_dir,
    get_models_dir,
    get_workspace_root,
    reveal_in_file_manager,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


# ---------------------------------------------------------------------------
# Safe Media Token Registry (zero path-traversal exposure)
# ---------------------------------------------------------------------------
_MEDIA_LOCK = threading.Lock()
_MEDIA_REGISTRY: dict[str, Path] = {}


def register_media(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path).resolve()
    if not p.is_file():
        return None
    token = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:20]
    with _MEDIA_LOCK:
        _MEDIA_REGISTRY[token] = p
    mtime_ns = p.stat().st_mtime_ns
    return f"/api/media/{token}?v={mtime_ns}"


def resolve_media_token(token: str) -> Path:
    with _MEDIA_LOCK:
        p = _MEDIA_REGISTRY.get(token)
    if p is None or not p.is_file():
        raise HTTPException(status_code=404, detail="Mediendatei nicht gefunden.")
    return p


def _ensure_8bit_preview(gray_16_path: Path) -> Path:
    """Create a browser/WebKit-compatible 8-bit PNG preview next to a 16-bit grayscale artifact."""
    preview_path = gray_16_path.with_name(gray_16_path.stem + "_preview8.png")
    if preview_path.is_file() and preview_path.stat().st_mtime >= gray_16_path.stat().st_mtime:
        return preview_path
    arr = cv2.imread(str(gray_16_path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return gray_16_path
    if arr.dtype == np.uint16:
        u8 = np.clip(np.round(arr.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    else:
        u8 = arr
    cv2.imwrite(str(preview_path), u8)
    return preview_path


def _format_backend_short(backend: str, quant: str = "q6") -> str:
    if backend == "fibo2":
        return "Fibo 2.0 Turbo"
    return f"FLUX.3 {quant.upper()}"


def _build_output_label(
    version_num: int,
    backend: str,
    quant: str,
    is_custom_zones: bool,
    variant_name: str = "",
    total_variants_in_run: int = 1,
    custom_note: str = "",
) -> str:
    base = _format_backend_short(backend, quant)
    if custom_note.strip():
        return f"#{version_num} · {custom_note.strip()}"
    if is_custom_zones:
        return f"#{version_num} · Zonen-Edit ({base})"
    if total_variants_in_run > 1 and variant_name:
        return f"#{version_num} · {base} ({variant_name})"
    return f"#{version_num} · {base}"


# ---------------------------------------------------------------------------
# Job & Settings Models
# ---------------------------------------------------------------------------
class JobSettingsModel(BaseModel):
    backend: str = "flux3"  # "flux3" | "fibo2"
    quant: str = "q6"
    variants: int = Field(default=1, ge=1, le=4)
    upscale: str | None = None  # None | "2x"
    keep_border: bool = False
    use_pup: bool = True
    seed: int = 42
    chroma_gain: float = Field(default=1.10, ge=0.5, le=2.0)
    allow_albedo_shift: bool = False
    force_refresh: bool = False
    max_retries: int = Field(default=2, ge=1, le=4)
    run_label: str = ""


class DownloadRequest(BaseModel):
    pack: str | None = None
    keys: list[str] | None = None


class LocalPathsRequest(BaseModel):
    paths: list[str]
    auto_start: bool = False
    settings: JobSettingsModel = Field(default_factory=JobSettingsModel)


class StartJobsRequest(BaseModel):
    job_ids: list[str] | None = None
    settings: JobSettingsModel | None = None


class RecolorRequest(BaseModel):
    scene_spec: dict[str, Any]
    settings: JobSettingsModel | None = None


class RefineZonesRequest(BaseModel):
    scene_spec: dict[str, Any]
    modified_indices: list[int] = Field(default_factory=list)
    directive: str = ""


class ExportRequest(BaseModel):
    output_id: str | None = None
    variant_index: int = 0
    resolution: str = "1x"  # "1x" | "2x"
    destination_dir: str | None = None
    reveal: bool = True


class RevealRequest(BaseModel):
    target: str  # "models" | "outputs" | "job_output"
    job_id: str | None = None
    output_id: str | None = None
    variant_index: int = 0
    resolution: str = "1x"


@dataclass
class RestorationJob:
    """Represents one Input Photo and its entire collection of generated Output Versions."""

    id: str
    filename: str
    input_path: str
    output_dir: str
    file_hash: str = ""
    status: str = "idle"  # idle | queued | running | completed | cancelled | error
    is_sample: bool = False
    stage_code: str = ""
    progress: float = 0.0
    message: str = "Bereit für erste Restaurierung"
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    eta_seconds: float | None = None
    eta_updated_at: float | None = None
    settings: dict[str, Any] = field(default_factory=lambda: JobSettingsModel().model_dump())
    active_run_settings: dict[str, Any] | None = None
    raw_input_url: str | None = None
    input_url: str | None = None
    mastered_gray_url: str | None = None
    width: int = 0
    height: int = 0
    raw_width: int = 0
    raw_height: int = 0
    prep: dict[str, Any] | None = None
    scene_spec: dict[str, Any] | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    latest_output_id: str | None = None
    next_version_num: int = 1
    # Legacy alias kept populated with latest outputs so older callers/tests stay compatible
    variants: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Studio State & Background Queue Engine
# ---------------------------------------------------------------------------
class StudioEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, RestorationJob] = {}
        self._job_order: list[str] = []
        self._cancel_events: dict[str, threading.Event] = {}
        self._wake_event = threading.Event()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

        self.uploads_dir = get_app_data_dir() / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir = get_default_outputs_dir()
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.collections_file = self.outputs_dir / "collections.json"

        boot_sys = collect_system_info(find_sd_cli(), find_llama_mtmd_cli())
        self.calibrator = TimingCalibrator(
            storage_path=get_app_data_dir() / "timing_profile.json",
            gpu_backend=boot_sys.gpu_backend,
            gpu_name=boot_sys.gpu_name,
            cpu_brand=boot_sys.cpu_brand,
            seed_outputs_dirs=[self.outputs_dir, get_workspace_root() / "outputs"],
        )

        self.downloader = ModelDownloadManager(on_update=self._on_download_update)
        self._load_or_hydrate_collections()

        self._worker = threading.Thread(target=self._queue_loop, daemon=True)
        self._worker.start()

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event_type: str, payload: Any) -> None:
        msg = {"type": event_type, "data": payload, "ts": time.time()}
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    _ = q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    pass

    def _on_download_update(self, dl_state: dict[str, object]) -> None:
        self._broadcast("download", dl_state)
        if dl_state.get("status") in {"completed", "cancelled", "error"}:
            self._broadcast("models", list_models_status())

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].to_dict() for jid in self._job_order if jid in self._jobs]

    def _recompute_queue_etas_locked(self) -> None:
        """Update cumulative ETA for all queued jobs behind any active running job."""
        prof = self.calibrator.get_profile()
        now_t = time.time()
        accum = 0.0
        for jid in self._job_order:
            j = self._jobs.get(jid)
            if not j:
                continue
            if j.status == "running" and j.eta_seconds is not None:
                accum += max(1.0, j.eta_seconds)
        for jid in self._job_order:
            j = self._jobs.get(jid)
            if not j:
                continue
            if j.status == "queued":
                cfg = j.active_run_settings or j.settings
                own = estimate_run_seconds(prof, cfg, has_cached_scene_spec=bool(j.scene_spec))
                accum += own
                j.eta_seconds = round(accum, 1)
                j.eta_updated_at = now_t

    def get_job(self, job_id: str) -> RestorationJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Eingabe-Foto {job_id} nicht gefunden.")
        return job

    def _probe_dimensions(self, img_path: Path) -> tuple[int, int]:
        arr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if arr is None:
            return (0, 0)
        return (int(arr.shape[1]), int(arr.shape[0]))

    def _compute_file_hash(self, path: Path) -> str:
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        except Exception:
            return ""

    def _refresh_output_urls(self, out_entry: dict[str, Any], raw_input_path: Path, prep_d: dict[str, Any] | None) -> dict[str, Any]:
        entry = dict(out_entry)
        entry["output_1x_url"] = register_media(entry.get("output_1x_path"))
        entry["output_2x_url"] = register_media(entry.get("output_2x_path"))
        entry["diagnostic_url"] = register_media(entry.get("diagnostic_path"))

        keep_b = bool(entry.get("settings", {}).get("keep_border", False))
        cropped_orig = Path((prep_d or {}).get("orig_cropped_rgb_path", "")) if prep_d else Path("")
        aligned_in = raw_input_path if (keep_b or not cropped_orig.is_file()) else cropped_orig
        entry["aligned_input_url"] = register_media(aligned_in)

        p1x = Path(entry.get("output_1x_path") or "")
        if p1x.is_file() and (not entry.get("width") or not entry.get("height")):
            ow, oh = self._probe_dimensions(p1x)
            entry["width"] = ow
            entry["height"] = oh
        return entry

    def _save_collections_locked(self) -> None:
        """Persist all input->output collections atomically to `collections.json`."""
        try:
            records: list[dict[str, Any]] = []
            for jid in self._job_order:
                job = self._jobs.get(jid)
                if not job:
                    continue
                # Persist any input that has at least 1 completed output (or local user path)
                if not job.outputs:
                    continue
                records.append(
                    {
                        "id": job.id,
                        "filename": job.filename,
                        "input_path": job.input_path,
                        "output_dir": job.output_dir,
                        "file_hash": job.file_hash,
                        "is_sample": job.is_sample,
                        "created_at": job.created_at,
                        "finished_at": job.finished_at,
                        "settings": job.settings,
                        "raw_width": job.raw_width,
                        "raw_height": job.raw_height,
                        "width": job.width,
                        "height": job.height,
                        "prep": job.prep,
                        "scene_spec": job.scene_spec,
                        "outputs": job.outputs,
                        "latest_output_id": job.latest_output_id,
                        "next_version_num": job.next_version_num,
                    }
                )
            tmp = self.collections_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"version": 2, "collections": records}, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.collections_file)
        except Exception:
            pass

    def _save_collections(self) -> None:
        with self._lock:
            self._save_collections_locked()

    def _load_or_hydrate_collections(self) -> None:
        """Load persisted Input->Outputs collections and auto-hydrate any standalone `*_metrics.json` restorations."""
        tracked_input_paths: set[str] = set()
        tracked_output_paths: set[str] = set()

        # 1. Load v2 collections.json if present
        if self.collections_file.is_file():
            try:
                payload = json.loads(self.collections_file.read_text(encoding="utf-8"))
                for rec in payload.get("collections", []):
                    in_path = Path(rec.get("input_path", ""))
                    if not in_path.is_file():
                        continue
                    prep_d = rec.get("prep") or {}
                    valid_outputs: list[dict[str, Any]] = []
                    for o in rec.get("outputs", []):
                        refreshed = self._refresh_output_urls(o, in_path, prep_d)
                        if refreshed.get("output_1x_url"):
                            valid_outputs.append(refreshed)
                            if refreshed.get("output_1x_path"):
                                tracked_output_paths.add(str(Path(refreshed["output_1x_path"]).resolve()))

                    if not valid_outputs:
                        continue

                    rw, rh = rec.get("raw_width") or 0, rec.get("raw_height") or 0
                    if not rw or not rh:
                        rw, rh = self._probe_dimensions(in_path)

                    mastered_p = Path(prep_d.get("mastered_gray_path", "")) if prep_d else Path("")
                    mastered_url = (
                        register_media(_ensure_8bit_preview(mastered_p))
                        if mastered_p.is_file()
                        else None
                    )
                    cropped_orig = Path(prep_d.get("orig_cropped_rgb_path", "")) if prep_d else Path("")
                    raw_in_url = register_media(in_path)
                    aligned_in_url = register_media(cropped_orig if cropped_orig.is_file() else in_path)

                    latest_out = valid_outputs[-1]
                    jid = str(rec.get("id") or f"col_{uuid.uuid4().hex[:10]}")
                    max_ver = max((int(o.get("version_num", 1)) for o in valid_outputs), default=0)
                    next_ver = max(int(rec.get("next_version_num", 1)), max_ver + 1)

                    job = RestorationJob(
                        id=jid,
                        filename=str(rec.get("filename") or in_path.name),
                        input_path=str(in_path),
                        output_dir=str(rec.get("output_dir") or self.outputs_dir),
                        file_hash=str(rec.get("file_hash") or self._compute_file_hash(in_path)),
                        status="completed",
                        is_sample=bool(rec.get("is_sample", False)),
                        stage_code="completed",
                        progress=100.0,
                        message=f"{len(valid_outputs)} Version(en) verfügbar ✓",
                        created_at=float(rec.get("created_at") or time.time()),
                        finished_at=rec.get("finished_at"),
                        settings=rec.get("settings") or JobSettingsModel().model_dump(),
                        raw_input_url=raw_in_url,
                        input_url=aligned_in_url,
                        mastered_gray_url=mastered_url,
                        raw_width=rw,
                        raw_height=rh,
                        width=int(latest_out.get("width") or rec.get("width") or rw),
                        height=int(latest_out.get("height") or rec.get("height") or rh),
                        prep=prep_d or None,
                        scene_spec=rec.get("scene_spec"),
                        outputs=valid_outputs,
                        latest_output_id=str(rec.get("latest_output_id") or latest_out["output_id"]),
                        next_version_num=next_ver,
                        variants=valid_outputs[-1:],
                    )
                    self._jobs[jid] = job
                    self._job_order.append(jid)
                    tracked_input_paths.add(str(in_path.resolve()))
            except Exception:
                pass

        # 2. Discover & hydrate any standalone `*_metrics.json` restorations not yet in collections.json
        ws = get_workspace_root()
        candidate_dirs: list[Path] = []
        for d in (self.outputs_dir, ws / "outputs"):
            if d.is_dir() and d.resolve() not in [x.resolve() for x in candidate_dirs]:
                candidate_dirs.append(d)

        sample_labels = {
            "test1_smz_s3a": "SMZ S-3A Winterdorf (Beispiel)",
            "test2_portrait": "Dorothea Lange Porträt 1936 (Beispiel)",
            "test3_street_scene": "Manhattan Broadway 1936 (Beispiel)",
            "test4_landscape": "Yellowstone Landschaft 1941 (Beispiel)",
        }

        hydrated_any = False
        for out_dir in candidate_dirs:
            for metrics_file in sorted(out_dir.glob("*_metrics.json")):
                stem = metrics_file.name[: -len("_metrics.json")]
                try:
                    data = json.loads(metrics_file.read_text(encoding="utf-8"))
                    in_path = Path(data["input_path"]).resolve()
                    if not in_path.is_file():
                        continue
                    raw_variants = data.get("variants", [])
                    if not raw_variants:
                        continue
                    first_out_p = str(Path(raw_variants[0].get("output_1x_path", "")).resolve())
                    if first_out_p in tracked_output_paths:
                        continue

                    prep_d = data.get("prep", {})
                    rw, rh = self._probe_dimensions(in_path)
                    cw = prep_d.get("border", {}).get("cropped_w") or rw
                    ch = prep_d.get("border", {}).get("cropped_h") or rh

                    # Check if an Input Collection already exists for this input_path
                    existing_job: RestorationJob | None = None
                    for cand_j in self._jobs.values():
                        if Path(cand_j.input_path).resolve() == in_path:
                            existing_job = cand_j
                            break

                    if existing_job is None:
                        is_builtin = stem in sample_labels
                        label = sample_labels.get(stem, in_path.name)
                        mastered_p = Path(prep_d.get("mastered_gray_path", ""))
                        mastered_url = (
                            register_media(_ensure_8bit_preview(mastered_p))
                            if mastered_p.is_file()
                            else None
                        )
                        cropped_orig = Path(prep_d.get("orig_cropped_rgb_path", ""))
                        jid = f"sample_{stem}" if is_builtin else f"col_{stem[:28]}"
                        existing_job = RestorationJob(
                            id=jid,
                            filename=label,
                            input_path=str(in_path),
                            output_dir=str(out_dir),
                            file_hash=self._compute_file_hash(in_path),
                            status="completed",
                            is_sample=is_builtin,
                            stage_code="completed",
                            progress=100.0,
                            message="Restauriert ✓",
                            raw_input_url=register_media(in_path),
                            input_url=register_media(cropped_orig if cropped_orig.is_file() else in_path),
                            mastered_gray_url=mastered_url,
                            raw_width=rw,
                            raw_height=rh,
                            width=cw,
                            height=ch,
                            prep=prep_d,
                            scene_spec=data.get("scene_spec"),
                            next_version_num=1,
                        )
                        self._jobs[jid] = existing_job
                        self._job_order.append(jid)

                    for v in raw_variants:
                        out1_str = v.get("output_1x_path", "")
                        if not out1_str or not Path(out1_str).is_file():
                            continue
                        ver_num = existing_job.next_version_num
                        existing_job.next_version_num += 1
                        backend_v = str(v.get("backend", "flux3"))
                        seed_v = int(v.get("seed_used", 42))
                        has_2x = bool(v.get("output_2x_path") and Path(v["output_2x_path"]).is_file())
                        default_cg = 1.10 if backend_v == "flux3" else 1.0
                        snap_settings = {
                            "backend": backend_v,
                            "quant": "q6",
                            "variants": len(raw_variants),
                            "upscale": "2x" if has_2x else None,
                            "keep_border": False,
                            "use_pup": backend_v == "flux3",
                            "seed": seed_v,
                            "chroma_gain": default_cg,
                            "force_refresh": False,
                            "max_retries": 2,
                            "run_label": "",
                        }
                        oid = f"out_{uuid.uuid4().hex[:10]}"
                        out_item = self._refresh_output_urls(
                            {
                                "output_id": oid,
                                "version_num": ver_num,
                                "created_at": metrics_file.stat().st_mtime,
                                "label": _build_output_label(
                                    version_num=ver_num,
                                    backend=backend_v,
                                    quant="q6",
                                    is_custom_zones=False,
                                    variant_name=str(v.get("variant_name", "")),
                                    total_variants_in_run=len(raw_variants),
                                ),
                                "is_custom_zones": False,
                                "wall_seconds": float(data.get("total_wall_seconds") or 0.0),
                                "settings": snap_settings,
                                "width": cw,
                                "height": ch,
                                "scene_spec": data.get("scene_spec"),
                                **v,
                            },
                            in_path,
                            prep_d,
                        )
                        existing_job.outputs.append(out_item)
                        existing_job.latest_output_id = oid
                        existing_job.settings = snap_settings
                        tracked_output_paths.add(str(Path(out1_str).resolve()))
                        hydrated_any = True

                    existing_job.variants = existing_job.outputs[-len(raw_variants) :]
                    existing_job.message = f"{len(existing_job.outputs)} Version(en) verfügbar ✓"
                except Exception:
                    continue

        if hydrated_any:
            self._save_collections_locked()

    def _find_job_by_hash_locked(self, file_hash: str) -> RestorationJob | None:
        if not file_hash:
            return None
        for jid in self._job_order:
            cand = self._jobs.get(jid)
            if cand and cand.file_hash and cand.file_hash == file_hash:
                return cand
        return None

    def add_photo_path(
        self,
        path: Path,
        settings: JobSettingsModel,
        auto_start: bool = False,
        display_name: str | None = None,
    ) -> RestorationJob:
        path = path.resolve()
        if not path.is_file():
            raise HTTPException(status_code=400, detail=f"Datei existiert nicht: {path}")
        w, h = self._probe_dimensions(path)
        if w == 0 or h == 0:
            raise HTTPException(status_code=400, detail=f"Ungültiges Bildformat: {path.name}")

        fhash = self._compute_file_hash(path)
        with self._lock:
            existing = self._find_job_by_hash_locked(fhash)
            if existing is not None:
                # Move existing input collection to top or keep clean position and return it
                if auto_start and existing.status != "running":
                    existing.settings = settings.model_dump()
                    existing.active_run_settings = settings.model_dump()
                    existing.status = "queued"
                    existing.progress = 0.0
                    existing.error = ""
                    existing.message = f"Version #{existing.next_version_num} in Warteschlange …"
                    self._cancel_events[existing.id] = threading.Event()
                job = existing
            else:
                jid = uuid.uuid4().hex[:12]
                in_url = register_media(path)
                job = RestorationJob(
                    id=jid,
                    filename=display_name or path.name,
                    input_path=str(path),
                    output_dir=str(self.outputs_dir),
                    file_hash=fhash,
                    status="queued" if auto_start else "idle",
                    message="In Warteschlange …" if auto_start else "Bereit für erste Restaurierung",
                    settings=settings.model_dump(),
                    active_run_settings=settings.model_dump() if auto_start else None,
                    raw_input_url=in_url,
                    input_url=in_url,
                    width=w,
                    height=h,
                    raw_width=w,
                    raw_height=h,
                )
                self._jobs[jid] = job
                self._job_order.insert(0, jid)
                self._cancel_events[jid] = threading.Event()

        self._broadcast("jobs", self.list_jobs())
        if auto_start:
            self._wake_event.set()
        return job

    def check_backend_models_ready(self, backend: str) -> tuple[bool, list[str]]:
        pack_key = "quality" if backend == "flux3" else "fast"
        req_keys = list(PACK_DEFINITIONS[pack_key]["keys"])  # type: ignore[arg-type]
        missing = [k for k in req_keys if not is_model_installed(k)[0]]
        return (len(missing) == 0, missing)

    def enqueue_jobs(self, job_ids: list[str] | None, settings: JobSettingsModel | None) -> list[dict[str, Any]]:
        target_backend = settings.backend if settings else "flux3"
        ready, missing = self.check_backend_models_ready(target_backend)
        if not ready:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "MODELS_MISSING",
                    "backend": target_backend,
                    "missing_keys": missing,
                    "message": "Benötigte KI-Modelle sind noch nicht heruntergeladen. Bitte im Modell-Manager laden.",
                },
            )
        if not find_sd_cli() or not find_llama_mtmd_cli():
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "RUNTIMES_MISSING",
                    "message": "sd-cli oder llama-mtmd-cli wurde nicht gefunden. Bitte im Modell-Manager prüfen.",
                },
            )

        with self._lock:
            ids = (
                job_ids
                if job_ids
                else [
                    jid
                    for jid in self._job_order
                    if self._jobs[jid].status in {"idle", "error", "cancelled"}
                ]
            )
            for jid in ids:
                job = self._jobs.get(jid)
                if not job or job.status == "running":
                    continue
                run_cfg = settings.model_dump() if settings is not None else dict(job.settings)
                job.settings = dict(run_cfg)
                job.active_run_settings = dict(run_cfg)
                job.status = "queued"
                job.is_sample = False
                job.progress = 0.0
                job.error = ""
                b_label = _format_backend_short(run_cfg.get("backend", "flux3"), run_cfg.get("quant", "q6"))
                job.message = f"Version #{job.next_version_num} ({b_label}) in Warteschlange …"
                self._cancel_events[jid] = threading.Event()
            self._recompute_queue_etas_locked()

        self._broadcast("jobs", self.list_jobs())
        self._wake_event.set()
        return self.list_jobs()

    def recolor_job(
        self,
        job_id: str,
        scene_spec_dict: dict[str, Any],
        settings: JobSettingsModel | None,
    ) -> dict[str, Any]:
        job = self.get_job(job_id)
        if job.status == "running":
            raise HTTPException(status_code=409, detail="Auftrag läuft bereits.")

        eff_settings = settings.model_dump() if settings else dict(job.settings)
        ready, missing = self.check_backend_models_ready(eff_settings.get("backend", "flux3"))
        if not ready:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "MODELS_MISSING",
                    "missing_keys": missing,
                    "message": "Benötigte KI-Modelle fehlen.",
                },
            )

        with self._lock:
            run_cfg = dict(eff_settings)
            run_cfg["_custom_recolor"] = True
            run_cfg["_custom_scene_spec"] = scene_spec_dict
            # Keep job.scene_spec holding the clean original VLM analysis so future normal runs stay pure!
            if job.scene_spec is None:
                job.scene_spec = scene_spec_dict
            job.settings = dict(eff_settings)
            job.active_run_settings = run_cfg
            job.status = "queued"
            job.is_sample = False
            job.progress = 10.0
            job.error = ""
            job.message = f"Version #{job.next_version_num} (Zonen-Edit) eingereiht …"
            self._cancel_events[job_id] = threading.Event()
            self._recompute_queue_etas_locked()

        self._broadcast("jobs", self.list_jobs())
        self._wake_event.set()
        return job.to_dict()

    def rescan_zones(self, job_id: str) -> dict[str, Any]:
        """Re-run Qwen3-VL-4B scene analysis from the original monochrome photo to freshly discover zones."""
        job = self.get_job(job_id)
        if job.status in {"running", "queued"}:
            raise HTTPException(status_code=409, detail="Foto wird gerade verarbeitet – bitte kurz warten.")
        if not is_model_installed("qwen3vl_4b")[0] or not is_model_installed("qwen3vl_4b_mmproj")[0]:
            raise HTTPException(status_code=409, detail="Qwen3-VL-4B Szenen-KI ist noch nicht installiert.")
        if not find_llama_mtmd_cli():
            raise HTTPException(status_code=409, detail="llama-mtmd-cli wurde nicht gefunden.")

        in_path = Path(job.input_path).resolve()
        out_dir = Path(job.output_dir).resolve()
        file_hash10 = hashlib.sha256(in_path.read_bytes()).hexdigest()[:10]
        work_dir = (out_dir / ".stage_cache" / f"{in_path.stem}_{file_hash10}").resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        ref_padded = work_dir / "ref_padded.png"
        residual_hint = "none"
        if not ref_padded.is_file():
            prep = run_stage1_prep(in_path, work_dir)
            ref_padded = prep.ref_padded_path
            residual_hint = prep.residual_hue_summary
            prep_dict = prep.to_dict()
        else:
            prep_dict = job.prep
            if prep_dict:
                residual_hint = str(prep_dict.get("residual_hue_summary", "none"))

        # Use slight temperature (0.22) when user already had a spec so re-scan genuinely explores fresh zone granularity
        temp = 0.22 if job.scene_spec is not None else 0.0
        fresh_spec = analyze_scene_vlm(
            image_path=ref_padded,
            work_dir=work_dir,
            residual_hint=residual_hint,
            temperature=temp,
        )
        spec_dict = fresh_spec.to_dict()

        with self._lock:
            job.scene_spec = spec_dict
            if prep_dict and not job.prep:
                job.prep = prep_dict
            self._save_collections_locked()

        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def refine_zones(
        self,
        job_id: str,
        scene_spec_dict: dict[str, Any],
        modified_indices: list[int],
        directive: str = "",
    ) -> dict[str, Any]:
        """Translate rough user zone edits or a short style directive into colorist-grade English descriptions via Qwen3-VL-4B."""
        job = self.get_job(job_id)
        if not is_model_installed("qwen3vl_4b")[0] or not is_model_installed("qwen3vl_4b_mmproj")[0]:
            raise HTTPException(status_code=409, detail="Qwen3-VL-4B Szenen-KI ist noch nicht installiert.")
        if not find_llama_mtmd_cli():
            raise HTTPException(status_code=409, detail="llama-mtmd-cli wurde nicht gefunden.")

        in_path = Path(job.input_path).resolve()
        out_dir = Path(job.output_dir).resolve()
        file_hash10 = hashlib.sha256(in_path.read_bytes()).hexdigest()[:10]
        work_dir = (out_dir / ".stage_cache" / f"{in_path.stem}_{file_hash10}").resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        ref_padded = work_dir / "ref_padded.png"
        if not ref_padded.is_file():
            prep = run_stage1_prep(in_path, work_dir)
            ref_padded = prep.ref_padded_path

        return refine_zones_vlm(
            image_path=ref_padded,
            scene_spec_dict=scene_spec_dict,
            modified_indices=modified_indices,
            work_dir=work_dir,
            directive=directive,
        )

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Auftrag nicht gefunden.")
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if job.status == "queued":
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Lauf abgebrochen ({len(job.outputs)} Versionen erhalten)"
                else:
                    job.status = "cancelled"
                    job.message = "Abgebrochen"
        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def delete_output_version(self, job_id: str, output_id: str) -> dict[str, Any]:
        """Remove a single generated output version from an input's collection without deleting the input."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Eingabe-Foto nicht gefunden.")
            target = next((o for o in job.outputs if o.get("output_id") == output_id), None)
            if target is None:
                raise HTTPException(status_code=404, detail="Output-Version nicht gefunden.")

            job.outputs = [o for o in job.outputs if o.get("output_id") != output_id]
            # Optionally clean up uniquely tagged PNGs from outputs_dir if safe
            for p_key in ("output_1x_path", "output_2x_path", "diagnostic_path"):
                p_str = target.get(p_key)
                if p_str:
                    p_obj = Path(p_str)
                    if p_obj.is_file() and f"_v{target.get('version_num')}_" in p_obj.name:
                        try:
                            p_obj.unlink()
                        except OSError:
                            pass

            if job.outputs:
                job.latest_output_id = job.outputs[-1]["output_id"]
                job.variants = job.outputs[-1:]
                if job.status not in {"running", "queued"}:
                    job.status = "completed"
                    job.message = f"{len(job.outputs)} Version(en) verfügbar ✓"
            else:
                job.latest_output_id = None
                job.variants = []
                if job.status not in {"running", "queued"}:
                    job.status = "idle"
                    job.progress = 0.0
                    job.message = "Bereit für neue Restaurierung"

            self._save_collections_locked()

        self._broadcast("jobs", self.list_jobs())
        return job.to_dict()

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            if job.status == "running":
                ev = self._cancel_events.get(job_id)
                if ev:
                    ev.set()
            self._jobs.pop(job_id, None)
            if job_id in self._job_order:
                self._job_order.remove(job_id)
            self._save_collections_locked()
        self._broadcast("jobs", self.list_jobs())

    def _resolve_output_entry(
        self,
        job: RestorationJob,
        output_id: str | None = None,
        variant_index: int = 0,
    ) -> dict[str, Any]:
        if output_id:
            found = next((o for o in job.outputs if o.get("output_id") == output_id), None)
            if found is not None:
                return found
        if job.outputs:
            idx = min(max(variant_index, 0), len(job.outputs) - 1)
            return job.outputs[idx]
        if job.variants:
            idx = min(max(variant_index, 0), len(job.variants) - 1)
            return job.variants[idx]
        raise HTTPException(status_code=400, detail="Noch keine restaurierte Output-Version vorhanden.")

    def _queue_loop(self) -> None:
        while True:
            self._wake_event.wait(timeout=1.0)
            next_job: RestorationJob | None = None
            cancel_ev: threading.Event | None = None

            with self._lock:
                for jid in self._job_order:
                    cand = self._jobs.get(jid)
                    if cand and cand.status == "queued":
                        next_job = cand
                        cancel_ev = self._cancel_events.get(jid) or threading.Event()
                        self._cancel_events[jid] = cancel_ev
                        cand.status = "running"
                        cand.started_at = time.time()
                        cand.finished_at = None
                        cand.error = ""
                        prof = self.calibrator.get_profile()
                        cand.eta_seconds = estimate_run_seconds(
                            prof,
                            cand.active_run_settings or cand.settings,
                            has_cached_scene_spec=bool(cand.scene_spec),
                        )
                        cand.eta_updated_at = cand.started_at
                        cand.message = f"Starte Version #{cand.next_version_num} …"
                        break
                if next_job is None:
                    self._wake_event.clear()
                else:
                    self._recompute_queue_etas_locked()

            if next_job is None:
                continue

            self._broadcast("jobs", self.list_jobs())
            self._execute_job(next_job, cancel_ev or threading.Event())

    def _execute_job(self, job: RestorationJob, cancel_ev: threading.Event) -> None:
        with self._lock:
            cfg = dict(job.active_run_settings or job.settings)
            base_ver_num = job.next_version_num
            had_cached_scene = bool(job.scene_spec)

        is_custom_recolor = bool(cfg.pop("_custom_recolor", False))
        custom_spec_dict = cfg.pop("_custom_scene_spec", None) or (job.scene_spec if is_custom_recolor else None)
        custom_spec: SceneSpec | None = None

        if is_custom_recolor and custom_spec_dict:
            sd = custom_spec_dict
            custom_spec = SceneSpec(
                era_and_setting=str(sd.get("era_and_setting", "historical photograph")),
                lighting_and_weather=str(sd.get("lighting_and_weather", "natural daylight")),
                zones=[ZoneColor(**z) for z in sd.get("zones", [])],
                achromatic_zones=[ZoneColor(**a) for a in sd.get("achromatic_zones", [])],
                variants=[
                    VariantPalette(
                        name=v["name"],
                        slug=v["slug"],
                        hero_overrides=[ZoneColor(**o) for o in v.get("hero_overrides", [])],
                    )
                    for v in sd.get("variants", [])
                ],
                raw_vlm_stats=sd.get("raw_vlm_stats", {}),
            )

        backend = str(cfg.get("backend", "flux3"))
        quant = str(cfg.get("quant", "q6"))
        seed = int(cfg.get("seed", 42))
        chroma_gain = float(cfg.get("chroma_gain", 1.10 if backend == "flux3" else 1.0))
        allow_albedo = bool(cfg.get("allow_albedo_shift", False))
        use_pup = bool(cfg.get("use_pup", True))
        keep_border = bool(cfg.get("keep_border", False))
        upscale = cfg.get("upscale")
        force_refresh = bool(cfg.get("force_refresh", False))
        run_label = str(cfg.get("run_label", "")).strip()

        # Unique disk run_tag guarantees every generated version keeps its own PNGs without overwriting previous outputs!
        cg_tag = f"cg{int(round(chroma_gain * 100))}"
        alb_tag = "_alb" if allow_albedo else ""
        pup_tag = "pup" if (backend == "flux3" and use_pup) else "direct"
        z_tag = f"_z{uuid.uuid4().hex[:4]}" if is_custom_recolor else ""
        run_tag = f"v{base_ver_num}_{backend}_s{seed}_{cg_tag}{alb_tag}_{pup_tag}{z_tag}"

        last_broadcast = 0.0
        cur_stage_tracker = {"code": "", "t0": time.time()}

        def _on_progress(stage_code: str, pct: float, msg: str) -> None:
            nonlocal last_broadcast
            now_wall = time.time()
            prev_stage = cur_stage_tracker["code"]
            if stage_code != prev_stage:
                cur_stage_tracker["code"] = stage_code
                cur_stage_tracker["t0"] = now_wall

            prof = self.calibrator.get_profile()
            rem_eta = estimate_remaining_live_seconds(
                profile=prof,
                settings=cfg,
                has_cached_scene_spec=had_cached_scene or is_custom_recolor,
                stage_code=stage_code,
                message=msg,
                stage_started_at=cur_stage_tracker["t0"],
                now=now_wall,
            )
            with self._lock:
                job.stage_code = stage_code
                job.progress = pct
                job.message = msg
                job.eta_seconds = rem_eta
                job.eta_updated_at = now_wall
                self._recompute_queue_etas_locked()
            now = time.perf_counter()
            if (now - last_broadcast) >= 0.20 or pct >= 99.9 or stage_code != prev_stage:
                last_broadcast = now
                self._broadcast("jobs", self.list_jobs())

        try:
            rep = restore_single_photo(
                input_path=Path(job.input_path),
                output_dir=Path(job.output_dir),
                variants=int(cfg.get("variants", 1)),
                upscale=upscale,
                keep_border=keep_border,
                backend=backend,
                flux3_quant=quant,
                use_pup=use_pup,
                base_seed=seed,
                max_critic_rounds=int(cfg.get("max_retries", 2)),
                chroma_gain_override=chroma_gain,
                albedo_adapt=0.92 if allow_albedo else None,
                run_tag=run_tag,
                force_refresh=force_refresh,
                custom_scene_spec=custom_spec,
                progress_callback=_on_progress,
                cancel_event=cancel_ev,
            )

            prep_d = rep.prep
            in_path_obj = Path(job.input_path)
            cropped_orig = Path(prep_d.get("orig_cropped_rgb_path", ""))
            aligned_input = in_path_obj if (keep_border or not cropped_orig.is_file()) else cropped_orig
            mastered_p = Path(prep_d.get("mastered_gray_path", ""))
            mastered_url = (
                register_media(_ensure_8bit_preview(mastered_p))
                if mastered_p.is_file()
                else None
            )

            w, h = self._probe_dimensions(Path(rep.variants[0].output_1x_path))

            clean_snap_settings = {
                "backend": backend,
                "quant": quant,
                "variants": int(cfg.get("variants", 1)),
                "upscale": upscale,
                "keep_border": keep_border,
                "use_pup": use_pup,
                "seed": seed,
                "chroma_gain": round(chroma_gain, 2),
                "allow_albedo_shift": allow_albedo,
                "force_refresh": False,
                "max_retries": int(cfg.get("max_retries", 2)),
                "run_label": run_label,
            }

            new_outputs: list[dict[str, Any]] = []
            with self._lock:
                for v in rep.variants:
                    ver_num = job.next_version_num
                    job.next_version_num += 1
                    vd = asdict(v)
                    oid = f"out_{uuid.uuid4().hex[:10]}"
                    lbl = _build_output_label(
                        version_num=ver_num,
                        backend=backend,
                        quant=quant,
                        is_custom_zones=is_custom_recolor,
                        variant_name=v.variant_name,
                        total_variants_in_run=len(rep.variants),
                        custom_note=run_label,
                    )
                    out_entry = self._refresh_output_urls(
                        {
                            "output_id": oid,
                            "version_num": ver_num,
                            "created_at": time.time(),
                            "label": lbl,
                            "is_custom_zones": is_custom_recolor,
                            "wall_seconds": rep.total_wall_seconds,
                            "settings": dict(clean_snap_settings, seed=v.seed_used),
                            "width": w or job.width,
                            "height": h or job.height,
                            "scene_spec": rep.scene_spec,
                            **vd,
                        },
                        in_path_obj,
                        prep_d,
                    )
                    job.outputs.append(out_entry)
                    new_outputs.append(out_entry)

                job.status = "completed"
                job.stage_code = "completed"
                job.progress = 100.0
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                job.message = (
                    f"Version #{new_outputs[-1]['version_num']} fertig in {rep.total_wall_seconds:.0f}s "
                    f"({len(job.outputs)} gesamt) ✓"
                )
                job.finished_at = time.time()
                job.raw_input_url = job.raw_input_url or register_media(in_path_obj)
                job.input_url = register_media(aligned_input)
                job.mastered_gray_url = mastered_url
                job.width = w or job.width
                job.height = h or job.height
                job.prep = prep_d
                # Only update base job.scene_spec on normal runs (never overwrite base spec with a one-off Zone Edit!)
                if not is_custom_recolor or job.scene_spec is None:
                    job.scene_spec = rep.scene_spec
                job.latest_output_id = new_outputs[-1]["output_id"]
                job.variants = new_outputs
                self._recompute_queue_etas_locked()
                self._save_collections_locked()

            updated_prof = self.calibrator.record_completed_report(
                rep.to_dict(),
                had_cached_scene=had_cached_scene or is_custom_recolor,
            )
            self._broadcast("timing", updated_prof)

        except JobCancelledError:
            with self._lock:
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Lauf abgebrochen ({len(job.outputs)} Versionen erhalten)"
                else:
                    job.status = "cancelled"
                    job.message = "Abgebrochen"
                job.finished_at = time.time()
        except Exception as exc:
            with self._lock:
                job.active_run_settings = None
                job.eta_seconds = None
                job.eta_updated_at = None
                job.error = str(exc)
                if job.outputs:
                    job.status = "completed"
                    job.progress = 100.0
                    job.message = f"Letzter Lauf fehlgeschlagen: {str(exc)[:110]}"
                else:
                    job.status = "error"
                    job.message = f"Fehler: {str(exc)[:140]}"
                job.finished_at = time.time()

        self._broadcast("jobs", self.list_jobs())


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    api = FastAPI(title="RestorePhoto Studio Engine", version="0.3.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    studio = StudioEngine()
    api.state.studio = studio

    @api.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "version": "0.3.0"}

    @api.get("/api/system")
    def system_status() -> dict[str, object]:
        sd_p = find_sd_cli()
        ll_p = find_llama_mtmd_cli()
        d = collect_system_info(sd_p, ll_p).to_dict()
        d["timing_profile"] = studio.calibrator.get_profile_dict()
        return d

    @api.get("/api/models")
    def models_status() -> dict[str, object]:
        data = list_models_status()
        data["download"] = studio.downloader.get_state()
        return data

    @api.post("/api/models/download")
    def models_download(req: DownloadRequest) -> dict[str, object]:
        try:
            return studio.downloader.start_download(keys=req.keys, pack=req.pack)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/models/cancel")
    def models_cancel() -> dict[str, object]:
        return studio.downloader.cancel()

    @api.delete("/api/models/{model_key}")
    def models_delete(model_key: str) -> dict[str, object]:
        try:
            removed = studio.downloader.delete_model(model_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        status = list_models_status()
        studio._broadcast("models", status)
        return {"removed": removed, **status}

    @api.get("/api/jobs")
    def get_jobs() -> dict[str, object]:
        return {"jobs": studio.list_jobs()}

    @api.post("/api/jobs/upload")
    async def upload_jobs(
        files: list[UploadFile] = File(...),
        auto_start: bool = Form(default=False),
        settings_json: str = Form(default="{}"),
    ) -> dict[str, object]:
        try:
            settings = JobSettingsModel.model_validate_json(settings_json)
        except Exception:
            settings = JobSettingsModel()

        created: list[dict[str, Any]] = []
        for uf in files:
            orig_name = Path(uf.filename or "photo.jpg").name
            ext = Path(orig_name).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            dest = studio.uploads_dir / f"{uuid.uuid4().hex[:8]}_{orig_name}"
            content = await uf.read()
            dest.write_bytes(content)
            job = studio.add_photo_path(dest, settings=settings, auto_start=False, display_name=orig_name)
            created.append(job.to_dict())

        if not created:
            raise HTTPException(status_code=400, detail="Keine unterstützten Bilddateien ausgewählt.")

        if auto_start:
            studio.enqueue_jobs([c["id"] for c in created], settings=settings)

        return {"created": created, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/paths")
    def add_local_paths(req: LocalPathsRequest) -> dict[str, object]:
        collected: list[Path] = []
        for raw in req.paths:
            p = Path(raw).expanduser().resolve()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                collected.append(p)
            elif p.is_dir():
                collected.extend(
                    sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in IMAGE_EXTENSIONS)
                )

        if not collected:
            raise HTTPException(status_code=400, detail="Keine unterstützten Bilddateien unter dem angegebenen Pfad gefunden.")

        created_ids: list[str] = []
        for img_p in reversed(collected):
            job = studio.add_photo_path(img_p, settings=req.settings, auto_start=False)
            if job.id not in created_ids:
                created_ids.append(job.id)
        created_ids.reverse()

        if req.auto_start:
            studio.enqueue_jobs(created_ids, settings=req.settings)

        return {"created_ids": created_ids, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/start")
    def start_jobs(req: StartJobsRequest) -> dict[str, object]:
        jobs = studio.enqueue_jobs(req.job_ids, req.settings)
        return {"jobs": jobs}

    @api.post("/api/jobs/{job_id}/recolor")
    def recolor_job(job_id: str, req: RecolorRequest) -> dict[str, object]:
        updated = studio.recolor_job(job_id, req.scene_spec, req.settings)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/rescan-zones")
    def rescan_job_zones(job_id: str) -> dict[str, object]:
        updated = studio.rescan_zones(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/refine-zones")
    def refine_job_zones(job_id: str, req: RefineZonesRequest) -> dict[str, object]:
        refined_spec = studio.refine_zones(
            job_id=job_id,
            scene_spec_dict=req.scene_spec,
            modified_indices=req.modified_indices,
            directive=req.directive,
        )
        return {"scene_spec": refined_spec}

    @api.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, object]:
        updated = studio.cancel_job(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.delete("/api/jobs/{job_id}/outputs/{output_id}")
    def remove_output_version(job_id: str, output_id: str) -> dict[str, object]:
        updated = studio.delete_output_version(job_id, output_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str) -> dict[str, object]:
        studio.delete_job(job_id)
        return {"jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/export")
    def export_job(job_id: str, req: ExportRequest) -> dict[str, object]:
        job = studio.get_job(job_id)
        out_entry = studio._resolve_output_entry(job, output_id=req.output_id, variant_index=req.variant_index)
        src_str = (
            out_entry.get("output_2x_path")
            if req.resolution == "2x" and out_entry.get("output_2x_path")
            else out_entry.get("output_1x_path")
        )
        if not src_str or not Path(src_str).is_file():
            raise HTTPException(status_code=404, detail="Ausgabedatei nicht gefunden.")

        src = Path(src_str)
        dest_dir = (
            Path(req.destination_dir).expanduser().resolve()
            if req.destination_dir
            else (Path.home() / "Pictures" / "RestorePhoto" / "Exports")
        )
        dest_dir.mkdir(parents=True, exist_ok=True)
        clean_stem = Path(job.filename).stem.replace(" (Beispiel)", "")
        v_num = out_entry.get("version_num", 1)
        backend_tag = out_entry.get("backend", "flux3")
        seed_tag = out_entry.get("seed_used", 42)
        res_tag = "2x" if (req.resolution == "2x" and out_entry.get("output_2x_path")) else "1x"
        dest_path = dest_dir / f"{clean_stem}_v{v_num}_{backend_tag}_s{seed_tag}_{res_tag}.png"
        shutil.copy2(src, dest_path)
        if req.reveal:
            reveal_in_file_manager(dest_path)
        return {"exported_path": str(dest_path)}

    @api.post("/api/system/reveal")
    def reveal_target(req: RevealRequest) -> dict[str, object]:
        if req.target == "models":
            p = get_models_dir()
            reveal_in_file_manager(p)
            return {"revealed": str(p)}
        if req.target == "outputs":
            p = studio.outputs_dir
            reveal_in_file_manager(p)
            return {"revealed": str(p)}
        if req.target == "job_output" and req.job_id:
            job = studio.get_job(req.job_id)
            out_entry = studio._resolve_output_entry(job, output_id=req.output_id, variant_index=req.variant_index)
            src_str = (
                out_entry.get("output_2x_path")
                if req.resolution == "2x" and out_entry.get("output_2x_path")
                else out_entry.get("output_1x_path")
            )
            if src_str and Path(src_str).is_file():
                reveal_in_file_manager(Path(src_str))
                return {"revealed": src_str}
        raise HTTPException(status_code=400, detail="Ziel konnte nicht geöffnet werden.")

    @api.get("/api/media/{token}")
    def serve_media(
        token: str,
        download: bool = Query(default=False),
        filename: str | None = Query(default=None),
    ) -> FileResponse:
        path = resolve_media_token(token)
        if download:
            dl_name = filename or path.name
            return FileResponse(path, filename=dl_name, media_type="application/octet-stream")
        return FileResponse(path)

    @api.get("/api/events")
    async def sse_events() -> StreamingResponse:
        sub_q = studio.subscribe()

        async def _gen():
            try:
                init_payload = {
                    "type": "init",
                    "data": {
                        "jobs": studio.list_jobs(),
                        "models": list_models_status(),
                        "download": studio.downloader.get_state(),
                        "timing_profile": studio.calibrator.get_profile_dict(),
                    },
                    "ts": time.time(),
                }
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

                while True:
                    try:
                        msg = await asyncio.to_thread(sub_q.get, True, 12.0)
                        yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                studio.unsubscribe(sub_q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Mount compiled frontend UI if available (`desktop-ui/dist`)
    dist_candidates = [
        Path(os.environ.get("RESTOREPHOTO_UI_DIST", "")) if os.environ.get("RESTOREPHOTO_UI_DIST") else None,
        get_workspace_root() / "desktop-ui" / "dist",
        Path(__file__).resolve().parent / "ui_dist",
    ]
    for cand in dist_candidates:
        if cand and cand.is_dir() and (cand / "index.html").is_file():
            api.mount("/", StaticFiles(directory=str(cand), html=True), name="ui")
            break

    return api


def main() -> None:
    parser = argparse.ArgumentParser(description="Start RestorePhoto Studio local backend / UI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("RESTOREPHOTO_PORT", "8420")), help="Bind port.")
    parser.add_argument("--open-browser", action="store_true", help="Open UI in default web browser.")
    args = parser.parse_args()

    if args.open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
