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

from restorephoto.describe import SceneSpec, VariantPalette, ZoneColor
from restorephoto.downloader import ModelDownloadManager
from restorephoto.models import (
    JobCancelledError,
    PACK_DEFINITIONS,
    find_llama_mtmd_cli,
    find_sd_cli,
    is_model_installed,
    list_models_status,
)
from restorephoto.pipeline import restore_single_photo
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
    max_retries: int = Field(default=3, ge=1, le=4)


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


class ExportRequest(BaseModel):
    variant_index: int = 0
    resolution: str = "1x"  # "1x" | "2x"
    destination_dir: str | None = None
    reveal: bool = True


class RevealRequest(BaseModel):
    target: str  # "models" | "outputs" | "job_output"
    job_id: str | None = None
    variant_index: int = 0
    resolution: str = "1x"


@dataclass
class RestorationJob:
    id: str
    filename: str
    input_path: str
    output_dir: str
    status: str = "idle"  # idle | queued | running | completed | cancelled | error
    is_sample: bool = False
    stage_code: str = ""
    progress: float = 0.0
    message: str = "Bereit zur Restaurierung"
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    settings: dict[str, Any] = field(default_factory=lambda: JobSettingsModel().model_dump())
    input_url: str | None = None
    mastered_gray_url: str | None = None
    width: int = 0
    height: int = 0
    prep: dict[str, Any] | None = None
    scene_spec: dict[str, Any] | None = None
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

        self.downloader = ModelDownloadManager(on_update=self._on_download_update)
        self._hydrate_existing_samples()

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

    def get_job(self, job_id: str) -> RestorationJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Auftrag {job_id} nicht gefunden.")
        return job

    def _probe_dimensions(self, img_path: Path) -> tuple[int, int]:
        arr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if arr is None:
            return (0, 0)
        return (int(arr.shape[1]), int(arr.shape[0]))

    def _hydrate_existing_samples(self) -> None:
        """Hydrate existing validated showcase restorations from ./outputs so users can inspect 300% split-view immediately."""
        ws = get_workspace_root()
        out_dir = ws / "outputs"
        if not out_dir.is_dir():
            return

        sample_labels = {
            "test1_smz_s3a": "SMZ S-3A Winterdorf (Beispiel)",
            "test2_portrait": "Dorothea Lange Porträt 1936 (Beispiel)",
            "test3_street_scene": "Manhattan Broadway 1936 (Beispiel)",
            "test4_landscape": "Yellowstone Landschaft 1941 (Beispiel)",
        }

        for stem, label in sample_labels.items():
            metrics_file = out_dir / f"{stem}_metrics.json"
            if not metrics_file.is_file():
                continue
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                in_path = Path(data["input_path"])
                if not in_path.is_file():
                    continue
                w, h = self._probe_dimensions(in_path)
                prep_d = data.get("prep", {})
                mastered_p = Path(prep_d.get("mastered_gray_path", ""))
                mastered_url = (
                    register_media(_ensure_8bit_preview(mastered_p))
                    if mastered_p.is_file()
                    else None
                )
                # Prefer cropped original for 1:1 aligned split-view comparison when border was cropped
                cropped_orig = Path(prep_d.get("orig_cropped_rgb_path", ""))
                aligned_in_url = register_media(cropped_orig if cropped_orig.is_file() else in_path)

                variants_ui: list[dict[str, Any]] = []
                for v in data.get("variants", []):
                    v_copy = dict(v)
                    v_copy["output_1x_url"] = register_media(v.get("output_1x_path"))
                    v_copy["output_2x_url"] = register_media(v.get("output_2x_path"))
                    v_copy["diagnostic_url"] = register_media(v.get("diagnostic_path"))
                    if v_copy["output_1x_url"]:
                        variants_ui.append(v_copy)

                if not variants_ui:
                    continue

                jid = f"sample_{stem}"
                job = RestorationJob(
                    id=jid,
                    filename=label,
                    input_path=str(in_path),
                    output_dir=str(out_dir),
                    status="completed",
                    is_sample=True,
                    stage_code="completed",
                    progress=100.0,
                    message="Restauriert ✓",
                    input_url=aligned_in_url,
                    mastered_gray_url=mastered_url,
                    width=prep_d.get("border", {}).get("cropped_w") or w,
                    height=prep_d.get("border", {}).get("cropped_h") or h,
                    prep=prep_d,
                    scene_spec=data.get("scene_spec"),
                    variants=variants_ui,
                    settings={
                        "backend": variants_ui[0].get("backend", "flux3"),
                        "quant": "q6",
                        "variants": len(variants_ui),
                        "upscale": "2x" if variants_ui[0].get("output_2x_url") else None,
                        "keep_border": False,
                        "use_pup": True,
                        "seed": variants_ui[0].get("seed_used", 42),
                        "max_retries": 3,
                    },
                )
                self._jobs[jid] = job
                self._job_order.append(jid)
            except Exception:
                continue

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

        jid = uuid.uuid4().hex[:12]
        in_url = register_media(path)
        job = RestorationJob(
            id=jid,
            filename=display_name or path.name,
            input_path=str(path),
            output_dir=str(self.outputs_dir),
            status="queued" if auto_start else "idle",
            message="In Warteschlange …" if auto_start else "Bereit zur Restaurierung",
            settings=settings.model_dump(),
            input_url=in_url,
            width=w,
            height=h,
        )
        with self._lock:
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
            ids = job_ids if job_ids else [
                jid for jid in self._job_order if self._jobs[jid].status in {"idle", "error", "cancelled"}
            ]
            for jid in ids:
                job = self._jobs.get(jid)
                if not job or job.status == "running":
                    continue
                if settings is not None:
                    job.settings = settings.model_dump()
                job.status = "queued"
                job.progress = 0.0
                job.error = ""
                job.message = "In Warteschlange …"
                ev = threading.Event()
                self._cancel_events[jid] = ev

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
            job.scene_spec = scene_spec_dict
            job.settings = eff_settings
            job.status = "queued"
            job.is_sample = False
            job.progress = 12.0
            job.error = ""
            job.message = "Mit angepassten Zonenfarben eingereiht …"
            job.settings["_custom_recolor"] = True
            self._cancel_events[job_id] = threading.Event()

        self._broadcast("jobs", self.list_jobs())
        self._wake_event.set()
        return job.to_dict()

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Auftrag nicht gefunden.")
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.message = "Abgebrochen"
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
        self._broadcast("jobs", self.list_jobs())

    def _queue_loop(self) -> None:
        while True:
            self._wake_event.wait(timeout=1.0)
            next_job: RestorationJob | None = None
            cancel_ev: threading.Event | None = None

            with self._lock:
                # Process in FIFO order among queued items (bottom-up of inserted list or top-down)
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
                        cand.message = "Starte Pipeline …"
                        break
                if next_job is None:
                    self._wake_event.clear()

            if next_job is None:
                continue

            self._broadcast("jobs", self.list_jobs())
            self._execute_job(next_job, cancel_ev or threading.Event())

    def _execute_job(self, job: RestorationJob, cancel_ev: threading.Event) -> None:
        cfg = dict(job.settings)
        is_custom_recolor = bool(cfg.pop("_custom_recolor", False))
        custom_spec: SceneSpec | None = None

        if is_custom_recolor and job.scene_spec:
            sd = job.scene_spec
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

        last_broadcast = 0.0

        def _on_progress(stage_code: str, pct: float, msg: str) -> None:
            nonlocal last_broadcast
            with self._lock:
                job.stage_code = stage_code
                job.progress = pct
                job.message = msg
            now = time.perf_counter()
            if (now - last_broadcast) >= 0.20 or pct >= 99.9 or stage_code != job.stage_code:
                last_broadcast = now
                self._broadcast("jobs", self.list_jobs())

        try:
            rep = restore_single_photo(
                input_path=Path(job.input_path),
                output_dir=Path(job.output_dir),
                variants=int(cfg.get("variants", 1)),
                upscale=cfg.get("upscale"),
                keep_border=bool(cfg.get("keep_border", False)),
                backend=str(cfg.get("backend", "flux3")),
                flux3_quant=str(cfg.get("quant", "q6")),
                use_pup=bool(cfg.get("use_pup", True)),
                base_seed=int(cfg.get("seed", 42)),
                max_critic_rounds=int(cfg.get("max_retries", 3)),
                custom_scene_spec=custom_spec,
                progress_callback=_on_progress,
                cancel_event=cancel_ev,
            )

            prep_d = rep.prep
            keep_border = bool(cfg.get("keep_border", False))
            cropped_orig = Path(prep_d.get("orig_cropped_rgb_path", ""))
            aligned_input = (
                Path(job.input_path)
                if keep_border or not cropped_orig.is_file()
                else cropped_orig
            )
            mastered_p = Path(prep_d.get("mastered_gray_path", ""))
            mastered_url = (
                register_media(_ensure_8bit_preview(mastered_p))
                if mastered_p.is_file()
                else None
            )

            variants_ui: list[dict[str, Any]] = []
            for v in rep.variants:
                vd = asdict(v)
                vd["output_1x_url"] = register_media(v.output_1x_path)
                vd["output_2x_url"] = register_media(v.output_2x_path)
                vd["diagnostic_url"] = register_media(v.diagnostic_path)
                variants_ui.append(vd)

            w, h = self._probe_dimensions(Path(rep.variants[0].output_1x_path))

            with self._lock:
                job.status = "completed"
                job.stage_code = "completed"
                job.progress = 100.0
                job.message = f"Fertig in {rep.total_wall_seconds:.0f}s ✓"
                job.finished_at = time.time()
                job.input_url = register_media(aligned_input)
                job.mastered_gray_url = mastered_url
                job.width = w or job.width
                job.height = h or job.height
                job.prep = prep_d
                job.scene_spec = rep.scene_spec
                job.variants = variants_ui
        except JobCancelledError:
            with self._lock:
                job.status = "cancelled"
                job.message = "Abgebrochen"
                job.finished_at = time.time()
        except Exception as exc:
            with self._lock:
                job.status = "error"
                job.error = str(exc)
                job.message = f"Fehler: {str(exc)[:140]}"
                job.finished_at = time.time()

        self._broadcast("jobs", self.list_jobs())


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    api = FastAPI(title="RestorePhoto Studio Engine", version="0.2.0")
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
        return {"ok": True, "version": "0.2.0"}

    @api.get("/api/system")
    def system_status() -> dict[str, object]:
        sd_p = find_sd_cli()
        ll_p = find_llama_mtmd_cli()
        return collect_system_info(sd_p, ll_p).to_dict()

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
        for img_p in collected:
            job = studio.add_photo_path(img_p, settings=req.settings, auto_start=False)
            created_ids.append(job.id)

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

    @api.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, object]:
        updated = studio.cancel_job(job_id)
        return {"job": updated, "jobs": studio.list_jobs()}

    @api.delete("/api/jobs/{job_id}")
    def remove_job(job_id: str) -> dict[str, object]:
        studio.delete_job(job_id)
        return {"jobs": studio.list_jobs()}

    @api.post("/api/jobs/{job_id}/export")
    def export_job(job_id: str, req: ExportRequest) -> dict[str, object]:
        job = studio.get_job(job_id)
        if not job.variants:
            raise HTTPException(status_code=400, detail="Noch kein restauriertes Ergebnis zum Exportieren vorhanden.")
        v = job.variants[min(max(req.variant_index, 0), len(job.variants) - 1)]
        src_str = v.get("output_2x_path") if req.resolution == "2x" and v.get("output_2x_path") else v.get("output_1x_path")
        if not src_str or not Path(src_str).is_file():
            raise HTTPException(status_code=404, detail="Ausgabedatei nicht gefunden.")

        src = Path(src_str)
        dest_dir = Path(req.destination_dir).expanduser().resolve() if req.destination_dir else (Path.home() / "Pictures" / "RestorePhoto")
        dest_dir.mkdir(parents=True, exist_ok=True)
        clean_stem = Path(job.filename).stem.replace(" (Beispiel)", "")
        slug = v.get("variant_slug", "restored")
        res_tag = "2x" if (req.resolution == "2x" and v.get("output_2x_path")) else "1x"
        dest_path = dest_dir / f"{clean_stem}_{slug}_{res_tag}.png"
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
            if job.variants:
                v = job.variants[min(max(req.variant_index, 0), len(job.variants) - 1)]
                src_str = (
                    v.get("output_2x_path")
                    if req.resolution == "2x" and v.get("output_2x_path")
                    else v.get("output_1x_path")
                )
                if src_str and Path(src_str).is_file():
                    reveal_in_file_manager(Path(src_str))
                    return {"revealed": src_str}
        raise HTTPException(status_code=400, detail="Ziel konnte nicht geöffnet werden.")

    @api.get("/api/media/{token}")
    def serve_media(token: str, download: bool = Query(default=False), filename: str | None = Query(default=None)) -> FileResponse:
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
                # Send initial snapshot immediately upon connection
                init_payload = {
                    "type": "init",
                    "data": {
                        "jobs": studio.list_jobs(),
                        "models": list_models_status(),
                        "download": studio.downloader.get_state(),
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
