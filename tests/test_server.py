"""Integration tests for the FastAPI Studio Engine server, Model Manager API, and Media Registry."""

from __future__ import annotations

import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from restorephoto.server import create_app


def test_server_system_models_and_upload_flow() -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    assert sys_data["ram_total_gb"] >= 8.0
    assert "gpu_backend" in sys_data
    assert "models_dir" in sys_data

    r_mod = client.get("/api/models")
    assert r_mod.status_code == 200
    mod_data = r_mod.json()
    assert len(mod_data["packs"]) == 2
    assert len(mod_data["models"]) >= 8

    # Upload a synthetic vintage grayscale JPEG via multipart form
    arr = np.linspace(30, 220, 120 * 160, dtype=np.uint8).reshape(120, 160)
    rgb = np.stack([arr, arr, arr], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
    buf.seek(0)

    r_up = client.post(
        "/api/jobs/upload",
        files=[("files", ("family_1958.jpg", buf.getvalue(), "image/jpeg"))],
        data={"auto_start": "false"},
    )
    assert r_up.status_code == 200
    created = r_up.json()["created"]
    assert len(created) == 1
    job = created[0]
    assert job["filename"] == "family_1958.jpg"
    assert job["width"] == 160
    assert job["height"] == 120
    assert job["input_url"].startswith("/api/media/")

    # Serve registered media token and confirm unregistered token returns 404
    r_img = client.get(job["input_url"])
    assert r_img.status_code == 200
    assert r_img.headers["content-type"].startswith("image/")

    r_bad = client.get("/api/media/nonexistent_token_12345")
    assert r_bad.status_code == 404

    # Delete uploaded job
    r_del = client.delete(f"/api/jobs/{job['id']}")
    assert r_del.status_code == 200

    # Verify compiled React Studio UI is served at `/`
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "RestorePhoto Studio" in r_root.text

