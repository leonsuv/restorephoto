"""Integration tests for the FastAPI Studio Engine server, Model Manager API, and Media Registry."""

from __future__ import annotations

import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from restorephoto.estimator import estimate_hardware_baseline, estimate_run_seconds
import restorephoto.server as server_mod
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
    assert "timing_profile" in sys_data
    tp = sys_data["timing_profile"]
    assert tp["stage3_flux3"] > tp["stage3_fibo2"] > 0

    # Verify cross-hardware M4 Air vs RTX 3060 Ti baseline scaling & settings formula
    p_cuda = estimate_hardware_baseline("CUDA", "NVIDIA GeForce RTX 3060 Ti")
    p_m4 = estimate_hardware_baseline("Metal", "Apple M4")
    t_fibo_warm = estimate_run_seconds(p_cuda, {"backend": "fibo2", "variants": 1, "upscale": "2x"}, has_cached_scene_spec=True)
    t_flux_warm = estimate_run_seconds(p_cuda, {"backend": "flux3", "use_pup": True, "variants": 1, "upscale": "2x"}, has_cached_scene_spec=True)
    t_flux_cold = estimate_run_seconds(p_cuda, {"backend": "flux3", "use_pup": True, "variants": 1, "upscale": "2x"}, has_cached_scene_spec=False)
    t_m4_cold = estimate_run_seconds(p_m4, {"backend": "flux3", "use_pup": True, "variants": 1, "upscale": "2x"}, has_cached_scene_spec=False)
    assert t_fibo_warm < t_flux_warm < t_flux_cold < t_m4_cold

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

    # Upload the exact same image bytes again and verify Input Collection deduplication
    buf2 = io.BytesIO(buf.getvalue())
    r_dup = client.post(
        "/api/jobs/upload",
        files=[("files", ("family_1958_copy.jpg", buf2.getvalue(), "image/jpeg"))],
        data={"auto_start": "false"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["created"][0]["id"] == job["id"]
    assert "outputs" in job

    # Verify /refine-zones endpoint contract before deleting job
    orig_refine = server_mod.refine_zones_vlm
    orig_installed = server_mod.is_model_installed
    orig_find_llama = server_mod.find_llama_mtmd_cli
    try:
        server_mod.is_model_installed = lambda _k: (True, None)
        server_mod.find_llama_mtmd_cli = lambda: server_mod.Path(__file__)

        def _fake_refine(image_path, scene_spec_dict, modified_indices, work_dir, directive=""):
            out = dict(scene_spec_dict)
            out["zones"] = [dict(z) for z in scene_spec_dict.get("zones", [])]
            for i in modified_indices:
                out["zones"][i]["color_description"] = f"refined english pigment ({directive or 'edit'})"
            return out

        server_mod.refine_zones_vlm = _fake_refine
        sample_spec = {
            "era_and_setting": "1936 Manhattan skyline",
            "lighting_and_weather": "natural daylight",
            "zones": [
                {"zone": "upper sky", "location": "top", "material": "sky", "color_description": "2037 cyberpunk sky"},
                {"zone": "river surface", "location": "left", "material": "water", "color_description": "grey-blue water"},
            ],
            "achromatic_zones": [],
            "variants": [],
        }
        r_ref = client.post(
            f"/api/jobs/{job['id']}/refine-zones",
            json={"scene_spec": sample_spec, "modified_indices": [0], "directive": ""},
        )
        assert r_ref.status_code == 200
        refined = r_ref.json()["scene_spec"]
        assert refined["zones"][0]["color_description"] == "refined english pigment (edit)"
        assert refined["zones"][1]["color_description"] == "grey-blue water"
    finally:
        server_mod.refine_zones_vlm = orig_refine
        server_mod.is_model_installed = orig_installed
        server_mod.find_llama_mtmd_cli = orig_find_llama

    # Delete uploaded job
    r_del = client.delete(f"/api/jobs/{job['id']}")
    assert r_del.status_code == 200

    # Verify compiled React Studio UI is served at `/`
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "RestorePhoto Studio" in r_root.text


def test_25_language_localization_parity() -> None:
    """Ensure all 25 MacTuner locales exist with 100% key and format-placeholder parity."""
    import json
    import re
    from pathlib import Path

    expected_locales = [
        "bg", "cs", "de", "el", "en", "es", "fr", "hr", "hu", "it",
        "ja", "ko", "nl", "pl", "pt", "ro", "ru", "sl", "sq", "sr",
        "sv", "tr", "uk", "zh-Hans", "zh-Hant",
    ]
    locales_path = Path(__file__).resolve().parents[1] / "desktop-ui" / "src" / "lib" / "locales.json"
    assert locales_path.is_file(), f"Missing locales.json at {locales_path}"

    data = json.loads(locales_path.read_text(encoding="utf-8"))
    assert sorted(data.keys()) == sorted(expected_locales)

    en_strings: dict[str, str] = data["en"]["strings"]
    assert len(en_strings) >= 180
    ph_re = re.compile(r"\{\d+\}")

    for code in expected_locales:
        entry = data[code]
        assert isinstance(entry.get("name"), str) and entry["name"].strip()
        strings = entry.get("strings", {})
        assert set(strings.keys()) == set(en_strings.keys()), f"Key mismatch in locale {code}"
        for k, v in strings.items():
            assert isinstance(v, str) and v.strip(), f"Empty value in {code} for {k!r}"
            assert set(ph_re.findall(v)) == set(ph_re.findall(k)), (
                f"Placeholder mismatch in {code} for {k!r}: {v!r}"
            )


