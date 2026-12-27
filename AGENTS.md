# AGENTS.md — Cross-Platform Engineering Rules & Antigravity Handoff (`macOS Metal` + `Windows CUDA`)

Welcome! **RestorePhoto Studio (`v0.3.0`)** is a dual-platform (**macOS Apple Silicon Metal** + **Windows 11 NVIDIA CUDA**) local photo restoration & OKLab colorization workstation.

**READ THIS ENTIRE FILE BEFORE EDITING CODE, RUNNING GIT COMMANDS, OR TOUCHING GITHUB RELEASES.**

---

## 1. Mission Brief for Antigravity on macOS: Add `RestorePhoto-macOS-arm64.dmg` to Release `v0.3.0`

`v0.3.0` is **already tagged, pushed, and published** on GitHub with the Windows x64 WebView2 build (`RestorePhoto-Windows-x64.zip`), Pro Darkroom UI (`desktop-ui/dist/`), and README/Release screenshots.

Your job on macOS is to **build, verify, and attach the Apple Silicon `.dmg` (`RestorePhoto-macOS-arm64.dmg`) onto the EXISTING `v0.3.0` GitHub Release** without breaking Windows support or overwriting existing release assets.

### Exact Step-by-Step Checklist on macOS
1. **Sync & Run Unit Tests First:**
   ```bash
   git pull --ff-only origin main
   uv sync --extra dev
   uv run pytest -v
   ```
   Confirm all `11` tests pass before building.
2. **Build the Portable, Path-Leak-Free macOS `.dmg`:**
   ```bash
   chmod +x scripts/package_macos_dmg.sh scripts/build_macos.sh scripts/setup_macos.sh
   bash scripts/package_macos_dmg.sh
   ```
   - **Why `scripts/package_macos_dmg.sh` instead of zipping `scripts/build_macos.sh`'s `dist/RestorePhoto.app`?**
     - `scripts/build_macos.sh` writes your local machine's path into `Contents/Resources/project_root.txt` for local dev convenience — distributing that `.app` leaks `/Users/<yourname>/...` and fails on every other Mac!
     - `scripts/package_macos_dmg.sh` omits `project_root.txt`, compiles **static** Apple Metal `arm64` binaries (`-DBUILD_SHARED_LIBS=OFF` + `-DGGML_METAL_EMBED_LIBRARY=ON` for `sd-cli` and `llama-mtmd-cli` so zero `/opt/homebrew/*.dylib` paths leak or break on clean Macs), bundles `Contents/Resources/engine/` (`pyproject.toml`, `src/restorephoto`, `desktop-ui/dist`, `bin/`), adds the `/Applications` drag-and-drop symlink, `codesign`s the bundle, and builds `dist/RestorePhoto-macOS-arm64.dmg` via `hdiutil`.
     - `desktop-shell/src/main.rs` (`resolve_project_root` + `ensure_macos_app_venv`) automatically detects `../Resources/engine` and bootstraps a writable Python 3.12 `.venv` inside `~/Library/Application Support/RestorePhoto/.venv` on first launch when run from `/Applications/RestorePhoto.app`.
3. **Smoke-Test the Built `.dmg` Before Uploading:**
   - Mount `dist/RestorePhoto-macOS-arm64.dmg`, launch `RestorePhoto.app`, verify the Pro Darkroom UI opens cleanly, `GET /api/system` detects `Metal` + `sd-cli: OK` + `llama: OK`, and close the app cleanly.
4. **Attach `.dmg` to the EXISTING `v0.3.0` Release (DO NOT DELETE THE RELEASE!):**
   ```bash
   gh release upload v0.3.0 dist/RestorePhoto-macOS-arm64.dmg --clobber
   gh release view v0.3.0 --json assets
   ```
   - Verify **BOTH** `RestorePhoto-Windows-x64.zip` AND `RestorePhoto-macOS-arm64.dmg` appear in `assets`!

---

## 2. Hard Repo & Release Guardrails ("Do Not Destroy the Repo" Rules)

1. **NEVER Delete or Recreate Release `v0.3.0`:**
   - Never run `gh release delete v0.3.0` and never delete `RestorePhoto-Windows-x64.zip`. Always add/replace the macOS asset with `gh release upload v0.3.0 dist/RestorePhoto-macOS-arm64.dmg --clobber`.
   - If editing release notes (`gh release edit v0.3.0`), **NEVER** change `https://github.com/leonsuv/restorephoto/raw/v0.3.0/docs/screenshots/...` to `raw.githubusercontent.com/...`! Because `leonsuv/restorephoto` is a **private** GitHub repo, `raw.githubusercontent.com` without a temporary token returns `404` (broken image icon), whereas `github.com/.../raw/...` authenticates via the browser session cookie.
2. **NEVER Force-Push or Move Tag `v0.3.0` Destructively unless a Bug Fix on macOS Strictly Requires a Commit:**
   - If zero tracked source files changed while building `dist/RestorePhoto-macOS-arm64.dmg`, you don't even need a commit — just `gh release upload v0.3.0 dist/RestorePhoto-macOS-arm64.dmg --clobber`!
   - If a genuine macOS build fix in `scripts/package_macos_dmg.sh` or `desktop-shell/src/main.rs` is required: run `uv run pytest -v`, commit cleanly on `main`, `git push origin main`, and only update the tag if explicitly desired by the user.
3. **NEVER Commit Binaries, `.dmg`, `.app`, `.gguf`, or Personal Paths to Git:**
   - `/dist/`, `/bin/`, `/models/`, `/.build_tmp/` are gitignored for a reason. Keep them out of Git.
   - Run `git grep -i "/Users/"` before any commit to ensure zero personal macOS paths are staged.
4. **Do NOT Unnecessarily Rebuild or Dirty `desktop-ui/dist/` unless Editing `desktop-ui/src/`:**
   - `desktop-ui/dist/` is intentionally checked into Git so end users don't need Node.js. Do not alter the Pro Darkroom UI design (pure achromatic `#09090a`/`#111113`/`#18181b` aesthetic — zero gradients, zero sparkles).

---

## 3. Cross-Platform Architecture & Windows 8 GB VRAM Invariants (Do Not Break!)

When editing any shared Python (`src/restorephoto/`) or Rust (`desktop-shell/`) file on either OS, preserve all platform invariants below:

- **Zero Hallucination Law (`SSIM(L_ok) >= 0.995`):**
  - Never use Face-GANs (`GFPGAN`/`CodeFormer`) and never output raw VAE RGB. Stage 4 (`src/restorephoto/fuse.py` + `color_math.py`) discards `L_gen` (except optional frequency-separated `albedo_adapt` when `allow_albedo_shift=True`) and fuses `(a_refined, b_refined)` onto `L_mastered` in linearized Ottosson **OKLab** using DIS Optical Flow alignment, Edge-Halo-Weighted Guided Filtering, and 12-step hue-preserving gamut bisection.
- **Windows DLL Isolation (`bin/sd/` vs `bin/llama/`):**
  - On Windows (`scripts/setup_windows.ps1`), `.\bin\sd\sd-cli.exe` and `.\bin\llama\llama-mtmd-cli.exe` MUST stay in **separate subdirectories** because prebuilt CUDA 12 `stable-diffusion.cpp` and `llama.cpp` ship incompatible `ggml*.dll` versions. Never remove `get_bin_dir() / "sd"` and `get_bin_dir() / "llama"` search paths from `src/restorephoto/models.py`!
- **Windows 8 GB VRAM Protections (RTX 3060 Ti):**
  - Keep every ML stage in its own short-lived subprocess (`llama-mtmd-cli` exits before `sd-cli` launches).
  - In `src/restorephoto/colorize.py`, keep `sd-cli -M dgl --run-once on` so `Qwen3-VL-4B` (2.5 GB) unloads **before** `FLUX.3 Image Klein Q6_K` (4.8 GB) loads (~5.5 GB peak VRAM).
  - In `src/restorephoto/describe.py`, keep `"-ngl", "99" if IS_MACOS else "auto"` — Apple Silicon Unified Memory safely takes `-ngl 99`, whereas 8 GB Windows GPUs need `-ngl auto` alongside DWM.
  - In `src/restorephoto/models.py`, keep `IS_WINDOWS` selecting `flux-3-image-klein-pup-Q4_K_M.gguf` (5.63 GB) on Windows and `flux-3-image-klein-pup-UD-Q4_K_XL.gguf` (5.97 GB) on macOS, with `shared_candidates` accepting either file.
  - In `desktop-shell/src/main.rs`, keep all `#[cfg(target_os = "windows")]` (`windows_subsystem = "windows"`, `pythonw.exe`, `CREATE_NO_WINDOW`, `menu.init_for_hwnd`) and `#[cfg(target_os = "macos")]` (`menu.init_for_nsapp()`, `ensure_macos_app_venv`, Homebrew `PATH` augmentation) blocks intact.
- **Line Endings (`.gitattributes`):**
  - `.gitattributes` enforces `LF` on `*.sh` and `CRLF` on `*.ps1` / `*.bat` so macOS and Windows commits never break each other's scripts.

---

## 4. Quick Windows Setup Reference (RTX 3060 Ti · 8 GB VRAM · CUDA 12)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
.\bin\sd\sd-cli.exe --list-devices
uv run pytest -v
.\run_windows.bat
```
See `docs/ENGINEERING_AND_WINDOWS_NOTES.md` for deep-dive color math and empirical M4 Air vs. RTX 3060 Ti stage timings.
