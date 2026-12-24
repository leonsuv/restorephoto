# AGENTS.md — Handoff Brief for Antigravity on Windows (RTX 3060 Ti · 8 GB VRAM)

Welcome! This project (**RestorePhoto Studio**) was built and validated on macOS (Apple M4 · 16 GB) and is ready to run and tune natively on **Windows 11 + NVIDIA RTX 3060 Ti (8 GB VRAM, CUDA 12)**.

## Immediate Windows Setup & Verification Checklist for Antigravity

1. **Bootstrap Python + Prebuilt CUDA 12 C++ Runtimes (`sd-cli.exe` & `llama-mtmd-cli.exe`):**
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
   ```
   - **CRITICAL DLL Isolation Rule:** Keep `.\bin\sd\sd-cli.exe` (+ its `cudart`/`ggml` DLLs) and `.\bin\llama\llama-mtmd-cli.exe` (+ its `cudart`/`ggml` DLLs) in **separate subdirectories** (`bin\sd\` vs `bin\llama\`). Never merge both zips into one flat folder, because `stable-diffusion.cpp` and `llama.cpp` ship incompatible `ggml.dll` versions. `src/restorephoto/models.py` already resolves `bin/sd/sd-cli.exe` and `bin/llama/llama-mtmd-cli.exe` automatically.
2. **Verify CUDA Device & Unit Tests:**
   ```powershell
   .\bin\sd\sd-cli.exe --list-devices
   uv run pytest -v
   ```
   Confirm `CUDA0` (`NVIDIA GeForce RTX 3060 Ti`) appears in `--list-devices` and all 10 tests pass.
3. **Launch the Desktop Studio UI (or Native WebView2 `.exe`):**
   - `desktop-ui/dist/` is already pre-built in the repo (no Node.js required unless editing `desktop-ui/src/`).
   - If Rust/Cargo + MSVC Build Tools are installed on Windows, `powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1` builds `dist\RestorePhoto\RestorePhoto Studio.exe` (~3 MB native Edge WebView2 shell).
   - Otherwise `.\run_windows.bat` or `uv run restore-ui --open-browser` launches the full UI immediately.
   - Inside the UI, open **Modell-Manager** (top right) -> click **`Paket laden`** on **Qualitäts-Paket (Empfohlen)** to download the HuggingFace GGUFs with live MB/s progress.

## Key Architecture & 8 GB VRAM Invariants (Do Not Break!)

- **Zero Hallucination Law (`SSIM(L_ok) >= 0.995`):** Never use Face-GANs (`GFPGAN`/`CodeFormer`) and never output raw VAE RGB. Stage 4 (`src/restorephoto/fuse.py` + `color_math.py`) always discards `L_gen` and fuses `(a_refined, b_refined)` onto `L_mastered` in linearized Ottosson **OKLab** using DIS Optical Flow alignment, Edge-Halo-Weighted Guided Filtering, and 12-step hue-preserving gamut bisection.
- **8 GB VRAM Safe Execution:**
  - Every ML stage runs in its own short-lived subprocess (`llama-mtmd-cli` terminates before `sd-cli` starts).
  - In `src/restorephoto/colorize.py`, `sd-cli -M dgl --run-once on` unloads `Qwen3-VL-4B` (2.5 GB) **before** loading `FLUX.3 Image Klein Q6_K` (4.8 GB), keeping peak DiT VRAM around **~5.5 GB** (fits 100% inside RTX 3060 Ti's ~7.2 GB free VRAM without PCIe CPU-offload).
  - In `src/restorephoto/describe.py`, Windows uses `-ngl auto` for `llama-mtmd-cli` and `flux-3-image-klein-pup-Q4_K_M.gguf` (5.63 GB) so the 9B prompt upsampler never hits `cudaMalloc out of memory` when Windows DWM/browsers hold ~0.8–1.0 GB VRAM.
- **Full Deep-Dive Notes:** Read `docs/ENGINEERING_AND_WINDOWS_NOTES.md` before tuning `target_pixels` (can be raised from `360_000` on fanless M4 Air to `600_000`–`750_000` on RTX 3060 Ti CUDA if desired) or adding Windows installer packaging.
