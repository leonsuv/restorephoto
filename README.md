<h1 align="center">RestorePhoto Studio — Local AI Photo Restoration &amp; Colorization</h1>

<p align="center">
  <strong>Free, open-source, 100% offline historical photo restoration &amp; OKLab luminance-locked B&amp;W photo colorization workstation for macOS (Apple Silicon Metal) &amp; Windows 11 (NVIDIA CUDA).</strong><br>
  Zero-hallucination alternative to DDColor, DeOldify &amp; cloud photo restorers — powered locally by FLUX.3 Image Klein, Fibo 2.0 Turbo &amp; Qwen3-VL with Pro Darkroom UI, Multi-Take Collections, 400% Split Loupe, AI Zone Colorist &amp; 25 Languages.
</p>

<p align="center">
  <a href="https://restorephoto.azendix.de"><img src="https://img.shields.io/badge/Website-restorephoto.azendix.de-d97706" alt="RestorePhoto Studio Website"></a>
  <a href="../../releases/latest"><img src="https://img.shields.io/github/v/release/leonsuv/restorephoto?label=Download&color=007AFF" alt="Download RestorePhoto Studio"></a>
  <img src="https://img.shields.io/badge/Platforms-Windows%2011%20CUDA%20%7C%20macOS%20Metal-lightgrey" alt="Windows 11 CUDA | macOS Metal">
  <img src="https://img.shields.io/badge/Languages-25-purple" alt="25 Languages">
  <img src="https://img.shields.io/badge/Privacy-100%25%20Local%20%2F%20Offline-2dd4bf" alt="100% Local Offline">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://restorephoto.azendix.de">Website</a> ·
  <a href="#before--after-showcase">Showcase</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks-apple-m4-air-vs-nvidia-rtx-3060-ti">Benchmarks</a> ·
  <a href="#install--quick-start">Install &amp; Quick Start</a> ·
  <a href="#cli--batch-usage">CLI &amp; Batch</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="#license--legal-notices">License &amp; Legal</a>
</p>

![RestorePhoto Studio — Pro Darkroom Split Workstation](docs/screenshots/01_studio_darkroom_split.jpg)

> **Guaranteed Structural &amp; Facial Identity (`SSIM(L_ok) >= 0.995`, typically `0.9990 – 0.9998`):** Zero face-hallucination GANs (`GFPGAN`/`CodeFormer`) and zero raw blurred VAE RGB outputs. 100% of high-frequency lightness detail—pores, facial identity, fabric weave, signage, and natural film grain—comes strictly from your gently mastered original photograph via an analytical **Ottosson OKLab Luminance Lock** with DIS Optical Flow micro-alignment and confidence-weighted Edge-Halo Guided Filtering.

Looking for archival video restoration, 4K upscaling, 60/120 fps RIFE frame generation & temporal B&W film colorization? See our sister app **[RestoreVideo Studio](https://restorevideo.azendix.de)** ([GitHub](https://github.com/leonsuv/restorevideo)) — shares 100% of downloaded GGUF/VAE weights automatically.

For deep-dive color math, DIS optical flow gating, and 8 GB VRAM CUDA tuning notes, see **[docs/ENGINEERING_AND_WINDOWS_NOTES.md](docs/ENGINEERING_AND_WINDOWS_NOTES.md)**.

---

## Before / After Showcase

![Before / After Historical Photo Restoration Showcase](docs/screenshots/05_before_after_showcase.jpg)

---

## Highlights

### 1. Pro Darkroom Workstation &amp; Non-Destructive Multi-Take Collections
- **Pure Achromatic 3-Pane Layout:** Zero blue/slate tint (`#09090a` / `#111113` / `#18181b`) so your color perception is never skewed while grading archival photographs.
- **Multiple Takes per Source Photo (`V1`, `V2`, `V3` …):** Every run with a different color engine (`FLUX.3 Q6_K` vs. `Fibo 2.0 Edit Turbo`), seed, OKLab chroma density (`0.65× – 1.65×`), or zone edit appends a non-destructive take in the bottom **Takes Filmstrip** rather than overwriting earlier restorations.
- **Instant A/B Loupe Comparison (`1`–`5` Shortcuts &amp; `Spacebar`):** Compare `Original B&W` (`A`, amber badge), `Cleaned L*`, or any previous take directly against your active take (`B`, optical white badge) in synchronized `Split` or `2-Up` views up to `300%–400%` zoom. Click **`Apply`** to load any earlier take's parameters &amp; zones back into the Inspector.
- **25 Languages Built In:** Automatic OS/browser language detection plus an instant top-right **Language Chooser** across all 25 languages (`English`, `Deutsch`, `Français`, `Español`, `Italiano`, `Português`, `Nederlands`, `Svenska`, `Polski`, `Čeština`, `Slovenščina`, `Hrvatski`, `Srpski`, `Български`, `Română`, `Magyar`, `Ελληνικά`, `Shqip`, `Türkçe`, `Русский`, `Українська`, `日本語`, `한국어`, `简体中文`, `繁體中文`).

### 2. Interactive Zone Palette with Local AI Colorist Helper &amp; Guided Albedo Transfer
- **Spatially Isolated Zone Control:** `Qwen3-VL-4B` automatically decomposes every photograph into named foreground, midground, and background zones plus transparent, removable **Neutral Locks** (glass, tires, chrome, steam) so saturated paint or clothing colors never bleed onto neighboring structures.
- **`Refine Edits with AI` &amp; 1-Line `Style Directive`:** Type shorthand notes in any language directly into individual zones (e.g. `crimson red`, `afro american`, `olive drab`) or enter a global style directive (e.g. `Golden Sunset 1955 Kodachrome`, `Cyberpunk Neon`, `Autumn foliage`). `Qwen3-VL-4B` translates them locally in ~4–5 s into precise colorist-grade English pigment, finish, and light-reflection descriptions with 0-ms **`AI Undo`**.
- **Detail-Preserving Tonal Recolor (`Guided Albedo Transfer`):** Enables targeted light/dark surface transformations (such as deeper skin tones or dark enamel paint over pale grayscale values) via frequency separation without losing a single pore, wrinkle, or surface texture.

![Interactive Zone Palette & AI Colorist Helper](docs/screenshots/02_zone_palette_ai_helper.jpg)

### 3. `300% Audit` Diagnostics &amp; Self-Calibrating Hardware ETA
- **`300% Audit` (`Key 5`):** Inspects the automatic quality and edge-bleed diagnostic sheet (`Original Input` vs. `Mastered Luminance L*` vs. `OKLab Restored` with three `300%` high-contrast detail crops) verified by the autonomous VLM Critic Loop.
- **Self-Calibrating Runtime Estimator (`estimator.py`):** Predicts exact runtimes for every setting combination (`FLUX.3 Q6` vs. `Fibo 2.0 Turbo`, `+9B PUP`, cached vs. fresh scene analysis, `1–3` variants, `2× SR`) across NVIDIA CUDA, Apple Silicon Metal, Vulkan, and CPU, and continuously self-calibrates via exponential moving average (`timing_profile.json`).

![300% Quality & Edge Diagnostic Sheet](docs/screenshots/03_300pct_audit.jpg)

### 4. Built-In 1-Click AI Model Manager
- Downloads all required GGUF weights (`FLUX.3 Image Klein Q6_K`, `flux-3-image-klein-pup 9B`, `Fibo 2.0 Edit Turbo`, `Qwen3-VL-4B`, `RealESRGAN_x2`) directly inside the app with HTTP-Range resume, disk-space preflight checks, and live MB/s progress—zero HuggingFace CLI or manual folder setup required.

![1-Click AI Model Manager on NVIDIA CUDA](docs/screenshots/04_model_manager_cuda.jpg)

---

## Benchmarks: Apple M4 Air vs. NVIDIA RTX 3060 Ti

Empirically measured end-to-end stage timings on a fanless **MacBook Air M4 (16 GB Unified Memory · Metal)** and a **Windows 11 PC with NVIDIA GeForce RTX 3060 Ti (8 GB GDDR6 · CUDA 12)**:

| Pipeline Stage / Mode | MacBook Air M4 (16 GB · Metal) | RTX 3060 Ti (8 GB · CUDA 12) |
| :--- | :---: | :---: |
| **Stage 1** — CPU Prep, Border-Crop &amp; `(0..7)` Shift-Invariant De-JPEG | ~0.3 s | **~0.3 – 0.4 s** |
| **Stage 2a** — `Qwen3-VL-4B` Scene Inventory *(1× per photo, cached thereafter)* | 38 – 55 s | **~10 – 11 s** |
| **Stage 2b** — `FLUX.3 9B` Prompt Upsampler (`Q4_K_M` / `UD-Q4_K_XL`) | 37 – 49 s | **~8.5 – 9.5 s** |
| **Stage 3** — `FLUX.3 Image Klein Q6_K` (16 Steps, `--run-once on`) | 360 – 500 s | **~17 – 19 s** |
| **Stage 3** — `Fibo 2.0 Edit Turbo` (4 Steps) | ~210 s | **~11 – 12 s** |
| **Stage 4** — DIS Optical Flow + OKLab Fusion + `300%` VLM Critic | 18 – 22 s | **~4.1 – 4.8 s** |
| **Optional `2×` Super-Resolution** (`RealESRGAN_x2` + 25% original grain) | + 5 – 12 s | **+ ~0.6 s** |
| **AI Zone Helper** (`Refine Edits with AI` / `Style Directive`) | ~18 – 24 s | **~4.0 – 5.5 s** |
| **Total: `Fibo 2.0 Turbo` (warm take / zone edit from cache)** | ~3.9 min | **~18 – 21 s** *(~30 s cold)* |
| **Total: `FLUX.3 Q6_K` + 9B PUP (warm take / zone edit from cache)** | ~7.2 min | **~33 – 35 s** *(~44 – 45 s cold)* |

---

## Install &amp; Quick Start

### macOS (Apple Silicon M1–M5 · 16 GB+ Unified Memory · Metal)

**Option A — Standalone `.dmg` Release (Zero Homebrew Required):**
1. Download **`RestorePhoto-macOS-arm64.dmg`** from [**Releases**](../../releases/latest), open it, and drag **`RestorePhoto.app`** to **`/Applications`**.
2. If macOS Gatekeeper prompts on first launch (ad-hoc signed bundle):
   ```bash
   xattr -cr /Applications/RestorePhoto.app
   ```
3. Launch **RestorePhoto Studio** — static Apple Metal `sd-cli` and `llama-mtmd-cli` binaries (with embedded Metal shaders) are bundled inside the app, and its isolated Python 3.12 runtime bootstraps automatically into `~/Library/Application Support/RestorePhoto/.venv` on first launch.

**Option B — Run / Build from Source:**
```bash
git clone https://github.com/leonsuv/restorephoto.git
cd restorephoto
chmod +x scripts/setup_macos.sh scripts/build_macos.sh
bash scripts/setup_macos.sh
open dist/RestorePhoto.app
```

---

### Windows 11 (NVIDIA CUDA · 8 GB+ VRAM)

The compiled Studio frontend (`desktop-ui/dist`) is pre-checked into the repository—**neither Node.js, Rust, Visual Studio Build Tools, nor the CUDA Toolkit SDK** are required on Windows (only an **NVIDIA GeForce Driver >= 551.x** and Git).

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/leonsuv/restorephoto.git
   cd restorephoto
   ```
2. **Double-click `run_windows.bat`** *(or run `.\run_windows.bat` in PowerShell)*:
   - On first launch, `scripts\setup_windows.ps1` automatically:
     - Installs `uv` and an isolated Python 3.12 virtual environment (`.venv`).
     - Downloads official prebuilt **CUDA 12** binaries (`cudart`/`cublas` included) for `stable-diffusion.cpp` (`.\bin\sd\sd-cli.exe`) and `llama.cpp` (`.\bin\llama\llama-mtmd-cli.exe`) into **strictly isolated subfolders** so their `ggml*.dll` versions never collide.
     - Verifies CUDA GPU detection via `sd-cli.exe --list-devices`.
     - Opens **RestorePhoto Studio** in a native Edge WebView2 desktop window (you can also extract `RestorePhoto-Windows-x64.zip` from [**Releases**](../../releases/latest) into `dist\RestorePhoto\` for the standalone native `RestorePhoto Studio.exe` launcher).
3. **Download Models in 1 Click:**
   - Click **`Models`** in the top-right toolbar and download the **Quality Pack (`FLUX.3 Q6_K` + `9B PUP` + `Qwen3-VL-4B` + `RealESRGAN_x2`)** or **Fast Pack (`Fibo 2.0 Edit Turbo`)**.
   - Drop any historical photograph into the studio and click **`Develop Take V1`**!

#### 8 GB VRAM Best Practices on Windows (e.g. RTX 3060 Ti)
- **Zero CUDA OOM (~5.5 GB Peak VRAM):** Every ML stage runs in a short-lived isolated subprocess; `sd-cli -M dgl --run-once on` unloads the 2.5 GB text encoder from VRAM *before* loading the 4.8 GB `FLUX.3 Q6_K` diffusion transformer. For the 9B Prompt Upsampler, Windows automatically selects `Q4_K_M` (5.63 GB) with `-ngl auto`.
- **Avoid WDDM Shared-RAM Spillover:** Close games or heavy GPU background apps during batch runs so ~6.2–7.0 GB of the 8 GB GDDR6 remain free.

---

## CLI &amp; Batch Usage

```bash
# Restore a single photo (Default: FLUX.3 Image Klein Q6_K + 9B Prompt Upsampler, 1x native resolution)
uv run restore path/to/photo.jpg -o outputs

# Generate 2 historical color variants + deterministic 2x super-resolution (preserving 25% film grain)
uv run restore path/to/photo.jpg --variants 2 --upscale 2x -o outputs

# Batch-restore an entire photo album folder
uv run restore ./family_album/ -o outputs/album

# Fast 4-step mode (Fibo 2.0 Edit Turbo)
uv run restore path/to/photo.jpg --backend fibo2 -o outputs

# Launch the Studio UI in any browser
uv run restore-ui --open-browser

# Run unit, API, and 25-language localization parity tests
uv run pytest -v
```

---

## Architecture

- `src/restorephoto/`
  - `prep.py` — **Stage 1 (CPU):** Auto-border-crop (with sky-safety check), OKLab eigenvalue color-state triage (`grayscale` / `monochrome_tinted` / `faded_polychrome`), shift-invariant `(0..7)` 8×8 JPEG deblocking, 2D-FFT halftone detection, C1 highlight shoulder roll-off &amp; zero-crop `BORDER_REFLECT_101` padding.
  - `describe.py` — **Stage 2 (`llama-mtmd-cli`):** Full foreground/background &amp; achromatic zone inventory via `Qwen3-VL-4B` (with achromatic sanitizer, spatial anti-spill isolation &amp; local AI Zone Colorist Refiner), split-subzone variant hue propagation &amp; official Black Forest Labs 9B `flux-3-image-klein-pup` Prompt Upsampler.
  - `colorize.py` — **Stage 3 (`sd-cli -M dgl`):** Sequential 1:1 zero-crop DGL computation graphs (`--run-once on`) for `FLUX.3 Image Klein` and `Fibo 2.0 Edit Turbo` with content-addressed stage caching &amp; live step progress streaming.
  - `color_math.py` &amp; `fuse.py` — **Stage 4 (CPU):** Modality-invariant DIS Optical Flow micro-alignment with forward-backward consistency gating (`err <= 1.25 px`), exact IEC 61966-2-1 linear sRGB ↔ Björn Ottosson OKLab transforms, confidence-weighted **Edge-Halo Guided Chroma Filter**, frequency-separated **Guided Albedo Transfer**, 12-step hue-preserving constant-lightness gamut bisection &amp; optional `2×` luminance super-resolution (`RealESRGAN_x2` + 25% original grain blend).
  - `critic.py` — **Autonomous Critic-Improver Loop:** Verifies `SSIM(L_ok) >= 0.995`, `p95(flow) <= 6.5 px`, spatial 6×4 anti-sepia &amp; background coverage gates, plus a `300%`-zoom diagnostic sheet VLM audit (up to 3 self-correction rounds).
  - `estimator.py` — Cross-platform hardware baseline profiler (Apple Silicon Metal, NVIDIA CUDA, Vulkan, CPU) with persistent EMA self-calibration and live step-rate ETA.
  - `downloader.py` &amp; `server.py` — Resumable HuggingFace model pack downloader + local FastAPI/SSE Studio server with persistent non-destructive take collections (`collections.json`).
- `desktop-ui/` — React + TypeScript Pro Darkroom Studio frontend with 25-language localization (`src/lib/i18n.ts` + `src/lib/locales.json`, pre-compiled `dist/` tracked in Git).
- `desktop-shell/` — Native cross-platform Rust desktop shell (`tao` + `wry` + `muda`: WebKit `.app` on macOS, Edge WebView2 `.exe` on Windows).
- `scripts/` — `setup_windows.ps1`, `build_windows.ps1`, `setup_macos.sh`, `build_macos.sh`, `package_macos_dmg.sh`, `generate_icons.py`.

---

## Contributing

Contributions, bug reports, benchmarks on additional GPUs/Apple Silicon chips, and translation refinements are welcome! See **[CONTRIBUTING.md](CONTRIBUTING.md)**, **[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)**, and **[SECURITY.md](SECURITY.md)**.

---

## License &amp; Legal Notices

- **Source Code:** **[MIT License](LICENSE)** (`Copyright (c) 2026 leonsuv`).
- **Third-Party Libraries &amp; Model Weights:** No AI model weights (`.gguf`, `.safetensors`, `.pth`) are distributed in this repository or its release binaries; weights are downloaded directly from Hugging Face by the user at runtime and remain subject to their respective upstream model licenses (`FLUX.3 Image Klein`, `Qwen3-VL-4B`, `Fibo 2.0`, `RealESRGAN`). See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for full attribution, trademark disclaimers, and upstream model licensing details.
