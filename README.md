# RestorePhoto Studio

Plattformübergreifende (**Windows 11 NVIDIA CUDA** & **macOS Apple Silicon Metal**), lokal und komplett offline laufende Foto-Restaurations- & Kolorierungs-Suite im Stil von LocalSR — mit integriertem **1-Klick KI-Modell-Manager**, pixelgenauem **Vorher/Nachher-Split-View (bis 400 % Synchron-Zoom)**, historischen Farbvarianten, deterministischem `2×`-Upscaling und interaktivem **Zonen-Farbeditor**.

> **Garantierte Struktur- & Gesichtsidentität (`SSIM(L_ok) >= 0.9996`):** Keine Face-Restoration-GANs (`GFPGAN`/`CodeFormer`), kein direktes Ausgeben weichgezeichneter VAE-Bilder. 100 % der Helligkeitsstruktur, Gesichtszüge, Kleidung, Schriften und des natürlichen Filmkorns stammen über einen analytischen **OKLab-Luminanz-Lock** exakt aus dem schonend bereinigten Originalfoto.

Ausführliche Architektur-, Mathematik- und RTX-3060-Ti-8GB-Tuning-Notizen: **[docs/ENGINEERING_AND_WINDOWS_NOTES.md](docs/ENGINEERING_AND_WINDOWS_NOTES.md)**.

---

## Schnellstart: Windows 11 (z. B. RTX 3060 Ti · 8 GB VRAM)

Das kompilierte Studio-Frontend (`desktop-ui/dist`) liegt bereits fertig im Repo – auf deinem Windows-PC werden **weder Node.js noch Rust noch Visual Studio Build Tools noch das CUDA Toolkit SDK** vorausgesetzt (nur ein aktueller **NVIDIA GeForce Treiber >= 551.x** und Git).

1. **Repository klonen:**
   ```powershell
   git clone https://github.com/leonsuv/restorephoto.git
   cd restorephoto
   ```
2. **Doppelklick auf `run_windows.bat`** *(oder in PowerShell `.\run_windows.bat`)*:
   - Beim allerersten Start führt das Skript automatisch `scripts\setup_windows.ps1` aus:
     - Installiert `uv` + eine isolierte Python-3.12-Umgebung (`.venv`).
     - Lädt die offiziellen vorkompilierten **CUDA-12-Binaries** inkl. `cudart`/`cublas`-DLLs für `stable-diffusion.cpp` (`.\bin\sd\sd-cli.exe`) und `llama.cpp` (`.\bin\llama\llama-mtmd-cli.exe`) in **getrennte Unterordner** (verhindert `ggml.dll`-Versionskonflikte!).
     - Prüft per `sd-cli.exe --list-devices`, ob deine NVIDIA-GPU über CUDA erkannt wird.
     - Öffnet **RestorePhoto Studio** direkt als eigenes Desktop-App-Fenster (Edge WebView2 App-Modus; falls `cargo`/Rust auf dem PC installiert ist, kompiliert es zusätzlich automatisch `dist\RestorePhoto\RestorePhoto Studio.exe`).
3. **Modelle in der App mit 1 Klick laden:**
   - Beim ersten Öffnen erscheint automatisch der **KI-Modell-Manager & Download-Assistent**.
   - Klicke beim **Qualitäts-Paket (Empfohlen · FLUX.3 Q6_K + 9B Prompt-Upsampler + Szenen-KI + 2× Upscaler, ~14,7 GB)** auf **`Paket laden`**.
   - Danach einfach Fotos per Drag & Drop hineinziehen und auf **`Foto jetzt restaurieren`** klicken!

### Wichtige Praxis-Tipps für 8 GB VRAM unter Windows (RTX 3060 Ti)
- **Kein VRAM-Overflow:** Unsere Pipeline startet niemals zwei Modelle gleichzeitig und entlädt in `sd-cli` (`--run-once on`) den 2,5-GB-Text-Encoder wieder aus dem VRAM, *bevor* das 4,8-GB-`FLUX.3 Q6_K`-Modell lädt (~5,5 GB Peak-VRAM). Für den 9B-Prompt-Upsampler nutzt Windows automatisch `Q4_K_M` (5,63 GB) mit `-ngl auto`, sodass `llama.cpp` exakt den freien VRAM belegt und niemals mit `CUDA out of memory` abstürzt.
- **WDDM-Bremse vermeiden:** Schließe während eines Durchlaufs Spiele oder Browser mit vielen hardwarebeschleunigten Video-/3D-Tabs, damit Windows mindestens ~6,2–6,8 GB der 8 GB VRAM frei hat und der NVIDIA-Treiber keine Tensoren über PCIe in den normalen System-RAM auslagert.
- **Erwartete Laufzeit auf der RTX 3060 Ti (8 GB):**
  - *Maximale Treue (`FLUX.3 Q6_K` + Upsampler, 16 Steps)*: **ca. 70 – 95 Sekunden pro Bild** *(vs. ~7,5–8,5 Min. auf dem lüfterlosen MacBook Air M4)*.
  - *Schnell-Modus (`Fibo 2.0 Edit Turbo`, 4 Steps)*: **ca. 25 – 40 Sekunden pro Bild**.
  - *`2×` Schärfe-Upscaling (`RealESRGAN_x2`)*: **+ ca. 1 – 2 Sekunden**.

---

## Schnellstart: macOS (Apple Silicon M1–M4 · 16 GB+ Unified Memory)

```bash
git clone https://github.com/leonsuv/restorephoto.git
cd restorephoto
chmod +x scripts/setup_macos.sh scripts/build_macos.sh
bash scripts/setup_macos.sh
open dist/RestorePhoto.app
```

Alternativ direkt im Browser starten:
```bash
uv run restore-ui --open-browser
```

---

## Kommandozeilen-Nutzung (CLI & Batch auf Windows + macOS)

```bash
# Einzelbild restaurieren (Standard: FLUX.3 Image Klein Q6_K + 9B Prompt-Upsampler, 1x Originalauflösung)
uv run restore pfad/zum/foto.jpg -o outputs

# 2 historische Farbvarianten (z. B. Fahrzeuglack / Kleidung) + deterministisches 2x-Upscaling (mit 25 % Filmkorn)
uv run restore pfad/zum/foto.jpg --variants 2 --upscale 2x -o outputs

# Ganzen Foto-Ordner im Batch restaurieren
uv run restore ./mein_fotoalbum/ -o outputs/album

# Schneller 4-Step-Modus (Fibo 2.0 Edit Turbo)
uv run restore pfad/zum/foto.jpg --backend fibo2 -o outputs

# Unit- & API-Tests ausführen
uv run pytest -v
```

---

## Projektstruktur

- `src/restorephoto/`
  - `prep.py` — **Stage 1 (CPU):** Auto-Border-Crop, OKLab-Farbzustands-Triage (Grau / Sepia / Verblasstes Farbfoto), shift-invariantes `(0..7)` 8×8-De-JPEG, 2D-FFT-Halftone-Prüfung, C1-Highlight-Roll-off & Zero-Crop-Reflect-Padding.
  - `describe.py` — **Stage 2 (`llama-mtmd-cli`):** Lückenloses Vorder-/Hintergrund- & Achromatic-Zoneninventar via `Qwen3-VL-4B`, Subzonen-Farbpropagierung für Varianten & offizieller BFL 9B `flux-3-image-klein-pup` Prompt-Upsampler.
  - `colorize.py` — **Stage 3 (`sd-cli -M dgl`):** Sequenzielle 1:1-Zero-Crop-DGL-Graphen (`--run-once on`) für `FLUX.3 Image Klein` und `Fibo 2.0 Edit Turbo` inkl. inhaltsadressiertem Stage-Caching & Live-Step-Streaming.
  - `color_math.py` & `fuse.py` — **Stage 4 (CPU):** Kontrastinvariantes DIS-Optical-Flow-Alignment mit Vorwärts-Rückwärts-Konsistenzgate, exakte lineare sRGB ↔ Ottosson-OKLab-Matrizen, konfidenzgewichteter **Edge-Halo Guided Chroma Filter**, Film-Toe/Shoulder-Neutralisierung, 12-Schritt-Gamut-Bisektion und optionales `2×`-Luminanz-Upscaling (`RealESRGAN_x2` + 25 % Original-Filmkorn).
  - `critic.py` — **Autonomer Critic-Improver-Loop:** Prüft `SSIM(L_ok) >= 0.995`, `p95(flow) <= 6.5 px`, räumliche Anti-Sepia-/Hintergrund-Abdeckung sowie einen `300 %`-Zoom-Diagnosebogen per VLM (max. 3 Selbstkorrektur-Runden).
  - `downloader.py` & `server.py` — Resumable HuggingFace-Model-Downloader + lokaler FastAPI/SSE-Engine-Server.
- `desktop-ui/` — React + TypeScript Studio-Frontend (`dist/` vorkompiliert eingecheckt).
- `desktop-shell/` — Native plattformübergreifende Rust-Desktop-Shell (`wry`/`tao`/`muda`: WebKit `.app` unter macOS, Edge WebView2 `.exe` unter Windows).
- `scripts/` — `setup_windows.ps1`, `build_windows.ps1`, `setup_macos.sh`, `build_macos.sh`, `generate_icons.py`.
