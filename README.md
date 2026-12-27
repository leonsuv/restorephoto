# RestorePhoto Studio

Plattformübergreifende (**Windows 11 NVIDIA CUDA** & **macOS Apple Silicon Metal**), lokal und 100 % offline laufende Foto-Restaurations- & Kolorierungs-Workstation — mit **Pro-Darkroom-UI**, nicht-destruktiven **Fassungs-Sammlungen (`V1`, `V2`, `V3` …)**, pixelgenauer **A/B-Split-Loupe (bis 400 % Synchron-Zoom)**, interaktiver **Zonen-Palette mit KI-Farbhelfer**, selbstkalibrierender **Live-Laufzeitschätzung (ETA)**, deterministischem `2×`-Upscaling und integriertem **1-Klick KI-Modell-Manager**.

![RestorePhoto Studio — Pro Darkroom Split Workstation](docs/screenshots/01_studio_darkroom_split.jpg)

> **Garantierte Struktur- & Gesichtsidentität (`SSIM(L_ok) >= 0.995`, typisch `0.9990 – 0.9998`):** Keine Face-Restoration-GANs (`GFPGAN`/`CodeFormer`), kein direktes Ausgeben weichgezeichneter VAE-Bilder. 100 % der hochfrequenten Helligkeitsstruktur, Poren, Falten, Kleidungstexturen, Schriften und des natürlichen Filmkorns stammen über einen analytischen **OKLab-Luminanz-Lock** mit DIS-Optical-Flow-Alignment und konfidenzgewichtetem Edge-Halo Guided Filter exakt aus dem Originalfoto.

Ausführliche Architektur-, Farbmathematik- und RTX-3060-Ti-8GB-Tuning-Notizen: **[docs/ENGINEERING_AND_WINDOWS_NOTES.md](docs/ENGINEERING_AND_WINDOWS_NOTES.md)**.

---

## Vorher / Nachher & Zonen-Kontrolle (Beispiele)

![Vorher / Nachher Restaurierungs-Beispiele](docs/screenshots/05_before_after_showcase.jpg)

---

## Studio-Highlights (`v0.3.0`)

### 1. Pro-Darkroom-Workstation & Nicht-destruktive Fassungs-Sammlungen
- **Mehrere Fassungen pro Quellfoto (`V1`, `V2`, `V3` …):** Jeder Lauf mit anderem Modell (`FLUX.3 Q6` vs. `Fibo 2.0 Turbo`), Seed, OKLab-Farbdichte oder Zonen-Edit legt eine eigene Version im unteren **Fassungs-Filmstreifen** an, statt frühere Ergebnisse zu überschreiben.
- **Freier A/B-Vergleich (`1`–`5` Shortcuts & `Leertaste`):** Vergleiche im Split-Slider oder `2-Up`-Modus jederzeit das `Original S/W` (`A`, gelb markiert) oder eine beliebige frühere Fassung direkt mit deiner aktuellen Fassung (`B`, weiß markiert). Mit **`Übernehmen`** lädst du alle Parameter & Zonen einer früheren Fassung mit einem Klick zurück in den Inspector.

### 2. Interaktive Zonen-Palette mit lokalem KI-Farbhelfer & Albedo-Umfärbung
- **Räumlich isolierte Zonen-Kontrolle:** `Qwen3-VL-4B` zerlegt jedes Foto automatisch in benannte Vorder-, Mittel- und Hintergrundzonen plus transparente **Neutral-Schutz-Zonen** (Glas, Reifen, Chrom, Dampf), damit kräftige Lack- oder Kleidungsfarben nicht auf Nachbarobjekte oder Gebäude abfärben.
- **`Edits mit KI verfeinern (~4–5 s)` & `Stil-Impuls`:** Schreibe kurze Notizen auf Deutsch oder Englisch direkt in einzelne Zonen (z. B. `knallrot`, `afro american`, `cyberpunk sky`) oder gib oben einen 1-Zeilen-Stil-Impuls für das gesamte Bild ein (z. B. `Goldener Sonnenuntergang 1955 Kodachrome`, `Cyberpunk Neon`). `Qwen3-VL-4B` übersetzt sie lokal in präzise englische Pigment- und Lichtreflexions-Beschreibungen inkl. 0-ms-`KI-Undo`.
- **Detailerhaltende Tonwert-Umfärbung (`Guided Albedo Transfer`):** Erlaubt gezielte Hell/Dunkel-Umfärbungen (z. B. dunkle Hauttöne oder tiefer Lack auf hellem Grauwert) per Frequenzseparation, ohne eine einzige Pore, Falte oder Gewebestruktur zu verlieren.

![Zonen-Palette & KI-Farbhelfer](docs/screenshots/02_zone_palette_ai_helper.jpg)

### 3. `300% Audit`-Diagnose & Selbstkalibrierende Hardware-ETA
- **`300% Audit` (`Taste 5`):** Zeigt für jede Fassung den automatischen Qualitäts- & Kantendiagnosebogen (`Original Input` vs. `Mastered Luminance L*` vs. `OKLab Restored` inkl. drei `300 %`-Detail-Crops), den auch der autonome VLM-Critic prüft.
- **Selbstkalibrierende Laufzeit-Schätzung (`estimator.py`):** Zeigt vorab für jede Einstellungskombination (`FLUX.3 Q6` vs. `Fibo 2.0 Turbo`, `+9B PUP`, gecachte vs. neue Szenenanalyse, `1–3` Varianten, `2× SR`) die erwartete Laufzeit auf deinem Rechner und kalibriert sich nach jedem echten Lauf per exponentiellem gleitendem Durchschnitt (`%LOCALAPPDATA%\RestorePhoto\timing_profile.json`) automatisch nach.

![300% Qualitäts- & Kantendiagnosebogen](docs/screenshots/03_300pct_audit.jpg)

### 4. Integrierter 1-Klick KI-Modell-Manager
- Lädt alle benötigten GGUF-Gewichte (`FLUX.3 Image Klein Q6_K`, `flux-3-image-klein-pup 9B`, `Fibo 2.0 Edit Turbo`, `Qwen3-VL-4B`, `RealESRGAN_x2`) mit Wiederaufnahme (Resume) und Live-MB/s-Anzeige direkt in der App herunter.

![1-Klick KI-Modell-Manager auf RTX 3060 Ti CUDA](docs/screenshots/04_model_manager_cuda.jpg)

---

## Gemessene Laufzeiten: Apple M4 Air vs. NVIDIA RTX 3060 Ti (8 GB CUDA 12)

| Modus / Pipeline-Stufe | MacBook Air M4 (16 GB · Metal, gemessen) | RTX 3060 Ti (8 GB · CUDA 12, gemessen) |
| :--- | :---: | :---: |
| **Stufe 1** — CPU Prep, Border-Crop & `(0..7)` De-JPEG | ~0,3 s | **~0,3 – 0,4 s** |
| **Stufe 2a** — `Qwen3-VL-4B` Szenen-Inventar *(1× pro Foto, danach gecacht)* | 38 – 55 s | **~10 – 11 s** |
| **Stufe 2b** — `FLUX.3 9B` Prompt-Upsampler (`Q4_K_M`, `-ngl auto`) | 37 – 49 s | **~8,5 – 9,5 s** |
| **Stufe 3** — `FLUX.3 Image Klein Q6_K` (16 Steps, `--run-once on`) | 360 – 500 s | **~17 – 19 s** |
| **Stufe 3** — `Fibo 2.0 Edit Turbo` (4 Steps) | ~210 s | **~11 – 12 s** |
| **Stufe 4** — DIS-Flow + OKLab-Fusion + `300 %`-VLM-Critic | 18 – 22 s | **~4,1 – 4,8 s** |
| **Optional `2×` Super-Resolution** (`RealESRGAN_x2` + 25 % Originalkorn) | + 5 – 12 s | **+ ~0,6 s** |
| **KI-Zonen-Helfer** (`Edits mit KI verfeinern` / `Stil-Impuls`) | ~18 – 24 s | **~4 – 5,5 s** |
| **Gesamt: `Fibo 2.0 Turbo` (weitere Fassung / Zonen-Edit aus Cache)** | ~3,9 Min. | **~18 – 21 s** *(~30 s kalt)* |
| **Gesamt: `FLUX.3 Q6_K` + 9B-PUP (weitere Fassung / Zonen-Edit aus Cache)** | ~7,2 Min. | **~33 – 35 s** *(~44 – 45 s kalt)* |

---

## Schnellstart: Windows 11 (NVIDIA CUDA · ab 8 GB VRAM)

Das kompilierte Studio-Frontend (`desktop-ui/dist`) liegt bereits fertig im Repo – auf deinem Windows-PC werden **weder Node.js noch Rust noch Visual Studio Build Tools noch das CUDA Toolkit SDK** vorausgesetzt (nur ein aktueller **NVIDIA GeForce Treiber >= 551.x** und Git).

1. **Repository klonen:**
   ```powershell
   git clone https://github.com/leonsuv/restorephoto.git
   cd restorephoto
   ```
2. **Doppelklick auf `run_windows.bat`** *(oder in PowerShell `.\run_windows.bat`)*:
   - Beim ersten Start führt das Skript automatisch `scripts\setup_windows.ps1` aus:
     - Installiert `uv` + eine isolierte Python-3.12-Umgebung (`.venv`).
     - Lädt die offiziellen vorkompilierten **CUDA-12-Binaries** inkl. `cudart`/`cublas`-DLLs für `stable-diffusion.cpp` (`.\bin\sd\sd-cli.exe`) und `llama.cpp` (`.\bin\llama\llama-mtmd-cli.exe`) in **strikt getrennte Unterordner** (verhindert `ggml.dll`-Konflikte).
     - Prüft per `sd-cli.exe --list-devices`, ob deine NVIDIA-GPU über CUDA erkannt wird.
     - Öffnet **RestorePhoto Studio** als eigenes Desktop-App-Fenster (Edge WebView2; falls Rust/`cargo` installiert ist, wird automatisch auch die native `dist\RestorePhoto\RestorePhoto Studio.exe` gebaut — alternativ direkt im GitHub-Release als `RestorePhoto-Windows-x64.zip` enthalten).
3. **Modelle in der App mit 1 Klick laden:**
   - Öffne oben rechts **`Modelle`** und klicke beim **Qualitäts-Paket (`FLUX.3 Q6_K` + `9B PUP` + `Qwen3-VL-4B` + `RealESRGAN_x2`)** oder **Schnell-Paket (`Fibo 2.0 Edit Turbo`)** auf **`Paket laden`**.
   - Fotos per Drag & Drop hineinziehen und unten rechts auf **`+ Fassung V1 entwickeln`** klicken!

### Wichtige Praxis-Tipps für 8 GB VRAM unter Windows (RTX 3060 Ti)
- **Kein VRAM-Overflow (~5,5 GB Peak):** Jede ML-Stufe läuft in einem isolierten Kurzzeit-Subprozess; `sd-cli -M dgl --run-once on` entlädt den 2,5-GB-Text-Encoder wieder aus dem VRAM, *bevor* das 4,8-GB-`FLUX.3 Q6_K`-Modell lädt. Für den 9B-Prompt-Upsampler nutzt Windows automatisch `Q4_K_M` (5,63 GB) mit `-ngl auto`, sodass niemals `cudaMalloc out of memory` auftritt.
- **WDDM-Auslagerung vermeiden:** Schließe während größerer Batch-Läufe Spiele oder stark GPU-lastige Hintergrundprogramme, damit ~6,2–7,0 GB der 8 GB GDDR6 frei bleiben.

---

## Schnellstart: macOS (Apple Silicon M1–M4 · 16 GB+ Unified Memory)

```bash
git clone https://github.com/leonsuv/restorephoto.git
cd restorephoto
chmod +x scripts/setup_macos.sh scripts/build_macos.sh
bash scripts/setup_macos.sh
open dist/RestorePhoto.app
```

Alternativ plattformübergreifend direkt im Browser starten:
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
  - `describe.py` — **Stage 2 (`llama-mtmd-cli`):** Lückenloses Vorder-/Hintergrund- & Achromatic-Zoneninventar via `Qwen3-VL-4B` (inkl. Achromatic-Sanitizer, räumlicher Anti-Spill-Isolierung & lokalem KI-Zonen-Refiner), Subzonen-Farbpropagierung & offizieller BFL 9B `flux-3-image-klein-pup` Prompt-Upsampler.
  - `colorize.py` — **Stage 3 (`sd-cli -M dgl`):** Sequenzielle 1:1-Zero-Crop-DGL-Graphen (`--run-once on`) für `FLUX.3 Image Klein` und `Fibo 2.0 Edit Turbo` inkl. inhaltsadressiertem Stage-Caching & Live-Step-Streaming.
  - `color_math.py` & `fuse.py` — **Stage 4 (CPU):** Kontrastinvariantes DIS-Optical-Flow-Alignment mit Vorwärts-Rückwärts-Konsistenzgate, exakte lineare sRGB ↔ Ottosson-OKLab-Matrizen, konfidenzgewichteter **Edge-Halo Guided Chroma Filter**, frequenzseparierter **Guided Albedo Transfer**, 12-Schritt-Gamut-Bisektion und optionales `2×`-Luminanz-Upscaling (`RealESRGAN_x2` + 25 % Original-Filmkorn).
  - `critic.py` — **Autonomer Critic-Improver-Loop:** Prüft `SSIM(L_ok) >= 0.995`, `p95(flow) <= 6.5 px`, räumliche Anti-Sepia-/Hintergrund-Abdeckung sowie einen `300 %`-Zoom-Diagnosebogen per VLM (max. 3 Selbstkorrektur-Runden).
  - `estimator.py` — Plattformübergreifendes Hardware-Baseline-Profil (Apple Silicon Metal, NVIDIA CUDA, Vulkan, CPU) mit EMA-Selbstkalibrierung und Live-Warteschlangen-ETA.
  - `downloader.py` & `server.py` — Resumable HuggingFace-Model-Downloader + lokaler FastAPI/SSE-Studio-Server mit persistenten Fassungs-Sammlungen (`collections.json`).
- `desktop-ui/` — React + TypeScript Pro-Darkroom-Frontend (`dist/` vorkompiliert eingecheckt).
- `desktop-shell/` — Native plattformübergreifende Rust-Desktop-Shell (`wry`/`tao`/`muda`: WebKit `.app` unter macOS, Edge WebView2 `.exe` unter Windows).
- `scripts/` — `setup_windows.ps1`, `build_windows.ps1`, `setup_macos.sh`, `build_macos.sh`, `package_macos_dmg.sh`, `generate_icons.py`.
