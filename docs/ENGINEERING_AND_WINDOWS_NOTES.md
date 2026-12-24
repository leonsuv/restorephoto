# Engineering, Color-Science & Windows RTX 3060 Ti (8 GB) Notes

Dieses Dokument bündelt sämtliche technischen Erkenntnisse, Architektur-Entscheidungen, gemessenen Benchmarks und Windows/CUDA-Hinweise aus Entwicklung und Validierung von **RestorePhoto Studio**.

---

## 1. Warum Standard-Tools bei historischen Fotos systematisch scheitern

1. **Klassische Lab-Schätzer (`DDColor`, `DeOldify`, diverse Online-Restorer):**
   - Sobald ein altes Foto überstrahlten Himmel ohne Wolkenzeichnung (`L* > 95`), flaue Schatten (`p0.5 ~ 12 %`), WhatsApp-Doppel-JPEG-Artefakte und überwiegend natürliche Materialien (Holz, Erde, Stroh, staubiges Metall) zeigt, fehlen dem Klassifikator sichere Farbanker für Blau oder Grün.
   - Das Modell fällt im `a*/b*`-Raum auf den statistischen Mittelwert historischer Trainingsdaten zurück: **einheitliches Gelbbraun / Sepia** (nur Gesichter bekommen etwas Rosa). Selbst vorheriges Entfärben des Inputs ändert daran nichts.
2. **Rohe Diffusions-Bildeditoren (`Qwen Image Edit`, rohes `FLUX` ohne Luminanz-Lock):**
   - Re-encodieren und decodieren das gesamte RGB-Bild durch einen 8×8-Latent-VAE.
   - Verändern dabei die Helligkeitsstruktur (`L*`): Gesichter werden durch generische KI-Gesichter glattgebügelt, Hüte/Kleidung umgeformt, Schriften auf Schildern zerstört und Kanten verbogen.
   - Ohne explizites Zonen-Inventar im Prompt („restore and colorize this photo“) färben Edit-Modelle außerdem oft nur das Hauptobjekt in der Bildmitte ein (oder lassen Lackfarbe über die Windschutzscheibe laufen), während Hintergrundhäuser, Zäune und Himmel grau oder sepia bleiben (*Selective-Color-Falle*).
3. **Das physikalische sRGB-Gamut-Problem in ausgebrannten Lichtern:**
   - Bei einer Helligkeit von `L_ok ≈ 0.98` hat der sRGB-Farbwürfel physikalisch fast null Volumen für negative `b`-Werte (Blau). Legt man die originale `L = 0.98`-Helligkeit ungeändert über einen blauen Himmelskanal, clippt der Blaukanal bei `255` und der Himmel wird im Endergebnis sofort wieder reinweiß oder gelblich.

---

## 2. Wie unsere 4-Stufen-Pipeline jedes dieser Probleme mathematisch löst

### Stage 1 (`prep.py` — CPU)
- **Auto-Border-Crop mit Himmels-Schutz:**
  - Weiße Papier-/Scanränder am Bildrand verleiten Edit-Modelle dazu, das Bild als „alten Vintage-Papierabzug“ zu interpretieren und Sepia beizubehalten.
  - Unser Detektor prüft pro Randstreifen gleichzeitig: (a) hohe Quantil-Uniformität (`>= 78–82 %` sehr hell oder sehr dunkel), (b) minimale tangentiale Textur entlang der Kante und (c) einen klaren Intensitätssprung ins Bildinnere. Dadurch wurde z. B. der `21 px` schmale rechte Papierrand des SMZ-S-3A-Fotos exakt abgeschnitten, während heller Himmel am oberen Rand niemals fälschlich beschnitten wird.
- **OKLab-Eigenwert-Triage & Shift-invariantes `(0..7)` 8×8-De-JPEG:**
  - Prüft über die Kovarianz-Eigenwerte der `(a, b)`-Verteilung automatisch, ob ein Graustufenbild, ein monochromer Sepia-/Farbstich (wird komplett verworfen) oder ein verblasstes echtes Farbfoto (Restfarbwinkel werden als weicher Hinweis an Stage 2 übergeben) vorliegt.
  - WhatsApp- oder nachträglich beschnittene JPEGs haben oft ein **verschobenes 8×8-DCT-Blockraster**. `measure_jpeg_and_halftone` misst Blockkanten über alle Offsets `(ox, oy) in 0..7` (fand beim Testbild exakt Offset `(7, 7)` mit Blockiness `0.422`) und trennt JPEG-Gitter im 2D-FFT-Spektrum sauber von echten gedruckten Zeitungsrastern (`halftone_score = 0.0` statt Fehlalarm wie in LocalSR).
  - Geglättet werden ausschließlich flache Blockstufen an den gefundenen 8×8-Nähten sowie leichter Mosquito-Saum neben harten Kanten – Poren, Wimpern, Holzmaserung und Filmkorn bleiben unangetastet.
- **Gamut-gerechtes Tonwert-Mastering (`L_mastered`):**
  - Verankert milchige Schatten sanft am `0,5.` Perzentil (max. `-0.065` Hub, blendet bis `L = 0.55` weich aus).
  - Rollt überstrahlte Lichter ab `knee = 0.865` über eine C1-stetige `tanh`-Schulterkurve auf `~0.928` (`sRGB ~237/255`) ab und injiziert `65 %` des lokalen Hochfrequenz-Details zurück.
  - **Warum genau `~0.925` der Sweet-Spot ist:** Bei `sRGB ≈ 236/255` wirkt neutraler Schnee (`Chroma ≈ 0`, z. B. `RGB [235, 236, 238]`) für das Auge weiterhin knackig schneeweiß ohne digitales `255`-Ausfressen, während gleichzeitig ein natürliches, blasses Winter-/Tageslicht-Himmelblau (`RGB [214, 234, 251]`) komplett ohne Kanal-Clipping in den sRGB-Würfel passt!
- **Zero-Crop Reflect-Padding (`BORDER_REFLECT_101`):**
  - `stable-diffusion.cpp` schneidet Referenzbilder (`-r`) intern per `center_crop_reference` zu, wenn die Abmessungen kein Vielfaches von `16` sind – beim späteren Rückskalieren verschieben sich sonst alle Ränder um mehrere Pixel.
  - Wir skalieren das Chrominanz-Referenzbild mit `INTER_AREA` auf `~0.36 MP` (Seitenverhältnis exakt erhalten), padden per `BORDER_REFLECT_101` auf Vielfache von `16`, übergeben es in unserem eigenen `.dgl`-Skript **1:1 ohne internes Resizing** an `vae_encode` und schneiden nach `sd-cli` exakt die Pad-Pixel wieder ab.

### Stage 2 (`describe.py` — `llama-mtmd-cli`)
- **`Qwen3-VL-4B-Instruct` Szenen-Inventar (`scene_spec.json`):**
  - Inventarisiert jedes sichtbare Vorder-, Mittel- und Hintergrundelement mit gedämpften Realwelt-Tageslichtfarben (erkannte beim Testbild vollautomatisch die russische Winter-Dorfszene inklusive Schnee auf den Dächern und am Boden, die Trennung zwischen Lackblech und beigem Stoffverdeck, Holzhäuser, Lattenzaun, Strohhaufen und Himmel).
  - Listet **explizit `achromatic_zones`** (klare Windschutzscheibe, dunkle Gummireifen, Chromringe, weißer Schnee, Augenweiß/Sklera, tiefer Innenraumschatten), damit keine Karosseriefarbe auf Scheiben oder Reifen blutet.
  - **Subzonen-Farbpropagierung für Varianten:** Teilt das VLM ein Hauptobjekt in mehrere Zonen auf (z. B. `Car body panels` + `Car front fender and bumper`), überträgt `_zones_for_variant` die Alternativfarbe (z. B. Sowjet-Taubenblaugrau statt Olivgrün) automatisch auf alle lackierten Teilzonen desselben Hauptobjekts, lässt aber andersfarbige Anbauteile (`Car canvas roof` in Beige, `Car tire` in Anthrazit) unberührt.
- **Offizieller BFL 9B Prompt-Upsampler (`flux-3-image-klein-pup`):**
  - `FLUX.3 Image Klein` ist von Black Forest Labs explizit auf die langen, räumlich verankerten Prosacaptions von `flux-3-image-klein-pup` (Qwen3.5-9B Fine-Tune) trainiert.
  - Wichtiger `llama-mtmd-cli`-Fund: Übergibt man `--jinja` zusammen mit `-sys`, evaluiert `llama-mtmd-cli` die System-Message isoliert vor der User-Message und triggert im Qwen3.5-Jinja-Template `No user query found in messages`. Ohne `--jinja` nutzt `llama.cpp` sein natives ChatML-Template und läuft fehlerfrei; eventuelle `<think>...</think>`-Präfixe werden deterministisch entfernt.

### Stage 3 (`colorize.py` — `sd-cli -M dgl --run-once on`)
- **Sequenzielles Modell-Unloading im DGL-Graphen:**
  - Reihenfolge im `.dgl`-Skript: `load_text_encoder` → `encode_prompt` → *(Text-Encoder wird durch `--run-once on` freigegeben!)* → `load_vae` & `vae_encode` → `load_dit` → `sample` (16 Euler-Steps, `CFG 1.0`) → *(DiT wird freigegeben!)* → `vae_decode` (`512×512` Tiling).
  - Wichtiger Performance-Fund: In den Standard-DGL-Templates von `stable-diffusion.cpp` steht `params_backend = "cpu"`. Entfernt man `params_backend = "cpu"`, legt der Residency-Manager von `sd-cli` das komplette `Q6_K`-DiT in **einem zusammenhängenden GPU-Segment** ab (verhindert ständiges Segment-Streaming pro Step).
  - **Warum `~0.36–0.42 MP` für den DiT-Farbpass ideal sind:** Da Stage 4 100 % der Helligkeit (`L*`) durch das volle `1×`- bzw. `2×`-Original ersetzt und das menschliche Auge hochfrequente Schärfe fast ausschließlich über `L*` wahrnimmt, vervierfacht das kompakte Chrominanz-Raster die DiT-Geschwindigkeit (`O(N^2)` Attention über gekoppelte Ziel- + Referenz-Tokens) ohne sichtbaren Qualitätsverlust.

### Stage 4 (`color_math.py`, `fuse.py`, `critic.py`)
1. **Modalitäts-invariantes DIS-Optical-Flow-Micro-Alignment:**
   - Ein roher Optical Flow auf Grauwerten verletzt die *Brightness Constancy*, sobald das Farbmodell z. B. dunklen Lack vor hellem Holz anders gewichtet.
   - Wir berechnen `DISOpticalFlow` vorwärts und rückwärts auf lokal mittelwert- und varianznormalisierten Struktur- plus Sobel-Kantenkarten, prüfen die Roundtrip-Konsistenz (`||f_fwd + f_bwd|| <= 1.25 px`), dämpfen Ausreißer `> 5 px` weich auf `0` und ziehen kleine 1–4 px Kantenverschiebungen per `cv2.remap` exakt auf die Originalgeometrie zurück.
2. **Exakte lineare sRGB ↔ Ottosson-OKLab-Transformation:**
   - Zwingend mit IEC-61966-2-1-Linearisierung (`<= 0.04045 -> c / 12.92`, sonst `((c + 0.055)/1.055)^2.4`) vor der Ottosson-LMS-Kubikwurzel-Matrix. Im Gegensatz zu CIELAB kippt OKLab in hellen Blautönen (Himmel) nicht ins Violette/Türkise.
3. **Edge-Halo Confidence-Weighted Guided Chroma Filter:**
   - Ein einfacher einzelner Guided-Filter-Pass lässt bei 4–5 px breiten 8×8-VAE-Farbsäumen noch ~60 % des Saums neben harten Kanten stehen.
   - Unsere konfidenzgewichtete Variante (`guided_filter_chroma` in `color_math.py`) gewichtet das 4-Pixel-Streuband direkt an starken Helligkeitsgradienten (`|\nabla L|`) auf `w ≈ 0.03` herunter, sodass das lokale lineare Farbmodell `q = A * L + B` aus den sauberen Objekt-Innenräumen gefittet wird und **messerscharf auf das exakte 1-Pixel-Helligkeitsprofil der Originalkante einrastet** (>95 % Halo-Eliminierung in `test_guided_filter_snaps_blurred_color_to_sharp_edge`).
4. **Film-Toe/Shoulder-Neutralisierung & Analytische 12-Schritt-Gamut-Bisektion:**
   - Tiefste Schatten (`L_ok < 0.18`, Reifen/Innenräume) und Spitzlichter (`L_ok > 0.945`, Chromglanz) werden sanft entsättigt.
   - Jedes Out-of-Gamut-Pixel wird bei **konstantem `L_mastered_ok`** und **konstantem Farbtonwinkel `atan2(b, a)`** per vektorisierter 12-Schritt-Bisektion exakt auf die Kante des linearen `[0, 1]`-sRGB-Würfels skaliert. Dadurch entsteht **null Helligkeitsverzerrung durch RGB-Clipping** (`SSIM(L_ok) = 0.99969 – 0.99984`).
5. **Autonomer Critic-Loop:**
   - Kombiniert harte numerische Gates (`SSIM >= 0.995`, ungeclamptes `p95(flow) <= 6.5 px`, räumliche 6×4-Grid-Hintergrundabdeckung & orthogonale `(a,b)`-Farbstreuung gegen Sepia-Kollaps) mit einem **300-%-Zoom-Diagnosebogen**, den `Qwen3-VL-4B` visuell prüft.
   - Live-Beweis aus der Validierung: Bei Variante 2 des SMZ-S-3A erzeugte `seed=1042` eine lokale Kanten-Drift von `p95_flow = 7.39 px` (`> 6.5 px`). Der Critic verwarf den Lauf automatisch, schärfte den Kontur-Prompt nach und erzielte in Runde 2 (`seed=1179`) **`p95_flow = 0.51 px`**!

---

## 3. Empirischer Modell-Benchmark (MacBook Air M4 · 16 GB) & RTX 3060 Ti (8 GB) Vergleich

### A. Modell-Shootout (`FLUX.3 Image Klein Q6_K + pup` vs. `Fibo 2.0 Edit Turbo Q4_K_M`)
Gemessen mit `/usr/bin/time -l` auf demselben Eingangsbild:
- **`FLUX.3 Image Klein (Q6_K, 16 Steps) + 9B pup` (Default-Sieger):**
  - **5,58 GB Peak Physical Footprint** auf M4 Air, `p95_flow = 0.56 – 1.66 px`, `SSIM(L_ok) = 0.99969`.
  - Hält weißen Winterschnee kühl-weiß, trifft natürliche Hauttöne ohne Übersättigung und trennt blassen Winterhimmel sauber vom Holz.
- **`Fibo 2.0 Edit Turbo (Q4_K_M, 4 Steps)` (Optionaler `--backend fibo2` Schnellmodus):**
  - ~2× schneller (`246 s` vs. `487 s` auf M4), `6,80 GB` Peak-RAM, neigt bei hellen Boden-/Schneeflächen jedoch zu einer warm-gelblichen Tönung und stärkerer Hautsättigung.

### B. Windows 11 + RTX 3060 Ti (8 GB VRAM) Detail-Hinweise
1. **Isolierte Binärordner `bin\sd\` und `bin\llama\` nicht zusammenwerfen:**
   - Sowohl `stable-diffusion.cpp` als auch `llama.cpp` liefern eigene `ggml*.dll`-Bibliotheken aus, die auf unterschiedlichen Commit-Ständen basieren. `scripts\setup_windows.ps1` installiert sie absichtlich getrennt in `.\bin\sd\` und `.\bin\llama\`; `models.py` löst beide Pfade automatisch auf.
2. **VRAM-Belegung & real gemessene Laufzeiten auf RTX 3060 Ti (8,0 GB GDDR6, CUDA 12):**
   - **Stage 1 (CPU Prep & De-JPEG):** **~0,38 s** (`0,16 – 0,53 s`).
   - **Stage 2a (`Qwen3-VL-4B` Szenen-Inventar):** ~3,1 GB RAM / ~3,5 GB VRAM → **~11,0 s** (einmalig pro Foto, danach gecacht).
   - **Stage 2b (`FLUX.3 9B pup Q4_K_M`, `-ngl auto`):** ~5,5 GB Peak → **~8,8 s** ohne CUDA-OOM.
   - **Stage 3 (`FLUX.3 Q6_K`, 16 Steps):** Durch `--run-once on` liegt das DiT komplett im GDDR6-VRAM → **~18,0 s** (`~0,9 s/Step` inkl. Load).
   - **Stage 3 (`Fibo 2.0 Edit Turbo`, 4 Steps):** **~11,6 s**.
   - **Stage 4 (Flow + OKLab + 300%-VLM-Critic) + `2×` Upscale (`RealESRGAN_x2`):** **~4,4 s** Critic/Fusion + **~0,6 s** `2×` Upscale.
   - **Gemessene Gesamtzeit pro Bild auf RTX 3060 Ti (15 echte Messläufe):**
     - *Maximale Treue (`FLUX.3 Q6_K` + 9B Upsampler + `2×` SR)*: **~44–45 s** (neues Foto, 1 Pass) bzw. **~34 s** (weitere Fassung auf analysiertem Foto; **~25 s** ohne 9B-Upsampler).
     - *Schnell-Modus (`Fibo 2.0 Edit Turbo`, 4 Steps + `2×` SR)*: **~18–21 s** (auf analysiertem Foto) bzw. **~30 s** (neues Foto).
3. **Höhere DiT-Chrominanz-Auflösung auf schnellen CUDA-GPUs (optional):**
   - Falls gewünscht, kann `target_pixels` in `src/restorephoto/prep.py` (`360_000`) auf einer RTX 3060 Ti problemlos auf `600_000`–`800_000` erhöht werden (dauert auf CUDA dann ~110–140 s statt ~60 s bei ~6,1 GB VRAM); dank `L*`-Lock + Edge-Halo Guided Filter ist der visuelle Unterschied jedoch minimal.
4. **Natives Windows-`.exe` bauen (optional):**
   - `run_windows.bat` öffnet standardmäßig sofort ein rahmenloses Edge-WebView2-App-Fenster ohne Compiler-Zwang.
   - Ist Rust (`winget install Rustlang.Rustup`) + C++ Build Tools installiert, erzeugt `powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1` (oder automatisch `setup_windows.ps1`) die native `dist\RestorePhoto\RestorePhoto Studio.exe` (2–3 MB, nutzt Windows 11 Edge WebView2).
