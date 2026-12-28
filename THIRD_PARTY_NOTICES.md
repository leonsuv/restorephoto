# Third-Party Notices & Model Licensing

**RestorePhoto Studio** source code (`src/`, `desktop-ui/`, `desktop-shell/`, `scripts/`, `tests/`) is licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 leonsuv`).

---

## 1. AI Model Weights (Downloaded On-Demand, Not Bundled)

**No AI model weights** (`.gguf`, `.safetensors`, `.pth`) are stored in this Git repository or bundled inside the GitHub Release installers (`RestorePhoto-macOS-arm64.dmg` / `RestorePhoto-Windows-x64.zip`).

When you use the built-in **Model Manager** or CLI (`uv run restore`), weights are downloaded directly from Hugging Face onto your local machine and are governed by their respective upstream licenses and terms of use:

| Model / Weight Artifact | Upstream Repository | Upstream License / Terms |
| :--- | :--- | :--- |
| **FLUX.3 Image Klein** (`Q6_K` / `Q4_K_M` GGUF) | `black-forest-labs/FLUX.3-Image-Klein` · `unsloth/flux-3-image-klein-GGUF` | Black Forest Labs FLUX.3 Klein Model License |
| **FLUX.3 Prompt Upsampler (9B)** (`flux-3-image-klein-pup` GGUF) | `black-forest-labs/FLUX.3-Image-Klein-pup` · `unsloth/flux-3-image-klein-pup-GGUF` | Black Forest Labs FLUX.3 Klein Model License |
| **FLUX Autoencoder (`flux2-vae.safetensors`)** | `Comfy-Org/Fibo-2.0` / Black Forest Labs | Upstream VAE License Terms |
| **Qwen3-VL-4B-Instruct** (`Q4_K_M` + `mmproj-Q8_0` GGUF) | `Qwen/Qwen3-VL-4B-Instruct-GGUF` | Apache License 2.0 |
| **Fibo 2.0 Edit Turbo** (`Q4_K_M` GGUF) | `briaai/Fibo-2.0` · `Abiray/Fibo-2.0-edit-turbo-GGUF` | Upstream Bria / Fibo Model License |
| **RealESRGAN_x2plus** (`RealESRGAN_x2plus.pth`) | `xinntao/Real-ESRGAN` | BSD 3-Clause License |

> **Commercial Use Notice:** Before using generated outputs commercially, verify the upstream license terms of the specific colorization backend you selected (`FLUX.3 Image Klein` vs. `Fibo 2.0 Edit Turbo`).

---

## 2. Open-Source Inference Runtimes & Libraries

RestorePhoto Studio builds upon the following open-source projects (including static Apple Metal `sd-cli` and `llama-mtmd-cli` binaries bundled inside `RestorePhoto-macOS-arm64.dmg`):

- **[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** (`leejet` & contributors) — **MIT License**
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** & **[ggml](https://github.com/ggml-org/ggml)** (`Georgi Gerganov` & contributors) — **MIT License**
- **[OKLab Perceptual Color Space](https://bottosson.github.io/posts/oklab/)** (`Björn Ottosson`, 2020) — **Public Domain / MIT License**
- **[OpenCV (`opencv-python-headless`)](https://github.com/opencv/opencv)** — **Apache License 2.0**
- **[NumPy](https://numpy.org/)**, **[SciPy](https://scipy.org/)**, **[Pillow](https://python-pillow.org/)**, **[psutil](https://github.com/giampaolo/psutil)** — **BSD / HPND Licenses**
- **[FastAPI](https://fastapi.tiangolo.com/)**, **[Uvicorn](https://www.uvicorn.org/)**, **[Pydantic](https://docs.pydantic.dev/)**, **[Typer](https://typer.tiangolo.com/)**, **[Rich](https://github.com/Textualize/rich)** — **MIT / BSD-3-Clause Licenses**
- **[Hugging Face Hub (`huggingface-hub`)](https://github.com/huggingface/huggingface_hub)** — **Apache License 2.0**
- **[React](https://react.dev/)** & **[Vite](https://vite.dev/)** — **MIT License**
- **[Lucide Icons (`lucide-react`)](https://lucide.dev/)** — **ISC / MIT License**
- **[Tauri Windowing & WebView Crates (`tao`, `wry`, `muda`)](https://github.com/tauri-apps/wry)** — **Apache License 2.0 / MIT License**

---

## 3. Sample Photographs & Trademarks

- Archival demonstration photographs shown in documentation screenshots (such as FSA/OWI Library of Congress historical photography by Dorothea Lange, Ansel Adams / National Park Service, and mid-century public-domain archival prints) belong to the **Public Domain** or are used strictly for technical restoration demonstration.
- **User Responsibility:** Only process photographs that you own, have permission to restore, or that are in the public domain. RestorePhoto Studio runs 100% locally offline—your photographs never leave your device.
- **No Affiliation:** RestorePhoto Studio is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Black Forest Labs, Alibaba Cloud (Qwen), Bria AI, Adobe, NVIDIA, Apple, or Microsoft. All product and company names are trademarks of their respective holders.
