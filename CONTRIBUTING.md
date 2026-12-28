# Contributing to RestorePhoto Studio

Thanks for helping improve RestorePhoto Studio! Keep contributions focused and clean:

1. **Bug Reports & Feature Ideas:** Open an [issue](../../issues) with your OS (`macOS Metal` or `Windows 11 CUDA`), GPU/VRAM, and a screenshot or `*_metrics.json` snippet if relevant.
2. **Pull Requests:** Fork the repository, create a feature/fix branch, and open a concise pull request. Small, focused PRs are easiest to review.
3. **Core Invariants (Do Not Break):**
   - **Zero-Hallucination OKLab `L*` Lock (`SSIM(L_ok) >= 0.995`):** Never introduce face-restoration GANs (`GFPGAN`/`CodeFormer`) and never output raw blurred VAE RGB images directly. High-frequency luminance structure must come from `L_mastered` (with optional frequency-separated `albedo_adapt` only when tonal recoloring is requested).
   - **Dual-Platform Compatibility (`macOS Apple Silicon Metal` + `Windows 11 NVIDIA CUDA 8 GB`):**
     - Keep `bin/sd/` and `bin/llama/` directory resolution separated on Windows so `ggml*.dll` versions never collide.
     - Keep ML stages in isolated short-lived subprocesses (`--run-once on` in `sd-cli`, `-ngl auto` on Windows vs. `-ngl 99` on macOS) so 8 GB VRAM GPUs never hit CUDA OOM.
   - **Pro Darkroom Aesthetic:** Keep the pure achromatic darkroom palette (`#09090a` / `#111113` / `#18181b`) free of blue/slate tints or gradients so photo color perception stays neutral.
4. **25-Language Localization (`desktop-ui/src/lib/locales.json`):**
   - Use English as the canonical key in `t("...")` calls.
   - Keep all 25 locales (`bg`, `cs`, `de`, `el`, `en`, `es`, `fr`, `hr`, `hu`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `ro`, `ru`, `sl`, `sq`, `sr`, `sv`, `tr`, `uk`, `zh-Hans`, `zh-Hant`) in parity and rebuild `desktop-ui/dist` (`cd desktop-ui && npm run build`) whenever `desktop-ui/src/` changes.
5. **Run the Test Suite Before Submitting:**
   ```bash
   uv sync --extra dev
   uv run pytest -v
   ```
   All unit, API, and 25-language placeholder parity tests must pass.
6. **Never Commit:**
   - AI model weights (`.gguf`, `.safetensors`, `.pth`), compiled C++/Rust binaries (`/bin/`, `/dist/`), private personal photographs, or hardcoded `/Users/<name>` / `C:\Users\<name>` paths.

By submitting a contribution, you agree that your contribution is licensed under the project's [MIT License](LICENSE).
