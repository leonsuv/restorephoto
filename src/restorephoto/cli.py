"""CLI entrypoint (`uv run restore <input_or_folder> ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from restorephoto.pipeline import PhotoRestorationReport, restore_single_photo

app = typer.Typer(
    name="restore",
    help="Local historical photo restoration & OKLab colorization engine for Apple Silicon (stable-diffusion.cpp + llama.cpp).",
    add_completion=False,
)
console = Console()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def _collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise typer.BadParameter(f"No supported image files found in directory: {target}")
        return files
    raise typer.BadParameter(f"Input path does not exist: {target}")


@app.command()
def main(
    target: Annotated[
        Path,
        typer.Argument(help="Path to an input historical image or a folder of images."),
    ],
    variants: Annotated[
        int,
        typer.Option("--variants", "-v", min=1, max=5, help="Number of historically plausible color variants to render."),
    ] = 1,
    upscale: Annotated[
        str | None,
        typer.Option("--upscale", "-u", help="Optional deterministic luminance upscale (`2x`)."),
    ] = None,
    keep_border: Annotated[
        bool,
        typer.Option("--keep-border", help="Re-attach desaturated original scan/paper border after restoration."),
    ] = False,
    backend: Annotated[
        str,
        typer.Option("--backend", "-b", help="Diffusion edit backend (`flux3` or `fibo2`)."),
    ] = "flux3",
    quant: Annotated[
        str,
        typer.Option("--quant", help="FLUX.3 DiT quantization (`q6` recommended, or `q4`)."),
    ] = "q6",
    no_pup: Annotated[
        bool,
        typer.Option("--no-pup", help="Skip FLUX.3 9B Prompt Upsampler and pass VLM scene prompt directly."),
    ] = False,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory where restored images and diagnostic sheets are saved."),
    ] = Path("./outputs"),
    seed: Annotated[
        int,
        typer.Option("--seed", "-s", help="Base deterministic RNG seed."),
    ] = 42,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=1, max=4, help="Maximum autonomous Critic-Improver rounds per variant."),
    ] = 3,
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Write batch summary JSON and rich summary table."),
    ] = True,
) -> None:
    """Restore and colorize historical monochrome/faded photographs with strict OKLab luminance locking."""
    if upscale is not None and upscale.lower() not in {"2x", "none"}:
        raise typer.BadParameter("--upscale only supports `2x` (or omit for exact 1x native resolution).")
    if backend not in {"flux3", "fibo2"}:
        raise typer.BadParameter("--backend must be `flux3` or `fibo2`.")

    inputs = _collect_inputs(target)
    reports: list[PhotoRestorationReport] = []

    for img_path in inputs:
        rep = restore_single_photo(
            input_path=img_path,
            output_dir=output_dir,
            variants=variants,
            upscale=None if (upscale and upscale.lower() == "none") else upscale,
            keep_border=keep_border,
            backend=backend,
            flux3_quant=quant,
            use_pup=not no_pup,
            base_seed=seed,
            max_critic_rounds=max_retries,
        )
        reports.append(rep)

    if report and reports:
        table = Table(title="Restoration Summary (OKLab L*-Locked)")
        table.add_column("Photo", style="cyan")
        table.add_column("Variant", style="white")
        table.add_column("SSIM(L*)", justify="right", style="green")
        table.add_column("p95 Flow", justify="right")
        table.add_column("BG Cov", justify="right")
        table.add_column("Critic", justify="center")
        table.add_column("Output", style="magenta")

        for r in reports:
            for v in r.variants:
                fm = v.fusion_metrics
                cv_res = v.critic_verdict
                table.add_row(
                    r.stem,
                    v.variant_name,
                    f"{fm['ssim_luminance_ok']:.5f}",
                    f"{fm['flow_p95_raw_px']:.2f}px",
                    f"{cv_res['bg_colored_ratio']:.0%}",
                    "PASS" if cv_res["passed"] else f"BEST ({cv_res['quality_score']:.1f})",
                    Path(v.output_1x_path).name,
                )
        console.print(table)

        if len(reports) > 1:
            batch_path = output_dir.resolve() / "batch_summary.json"
            batch_path.write_text(
                json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


if __name__ == "__main__":
    app()
