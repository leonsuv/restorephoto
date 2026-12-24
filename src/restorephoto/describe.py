"""Stage 2 (llama-mtmd-cli): Exhaustive VLM scene color inventory and FLUX.3 prompt upsampling."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from restorephoto.models import ensure_model, resolve_llama_mtmd_cli, run_timed_subprocess
from restorephoto.platform_paths import IS_MACOS


@dataclass
class ZoneColor:
    zone: str
    location: str
    material: str
    color_description: str


@dataclass
class VariantPalette:
    name: str
    slug: str
    hero_overrides: list[ZoneColor]


@dataclass
class SceneSpec:
    era_and_setting: str
    lighting_and_weather: str
    zones: list[ZoneColor]
    achromatic_zones: list[ZoneColor]
    variants: list[VariantPalette] = field(default_factory=list)
    raw_vlm_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VLM_SCENE_SYSTEM_PROMPT = (
    "You are an archival historical photograph colorist and computer-vision analyst. "
    "Inspect the monochrome photograph carefully and output ONLY valid JSON (no markdown fences, no commentary)."
)

VLM_SCENE_USER_PROMPT_TEMPLATE = """Analyze every visible region of this historical photograph from foreground to deepest background so a colorization model leaves ZERO uncolored grey or sepia areas.
Residual input color hint (if any): {residual_hint}

Return strictly valid JSON matching this exact schema:
{{
  "era_and_setting": "concise description of approximate decade and physical setting ONLY (do NOT mention black-and-white, monochrome, or sepia here)",
  "lighting_and_weather": "natural daylight/indoor lighting quality, season, sky condition (note snow if visible on roofs/ground!)",
  "zones": [
    {{
      "zone": "specific visible element (MUST include ALL visible regions: every person's face/hands skin, each hat/coat/garment, main subject/vehicle body panels vs fabric/canvas roof, EVERY background house/wall/fence, hay/straw/trees/vegetation, dirt/road/ground, AND upper sky above roofs/horizon if any sky is visible)",
      "location": "frame-relative position (e.g. foreground-center, upper-left sky, upper background, right foreground)",
      "material": "observable physical surface (e.g. weathered grey-brown log wood, dusty painted sheet metal, dry golden straw, fair skin with rosy cheeks, overcast sky)",
      "color_description": "authentic, muted natural real-world daylight color with subtle tonal micro-variation (NEVER sepia, NEVER neon/oversaturated; sky should be soft pale overcast daylight blue)"
    }}
  ],
  "achromatic_zones": [
    {{
      "zone": "strictly neutral/low-saturation element (e.g. rubber tires, clear windshield glass, chrome headlight bezels/bumper, white snow on roofs/yard, sclera/teeth, dark interior shadow, asphalt)",
      "location": "frame-relative position",
      "material": "rubber / clear glass / chrome / snow / shadow",
      "color_description": "exact neutral appearance so neighboring paint never bleeds onto it (e.g. dark charcoal rubber tire, clear transparent glass showing neutral dark interior, crisp cool-white snow)"
    }}
  ],
  "variants": [
    {{
      "name": "Primary Historical Palette",
      "slug": "olive_sage_or_primary",
      "hero_overrides": [
        {{
          "zone": "exact zone name matching the main color-ambiguous hero subject in zones (e.g. Car body panels or Main coat/dress)",
          "location": "frame-relative position",
          "material": "material",
          "color_description": "most historically authentic primary color applied consistently across the entire subject surface (hood, doors, fenders, or full garment) with natural shading and subtle lower-edge dust"
        }}
      ]
    }},
    {{
      "name": "Alternative Historical Palette",
      "slug": "dove_greyblue_or_alt",
      "hero_overrides": [
        {{
          "zone": "same exact zone name as Variant 1",
          "location": "frame-relative position",
          "material": "material",
          "color_description": "a DISTINCTLY DIFFERENT historically authentic hue family from Variant 1 applied consistently across the entire subject surface (e.g. muted Soviet dove grey-blue paint across hood, fenders, and doors if Variant 1 is olive-green, or muted slate-navy/burgundy/ochre for garments)"
        }}
      ]
    }}
  ]
}}"""


def _clean_llm_output(stdout: str) -> str:
    """Strip <think>...</think> blocks and CLI banners from llama-mtmd-cli stdout."""
    text = re.sub(r"<think>.*?</think>", "", stdout, flags=re.DOTALL)
    # In case an unclosed <think> occurred before JSON/caption
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract the outermost JSON object from LLM output."""
    cleaned = _clean_llm_output(raw)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in VLM output:\n{raw[-800:]}")
    snippet = cleaned[start : end + 1]
    return json.loads(snippet)


def run_llama_mtmd(
    model_path: Path,
    mmproj_path: Path,
    image_path: Path,
    user_prompt: str,
    work_dir: Path,
    system_prompt: str | None = None,
    max_tokens: int = 1600,
    temp: float = 0.0,
    ctx_size: int = 8192,
    cancel_event: threading.Event | None = None,
) -> tuple[str, dict[str, float]]:
    """Invoke llama-mtmd-cli as an isolated short-lived subprocess with q8_0 KV cache."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    llama_bin = resolve_llama_mtmd_cli()
    prompt_file = (work_dir / "_mtmd_prompt.txt").resolve()
    prompt_file.write_text(user_prompt, encoding="utf-8")

    cmd = [
        str(llama_bin),
        "-m",
        str(model_path.resolve()),
        "--mmproj",
        str(mmproj_path.resolve()),
        "--image",
        str(image_path.resolve()),
        "-f",
        str(prompt_file),
        "-c",
        str(ctx_size),
        "-n",
        str(max_tokens),
        "-ngl",
        "99" if IS_MACOS else "auto",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--temp",
        f"{temp:.2f}",
        "--top-k",
        "1" if temp <= 0.01 else "20",
        "--presence-penalty",
        "0.0",
        "--no-warmup",
    ]
    if system_prompt:
        cmd.extend(["-sys", system_prompt])

    proc, stats = run_timed_subprocess(cmd, cwd=work_dir, timeout=420, cancel_event=cancel_event)
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-mtmd-cli failed (rc={proc.returncode}):\nSTDERR:\n{proc.stderr[-1500:]}\nSTDOUT:\n{proc.stdout[-800:]}"
        )
    return _clean_llm_output(proc.stdout), stats


def analyze_scene_vlm(
    image_path: Path,
    work_dir: Path,
    residual_hint: str = "none",
    cancel_event: threading.Event | None = None,
) -> SceneSpec:
    """Run Qwen3-VL-4B via llama-mtmd-cli to produce exhaustive `scene_spec.json`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    vlm_model = ensure_model("qwen3vl_4b")
    vlm_mmproj = ensure_model("qwen3vl_4b_mmproj")

    user_prompt = VLM_SCENE_USER_PROMPT_TEMPLATE.format(residual_hint=residual_hint) + "\n/no_think"
    raw_out, stats = run_llama_mtmd(
        model_path=vlm_model,
        mmproj_path=vlm_mmproj,
        image_path=image_path,
        user_prompt=user_prompt,
        work_dir=work_dir,
        system_prompt=VLM_SCENE_SYSTEM_PROMPT,
        max_tokens=1800,
        temp=0.0,
        cancel_event=cancel_event,
    )

    try:
        data = _extract_json_object(raw_out)
    except Exception:
        # Retry once with slight temperature if JSON had a trailing syntax hiccup
        raw_out, stats = run_llama_mtmd(
            model_path=vlm_model,
            mmproj_path=vlm_mmproj,
            image_path=image_path,
            user_prompt=user_prompt,
            work_dir=work_dir,
            system_prompt=VLM_SCENE_SYSTEM_PROMPT,
            max_tokens=1800,
            temp=0.15,
            cancel_event=cancel_event,
        )
        data = _extract_json_object(raw_out)

    zones = [
        ZoneColor(
            zone=str(z.get("zone", "")),
            location=str(z.get("location", "")),
            material=str(z.get("material", "")),
            color_description=str(z.get("color_description", "")),
        )
        for z in data.get("zones", [])
        if z.get("zone")
    ]
    achromatic = [
        ZoneColor(
            zone=str(z.get("zone", "")),
            location=str(z.get("location", "")),
            material=str(z.get("material", "")),
            color_description=str(z.get("color_description", "")),
        )
        for z in data.get("achromatic_zones", [])
        if z.get("zone")
    ]
    variants: list[VariantPalette] = []
    for idx, v in enumerate(data.get("variants", []), start=1):
        slug_raw = re.sub(r"[^a-z0-9_]+", "_", str(v.get("slug") or f"variant_{idx}").lower()).strip("_")
        overrides = [
            ZoneColor(
                zone=str(o.get("zone", "")),
                location=str(o.get("location", "")),
                material=str(o.get("material", "")),
                color_description=str(o.get("color_description", "")),
            )
            for o in v.get("hero_overrides", [])
            if o.get("zone")
        ]
        variants.append(
            VariantPalette(
                name=str(v.get("name", f"Variant {idx}")),
                slug=slug_raw or f"variant_{idx}",
                hero_overrides=overrides,
            )
        )

    era_clean = re.sub(
        r",?\s*\b(black[- ]and[- ]white|monochrome|sepia|grayscale|b&w)\s*(film\s*)?(photograph(y)?|photo|image)?\b",
        "",
        str(data.get("era_and_setting", "mid-20th-century scene")),
        flags=re.IGNORECASE,
    ).strip(" ,.-")
    if not era_clean:
        era_clean = "mid-20th-century historical scene"

    spec = SceneSpec(
        era_and_setting=era_clean,
        lighting_and_weather=str(data.get("lighting_and_weather", "natural overcast daylight")),
        zones=zones,
        achromatic_zones=achromatic,
        variants=variants,
        raw_vlm_stats=stats,
    )
    (work_dir / "scene_spec.json").write_text(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return spec


_COLOR_TOKENS = (
    "olive-green",
    "olive",
    "sage",
    "green",
    "blue-grey",
    "grey-blue",
    "blue",
    "navy",
    "red",
    "burgundy",
    "maroon",
    "yellow",
    "ochre",
    "orange",
    "turquoise",
    "teal",
    "cream",
    "tan",
)


def _zones_for_variant(spec: SceneSpec, variant_index: int) -> tuple[list[ZoneColor], str, str]:
    """Apply variant hero overrides onto the base zone list, propagating consistently to split sub-parts of the same hero object."""
    if not spec.variants:
        return list(spec.zones), "Primary Palette", "primary"

    v = spec.variants[min(variant_index, len(spec.variants) - 1)]
    override_by_name = {o.zone.lower().strip(): o for o in v.hero_overrides}

    # Track (subject_prefix, original_hue_tokens) so split sub-zones of the same painted hero object
    # (e.g. "Car body panels" + "Car front fender") don't keep conflicting hues from Variant 1.
    sibling_propagations: list[tuple[str, set[str], str]] = []
    for z in spec.zones:
        key = z.zone.lower().strip()
        for ok, ov in override_by_name.items():
            if key == ok or ok in key or key in ok:
                words = re.findall(r"[a-z]+", key)
                if words:
                    prefix = words[0]
                    orig_colors = {tok for tok in _COLOR_TOKENS if tok in z.color_description.lower()}
                    if orig_colors:
                        sibling_propagations.append((prefix, orig_colors, ov.color_description))

    merged: list[ZoneColor] = []
    used_keys: set[str] = set()
    for z in spec.zones:
        key = z.zone.lower().strip()
        matched_key = None
        if key in override_by_name:
            matched_key = key
        else:
            for ok in override_by_name:
                if ok in key or key in ok:
                    matched_key = ok
                    break
        if matched_key:
            merged.append(override_by_name[matched_key])
            used_keys.add(matched_key)
            continue

        # Check if this zone is another painted sub-part of the same hero object carrying the old primary color
        words = re.findall(r"[a-z]+", key)
        prefix = words[0] if words else ""
        propagated_desc: str | None = None
        for sib_prefix, orig_colors, new_desc in sibling_propagations:
            if prefix == sib_prefix and any(tok in z.color_description.lower() for tok in orig_colors):
                propagated_desc = new_desc
                break

        if propagated_desc is not None:
            merged.append(
                ZoneColor(
                    zone=z.zone,
                    location=z.location,
                    material=z.material,
                    color_description=propagated_desc,
                )
            )
        else:
            merged.append(z)

    for ok, ov in override_by_name.items():
        if ok not in used_keys:
            merged.insert(0, ov)

    return merged, v.name, v.slug


def compile_edit_instruction(
    spec: SceneSpec,
    variant_index: int = 0,
    backend: str = "flux3",
    critic_feedback: str = "",
) -> tuple[str, str, str]:
    """Compile model-tailored editing instruction for FLUX.3 (or Fibo 2.0 without 'keep unchanged' triggers)."""
    zones, variant_name, variant_slug = _zones_for_variant(spec, variant_index)

    zone_clauses = [
        f"{z.zone} ({z.location}) in {z.color_description} ({z.material})"
        for z in zones
    ]
    neutral_clauses = [
        f"{a.zone} ({a.location}) as {a.color_description}"
        for a in spec.achromatic_zones
    ]

    if backend == "fibo2":
        # IMPORTANT per Fibo 2.0 specification: strictly describe the finished full-color target state ONLY;
        # avoid negative or "keep X unchanged" phrasing which triggers re-rendering in Fibo 2.0.
        parts = [
            f"Authentic full-color {spec.era_and_setting} captured in {spec.lighting_and_weather} based on <image_1>.",
            "Every foreground, midground, and background area exhibits realistic muted natural daylight color and authentic surface texture: "
            + "; ".join(zone_clauses)
            + ".",
        ]
        if neutral_clauses:
            parts.append("Neutral and transparent surfaces show realistic natural tones: " + "; ".join(neutral_clauses) + ".")
        if critic_feedback:
            parts.append(critic_feedback)
        return " ".join(parts), variant_name, variant_slug

    # FLUX.3 Image Klein edit instruction (fed to flux-3-image-klein-pup or directly)
    parts = [
        f"Convert the entire monochrome photograph into an authentic full-color {spec.era_and_setting} in {spec.lighting_and_weather}, "
        "colorizing every single foreground, midground, and distant background element completely with natural muted film colors and realistic surface weathering, leaving zero sepia or uncolored grey regions:",
        "; ".join(zone_clauses) + ".",
    ]
    if neutral_clauses:
        parts.append(
            "Render neutral and transparent elements cleanly without color spill from adjacent paint: "
            + "; ".join(neutral_clauses)
            + "."
        )
    if critic_feedback:
        parts.append(critic_feedback)
    parts.append(
        "Keep every person's exact facial features, expression, headwear, clothing folds, vehicle geometry, and background structure strictly unchanged."
    )
    return " ".join(parts), variant_name, variant_slug


def upsample_prompt_flux3_pup(
    ref_padded_path: Path,
    edit_instruction: str,
    work_dir: Path,
    cancel_event: threading.Event | None = None,
) -> tuple[str, dict[str, float]]:
    """Run Black Forest Labs' official `flux-3-image-klein-pup` (Qwen3.5-9B) in an isolated subprocess."""
    pup_model = ensure_model("flux3_pup")
    pup_mmproj = ensure_model("flux3_pup_mmproj")
    prompts_json = ensure_model("flux3_pup_prompts")

    sys_prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    i2i_system = sys_prompts["i2i"]

    # Official BFL i2i user message format from black-forest-labs/flux-3-image-klein-pup
    user_msg = (
        "Reference images follow in order (the first image).\n"
        f"User request: {edit_instruction}\n"
        "Output the caption."
    )

    caption, stats = run_llama_mtmd(
        model_path=pup_model,
        mmproj_path=pup_mmproj,
        image_path=ref_padded_path,
        user_prompt=user_msg,
        work_dir=work_dir,
        system_prompt=i2i_system,
        max_tokens=900,
        temp=0.0,
        ctx_size=8192,
        cancel_event=cancel_event,
    )
    # Collapse any accidental multi-line breaks into a single continuous prose block as required by BFL
    clean_caption = " ".join(caption.split())
    return clean_caption, stats
