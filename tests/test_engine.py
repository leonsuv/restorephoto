"""Unit tests for exact OKLab color math, gamut bisection, guided filter, border crop, and flow alignment."""

from __future__ import annotations

import cv2
import numpy as np

from restorephoto.color_math import (
    compute_ssim,
    gamut_map_oklab_to_srgb,
    gray_srgb_to_oklab_L,
    guided_filter_chroma,
    linear_srgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_srgb,
    srgb_to_linear,
    srgb_u8_to_oklab,
)
from restorephoto.critic import evaluate_spatial_chroma_gates
from restorephoto.fuse import align_generated_rgb, fuse_oklab_chrominance
from restorephoto.prep import (
    build_zero_crop_dit_reference,
    classify_color_state,
    detect_border_crop,
    master_luminance_for_gamut,
    strip_dit_padding_and_resize,
)


def test_oklab_srgb_roundtrip_exact() -> None:
    rng = np.random.default_rng(123)
    srgb = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    lin = srgb_to_linear(srgb)
    L, a, b = linear_srgb_to_oklab(lin)
    lin_back = oklab_to_linear_srgb(L, a, b)
    srgb_back = linear_to_srgb(lin_back)
    assert np.max(np.abs(srgb - srgb_back)) < 1e-4

    # Neutral axis check: R=G=B must yield a=0, b=0 and match gray_srgb_to_oklab_L
    gray = np.linspace(0.0, 1.0, 50, dtype=np.float32).reshape(5, 10)
    rgb_gray = np.stack([gray, gray, gray], axis=-1)
    Lg, ag, bg = linear_srgb_to_oklab(srgb_to_linear(rgb_gray))
    L_fast = gray_srgb_to_oklab_L(gray)
    assert np.max(np.abs(Lg - L_fast)) < 1e-5
    assert np.max(np.abs(ag)) < 1e-6
    assert np.max(np.abs(bg)) < 1e-6


def test_gamut_mapping_preserves_hue_and_lightness() -> None:
    # Out-of-gamut intense blue at bright sky lightness L_ok = 0.90
    L = np.full((16, 16), 0.90, dtype=np.float32)
    a = np.full((16, 16), -0.04, dtype=np.float32)
    b = np.full((16, 16), -0.22, dtype=np.float32)
    orig_hue = float(np.arctan2(b[0, 0], a[0, 0]))

    srgb, a_map, b_map, clipped_frac = gamut_map_oklab_to_srgb(L, a, b)
    assert clipped_frac == 1.0
    assert np.all((srgb >= 0.0) & (srgb <= 1.0))

    # Hue angle must stay invariant
    mapped_hue = float(np.arctan2(b_map[0, 0], a_map[0, 0]))
    assert abs(orig_hue - mapped_hue) < 1e-4

    # Re-converted OKLab L must equal original L (no white-clipping lightness distortion)
    L_out, _, _ = linear_srgb_to_oklab(srgb_to_linear(srgb))
    assert np.max(np.abs(L_out - L)) < 1e-4


def test_guided_filter_snaps_blurred_color_to_sharp_edge() -> None:
    # Sharp vertical step edge at x=64
    guide = np.zeros((128, 128), dtype=np.float32)
    guide[:, :64] = 0.25
    guide[:, 64:] = 0.78

    # Color channel that bled 5 pixels across x=64
    a_bleed = np.zeros((128, 128), dtype=np.float32)
    a_bleed[:, :69] = 0.08
    a_bleed[:, 69:] = -0.06
    b_bleed = np.zeros_like(a_bleed)

    a_ref, _ = guided_filter_chroma(guide, a_bleed, b_bleed, radius=6, eps=1e-5)
    # Edge contrast right across x=63 vs x=65 should be much sharper than inside [65..68]
    jump_at_true_edge = float(abs(a_ref[64, 63] - a_ref[64, 65]))
    bleed_residual_inside = float(abs(a_ref[64, 66] - a_ref[64, 80]))
    assert jump_at_true_edge > 0.06
    assert bleed_residual_inside < jump_at_true_edge


def test_border_crop_trims_paper_margin_without_cropping_sky() -> None:
    # Synthetic scene: top half has bright sky on left (245) + darker house roof on right (110),
    # bottom half has dark ground (65), and right edge has a 14-pixel uniform white paper border (246).
    img = np.full((240, 320, 3), 65, dtype=np.uint8)
    img[:110, :150] = 244  # sky on top-left only
    img[:110, 150:] = 115  # roof on top-right
    img[:, -14:] = 246     # full-height right paper border

    crop = detect_border_crop(img)
    assert crop.top == 0
    assert crop.bottom == 0
    assert crop.left == 0
    assert 13 <= crop.right <= 15


def test_zero_crop_padding_roundtrip() -> None:
    gray = np.linspace(0.1, 0.9, 938 * 1406, dtype=np.float32).reshape(938, 1406)
    padded_rgb, info = build_zero_crop_dit_reference(gray)
    assert padded_rgb.shape[0] % 16 == 0
    assert padded_rgb.shape[1] % 16 == 0
    restored = strip_dit_padding_and_resize(padded_rgb, info, target_w=1406, target_h=938)
    assert restored.shape == (938, 1406, 3)


def test_color_state_triage_distinguishes_gray_sepia_polychrome() -> None:
    base = np.linspace(40, 210, 100 * 100, dtype=np.float32).reshape(100, 100)
    gray_rgb = np.stack([base, base, base], axis=-1).astype(np.uint8)
    state_g, _ = classify_color_state(gray_rgb)
    assert state_g == "grayscale"

    # Uniform warm sepia tint
    sepia_rgb = np.stack(
        [np.clip(base * 1.12, 0, 255), np.clip(base * 0.98, 0, 255), np.clip(base * 0.76, 0, 255)],
        axis=-1,
    ).astype(np.uint8)
    state_s, _ = classify_color_state(sepia_rgb)
    assert state_s == "monochrome_tinted"

    # Polychrome image (blue sky top + green grass middle + warm brick bottom)
    poly = np.zeros((120, 120, 3), dtype=np.uint8)
    poly[:40, :] = [130, 175, 225]
    poly[40:80, :] = [85, 145, 75]
    poly[80:, :] = [175, 105, 80]
    state_p, _ = classify_color_state(poly)
    assert state_p == "faded_polychrome"


def test_optical_flow_micro_alignment_and_oklab_fusion() -> None:
    # Create textured grayscale scene with a central circle + textured bars
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    texture = 0.5 + 0.15 * np.sin(xx * 0.25) * np.cos(yy * 0.25)
    mask_obj = ((xx - 80) ** 2 + (yy - 80) ** 2) < 34 ** 2
    clean_gray = np.where(mask_obj, texture * 0.55, texture * 0.95).astype(np.float32)
    mastered, _, _ = master_luminance_for_gamut(clean_gray)

    # Create colored target shifted by (+3, -2) pixels
    colored = np.zeros((160, 160, 3), dtype=np.uint8)
    base_u8 = np.clip(clean_gray * 255.0, 0, 255).astype(np.uint8)
    colored[..., 0] = np.where(mask_obj, np.clip(base_u8 * 0.6, 0, 255), np.clip(base_u8 * 0.85, 0, 255)).astype(np.uint8)
    colored[..., 1] = np.where(mask_obj, np.clip(base_u8 * 1.1, 0, 255), np.clip(base_u8 * 0.92, 0, 255)).astype(np.uint8)
    colored[..., 2] = np.where(mask_obj, np.clip(base_u8 * 0.5, 0, 255), np.clip(base_u8 * 1.05, 0, 255)).astype(np.uint8)

    M = np.float32([[1, 0, 3.0], [0, 1, -2.0]])
    shifted_gen = cv2.warpAffine(colored, M, (160, 160), borderMode=cv2.BORDER_REPLICATE)

    _, flow_stats = align_generated_rgb(clean_gray, shifted_gen)
    assert flow_stats["flow_p95_raw_px"] >= 2.0

    fused_u8, _, _, metrics = fuse_oklab_chrominance(clean_gray, mastered, shifted_gen)
    assert fused_u8.shape == (160, 160, 3)
    assert metrics.ssim_luminance_ok >= 0.995
    assert compute_ssim(gray_srgb_to_oklab_L(mastered), srgb_u8_to_oklab(fused_u8)[0]) >= 0.995


def test_spatial_anti_sepia_gate_rejects_pure_sepia() -> None:
    yy, xx = np.mgrid[0:120, 0:180].astype(np.float32)
    lum = (90 + 60 * np.sin(xx * 0.05) * np.cos(yy * 0.05)).astype(np.float32)
    sepia = np.stack([np.clip(lum * 1.18, 0, 255), np.clip(lum * 0.98, 0, 255), np.clip(lum * 0.68, 0, 255)], axis=-1).astype(np.uint8)
    anti_sepia_ok, _, ortho, wedge_ratio, _, _ = evaluate_spatial_chroma_gates(sepia)
    assert not anti_sepia_ok
    assert wedge_ratio > 0.90
    assert ortho < 0.007


def test_variant_override_propagates_to_split_hero_subzones() -> None:
    from restorephoto.describe import SceneSpec, VariantPalette, ZoneColor, compile_edit_instruction

    spec = SceneSpec(
        era_and_setting="1950s rural village",
        lighting_and_weather="Overcast winter daylight",
        zones=[
            ZoneColor("Car body panels", "center", "sheet metal", "muted olive-green paint"),
            ZoneColor("Car front fender and bumper", "left", "sheet metal", "dull olive-green with scratches"),
            ZoneColor("Car canvas roof", "top", "canvas", "soft beige canvas"),
        ],
        achromatic_zones=[],
        variants=[
            VariantPalette(
                name="Primary",
                slug="olive",
                hero_overrides=[ZoneColor("Car body panels", "center", "sheet metal", "muted olive-green paint")],
            ),
            VariantPalette(
                name="Dove Blue",
                slug="dove_greyblue",
                hero_overrides=[ZoneColor("Car body panels", "center", "sheet metal", "muted Soviet dove grey-blue paint")],
            ),
        ],
    )
    inst_v2, _, _ = compile_edit_instruction(spec, variant_index=1, backend="flux3")
    assert "dove grey-blue" in inst_v2
    assert "olive-green" not in inst_v2
    assert "soft beige canvas" in inst_v2


def test_achromatic_zone_sanitizer_and_guided_albedo_transfer() -> None:
    from restorephoto.describe import SceneSpec, ZoneColor, compile_edit_instruction, sanitize_achromatic_zones

    zones = [
        ZoneColor("steam locomotive", "center", "painted steel", "dark green with green sheen on smokestack and boiler"),
        ZoneColor("woman's face and hands", "center", "fair skin with wrinkles", "afro american woman, rich dark ebony brown skin"),
    ]
    achromatic = [
        ZoneColor("locomotive boiler", "center", "steel", "dark grey"),
        ZoneColor("locomotive smokestack", "right", "metal", "dark charcoal grey"),
        ZoneColor("locomotive cab windows", "upper", "glass", "clear transparent glass"),
        ZoneColor("woman's mouth", "center", "skin", "neutral white"),
    ]
    cleaned = sanitize_achromatic_zones(zones, achromatic)
    assert [a.zone for a in cleaned] == ["locomotive cab windows"]

    spec = SceneSpec("1930s scene", "overcast daylight", zones=zones, achromatic_zones=achromatic)
    inst, _, _ = compile_edit_instruction(spec, backend="fibo2", modified_zone_indices={1})
    assert "fair skin" not in inst
    assert "locomotive boiler" not in inst
    assert "afro american woman" in inst

    # Verify Guided Albedo Transfer darkens lightness while preserving high-frequency detail
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    orig_gray = (0.76 + 0.04 * np.sin(xx * 0.6) * np.cos(yy * 0.6)).astype(np.float32)
    dark_gen = np.full((96, 96, 3), [72, 46, 33], dtype=np.uint8)
    fused_locked, _, _, _ = fuse_oklab_chrominance(orig_gray, orig_gray, dark_gen, albedo_adapt=0.0)
    fused_albedo, _, _, _ = fuse_oklab_chrominance(orig_gray, orig_gray, dark_gen, albedo_adapt=0.85)
    assert float(np.mean(fused_albedo)) < float(np.mean(fused_locked)) - 60.0
    assert float(np.std(fused_albedo[..., 0].astype(np.float32))) > 2.5


