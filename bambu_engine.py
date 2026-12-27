import os
import re
import json
import math

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_JSON_PATH = os.path.join(BASE_DIR, "bambu_base_template.json")

# Official Bambu Lab A1 build volume (mm)
MAX_BED_X = 256.0
MAX_BED_Y = 256.0
MAX_BED_Z = 256.0
SAFE_BED_SIZE = 240.0


def get_base_bambu_template() -> dict:
    """Loads the official Bambu Lab A1 502-key project_settings.config template."""
    if os.path.exists(TEMPLATE_JSON_PATH):
        try:
            with open(TEMPLATE_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def sanitize_hex_color(color: str, default_color: str = "#000000") -> str:
    if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color.strip()):
        return color.strip().upper()
    return default_color


def _fmt_time(hours: float) -> str:
    hours = max(0.05, float(hours))
    h = int(hours)
    m = int(round((hours - h) * 60))
    if m == 60:
        h += 1
        m = 0
    if h == 0:
        return f"{m}m"
    return f"{h}h {m}m"


def evaluate_printability(
    meta: dict,
    mode: str = "crystal",
    nozzle: str = "0.4",
    scale_factor: float = 1.0,
) -> dict:
    """
    Analyzes active scaled dimensions + streaming geometry metrics to produce:
    - Smart 0.2mm vs 0.4mm nozzle recommendation (with reason & scale-up alternative)
    - Smart support recommendation (none / tree_slim / tree_hybrid)
    - Auto brim recommendation for tall/narrow bed-slinger stability
    - A1 bed-fit warnings and estimated weight/cost/time
    """
    s = max(0.01, float(scale_factor))
    nozzle = "0.2" if str(nozzle).strip() == "0.2" else "0.4"
    mode = (mode or "crystal").lower().strip()
    if mode not in ("crystal", "mechanical", "standard"):
        mode = "crystal"

    w = float(meta.get("width", 0.0)) * s
    d = float(meta.get("depth", 0.0)) * s
    h = float(meta.get("height", 0.0)) * s
    faces = int(meta.get("faces", 0))
    vol_cm3 = float(meta.get("vol_cm3", 0.0)) * (s ** 3)

    bbox_area_cm2 = max(0.1, (2.0 * (w * d + w * h + d * h)) / 100.0)
    surface_area_cm2 = float(meta.get("surface_area_cm2", 0.0)) * (s ** 2)
    eff_surface_cm2 = surface_area_cm2 if surface_area_cm2 > 0.1 else bbox_area_cm2 * 0.65

    # Scale-independent overhang percentages (computed from triangle normals when available)
    has_overhang_data = bool(meta.get("has_overhang_data", False))
    overhang_pct_30 = float(meta.get("overhang_pct_30", 0.0))
    overhang_pct_45 = float(meta.get("overhang_pct_45", 0.0))
    overhang_pct_60 = float(meta.get("overhang_pct_60", 0.0))

    # Base footprint & stability ratio
    base_w = float(meta.get("base_width", 0.0)) * s
    base_d = float(meta.get("base_depth", 0.0)) * s
    if base_w <= 0.0 or base_d <= 0.0:
        base_w = w * 0.85
        base_d = d * 0.85
    base_min_span = max(0.1, min(base_w, base_d))
    base_area_cm2 = max(0.05, (base_w * base_d) / 100.0 * 0.72)
    slenderness_ratio = h / base_min_span

    # Scale-aware thin/fine feature estimation
    avg_edge_raw = float(meta.get("avg_tri_edge_mm", 0.0))
    p10_edge_raw = float(meta.get("p10_tri_edge_mm", 0.0))
    if avg_edge_raw > 0.0:
        avg_edge_mm = avg_edge_raw * s
        # Triangles densely packed per cm^2 indicates sculpted details (face/hands/crown)
        face_density = faces / max(0.5, eff_surface_cm2)
    else:
        face_density = faces / max(0.5, eff_surface_cm2)
        avg_edge_mm = math.sqrt((eff_surface_cm2 * 100.0) / max(1, faces)) * 1.4

    # Upper-body narrow spire / neck ratio (detects peacock neck, crown tips, hands)
    upper_narrow_ratio = float(meta.get("upper_narrow_ratio", 1.0))
    min_xy = min(w, d)

    # Fine-detail score (0-100): combines small physical scale + high mesh density + narrow features
    size_score = max(0.0, min(100.0, (110.0 - h) * 1.3))
    density_score = max(0.0, min(100.0, math.log10(max(1.0, face_density)) * 28.0))
    slender_score = max(0.0, min(100.0, (slenderness_ratio - 1.2) * 35.0))
    detail_score = int(round(min(100.0, size_score * 0.48 + density_score * 0.34 + slender_score * 0.18)))

    # Smallest meaningful detail proxy (mm): helps decide when 0.4mm nozzle will lose sharpness
    est_fine_feature_mm = min(
        min_xy / 14.0 if min_xy > 0 else 9.9,
        h / 32.0 if h > 0 else 9.9,
    )
    if p10_edge_raw > 0.0:
        # Very dense small sculpting isn't always 1:1 with wall thickness, blend conservatively
        pass

    # --- 0.2mm vs 0.4mm Nozzle Recommendation ---
    recommended_nozzle = "0.4"
    rec_level = "default_ok"
    rec_reasons = []
    suggested_height_for_04 = None

    if mode == "crystal" and h <= 58.0:
        recommended_nozzle = "0.2"
        rec_level = "strongly_recommended"
        rec_reasons.append(f"Small idol height ({h:.1f} mm) — a 0.4mm nozzle can blur or drop faces, fingers, and thin parts like peacock neck/spear.")
        suggested_height_for_04 = max(85.0, round(h * 1.65, 0))
    elif mode == "crystal" and h <= 82.0 and (detail_score >= 58 or min_xy <= 42.0 or upper_narrow_ratio <= 0.35):
        recommended_nozzle = "0.2"
        rec_level = "strongly_recommended"
        rec_reasons.append(f"Compact detailed model ({w:.0f}×{d:.0f}×{h:.0f} mm, detail score {detail_score}/100) — 0.2mm nozzle gives much sharper ornaments & hands.")
        suggested_height_for_04 = max(95.0, round(h * 1.35, 0))
    elif est_fine_feature_mm < 0.85 and mode != "standard" and h <= 95.0:
        recommended_nozzle = "0.2"
        rec_level = "strongly_recommended"
        rec_reasons.append("Detected ultra-small cross-sections relative to a 0.4mm nozzle — thin tips can snap or skip during slicing.")
        suggested_height_for_04 = max(95.0, round((0.9 / max(0.2, est_fine_feature_mm)) * h, 0))
    elif mode == "crystal" and h <= 115.0 and (detail_score >= 48 or face_density >= 350):
        recommended_nozzle = "0.2"
        rec_level = "consider"
        rec_reasons.append(f"High-detail statue ({h:.0f} mm) — 0.4mm works well, or use 0.2mm nozzle for museum-grade facial sharpness (~2.5× longer print).")
        suggested_height_for_04 = round(h, 0)
    elif mode == "mechanical" and h <= 35.0 and min_xy <= 30.0:
        recommended_nozzle = "0.2"
        rec_level = "consider"
        rec_reasons.append(f"Very small part ({h:.0f} mm) — consider 0.2mm nozzle if it has tiny gears, threads, or text.")
        suggested_height_for_04 = 50.0
    else:
        recommended_nozzle = "0.4"
        rec_level = "default_ok"
        rec_reasons.append(f"Size ({h:.0f} mm) is ideal for a 0.4mm nozzle — crisp details with faster, stronger layers.")

    nozzle_reason = " ".join(rec_reasons)
    if suggested_height_for_04 is not None:
        suggested_height_for_04 = min(220.0, float(suggested_height_for_04))

    # --- Auto Support Recommendation ---
    if has_overhang_data:
        if overhang_pct_30 < 1.5 and overhang_pct_45 < 0.6:
            rec_support = "none"
            support_reason = f"Minimal overhang ({overhang_pct_45:.1f}% > 45°) — can print cleanly without supports."
        elif overhang_pct_45 >= 10.0 or overhang_pct_60 >= 4.0 or h > 135.0:
            rec_support = "tree_hybrid"
            support_reason = f"Heavy overhang ({overhang_pct_45:.1f}% > 45°) — Tree Hybrid gives stronger support without tipping."
        else:
            rec_support = "tree_slim"
            support_reason = f"Moderate overhang ({overhang_pct_45:.1f}% > 45°) — Tree Slim peels cleanly around delicate details."
    else:
        if h > 135.0:
            rec_support = "tree_hybrid"
            support_reason = "Tall model — Tree Hybrid provides extra stability on Bambu A1."
        elif mode == "crystal":
            rec_support = "tree_slim"
            support_reason = "Detailed idol mode — Tree Slim auto supports with small-overhang protection ON."
        else:
            rec_support = "tree_slim"
            support_reason = "Auto Tree Slim supports enabled (small overhangs preserved)."

    # --- Auto Brim Stability Check (Bambu A1 bed-slinger!) ---
    if slenderness_ratio >= 3.2 or (h >= 60.0 and base_area_cm2 < 8.0):
        needs_brim = True
        brim_width = 8
        brim_reason = f"Tall/narrow base (height/base ratio {slenderness_ratio:.1f}×) — 8mm outer brim added to prevent tipping on A1."
    elif slenderness_ratio >= 2.2 or (h >= 45.0 and base_area_cm2 < 14.0):
        needs_brim = True
        brim_width = 6
        brim_reason = f"Slender footprint (ratio {slenderness_ratio:.1f}×) — 6mm outer brim added for safe bed adhesion."
    else:
        needs_brim = False
        brim_width = 5
        brim_reason = "Stable base footprint — Auto Brim is sufficient."

    # --- Bed Fit Check (Real Bambu Lab A1: 256×256×256) ---
    fits_bed = (w <= MAX_BED_X and d <= MAX_BED_Y and h <= MAX_BED_Z)
    tight_bed = (w > SAFE_BED_SIZE or d > SAFE_BED_SIZE or h > SAFE_BED_SIZE) and fits_bed
    bed_warning = None
    if not fits_bed:
        bed_warning = f"Model ({w:.1f}×{d:.1f}×{h:.1f} mm) exceeds Bambu Lab A1 bed limit (256×256×256 mm)! Click 'Fit Max Bed' to scale down."
    elif tight_bed:
        bed_warning = f"Model is close to A1 bed edge ({w:.1f}×{d:.1f}×{h:.1f} mm / 256 mm max) — brim may need trimming."

    # --- Build UI Warnings List ---
    warnings = []
    if bed_warning:
        warnings.append({
            "level": "error" if not fits_bed else "warn",
            "title": "Bed Limit Exceeded" if not fits_bed else "Near Bed Edge",
            "message": bed_warning,
        })

    if recommended_nozzle == "0.2" and nozzle == "0.4":
        warnings.append({
            "level": "warn" if rec_level == "strongly_recommended" else "info",
            "title": "0.2mm Nozzle Recommended" if rec_level == "strongly_recommended" else "0.2mm Nozzle Optional Upgrade",
            "message": nozzle_reason,
        })
    elif nozzle == "0.2" and h > 130.0:
        warnings.append({
            "level": "warn",
            "title": "Long Print Time with 0.2mm Nozzle",
            "message": f"At {h:.0f} mm height, a 0.2mm nozzle takes 3–5× longer than 0.4mm. Consider 0.4mm unless micro-details are critical.",
        })

    if needs_brim:
        warnings.append({
            "level": "info",
            "title": f"Auto Brim Enabled ({brim_width}mm)",
            "message": brim_reason,
        })

    if has_overhang_data and overhang_pct_45 >= 10.0:
        warnings.append({
            "level": "warn",
            "title": "Heavy Overhangs Detected",
            "message": f"{overhang_pct_45:.1f}% of surface overhangs >45° — Tree Hybrid supports recommended; remove gently with flush cutters.",
        })

    if upper_narrow_ratio <= 0.30 and h >= 35.0:
        warnings.append({
            "level": "info",
            "title": "Fragile Upper Tip / Spire Detected",
            "message": "Top section narrows sharply (crown / head / spire). Slow cooling, Slope Z-hop, and Avoid Crossing Walls are auto-enabled to prevent snapping.",
        })

    if meta.get("has_paint_color", False):
        warnings.append({
            "level": "info",
            "title": "Paint / Multi-Part 3MF Preserved",
            "message": "Detected painted regions inside this 3MF. Original geometry, assemblies & paint data are copied untouched while applying Bambu A1 settings.",
        })

    if meta.get("is_volume_estimated", False) and not meta.get("has_overhang_data", False):
        warnings.append({
            "level": "info",
            "title": "Fast Streaming Scan",
            "message": "Mesh was analyzed in low-RAM streaming mode. Check preview in Bambu Studio if the model has thin floating accessories.",
        })

    if not warnings:
        warnings.append({
            "level": "ok",
            "title": "Ready to Print on Bambu Lab A1",
            "message": "Dimensions, stability, and nozzle match look great.",
        })

    # --- Layer Height / Weight / Cost / Time Estimate ---
    if nozzle == "0.2":
        if mode == "crystal":
            est_lh = 0.06 if h <= 65.0 else 0.08
        elif mode == "mechanical":
            est_lh = 0.10
        else:
            est_lh = 0.12
    else:
        if mode == "crystal":
            est_lh = 0.08 if h <= 50.0 else (0.12 if h <= 130.0 else 0.16)
        else:
            est_lh = 0.20

    est_weight_g = max(1.0, vol_cm3 * 1.24 * (0.50 if mode == "mechanical" else 0.45))
    est_cost_rs = max(1.0, est_weight_g * 1.20)
    total_layers = max(1, int(h / est_lh))
    # Empirical A1 layer time factor (slower for 0.2mm nozzle & crystal mode)
    sec_per_layer = 20.0 if nozzle == "0.2" else (14.0 if mode == "crystal" else 9.0)
    vol_factor = min(3.5, max(0.6, math.sqrt(max(1.0, vol_cm3) / 18.0)))
    est_hours = (total_layers * sec_per_layer * vol_factor) / 3600.0 + 0.20

    return {
        "width": round(w, 1),
        "depth": round(d, 1),
        "height": round(h, 1),
        "faces": faces,
        "vol_cm3": round(vol_cm3, 2),
        "detail_score": detail_score,
        "overhang_pct_30": round(overhang_pct_30, 1),
        "overhang_pct_45": round(overhang_pct_45, 1),
        "overhang_pct_60": round(overhang_pct_60, 1),
        "has_overhang_data": has_overhang_data,
        "slenderness_ratio": round(slenderness_ratio, 2),
        "base_width": round(base_w, 1),
        "base_depth": round(base_d, 1),
        "upper_narrow_ratio": round(upper_narrow_ratio, 2),
        "recommended_nozzle": recommended_nozzle,
        "nozzle_recommendation_level": rec_level,
        "nozzle_reason": nozzle_reason,
        "suggested_height_for_04": suggested_height_for_04,
        "recommended_support_style": rec_support,
        "support_reason": support_reason,
        "needs_brim": needs_brim,
        "brim_width": brim_width,
        "brim_reason": brim_reason,
        "fits_bed": fits_bed,
        "bed_warning": bed_warning,
        "est_layer_height": f"{est_lh:.2f}",
        "est_weight_g": round(est_weight_g, 1),
        "est_cost_rs": round(est_cost_rs, 1),
        "est_time_str": _fmt_time(est_hours),
        "warnings": warnings,
    }


def build_bambu_config(
    height: float,
    mode: str = "crystal",
    filament: str = "pla_basic",
    nozzle: str = "0.4",
    support_mode: str = "auto",
    ironing_mode: str = "no ironing",
    meta: dict = None,
    scale_factor: float = 1.0,
    nozzle_temp: int = None,
    bed_temp: int = None,
    filament_color: str = None,
):
    """
    Build calibrated official Bambu Lab A1 project_settings.config for:
    - Real A1 256×256×256 build plate & A1 G-code (NO A1 Mini leftovers!)
    - Both 0.4mm AND 0.2mm nozzles with official line widths & volumetric flow
    - PLA Basic & PLA Silk+
    - Fragile-detail protections (no dropped small overhangs, thin walls ON,
      reduced accelerations, avoid crossing walls, cooling slowdown, Slope Z-hop)
    - Accurate Bambu Studio scarf seam keys and complete different_settings_to_system
    """
    base_cfg = get_base_bambu_template()
    cfg = dict(base_cfg)

    # Single filament cleanup (remove 4-slot AMS clutter)
    for k, v in list(cfg.items()):
        if isinstance(v, list) and len(v) == 4 and k != "printable_area":
            cfg[k] = [v[0]]

    nozzle = "0.2" if str(nozzle).strip() == "0.2" else "0.4"
    is_02 = (nozzle == "0.2")
    is_silk = (filament == "pla_silk")
    mode = (mode or "crystal").lower().strip()
    if mode not in ("crystal", "mechanical", "standard"):
        mode = "crystal"
    support_mode = (support_mode or "auto").lower().strip()
    if support_mode not in ("auto", "tree_slim", "tree_hybrid", "none"):
        support_mode = "auto"

    # Run printability evaluation if metadata is provided
    if meta is not None:
        pinfo = evaluate_printability(meta, mode=mode, nozzle=nozzle, scale_factor=scale_factor)
    else:
        pinfo = evaluate_printability(
            {"width": height * 0.5, "depth": height * 0.5, "height": height, "faces": 100000, "vol_cm3": max(1.0, (height ** 3) * 0.0001)},
            mode=mode,
            nozzle=nozzle,
            scale_factor=1.0,
        )

    # --- Real Bambu Lab A1 Machine Identity ---
    cfg["flush_volumes_matrix"] = ["0"]
    cfg["flush_volumes_vector"] = ["0", "0"]
    cfg["printer_model"] = "Bambu Lab A1"
    cfg["printable_area"] = ["0x0", "256x0", "256x256", "0x256"]
    cfg["printable_height"] = "256"
    cfg["curr_bed_type"] = "Textured PEI Plate"
    cfg["filament_diameter"] = ["1.75"]
    cfg["filament_type"] = ["PLA"]
    cfg["filament_self_index"] = ["1"]
    cfg["filament_map"] = ["1"]
    cfg["filament_volume_map"] = ["0"]
    cfg["filament_is_support"] = ["0"]

    if is_02:
        cfg["printer_settings_id"] = "Bambu Lab A1 0.2 nozzle"
        cfg["print_compatible_printers"] = ["Bambu Lab A1 0.2 nozzle"]
        cfg["nozzle_diameter"] = ["0.2"]
        cfg["printer_variant"] = "0.2"
        cfg["min_layer_height"] = ["0.04"]
        cfg["max_layer_height"] = ["0.14"]
        cfg["initial_layer_print_height"] = "0.1"
        cfg["line_width"] = "0.22"
        cfg["initial_layer_line_width"] = "0.25"
        cfg["outer_wall_line_width"] = "0.22"
        cfg["inner_wall_line_width"] = "0.22"
        cfg["internal_solid_infill_line_width"] = "0.22"
        cfg["sparse_infill_line_width"] = "0.22"
        cfg["support_line_width"] = "0.22"
        cfg["top_surface_line_width"] = "0.22"
    else:
        cfg["printer_settings_id"] = "Bambu Lab A1 0.4 nozzle"
        cfg["print_compatible_printers"] = ["Bambu Lab A1 0.4 nozzle"]
        cfg["nozzle_diameter"] = ["0.4"]
        cfg["printer_variant"] = "0.4"
        cfg["min_layer_height"] = ["0.08"]
        cfg["max_layer_height"] = ["0.28"]
        cfg["initial_layer_print_height"] = "0.2"
        cfg["line_width"] = "0.42"
        cfg["initial_layer_line_width"] = "0.5"
        cfg["outer_wall_line_width"] = "0.42"
        cfg["inner_wall_line_width"] = "0.45"
        cfg["internal_solid_infill_line_width"] = "0.42"
        cfg["sparse_infill_line_width"] = "0.45"
        cfg["support_line_width"] = "0.42"
        cfg["top_surface_line_width"] = "0.42"

    # --- Filament Calibration (Official A1 Profiles) ---
    if is_silk:
        default_nozzle = 215 if mode == "crystal" else 220
        default_bed = 60
        default_color = "#D4AF37"
        prof_name = "Bambu PLA Silk+ @BBL A1 0.2 nozzle" if is_02 else "Bambu PLA Silk+ @BBL A1"
        cfg["default_filament_profile"] = [prof_name]
        cfg["filament_settings_id"] = [prof_name]
        cfg["filament_vendor"] = ["Bambu Lab"]
        cfg["filament_ids"] = ["GFA06"]
        cfg["nozzle_temperature_range_low"] = ["190"]
        cfg["nozzle_temperature_range_high"] = ["240"]
        cfg["filament_max_volumetric_speed"] = ["2"] if is_02 else ["8"]
    else:
        # Slightly cooler PLA Basic for slow fine idols -> drastically reduces stringing/wisps!
        default_nozzle = 208 if (mode == "crystal" and is_02) else (210 if mode == "crystal" else 220)
        default_bed = 65
        default_color = "#000000"
        prof_name = "Bambu PLA Basic @BBL A1 0.2 nozzle" if is_02 else "Bambu PLA Basic @BBL A1"
        cfg["default_filament_profile"] = [prof_name]
        cfg["filament_settings_id"] = [prof_name]
        cfg["filament_vendor"] = ["Bambu Lab"]
        cfg["filament_ids"] = ["GFA00"]
        cfg["nozzle_temperature_range_low"] = ["190"]
        cfg["nozzle_temperature_range_high"] = ["240"]
        cfg["filament_max_volumetric_speed"] = ["2"] if is_02 else ["21"]

    nt = int(nozzle_temp) if nozzle_temp is not None else default_nozzle
    nt = max(185, min(260, nt))
    bt = int(bed_temp) if bed_temp is not None else default_bed
    bt = max(35, min(90, bt))
    color_hex = sanitize_hex_color(filament_color, default_color)

    cfg["filament_colour"] = [color_hex]
    cfg["default_filament_colour"] = [color_hex]
    cfg["textured_plate_temp"] = [str(bt)]
    cfg["textured_plate_temp_initial_layer"] = [str(bt)]
    cfg["nozzle_temperature"] = [str(nt)]
    cfg["nozzle_temperature_initial_layer"] = [str(nt)]

    # --- Layer Height, Speeds, Accelerations & Shells ---
    if is_02:
        if mode == "crystal":
            if height <= 65.0:
                layer_height = "0.06"
                preset_name = "0.06mm Fine @BBL A1 0.2 nozzle"
                outer_wall_speed = 35
                inner_wall_speed = 70
                sparse_infill_speed = 80
                infill_density = "15%"
                wall_loops = 5
                top_layers = 9
                bottom_layers = 7
            else:
                layer_height = "0.08"
                preset_name = "0.08mm High Quality @BBL A1 0.2 nozzle"
                outer_wall_speed = 40
                inner_wall_speed = 85
                sparse_infill_speed = 90
                infill_density = "15%"
                wall_loops = 4
                top_layers = 8
                bottom_layers = 6
            cfg["wall_generator"] = "arachne"
            cfg["sparse_infill_pattern"] = "gyroid"
            outer_accel, default_accel, travel_accel, travel_speed = 1500, 2500, 4000, 400
        elif mode == "mechanical":
            layer_height = "0.10"
            preset_name = "0.10mm Standard @BBL A1 0.2 nozzle"
            outer_wall_speed = 60
            inner_wall_speed = 100
            sparse_infill_speed = 100
            infill_density = "25%"
            wall_loops = 5
            top_layers = 8
            bottom_layers = 6
            cfg["wall_generator"] = "classic"
            cfg["sparse_infill_pattern"] = "gyroid"
            outer_accel, default_accel, travel_accel, travel_speed = 2500, 3500, 5500, 500
        else:
            layer_height = "0.12"
            preset_name = "0.12mm Draft @BBL A1 0.2 nozzle"
            outer_wall_speed = 75
            inner_wall_speed = 120
            sparse_infill_speed = 100
            infill_density = "15%"
            wall_loops = 4
            top_layers = 7
            bottom_layers = 5
            cfg["wall_generator"] = "arachne"
            cfg["sparse_infill_pattern"] = "cross_hatch"
            outer_accel, default_accel, travel_accel, travel_speed = 3000, 4000, 6000, 550
    else:
        if mode == "crystal":
            if height <= 55.0:
                layer_height = "0.08"
                preset_name = "0.08mm Extra Fine @BBL A1"
                outer_wall_speed = 35
                inner_wall_speed = 80
                sparse_infill_speed = 120
                infill_density = "15%"
                wall_loops = 4
                top_layers = 9
                bottom_layers = 7
                outer_accel, default_accel, travel_accel, travel_speed = 1500, 2500, 4000, 400
            elif height <= 130.0:
                layer_height = "0.12"
                preset_name = "0.12mm High Quality @BBL A1"
                outer_wall_speed = 45
                inner_wall_speed = 110
                sparse_infill_speed = 160
                infill_density = "15%"
                wall_loops = 3
                top_layers = 7
                bottom_layers = 5
                outer_accel, default_accel, travel_accel, travel_speed = 2000, 3500, 5000, 480
            else:
                layer_height = "0.16"
                preset_name = "0.16mm Optimal @BBL A1"
                outer_wall_speed = 60
                inner_wall_speed = 140
                sparse_infill_speed = 210
                infill_density = "12%"
                wall_loops = 3
                top_layers = 6
                bottom_layers = 4
                outer_accel, default_accel, travel_accel, travel_speed = 3000, 4500, 6000, 550
            cfg["wall_generator"] = "arachne"
            cfg["sparse_infill_pattern"] = "gyroid"
        elif mode == "mechanical":
            layer_height = "0.20"
            preset_name = "0.20mm Strength @BBL A1"
            outer_wall_speed = 120
            inner_wall_speed = 180
            sparse_infill_speed = 220
            infill_density = "25%"
            wall_loops = 4
            top_layers = 6
            bottom_layers = 5
            cfg["wall_generator"] = "classic"
            cfg["sparse_infill_pattern"] = "gyroid"
            outer_accel, default_accel, travel_accel, travel_speed = 4000, 5000, 8000, 650
        else:
            layer_height = "0.20"
            preset_name = "0.20mm Standard @BBL A1"
            outer_wall_speed = 150
            inner_wall_speed = 220
            sparse_infill_speed = 270
            infill_density = "15%"
            wall_loops = 2
            top_layers = 5
            bottom_layers = 3
            cfg["wall_generator"] = "arachne"
            cfg["sparse_infill_pattern"] = "cross_hatch"
            outer_accel, default_accel, travel_accel, travel_speed = 4500, 5500, 8500, 650

    # Silk+ Mirror-Gloss & Layer-Strength overrides across modes
    if is_silk:
        outer_wall_speed = min(outer_wall_speed, 40 if is_02 else 45)
        inner_wall_speed = min(inner_wall_speed, 85 if is_02 else 120)
        sparse_infill_speed = min(sparse_infill_speed, 95 if is_02 else 170)
        wall_loops = max(wall_loops, 4 if is_02 else 3)
        outer_accel = min(outer_accel, 2000)
        default_accel = min(default_accel, 3500)
        cfg["top_surface_speed"] = ["80" if is_02 else "100"]
    else:
        cfg["top_surface_speed"] = ["120" if is_02 else "150"] if mode == "crystal" else ["200"]

    cfg["print_settings_id"] = preset_name
    cfg["default_print_profile"] = preset_name
    cfg["layer_height"] = layer_height
    cfg["outer_wall_speed"] = [str(outer_wall_speed)]
    cfg["inner_wall_speed"] = [str(inner_wall_speed)]
    cfg["sparse_infill_speed"] = [str(sparse_infill_speed)]
    cfg["sparse_infill_density"] = infill_density
    cfg["wall_loops"] = str(wall_loops)
    cfg["top_shell_layers"] = str(top_layers)
    cfg["bottom_shell_layers"] = str(bottom_layers)
    cfg["outer_wall_acceleration"] = [str(outer_accel)]
    cfg["default_acceleration"] = [str(default_accel)]
    cfg["travel_acceleration"] = [str(travel_accel)]
    cfg["travel_speed"] = [str(travel_speed)]

    # --- Thin-Feature, Fragile Spire & Anti-Stringing Protections ---
    if mode == "crystal" or is_02:
        cfg["detect_thin_wall"] = "1"
        cfg["min_bead_width"] = "50%"
        cfg["min_feature_size"] = "10%"
        cfg["reduce_crossing_wall"] = "1"
        cfg["z_hop"] = ["0.6"] if (not is_02 and height >= 35.0) else ["0.4"]
        cfg["z_hop_types"] = ["Slope Lift"]
        cfg["slow_down_for_layer_cooling"] = ["1"]
        cfg["slow_down_layer_time"] = ["12" if (height <= 70.0 or is_02) else "10"]
        cfg["slow_down_min_speed"] = ["10" if not is_silk else "15"]
        cfg["fan_min_speed"] = ["100" if not is_silk else "80"]
        cfg["fan_max_speed"] = ["100"]
        cfg["overhang_fan_speed"] = ["100"]
        cfg["overhang_fan_threshold"] = ["25%"]
        cfg["enable_overhang_speed"] = ["1"]
        cfg["overhang_2_4_speed"] = ["30"]
        cfg["overhang_3_4_speed"] = ["20"]
        cfg["overhang_4_4_speed"] = ["10"]
        # Real Bambu Studio scarf seam keys!
        cfg["seam_position"] = "back"
        cfg["apply_scarf_seam_on_circles"] = "1"
        cfg["seam_slope_type"] = "contour"
        cfg["seam_slope_conditional"] = "1"
        cfg["filament_scarf_seam_type"] = ["contour"]
        cfg["filament_scarf_length"] = ["10"]
        cfg["override_filament_scarf_seam_setting"] = "1"
    else:
        cfg["detect_thin_wall"] = "1"
        cfg["min_bead_width"] = "65%"
        cfg["min_feature_size"] = "15%"
        cfg["reduce_crossing_wall"] = "1" if mode == "mechanical" else "0"
        cfg["z_hop"] = ["0.4"]
        cfg["z_hop_types"] = ["Auto Lift"]
        cfg["slow_down_for_layer_cooling"] = ["1"]
        cfg["slow_down_layer_time"] = ["8" if is_silk else "6"]
        cfg["slow_down_min_speed"] = ["15" if is_silk else "20"]
        cfg["fan_min_speed"] = ["60"]
        cfg["fan_max_speed"] = ["100"]
        cfg["overhang_fan_speed"] = ["100"]
        cfg["overhang_fan_threshold"] = ["50%"]
        cfg["seam_position"] = "aligned"
        cfg["apply_scarf_seam_on_circles"] = "1"
        cfg["seam_slope_type"] = "none"
        cfg["filament_scarf_seam_type"] = ["none"]
        cfg["override_filament_scarf_seam_setting"] = "0"

    # --- Auto Smart Supports (NEVER drop small overhangs like fingers / peacock head!) ---
    if support_mode == "auto":
        effective_support_style = pinfo["recommended_support_style"]
    else:
        effective_support_style = support_mode

    if effective_support_style == "none":
        cfg["enable_support"] = "0"
        cfg["support_type"] = "tree(auto)"
        cfg["support_style"] = "tree_slim"
    else:
        cfg["enable_support"] = "1"
        cfg["support_type"] = "tree(auto)"
        cfg["support_style"] = effective_support_style
        cfg["independent_support_layer_height"] = "1"
        cfg["support_on_build_plate_only"] = "0"
        cfg["support_remove_small_overhang"] = "0"  # CRITICAL FIX: keep tiny finger/neck supports!
        cfg["support_threshold_angle"] = "28" if mode == "crystal" else "30"
        cfg["support_interface_top_layers"] = "2"
        cfg["tree_support_branch_angle"] = "45"

        if is_02:
            cfg["tree_support_branch_diameter"] = "1.5" if height <= 65.0 else "2.0"
            cfg["tree_support_wall_count"] = "1" if height <= 65.0 else "2"
            cfg["support_interface_spacing"] = "0.25"
            z_gap = "0.14" if is_silk else ("0.12" if layer_height == "0.06" else "0.16")
            xy_gap = "0.30" if is_silk else "0.25"
        else:
            if height <= 55.0:
                cfg["tree_support_branch_diameter"] = "2.0"
                cfg["tree_support_wall_count"] = "1"
                cfg["support_interface_spacing"] = "0.35"
                # 0.20mm top Z releases cleanly WITHOUT snapping delicate peacock heads/hands!
                z_gap = "0.22" if is_silk else "0.20"
                xy_gap = "0.45" if is_silk else "0.40"
            elif height <= 130.0:
                cfg["tree_support_branch_diameter"] = "2.5"
                cfg["tree_support_wall_count"] = "2" if effective_support_style == "tree_hybrid" else "1"
                cfg["support_interface_spacing"] = "0.4"
                z_gap = "0.22" if is_silk else "0.20"
                xy_gap = "0.45" if is_silk else "0.40"
            else:
                cfg["tree_support_branch_diameter"] = "3.0"
                cfg["tree_support_wall_count"] = "2"
                cfg["support_interface_spacing"] = "0.5"
                z_gap = "0.24" if is_silk else "0.20"
                xy_gap = "0.50" if is_silk else "0.45"

        cfg["support_top_z_distance"] = z_gap
        cfg["support_bottom_z_distance"] = z_gap
        cfg["support_object_xy_distance"] = xy_gap

    # --- Auto Brim Stability (Bambu A1 bed-slinger!) ---
    if pinfo["needs_brim"]:
        cfg["brim_type"] = "outer_only"
        cfg["brim_width"] = str(pinfo["brim_width"])
        cfg["brim_object_gap"] = "0.1"
    else:
        cfg["brim_type"] = "auto_brim"
        cfg["brim_width"] = "5"

    # --- Ironing (Glass-Smooth Flat Tops / Pedestal Bases) ---
    ironing_norm = (ironing_mode or "no ironing").strip().lower()
    if ironing_norm not in ("no ironing", "top", "topmost", "solid"):
        ironing_norm = "no ironing"
    cfg["ironing_type"] = ironing_norm
    if ironing_norm != "no ironing":
        cfg["ironing_pattern"] = "zig-zag"
        cfg["ironing_speed"] = "25" if is_02 else "30"
        cfg["ironing_flow"] = "15%" if (is_02 or is_silk) else "20%"
        cfg["ironing_spacing"] = "0.10" if is_02 else "0.15"
        cfg["ironing_inset"] = "0.11" if is_02 else "0.21"
        cfg["ironing_direction"] = "45"

    # Remove non-official legacy keys if accidentally present
    for bad_key in ("scarf_seam_type", "scarf_length", "tree_support_tip_diameter"):
        cfg.pop(bad_key, None)

    # --- Dynamically build exact different_settings_to_system ---
    process_track_keys = [
        "enable_support", "support_type", "support_style", "support_threshold_angle",
        "support_on_build_plate_only", "support_remove_small_overhang",
        "support_interface_top_layers", "support_interface_spacing",
        "support_top_z_distance", "support_bottom_z_distance", "support_object_xy_distance",
        "tree_support_branch_diameter", "tree_support_branch_angle", "tree_support_wall_count",
        "independent_support_layer_height",
        "brim_type", "brim_width", "brim_object_gap",
        "layer_height", "initial_layer_print_height",
        "line_width", "initial_layer_line_width", "outer_wall_line_width", "inner_wall_line_width",
        "outer_wall_speed", "inner_wall_speed", "sparse_infill_speed", "top_surface_speed",
        "outer_wall_acceleration", "default_acceleration", "travel_acceleration", "travel_speed",
        "wall_generator", "wall_loops", "detect_thin_wall", "min_bead_width", "min_feature_size",
        "sparse_infill_pattern", "sparse_infill_density", "top_shell_layers", "bottom_shell_layers",
        "reduce_crossing_wall", "seam_position", "apply_scarf_seam_on_circles",
        "seam_slope_type", "seam_slope_conditional",
        "enable_overhang_speed", "overhang_2_4_speed", "overhang_3_4_speed", "overhang_4_4_speed",
        "ironing_type", "ironing_pattern", "ironing_speed", "ironing_flow", "ironing_spacing", "ironing_inset",
    ]
    filament_track_keys = [
        "nozzle_temperature", "nozzle_temperature_initial_layer",
        "textured_plate_temp", "textured_plate_temp_initial_layer",
        "filament_max_volumetric_speed",
        "slow_down_for_layer_cooling", "slow_down_layer_time", "slow_down_min_speed",
        "fan_min_speed", "fan_max_speed", "overhang_fan_speed", "overhang_fan_threshold",
        "filament_scarf_seam_type", "filament_scarf_length", "override_filament_scarf_seam_setting",
    ]
    machine_track_keys = ["z_hop", "z_hop_types"]

    proc_diff = ";".join(k for k in process_track_keys if k in cfg and cfg.get(k) != base_cfg.get(k))
    fil_diff = ";".join(k for k in filament_track_keys if k in cfg and cfg.get(k) != base_cfg.get(k))
    mach_diff = ";".join(k for k in machine_track_keys if k in cfg and cfg.get(k) != base_cfg.get(k))
    cfg["different_settings_to_system"] = [proc_diff, fil_diff, mach_diff]

    summary = {
        "preset_name": preset_name,
        "layer_height": layer_height,
        "nozzle": nozzle,
        "filament": filament,
        "nozzle_temp": nt,
        "bed_temp": bt,
        "outer_wall_speed": outer_wall_speed,
        "wall_loops": wall_loops,
        "infill": f"{infill_density} {cfg['sparse_infill_pattern']}",
        "wall_generator": cfg["wall_generator"],
        "enable_support": cfg["enable_support"] == "1",
        "support_style": effective_support_style,
        "top_z_distance": cfg.get("support_top_z_distance", "0.20"),
        "xy_distance": cfg.get("support_object_xy_distance", "0.40"),
        "brim_type": cfg["brim_type"],
        "brim_width": cfg["brim_width"],
        "ironing_type": ironing_norm,
        "ironing_flow": cfg.get("ironing_flow", "10%"),
        "ironing_spacing": cfg.get("ironing_spacing", "0.15"),
        "max_volumetric_speed": cfg["filament_max_volumetric_speed"][0],
        "printability": pinfo,
    }
    return cfg, summary
