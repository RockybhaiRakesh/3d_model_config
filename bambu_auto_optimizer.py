import os
import sys
import json
import zipfile
import subprocess
import trimesh
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from bambu_engine import (
    MAX_BED_Z as MAX_BED_SIZE,
    get_base_bambu_template,
    build_bambu_config,
)

BAMBU_STUDIO_PATH = r"C:\Program Files\Bambu Studio\bambu-studio.exe"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_JSON_PATH = os.path.join(SCRIPT_DIR, "bambu_base_template.json")
ICON_PATH = os.path.join(SCRIPT_DIR, "app_icon.ico")

def load_mesh_safe(file_path):
    """
    Safely loads STL, 3MF, OBJ, etc. and returns a single concatenated Trimesh object.
    """
    loaded = trimesh.load(file_path)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
        else:
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    return mesh

def extract_mesh_meta(mesh):
    bounds = mesh.bounds
    extents = mesh.extents
    width, depth, height = float(extents[0]), float(extents[1]), float(extents[2])
    min_z = float(bounds[0][2])
    vol = (width * depth * height) / 1000.0 * 0.35
    is_vol_est = True
    if hasattr(mesh, "is_volume") and mesh.is_volume and mesh.volume > 0:
        vol = float(mesh.volume) / 1000.0
        is_vol_est = False

    has_oh = False
    oh30 = oh45 = oh60 = 0.0
    sa_cm2 = 0.0
    try:
        fn = mesh.face_normals
        fa = mesh.area_faces
        tri_max_z = mesh.triangles[:, :, 2].max(axis=1)
        above_bed = tri_max_z > (min_z + 0.5)
        tot = float(fa.sum())
        if tot > 1e-6:
            sa_cm2 = tot / 100.0
            nz = fn[:, 2]
            oh30 = float(fa[above_bed & (nz < -0.50)].sum()) / tot * 100.0
            oh45 = float(fa[above_bed & (nz < -0.70710678)].sum()) / tot * 100.0
            oh60 = float(fa[above_bed & (nz < -0.86602540)].sum()) / tot * 100.0
            has_oh = True
    except Exception:
        pass

    base_w, base_d, upper_narrow_ratio = width * 0.85, depth * 0.85, 1.0
    try:
        verts = mesh.vertices
        h_total = max(1e-6, height)
        b_mask = verts[:, 2] <= (min_z + h_total * 0.10)
        if np.any(b_mask):
            bv = verts[b_mask]
            base_w = float(bv[:, 0].max() - bv[:, 0].min())
            base_d = float(bv[:, 1].max() - bv[:, 1].min())
        body_spans = []
        upper_spans = []
        for i in range(4, 19):
            z0 = min_z + h_total * (i / 20.0)
            z1 = min_z + h_total * ((i + 1) / 20.0)
            m = (verts[:, 2] >= z0) & (verts[:, 2] < z1)
            if np.any(m):
                sv = verts[m]
                span = float(max(sv[:, 0].max() - sv[:, 0].min(), sv[:, 1].max() - sv[:, 1].min()))
                if i < 14:
                    body_spans.append(span)
                else:
                    upper_spans.append(span)
        if body_spans and upper_spans:
            upper_narrow_ratio = min(1.0, min(upper_spans) / max(1e-3, float(np.median(body_spans))))
    except Exception:
        pass

    return {
        "width": width,
        "depth": depth,
        "height": height,
        "faces": int(len(mesh.faces)),
        "vol_cm3": float(vol),
        "is_volume_estimated": is_vol_est,
        "surface_area_cm2": float(sa_cm2),
        "has_overhang_data": has_oh,
        "overhang_pct_30": float(oh30),
        "overhang_pct_45": float(oh45),
        "overhang_pct_60": float(oh60),
        "base_width": float(base_w),
        "base_depth": float(base_d),
        "upper_narrow_ratio": float(upper_narrow_ratio),
    }


def analyze_and_optimize_settings(mesh, mode="crystal", nozzle="0.4", filament="pla_basic", ironing_mode="top"):
    """
    Uses shared Bambu Lab A1 engine (official A1 template, 0.4/0.2mm nozzle, ironing, smart recommendations).
    """
    meta = extract_mesh_meta(mesh)
    cfg, summary = build_bambu_config(
        meta["height"],
        mode=mode,
        filament=filament,
        nozzle=nozzle,
        support_mode="auto",
        ironing_mode=ironing_mode,
        meta=meta,
        scale_factor=1.0,
    )
    p = summary["printability"]
    analysis = {
        "width": meta["width"],
        "depth": meta["depth"],
        "height": meta["height"],
        "volume_cm3": meta["vol_cm3"],
        "est_weight_g": p["est_weight_g"],
        "est_cost_rs": p["est_cost_rs"],
        "est_time_str": p["est_time_str"],
        "category": f"A1 {nozzle}mm Nozzle ({mode.capitalize()})",
        "preset_name": summary["preset_name"],
        "layer_height": summary["layer_height"],
        "wall_loops": summary["wall_loops"],
        "infill": summary["infill"],
        "outer_wall_speed": f"{summary['outer_wall_speed']} mm/s",
        "wall_generator": summary["wall_generator"].capitalize(),
        "support_summary": (f"{summary['support_style']} (Z={summary['top_z_distance']}mm, XY={summary['xy_distance']}mm)" if summary["enable_support"] else "Off"),
        "recommended_nozzle": p["recommended_nozzle"],
        "nozzle_reason": p["nozzle_reason"],
        "nozzle_recommendation_level": p["nozzle_recommendation_level"],
        "needs_brim": p["needs_brim"],
        "brim_width": p["brim_width"],
        "overhang_pct_45": p["overhang_pct_45"],
        "nozzle_temp": summary["nozzle_temp"],
        "bed_temp": summary["bed_temp"],
        "ironing_type": summary["ironing_type"],
        "ironing_flow": summary["ironing_flow"],
    }
    return cfg, analysis


def generate_bambu_3mf(input_file_path, output_3mf_path, mode="crystal", scale_factor=1.0, nozzle="0.4", filament="pla_basic", ironing_mode="top"):
    """
    Handles scaling, centering, and official Bambu A1 project packaging for STL, 3MF, etc.
    """
    is_3mf = input_file_path.lower().endswith(".3mf")
    if is_3mf:
        # Universal non-destructive 3MF path: preserves multi-part assemblies,
        # shared component .model files, paint_color/paint_supports & thumbnails!
        import web_app as _wa
        meta = _wa.analyze_3mf_streaming(input_file_path)
        cfg, summary = build_bambu_config(
            meta["height"] * scale_factor,
            mode=mode,
            filament=filament,
            nozzle=nozzle,
            support_mode="auto",
            ironing_mode=ironing_mode,
            meta=meta,
            scale_factor=scale_factor,
        )
        _wa._optimize_3mf_streaming_to_3mf(
            input_file_path,
            output_3mf_path,
            meta,
            cfg,
            scale_factor,
            os.path.basename(input_file_path),
        )
        p = summary["printability"]
        return {
            "width": meta["width"] * scale_factor,
            "depth": meta["depth"] * scale_factor,
            "height": meta["height"] * scale_factor,
            "volume_cm3": meta["vol_cm3"] * (scale_factor ** 3),
            "est_weight_g": p["est_weight_g"],
            "est_cost_rs": p["est_cost_rs"],
            "est_time_str": p["est_time_str"],
            "category": f"A1 {nozzle}mm Nozzle ({mode.capitalize()})",
            "preset_name": summary["preset_name"],
            "layer_height": summary["layer_height"],
            "wall_loops": summary["wall_loops"],
            "infill": summary["infill"],
            "outer_wall_speed": f"{summary['outer_wall_speed']} mm/s",
            "wall_generator": summary["wall_generator"].capitalize(),
            "support_summary": (f"{summary['support_style']} (Z={summary['top_z_distance']}mm, XY={summary['xy_distance']}mm)" if summary["enable_support"] else "Off"),
            "recommended_nozzle": p["recommended_nozzle"],
            "nozzle_reason": p["nozzle_reason"],
            "nozzle_recommendation_level": p["nozzle_recommendation_level"],
            "needs_brim": p["needs_brim"],
            "brim_width": p["brim_width"],
            "overhang_pct_45": p["overhang_pct_45"],
            "nozzle_temp": summary["nozzle_temp"],
            "bed_temp": summary["bed_temp"],
            "ironing_type": summary["ironing_type"],
            "ironing_flow": summary["ironing_flow"],
        }

    mesh = load_mesh_safe(input_file_path)

    if abs(scale_factor - 1.0) > 1e-4:
        mesh.apply_scale(scale_factor)

    cfg, analysis = analyze_and_optimize_settings(mesh, mode=mode, nozzle=nozzle, filament=filament, ironing_mode=ironing_mode)
    active_nozzle = 0.2 if str(nozzle).strip() == "0.2" else 0.4
    active_color = cfg["filament_colour"][0] if isinstance(cfg.get("filament_colour"), list) else "#000000"

    if False:
        plate_1_data = {
            "bed_type": "textured_plate",
            "filament_colors": [active_color],
            "filament_ids": [0],
            "first_extruder": 0,
            "nozzle_diameter": active_nozzle
        }
        with zipfile.ZipFile(input_file_path, 'r') as zin:
            existing_cfg = {}
            if 'Metadata/project_settings.config' in zin.namelist():
                try:
                    existing_cfg = json.loads(zin.read('Metadata/project_settings.config').decode('utf-8'))
                except Exception:
                    pass
            existing_cfg.update(cfg)
            
            with zipfile.ZipFile(output_3mf_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == 'Metadata/project_settings.config':
                        zout.writestr(item, json.dumps(existing_cfg, indent=4))
                    elif item.filename == 'Metadata/plate_1.json':
                        zout.writestr(item, json.dumps(plate_1_data, indent=4))
                    else:
                        if item.filename == '3D/3dmodel.model':
                            text = data.decode('utf-8', errors='ignore')
                            if 'xmlns:BambuStudio' not in text:
                                text = text.replace('<model ', '<model xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" ', 1)
                            if 'BambuStudio:3mfVersion' not in text:
                                m_start = text.find('<model')
                                m_end = text.find('>', m_start)
                                meta_tags = (
                                    '\n <metadata name="Application">BambuStudio-02.04.00.70</metadata>'
                                    '\n <metadata name="BambuStudio:3mfVersion">1</metadata>'
                                )
                                text = text[:m_end+1] + meta_tags + text[m_end+1:]
                            data = text.encode('utf-8')
                        zout.writestr(item, data)
                if 'Metadata/project_settings.config' not in zin.namelist():
                    zout.writestr('Metadata/project_settings.config', json.dumps(cfg, indent=4))
                if 'Metadata/plate_1.json' not in zin.namelist():
                    zout.writestr('Metadata/plate_1.json', json.dumps(plate_1_data, indent=4))
                if 'Metadata/filament_sequence.json' not in zin.namelist():
                    zout.writestr('Metadata/filament_sequence.json', '{"plate_1":{"sequence":[]}}')
                if 'Metadata/cut_information.xml' not in zin.namelist():
                    zout.writestr('Metadata/cut_information.xml', '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n <object id="1">\n  <cut_id id="0" check_sum="1" connectors_cnt="0"/>\n </object>\n</objects>\n')
    else:
        # Re-center scaled mesh on Bambu A1 bed (256x256, center at 128, 128)
        bounds = mesh.bounds
        min_z = bounds[0][2]
        mesh.apply_translation([-mesh.centroid[0] + 128.0, -mesh.centroid[1] + 128.0, -min_z])
        
        temp_base_3mf = output_3mf_path + ".temp.3mf"
        mesh.export(temp_base_3mf)
        
        slice_info_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <header>\n    <header_item key="X-BBL-Client-Type" value="slicer"/>\n    <header_item key="X-BBL-Client-Version" value="02.09.01.70"/>\n  </header>\n</config>\n'
        model_settings_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="1">
    <metadata key="name" value="{os.path.basename(input_file_path)}"/>
    <metadata key="extruder" value="1"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="{os.path.basename(input_file_path)}"/>
      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>
      <metadata key="extruder" value="1"/>
    </part>
  </object>
  <plate>
    <metadata key="plater_id" value="1"/>
    <metadata key="plater_name" value=""/>
    <metadata key="locked" value="false"/>
    <metadata key="filament_maps" value="1"/>
    <metadata key="filament_volume_maps" value="0"/>
    <model_instance>
      <metadata key="object_id" value="1"/>
      <metadata key="instance_id" value="0"/>
      <metadata key="identify_id" value="1"/>
    </model_instance>
  </plate>
</config>'''

        plate_1_data = {
            "bed_type": "textured_plate",
            "filament_colors": [active_color],
            "filament_ids": [0],
            "first_extruder": 0,
            "nozzle_diameter": active_nozzle
        }

        with zipfile.ZipFile(temp_base_3mf, 'r') as zin:
            with zipfile.ZipFile(output_3mf_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == '3D/3dmodel.model':
                        text = data.decode('utf-8', errors='ignore')
                        if 'xmlns:BambuStudio' not in text:
                            text = text.replace('<model ', '<model xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" ', 1)
                        if 'BambuStudio:3mfVersion' not in text:
                            m_start = text.find('<model')
                            m_end = text.find('>', m_start)
                            meta_tags = (
                                '\n <metadata name="Application">BambuStudio-02.04.00.70</metadata>'
                                '\n <metadata name="BambuStudio:3mfVersion">1</metadata>'
                            )
                            text = text[:m_end+1] + meta_tags + text[m_end+1:]
                        data = text.encode('utf-8')
                    zout.writestr(item, data)
                zout.writestr('Metadata/project_settings.config', json.dumps(cfg, indent=4))
                zout.writestr('Metadata/model_settings.config', model_settings_xml)
                zout.writestr('Metadata/slice_info.config', slice_info_xml)
                zout.writestr('Metadata/plate_1.json', json.dumps(plate_1_data, indent=4))
                zout.writestr('Metadata/filament_sequence.json', '{"plate_1":{"sequence":[]}}')
                zout.writestr('Metadata/cut_information.xml', '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n <object id="1">\n  <cut_id id="0" check_sum="1" connectors_cnt="0"/>\n </object>\n</objects>\n')
                
        if os.path.exists(temp_base_3mf):
            os.remove(temp_base_3mf)
            
    return analysis

class BambuOptimizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bambu A1 Smart Print Optimizer")
        self.root.geometry("680x850")
        self.root.minsize(640, 800)
        self.root.configure(bg="#F4F6F9")
        
        if os.path.exists(ICON_PATH):
            try:
                self.root.iconbitmap(ICON_PATH)
            except Exception:
                pass
        
        self.input_file = tk.StringVar()
        self.mode_var = tk.StringVar(value="crystal")
        self.nozzle_var = tk.StringVar(value="0.4")
        self.filament_var = tk.StringVar(value="pla_basic")
        self.ironing_var = tk.StringVar(value="top")
        self.status_var = tk.StringVar(value="Ready. Select any STL, OBJ or 3MF file to begin.")
        
        self.orig_mesh = None
        self.current_scale = 1.0
        
        self.target_height_var = tk.StringVar(value="")
        self.scale_pct_var = tk.StringVar(value="100")
        
        self.create_widgets()
        
    def create_widgets(self):
        # Header Frame
        header = tk.Frame(self.root, bg="#008053", padx=20, pady=12)
        header.pack(fill="x")
        
        title = tk.Label(header, text="🎯 Bambu A1 Smart Print Optimizer", font=("Segoe UI", 18, "bold"), fg="white", bg="#008053")
        title.pack(anchor="w")
        subtitle = tk.Label(header, text="Auto 1-Click Crystal Clear Slicing Presets for Bambu Lab A1 + PLA Basic", font=("Segoe UI", 10), fg="#E0F2E9", bg="#008053")
        subtitle.pack(anchor="w")
        
        main_frame = tk.Frame(self.root, bg="#F4F6F9", padx=18, pady=10)
        main_frame.pack(fill="both", expand=True)
        
        # 1. File Selection Card
        file_card = tk.LabelFrame(main_frame, text=" 1. Select 3D Model (MakerWorld / STL / 3MF) ", font=("Segoe UI", 10, "bold"), bg="white", fg="#2C3E50", padx=12, pady=10)
        file_card.pack(fill="x", pady=(0, 10))
        
        entry = tk.Entry(file_card, textvariable=self.input_file, font=("Segoe UI", 10), bg="#F8F9FA", relief="solid", bd=1)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=4)
        
        btn_browse = tk.Button(file_card, text="📂 Browse Model", command=self.browse_file, bg="#008053", fg="white", font=("Segoe UI", 9, "bold"), relief="flat", padx=14, pady=4, cursor="hand2")
        btn_browse.pack(side="right")
        
        # 2. Size & Scaling Controls Card
        size_card = tk.LabelFrame(main_frame, text=" 2. Model Size & Scaling (Scale Anytime) ", font=("Segoe UI", 10, "bold"), bg="white", fg="#2C3E50", padx=12, pady=10)
        size_card.pack(fill="x", pady=(0, 10))
        
        self.lbl_orig_dims = tk.Label(size_card, text="Original Size: No model loaded", font=("Segoe UI", 9), bg="white", fg="#666")
        self.lbl_orig_dims.pack(anchor="w", pady=(0, 4))
        
        scale_input_frame = tk.Frame(size_card, bg="white")
        scale_input_frame.pack(fill="x", pady=4)
        
        tk.Label(scale_input_frame, text="Target Height (Z):", font=("Segoe UI", 9, "bold"), bg="white").pack(side="left", padx=(0, 4))
        ent_h = tk.Entry(scale_input_frame, textvariable=self.target_height_var, width=8, font=("Segoe UI", 9), bg="#F8F9FA", relief="solid", bd=1)
        ent_h.pack(side="left", padx=(0, 4), ipady=2)
        tk.Label(scale_input_frame, text="mm", font=("Segoe UI", 9), bg="white").pack(side="left", padx=(0, 10))
        
        btn_apply_h = tk.Button(scale_input_frame, text="Set Height", command=self.apply_target_height, bg="#34495E", fg="white", font=("Segoe UI", 8, "bold"), relief="flat", padx=8, pady=2, cursor="hand2")
        btn_apply_h.pack(side="left", padx=(0, 18))
        
        tk.Label(scale_input_frame, text="Scale %:", font=("Segoe UI", 9, "bold"), bg="white").pack(side="left", padx=(0, 4))
        ent_pct = tk.Entry(scale_input_frame, textvariable=self.scale_pct_var, width=6, font=("Segoe UI", 9), bg="#F8F9FA", relief="solid", bd=1)
        ent_pct.pack(side="left", padx=(0, 4), ipady=2)
        tk.Label(scale_input_frame, text="%", font=("Segoe UI", 9), bg="white").pack(side="left", padx=(0, 10))
        
        btn_apply_pct = tk.Button(scale_input_frame, text="Apply %", command=self.apply_scale_pct, bg="#34495E", fg="white", font=("Segoe UI", 8, "bold"), relief="flat", padx=8, pady=2, cursor="hand2")
        btn_apply_pct.pack(side="left")
        
        presets_frame = tk.Frame(size_card, bg="white")
        presets_frame.pack(fill="x", pady=(6, 2))
        
        tk.Label(presets_frame, text="Quick Presets:", font=("Segoe UI", 9), bg="white", fg="#555").pack(side="left", padx=(0, 8))
        for p, label in [(50, "50%"), (100, "100%"), (150, "150%"), (200, "200%"), (250, "250%")]:
            btn = tk.Button(presets_frame, text=label, command=lambda val=p: self.set_preset_scale(val), bg="#EAECEE", fg="#333", font=("Segoe UI", 8), relief="groove", padx=6, pady=1, cursor="hand2")
            btn.pack(side="left", padx=2)
            
        btn_fit = tk.Button(presets_frame, text="🎯 Fit Bed (220mm)", command=self.fit_to_bed, bg="#D4EFDF", fg="#0E6251", font=("Segoe UI", 8, "bold"), relief="groove", padx=6, pady=1, cursor="hand2")
        btn_fit.pack(side="left", padx=(6, 2))
        
        btn_reset = tk.Button(presets_frame, text="🔄 Reset", command=lambda: self.set_preset_scale(100), bg="#FADBD8", fg="#78281F", font=("Segoe UI", 8, "bold"), relief="groove", padx=6, pady=1, cursor="hand2")
        btn_reset.pack(side="left", padx=(6, 2))
        
        self.lbl_active_dims = tk.Label(size_card, text="Active Print Size: -", font=("Segoe UI", 9, "bold"), bg="white", fg="#008053")
        self.lbl_active_dims.pack(anchor="w", pady=(6, 0))
        
        # 3. Print Mode Card
        mode_card = tk.LabelFrame(main_frame, text=" 3. Choose Optimization Goal ", font=("Segoe UI", 10, "bold"), bg="white", fg="#2C3E50", padx=12, pady=8)
        mode_card.pack(fill="x", pady=(0, 10))
        
        rb1 = tk.Radiobutton(mode_card, text="🌟 Devotional Idol / Statue / Face (Arachne + Gyroid + Micro Tree Support)", variable=self.mode_var, value="crystal", command=self.update_preview, bg="white", font=("Segoe UI", 9, "bold"), fg="#111", selectcolor="white")
        rb1.pack(anchor="w", pady=2)
        
        rb2 = tk.Radiobutton(mode_card, text="⚙️ Mechanical / Functional (High Strength, 4 Walls, 25% Gyroid, Snap-fit Locks)", variable=self.mode_var, value="mechanical", command=self.update_preview, bg="white", font=("Segoe UI", 9), fg="#333", selectcolor="white")
        rb2.pack(anchor="w", pady=2)
        
        rb3 = tk.Radiobutton(mode_card, text="⚡ Fast Draft (0.20mm Standard, Everyday Fast Prints)", variable=self.mode_var, value="standard", command=self.update_preview, bg="white", font=("Segoe UI", 9), fg="#333", selectcolor="white")
        rb3.pack(anchor="w", pady=2)

        hw_row = tk.Frame(mode_card, bg="white")
        hw_row.pack(fill="x", pady=(6, 0))
        tk.Label(hw_row, text="Nozzle:", font=("Segoe UI", 9, "bold"), bg="white").pack(side="left", padx=(0, 4))
        tk.Radiobutton(hw_row, text="0.4mm", variable=self.nozzle_var, value="0.4", command=self.update_preview, bg="white", font=("Segoe UI", 9), selectcolor="white").pack(side="left")
        tk.Radiobutton(hw_row, text="0.2mm (Ultra-Fine)", variable=self.nozzle_var, value="0.2", command=self.update_preview, bg="white", font=("Segoe UI", 9), selectcolor="white").pack(side="left", padx=(4, 14))
        tk.Label(hw_row, text="Filament:", font=("Segoe UI", 9, "bold"), bg="white").pack(side="left", padx=(0, 4))
        tk.Radiobutton(hw_row, text="PLA Basic", variable=self.filament_var, value="pla_basic", command=self.update_preview, bg="white", font=("Segoe UI", 9), selectcolor="white").pack(side="left")
        tk.Radiobutton(hw_row, text="PLA Silk+", variable=self.filament_var, value="pla_silk", command=self.update_preview, bg="white", font=("Segoe UI", 9), selectcolor="white").pack(side="left", padx=(4, 0))
        tk.Checkbutton(hw_row, text="Ironing (Top)", variable=self.ironing_var, onvalue="top", offvalue="no ironing", command=self.update_preview, bg="white", font=("Segoe UI", 9, "bold"), fg="#008053", selectcolor="white").pack(side="right")

        self.lbl_nozzle_rec = tk.Label(mode_card, text="", font=("Segoe UI", 8, "bold"), bg="#FEF3C7", fg="#92400E", justify="left", wraplength=600, anchor="w", padx=8, pady=4)
        
        # 4. Settings Preview & Cost Estimate Card
        self.settings_card = tk.LabelFrame(main_frame, text=" 4. Auto-Tuned Settings & Cost Estimate ", font=("Segoe UI", 10, "bold"), bg="white", fg="#2C3E50", padx=12, pady=8)
        self.settings_card.pack(fill="x", pady=(0, 10))
        
        self.lbl_preview = tk.Label(self.settings_card, text="• Layer Height: Auto\n• Wall Generator: Arachne\n• Infill: Gyroid (No nozzle scraping)\n• Support: Tree Slim Auto\n• Bed: 65°C Textured PEI | Nozzle: 220°C Bambu PLA", font=("Segoe UI", 9), bg="white", fg="#333", justify="left")
        self.lbl_preview.pack(anchor="w")
        
        self.lbl_estimate = tk.Label(self.settings_card, text="Estimates: -", font=("Segoe UI", 9, "bold"), bg="white", fg="#D35400")
        self.lbl_estimate.pack(anchor="w", pady=(6, 0))
        
        # 5. Action Buttons
        btn_frame = tk.Frame(main_frame, bg="#F4F6F9")
        btn_frame.pack(fill="x", pady=(4, 6))
        
        btn_generate = tk.Button(btn_frame, text="💾 Save Optimized 3MF", command=self.generate_file_only, bg="#2C3E50", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=15, pady=9, cursor="hand2")
        btn_generate.pack(side="left", fill="x", expand=True, padx=(0, 6))
        
        btn_open = tk.Button(btn_frame, text="🚀 Generate & Open in Bambu Studio", command=self.generate_and_open, bg="#008053", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=15, pady=9, cursor="hand2")
        btn_open.pack(side="right", fill="x", expand=True, padx=(6, 0))
        
        # Status Bar
        status_bar = tk.Label(self.root, textvariable=self.status_var, font=("Segoe UI", 9), bg="#EAECEE", fg="#444", anchor="w", padx=15, pady=5)
        status_bar.pack(side="bottom", fill="x")

    def browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Select 3D Model",
            filetypes=[("3D Files", "*.stl *.3mf *.obj"), ("3MF files", "*.3mf"), ("STL files", "*.stl"), ("All files", "*.*")]
        )
        if file_path:
            self.input_file.set(file_path)
            self.load_model(file_path)
            
    def load_model(self, file_path):
        try:
            self.status_var.set(f"Analyzing {os.path.basename(file_path)}...")
            self.root.update_idletasks()
            
            self.orig_mesh = load_mesh_safe(file_path)
            self.current_scale = 1.0
            self.scale_pct_var.set("100")
            
            orig_h = float(self.orig_mesh.extents[2])
            self.target_height_var.set(f"{orig_h:.1f}")
            
            w, d, h = float(self.orig_mesh.extents[0]), float(self.orig_mesh.extents[1]), float(self.orig_mesh.extents[2])
            self.lbl_orig_dims.config(text=f"Original Size: Width: {w:.1f} mm  ×  Depth: {d:.1f} mm  ×  Height: {h:.1f} mm")
            
            self.update_preview()
            self.status_var.set("Model loaded! You can adjust size or click Generate.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load 3D model:\n{str(e)}")
            self.status_var.set("Error loading model.")
            
    def apply_target_height(self):
        if not self.orig_mesh:
            return
        try:
            target_h = float(self.target_height_var.get().strip())
            if target_h <= 0:
                raise ValueError("Height must be positive.")
            if target_h > MAX_BED_SIZE:
                messagebox.showwarning("Bed Limit Warning", f"Height ({target_h:.1f} mm) exceeds Bambu A1 bed height (256 mm)!")
            orig_h = float(self.orig_mesh.extents[2])
            self.current_scale = target_h / orig_h
            self.scale_pct_var.set(f"{self.current_scale * 100:.1f}")
            self.update_preview()
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid target height number.")

    def apply_scale_pct(self):
        if not self.orig_mesh:
            return
        try:
            pct = float(self.scale_pct_var.get().strip().replace("%", ""))
            if pct <= 0:
                raise ValueError("Scale must be positive.")
            self.current_scale = pct / 100.0
            orig_h = float(self.orig_mesh.extents[2])
            self.target_height_var.set(f"{orig_h * self.current_scale:.1f}")
            self.update_preview()
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid scale percentage number.")

    def set_preset_scale(self, pct):
        if not self.orig_mesh:
            return
        self.scale_pct_var.set(str(pct))
        self.apply_scale_pct()

    def fit_to_bed(self):
        if not self.orig_mesh:
            return
        max_extent = max(self.orig_mesh.extents)
        if max_extent > 0:
            scale = 220.0 / max_extent
            self.scale_pct_var.set(f"{scale * 100:.1f}")
            self.apply_scale_pct()

    def get_current_scaled_mesh(self):
        if not self.orig_mesh:
            return None
        m = self.orig_mesh.copy()
        if abs(self.current_scale - 1.0) > 1e-4:
            m.apply_scale(self.current_scale)
        return m

    def update_preview(self):
        scaled_mesh = self.get_current_scaled_mesh()
        if not scaled_mesh:
            return
            
        w, d, h = float(scaled_mesh.extents[0]), float(scaled_mesh.extents[1]), float(scaled_mesh.extents[2])
        self.lbl_active_dims.config(text=f"Active Print Size: Width: {w:.1f} mm  ×  Depth: {d:.1f} mm  ×  Height: {h:.1f} mm  (Scale: {self.current_scale*100:.1f}%)")
        
        _, analysis = analyze_and_optimize_settings(
            scaled_mesh,
            mode=self.mode_var.get(),
            nozzle=self.nozzle_var.get(),
            filament=self.filament_var.get(),
            ironing_mode=self.ironing_var.get(),
        )
        preview_text = (
            f"• Category: {analysis['category']} | Overhang >45°: {analysis['overhang_pct_45']}%\n"
            f"• Preset: {analysis['preset_name']} (Layer Height: {analysis['layer_height']} mm)\n"
            f"• Wall Generator: {analysis['wall_generator']} | Thin Walls: ON | Avoid Crossing: ON\n"
            f"• Outer Wall Speed: {analysis['outer_wall_speed']} | Wall Loops: {analysis['wall_loops']} | Ironing: {analysis['ironing_type']}\n"
            f"• Infill: {analysis['infill']} | Support: {analysis['support_summary']}\n"
            f"• Brim: {'outer_only ' + str(analysis['brim_width']) + 'mm' if analysis['needs_brim'] else 'auto_brim'} | "
            f"Nozzle: {analysis['nozzle_temp']}°C | Bed: {analysis['bed_temp']}°C Textured PEI"
        )
        self.lbl_preview.config(text=preview_text)

        if analysis["recommended_nozzle"] == "0.2" and self.nozzle_var.get() == "0.4":
            self.lbl_nozzle_rec.config(
                text=f"RECOMMENDED: Switch to 0.2mm Nozzle! {analysis['nozzle_reason']}",
                bg="#FEF3C7", fg="#92400E"
            )
            self.lbl_nozzle_rec.pack(fill="x", pady=(6, 0))
        else:
            self.lbl_nozzle_rec.pack_forget()
        
        est_text = f"📊 Approx Estimates: Weight: ~{analysis['est_weight_g']:.1f}g  |  Material Cost: ~₹{analysis['est_cost_rs']:.0f}  |  Est Time: ~{analysis['est_time_str']}"
        self.lbl_estimate.config(text=est_text)
        
    def generate_file_only(self):
        output_path = self.process_generation()
        if output_path:
            messagebox.showinfo("Success", f"Optimized 3MF Project successfully created!\n\nLocation:\n{output_path}\n\nYou can now open it in Bambu Studio or send it directly to your Bambu A1!")

    def generate_and_open(self):
        output_path = self.process_generation()
        if output_path:
            if os.path.exists(BAMBU_STUDIO_PATH):
                self.status_var.set("Launching Bambu Studio...")
                subprocess.Popen([BAMBU_STUDIO_PATH, output_path])
                self.status_var.set("Bambu Studio launched with all optimal settings preloaded!")
            else:
                messagebox.showwarning("Notice", f"File created at:\n{output_path}\n\nBambu Studio executable not found at default path, please open the file manually.")

    def process_generation(self):
        path = self.input_file.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Warning", "Please select a valid 3D model (.stl or .3mf) first.")
            return None
            
        base_name = os.path.splitext(os.path.basename(path))[0]
        dir_name = os.path.dirname(path)
        mode = self.mode_var.get()
        nozzle = self.nozzle_var.get()
        filament = self.filament_var.get()
        ironing_mode = self.ironing_var.get()
        scale_suffix = f"_{int(self.current_scale*100)}pct" if abs(self.current_scale - 1.0) > 1e-4 else ""
        noz_suffix = "_0.2mm" if nozzle == "0.2" else ""
        iron_suffix = "_Ironed" if ironing_mode != "no ironing" else ""
        output_path = os.path.join(dir_name, f"{base_name}{scale_suffix}{noz_suffix}{iron_suffix}_BambuA1_{mode.capitalize()}_Optimized.3mf")

        try:
            self.status_var.set("Generating 1-click optimized Bambu A1 3MF...")
            self.root.update_idletasks()
            generate_bambu_3mf(path, output_path, mode=mode, scale_factor=self.current_scale, nozzle=nozzle, filament=filament, ironing_mode=ironing_mode)
            self.status_var.set(f"Done! Saved: {os.path.basename(output_path)}")
            return output_path
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate optimized 3MF:\n{str(e)}")
            self.status_var.set("Generation failed.")
            return None

if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        model_file = sys.argv[1]
        mode = sys.argv[2] if len(sys.argv) > 2 else "crystal"
        scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        nozzle = sys.argv[4] if len(sys.argv) > 4 else "0.4"
        filament = sys.argv[5] if len(sys.argv) > 5 else "pla_basic"
        noz_suffix = "_0.2mm" if nozzle == "0.2" else ""
        out_file = os.path.splitext(model_file)[0] + f"{noz_suffix}_BambuA1_{mode.capitalize()}_Optimized.3mf"
        print(f"Generating optimized 3MF for: {model_file} (Mode: {mode}, Scale: {scale}, Nozzle: {nozzle}mm, Filament: {filament})")
        analysis = generate_bambu_3mf(model_file, out_file, mode=mode, scale_factor=scale, nozzle=nozzle, filament=filament)
        print("Done! Output:", out_file)
        print("Analysis:", analysis)
        sys.exit(0)
        
    root = tk.Tk()
    app = BambuOptimizerApp(root)
    root.mainloop()
