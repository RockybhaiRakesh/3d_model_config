import os
import re
import sys
import gc
import html
import time
import uuid
import json
import math
import shutil
import struct
import zipfile
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, Request, Response, BackgroundTasks, status
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from bambu_engine import (
    BASE_DIR,
    TEMPLATE_JSON_PATH,
    get_base_bambu_template,
    sanitize_hex_color,
    evaluate_printability,
    build_bambu_config,
)

app = FastAPI(title="Bambu A1 Cloud Optimizer SaaS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ICON_PATH = os.path.join(BASE_DIR, "app_icon.ico")
UPLOAD_TMP_DIR = os.path.join(tempfile.gettempdir(), "blogo_bambu_uploads")
os.makedirs(UPLOAD_TMP_DIR, exist_ok=True)

# Environment-driven Authentication (Defaults provided for quick start)
AUTH_USER = os.getenv("APP_AUTH_USER", "blogo")
AUTH_PASS = os.getenv("APP_AUTH_PASS", "Blogo@12")
AUTH_TOKEN = os.getenv("APP_AUTH_TOKEN", "blogo_secure_session_token_2026_a1")

STL_DTYPE = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])

UNIT_TO_MM = {
    "millimeter": 1.0,
    "centimeter": 10.0,
    "meter": 1000.0,
    "inch": 25.4,
    "foot": 304.8,
    "micron": 0.001,
}

# Fast compiled byte regexes for streaming 3MF XML
_RE_VERTEX_FAST = re.compile(rb'<vertex\s+x="([^"]+)"\s+y="([^"]+)"\s+z="([^"]+)"')
_RE_VERTEX_TAG = re.compile(rb'<vertex\s+([^>]+)>')
_RE_ATTR_X = re.compile(rb'\bx=["\']([^"\']+)["\']')
_RE_ATTR_Y = re.compile(rb'\by=["\']([^"\']+)["\']')
_RE_ATTR_Z = re.compile(rb'\bz=["\']([^"\']+)["\']')
_RE_TRI_FAST = re.compile(rb'<triangle\s+v1="(\d+)"\s+v2="(\d+)"\s+v3="(\d+)"')
_RE_TRI_TAG = re.compile(rb'<triangle\s+([^>]+)>')
_RE_ATTR_V1 = re.compile(rb'\bv1=["\'](\d+)["\']')
_RE_ATTR_V2 = re.compile(rb'\bv2=["\'](\d+)["\']')
_RE_ATTR_V3 = re.compile(rb'\bv3=["\'](\d+)["\']')

CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '<Default Extension="png" ContentType="image/png"/>'
    '<Default Extension="jpg" ContentType="image/jpeg"/>'
    '<Default Extension="jpeg" ContentType="image/jpeg"/>'
    '</Types>'
)

RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>'
)


def get_current_user(request: Request):
    token = request.cookies.get("blogo_token") or request.headers.get("X-Blogo-Auth")
    if not token:
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]

    if token != AUTH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Please log in with valid credentials."
        )
    return AUTH_USER


# ==============================================================================
# ULTRA-LOW-RAM STREAMING 3D GEOMETRY ENGINE (STL / 3MF / OBJ)
# Designed to handle 70MB+ STLs and 225MB+ uncompressed 3MFs inside 512MB RAM!
# ==============================================================================

def is_binary_stl(file_path: str) -> bool:
    size = os.path.getsize(file_path)
    if size < 84:
        return False
    with open(file_path, 'rb') as f:
        header = f.read(84)
    n_tri = struct.unpack('<I', header[80:84])[0]
    return size == 84 + n_tri * 50


def _compute_z_profile_metrics(min_xyz, max_xyz, bin_min_x, bin_max_x, bin_min_y, bin_max_y):
    """Compute base footprint and upper narrow spire ratio from 20-bin streaming Z histogram."""
    dims = max_xyz - min_xyz
    w, d = float(dims[0]), float(dims[1])
    # Base footprint: lowest 2 bins (bottom 10% of height)
    base_min_x, base_max_x = np.inf, -np.inf
    base_min_y, base_max_y = np.inf, -np.inf
    for b in (0, 1):
        if np.isfinite(bin_min_x[b]):
            base_min_x = min(base_min_x, float(bin_min_x[b]))
            base_max_x = max(base_max_x, float(bin_max_x[b]))
            base_min_y = min(base_min_y, float(bin_min_y[b]))
            base_max_y = max(base_max_y, float(bin_max_y[b]))
    if np.isfinite(base_min_x):
        base_w = max(0.1, base_max_x - base_min_x)
        base_d = max(0.1, base_max_y - base_min_y)
    else:
        base_w, base_d = w * 0.85, d * 0.85

    # Upper narrow ratio: smallest XY span in top 30% (bins 14..18) vs body median span (bins 4..13)
    body_spans = []
    for b in range(4, 14):
        if np.isfinite(bin_min_x[b]):
            sx = float(bin_max_x[b] - bin_min_x[b])
            sy = float(bin_max_y[b] - bin_min_y[b])
            body_spans.append(max(sx, sy))
    upper_spans = []
    for b in range(14, 19):
        if np.isfinite(bin_min_x[b]):
            sx = float(bin_max_x[b] - bin_min_x[b])
            sy = float(bin_max_y[b] - bin_min_y[b])
            upper_spans.append(max(sx, sy))

    if body_spans and upper_spans:
        ref = max(1e-3, float(np.median(body_spans)))
        upper_narrow_ratio = min(1.0, float(min(upper_spans)) / ref)
    else:
        upper_narrow_ratio = 1.0

    return float(base_w), float(base_d), float(upper_narrow_ratio)


def analyze_binary_stl(file_path: str) -> dict:
    with open(file_path, 'rb') as f:
        header = f.read(84)
        n_tri = struct.unpack('<I', header[80:84])[0]
        if n_tri == 0:
            raise ValueError("STL file contains 0 triangles.")

        min_xyz = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        max_xyz = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        signed_vol = 0.0
        chunk_tris = 50000
        remaining = n_tri

        # Pass 1: Bounds & signed volume (ultra-fast chunked read)
        while remaining > 0:
            cnt = min(chunk_tris, remaining)
            buf = f.read(cnt * 50)
            if not buf:
                break
            arr = np.frombuffer(buf, dtype=STL_DTYPE)
            v = arr['v']  # (cnt, 3, 3) float32
            min_xyz = np.minimum(min_xyz, v.min(axis=(0, 1)))
            max_xyz = np.maximum(max_xyz, v.max(axis=(0, 1)))
            v0 = v[:, 0, :].astype(np.float64)
            v1 = v[:, 1, :].astype(np.float64)
            v2 = v[:, 2, :].astype(np.float64)
            signed_vol += float(np.einsum('ij,ij->i', v0, np.cross(v1, v2)).sum()) / 6.0
            remaining -= cnt

        # Pass 2: Geometry health (exact overhang %, surface area, base stability, narrow upper spires)
        dims = max_xyz - min_xyz
        min_z = float(min_xyz[2])
        h_total = max(1e-6, float(dims[2]))
        n_bins = 20
        bin_min_x = np.full(n_bins, np.inf, dtype=np.float64)
        bin_max_x = np.full(n_bins, -np.inf, dtype=np.float64)
        bin_min_y = np.full(n_bins, np.inf, dtype=np.float64)
        bin_max_y = np.full(n_bins, -np.inf, dtype=np.float64)

        total_area = 0.0
        overhang_area_30 = 0.0
        overhang_area_45 = 0.0
        overhang_area_60 = 0.0
        edge_sum = 0.0
        # Overhang angle from horizontal: 30 deg -> |nz| > sin(30)=0.5; 45 -> 0.7071; 60 -> 0.8660
        cos_30 = -0.50
        cos_45 = -0.70710678
        cos_60 = -0.86602540
        bed_ignore_z = min_z + 0.5

        f.seek(84)
        remaining = n_tri
        while remaining > 0:
            cnt = min(chunk_tris, remaining)
            buf = f.read(cnt * 50)
            if not buf:
                break
            arr = np.frombuffer(buf, dtype=STL_DTYPE)
            v = arr['v']
            v0 = v[:, 0, :].astype(np.float64)
            v1 = v[:, 1, :].astype(np.float64)
            v2 = v[:, 2, :].astype(np.float64)
            e1 = v1 - v0
            e2 = v2 - v0
            cross = np.cross(e1, e2)
            double_area = np.linalg.norm(cross, axis=1)
            tri_area = double_area * 0.5
            valid = double_area > 1e-12
            if np.any(valid):
                nz = cross[valid, 2] / double_area[valid]
                ta = tri_area[valid]
                tri_max_z = np.maximum(np.maximum(v0[valid, 2], v1[valid, 2]), v2[valid, 2])
                above_bed = tri_max_z > bed_ignore_z
                total_area += float(ta.sum())
                overhang_area_30 += float(ta[above_bed & (nz < cos_30)].sum())
                overhang_area_45 += float(ta[above_bed & (nz < cos_45)].sum())
                overhang_area_60 += float(ta[above_bed & (nz < cos_60)].sum())
                edge_sum += float(np.linalg.norm(e1[valid], axis=1).sum())

            # Update Z-profile bins (fast vectorized)
            z_cent = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
            b_idx = np.clip(((z_cent - min_z) / h_total * n_bins).astype(np.int32), 0, n_bins - 1)
            tx_min = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
            tx_max = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
            ty_min = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
            ty_max = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
            np.minimum.at(bin_min_x, b_idx, tx_min)
            np.maximum.at(bin_max_x, b_idx, tx_max)
            np.minimum.at(bin_min_y, b_idx, ty_min)
            np.maximum.at(bin_max_y, b_idx, ty_max)
            remaining -= cnt

    vol_cm3 = abs(signed_vol) / 1000.0
    bbox_vol_cm3 = float(dims[0] * dims[1] * dims[2]) / 1000.0
    is_vol_est = False
    if vol_cm3 <= 0.0 or vol_cm3 > bbox_vol_cm3 * 1.05:
        vol_cm3 = bbox_vol_cm3 * 0.35
        is_vol_est = True

    base_w, base_d, upper_narrow_ratio = _compute_z_profile_metrics(
        min_xyz, max_xyz, bin_min_x, bin_max_x, bin_min_y, bin_max_y
    )
    sa_cm2 = total_area / 100.0
    oh30 = (overhang_area_30 / total_area * 100.0) if total_area > 1e-6 else 0.0
    oh45 = (overhang_area_45 / total_area * 100.0) if total_area > 1e-6 else 0.0
    oh60 = (overhang_area_60 / total_area * 100.0) if total_area > 1e-6 else 0.0
    avg_edge = (edge_sum / max(1, n_tri))

    return {
        "min_xyz": [float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])],
        "max_xyz": [float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])],
        "width": float(dims[0]),
        "depth": float(dims[1]),
        "height": float(dims[2]),
        "faces": int(n_tri),
        "vol_cm3": float(vol_cm3),
        "is_volume_estimated": is_vol_est,
        "surface_area_cm2": float(sa_cm2),
        "has_overhang_data": True,
        "overhang_pct_30": float(oh30),
        "overhang_pct_45": float(oh45),
        "overhang_pct_60": float(oh60),
        "base_width": float(base_w),
        "base_depth": float(base_d),
        "upper_narrow_ratio": float(upper_narrow_ratio),
        "avg_tri_edge_mm": float(avg_edge),
    }


def _parse_3mf_matrix(t_str: str) -> np.ndarray:
    """Parse 12-float 3MF affine transform into a 4x4 row-vector matrix (p' = p @ M)."""
    M = np.eye(4, dtype=np.float64)
    if not t_str:
        return M
    parts = t_str.strip().split()
    if len(parts) != 12:
        return M
    vals = [float(x) for x in parts]
    M[0, :3] = vals[0:3]
    M[1, :3] = vals[3:6]
    M[2, :3] = vals[6:9]
    M[3, :3] = vals[9:12]
    return M


def _strip_ns(tag: str) -> str:
    return tag.split('}', 1)[-1] if '}' in tag else tag


_RE_OBJ_OPEN = re.compile(rb'<object\b[^>]*\bid=["\']([^"\']+)["\'][^>]*>')
_RE_OBJ_CLOSE = re.compile(rb'</object\s*>')
_RE_ITEM_TAG = re.compile(rb'<item\b([^>]*?)(/?)>')
_RE_TRANSFORM_ATTR = re.compile(rb'\btransform=["\']([^"\']+)["\']')
_RE_UNIT_ATTR = re.compile(r'\bunit=["\']([^"\']+)["\']', re.IGNORECASE)


def _format_3mf_matrix(M: np.ndarray) -> str:
    vals = [
        M[0, 0], M[0, 1], M[0, 2],
        M[1, 0], M[1, 1], M[1, 2],
        M[2, 0], M[2, 1], M[2, 2],
        M[3, 0], M[3, 1], M[3, 2],
    ]
    return " ".join(f"{float(v):.8g}" for v in vals)


def _get_3mf_parts(zip_path: str):
    """
    Inspect a 3MF archive without loading huge geometry XMLs into DOM.
    Returns (unit_scale, parts) where parts = [(zip_member_path, target_object_id_or_None, 4x4_matrix), ...].
    Tracks exact objectid per component so multi-component files sharing a single
    3D/Objects/*.model (like MakerWorld assemblies) are NEVER double-counted!
    """
    with zipfile.ZipFile(zip_path, 'r') as z:
        names = z.namelist()
        root_name = None
        for n in names:
            if n.lower() == '3d/3dmodel.model':
                root_name = n
                break
        if not root_name:
            model_files = [n for n in names if n.lower().endswith('.model')]
            if not model_files:
                raise ValueError("No .model geometry found inside 3MF archive.")
            root_name = model_files[0]

        root_info = z.getinfo(root_name)
        with z.open(root_name) as f:
            head = f.read(4096).decode('utf-8', errors='ignore')

        unit_match = _RE_UNIT_ATTR.search(head)
        unit_name = unit_match.group(1).lower() if unit_match else "millimeter"
        unit_scale = UNIT_TO_MM.get(unit_name, 1.0)

        # Case A: Small root 3dmodel.model (typically references 3D/Objects/*.model)
        if root_info.file_size < 2 * 1024 * 1024:
            root_xml = z.read(root_name)
            try:
                tree_root = ET.fromstring(root_xml)
                objects = {}
                for elem in tree_root.iter():
                    if _strip_ns(elem.tag) == 'object':
                        oid = elem.attrib.get('id')
                        if oid is not None:
                            objects[oid] = elem

                name_lookup = {n.lstrip('/').lower(): n for n in names}

                def resolve_obj(oid, parent_mat, depth=0):
                    if depth > 12 or oid not in objects:
                        return []
                    obj_el = objects[oid]
                    res = []
                    has_mesh = False
                    has_comp = False
                    for child in obj_el:
                        ctag = _strip_ns(child.tag)
                        if ctag == 'mesh':
                            has_mesh = True
                        elif ctag == 'components':
                            for comp in child:
                                if _strip_ns(comp.tag) == 'component':
                                    has_comp = True
                                    c_mat = _parse_3mf_matrix(comp.attrib.get('transform', ''))
                                    combined = c_mat @ parent_mat
                                    c_oid = comp.attrib.get('objectid')
                                    c_path = None
                                    for ak, av in comp.attrib.items():
                                        if ak.endswith('path'):
                                            c_path = av
                                            break
                                    if c_path:
                                        norm = c_path.lstrip('/').lower()
                                        if norm in name_lookup:
                                            res.append((name_lookup[norm], c_oid, combined))
                                    elif c_oid:
                                        res.extend(resolve_obj(c_oid, combined, depth + 1))
                    if has_mesh and not has_comp:
                        res.append((root_name, oid, parent_mat))
                    return res

                parts = []
                for elem in tree_root.iter():
                    if _strip_ns(elem.tag) == 'item':
                        oid = elem.attrib.get('objectid')
                        imat = _parse_3mf_matrix(elem.attrib.get('transform', ''))
                        parts.extend(resolve_obj(oid, imat))
                if parts:
                    return unit_scale, parts
            except Exception:
                pass

        # Case B: Large inline 3dmodel.model -> stream to read <build> tail without loading full XML
        ext_models = [n for n in names if n.lower().endswith('.model') and n != root_name]
        if ext_models:
            return unit_scale, [(m, None, np.eye(4, dtype=np.float64)) for m in ext_models]

        tail_items = []
        try:
            tail_bytes = b""
            with z.open(root_name) as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    if len(chunk) >= 32768:
                        tail_bytes = chunk[-32768:]
                    else:
                        tail_bytes = (tail_bytes + chunk)[-32768:]
            tail_str = tail_bytes.decode('utf-8', errors='ignore')
            build_idx = tail_str.rfind('<build')
            search_area = tail_str[build_idx:] if build_idx != -1 else tail_str
            for m_item in re.finditer(r'<item\b([^>]*)>', search_area):
                attrs = m_item.group(1)
                m_oid = re.search(r'\bobjectid=["\']([^"\']+)["\']', attrs)
                m_tr = re.search(r'\btransform=["\']([^"\']+)["\']', attrs)
                oid = m_oid.group(1) if m_oid else None
                imat = _parse_3mf_matrix(m_tr.group(1)) if m_tr else np.eye(4, dtype=np.float64)
                tail_items.append((root_name, oid, imat))
        except Exception:
            pass

        if tail_items:
            return unit_scale, tail_items
        return unit_scale, [(root_name, None, np.eye(4, dtype=np.float64))]


def _extract_vertices_from_chunk(proc: bytes):
    """Extract float32 (N, 3) vertices from an XML byte chunk using fast path + order-agnostic fallback."""
    matches = _RE_VERTEX_FAST.findall(proc)
    if matches:
        return np.array(matches, dtype=np.float32)
    # Fallback for unusual attribute order or single quotes
    pts = []
    for m in _RE_VERTEX_TAG.finditer(proc):
        attrs = m.group(1)
        mx = _RE_ATTR_X.search(attrs)
        my = _RE_ATTR_Y.search(attrs)
        mz = _RE_ATTR_Z.search(attrs)
        if mx and my and mz:
            pts.append((float(mx.group(1)), float(my.group(1)), float(mz.group(1))))
    if pts:
        return np.array(pts, dtype=np.float32)
    return None


def _extract_triangles_from_chunk(proc: bytes):
    """Extract (v1, v2, v3) tuples from an XML byte chunk."""
    matches = _RE_TRI_FAST.findall(proc)
    if matches:
        return matches
    tris = []
    for m in _RE_TRI_TAG.finditer(proc):
        attrs = m.group(1)
        m1 = _RE_ATTR_V1.search(attrs)
        m2 = _RE_ATTR_V2.search(attrs)
        m3 = _RE_ATTR_V3.search(attrs)
        if m1 and m2 and m3:
            tris.append((m1.group(1), m2.group(1), m3.group(1)))
    return tris


_RE_OBJ_BOUNDARY = re.compile(rb'(<object\b[^>]*\bid=["\'][^"\']+["\'][^>]*>|</object\s*>)')


def _iter_3mf_object_segments(z: zipfile.ZipFile, model_name: str):
    """Stream (current_object_id_or_None, bytes_segment) across a .model XML file in low RAM."""
    cur_oid = None
    with z.open(model_name) as f:
        rem = b''
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            data = rem + chunk
            last_gt = data.rfind(b'>')
            if last_gt != -1:
                proc, rem = data[:last_gt + 1], data[last_gt + 1:]
            else:
                proc, rem = b'', data

            if b'<object' in proc or b'</object' in proc:
                segs = _RE_OBJ_BOUNDARY.split(proc)
            else:
                segs = [proc]

            for seg in segs:
                if not seg:
                    continue
                if seg.startswith(b'<object'):
                    m = _RE_OBJ_OPEN.match(seg)
                    if m:
                        cur_oid = m.group(1).decode('utf-8', errors='ignore')
                elif seg.startswith(b'</object'):
                    cur_oid = None
                else:
                    yield cur_oid, seg


def analyze_3mf_streaming(file_path: str) -> dict:
    """
    Ultra-low-RAM 3MF analyzer that reads each .model archive member ONCE per pass,
    matches transforms by exact objectid (no double-counting!), detects paint_color,
    and builds a 20-bin Z-profile for stability/spire analysis.
    """
    unit_scale, parts = _get_3mf_parts(file_path)

    # Group transforms by (model_name -> {objectid_or_None: [mat, ...]})
    grouped = {}
    for model_name, oid, mat in parts:
        grouped.setdefault(model_name, {}).setdefault(oid, []).append(mat)

    min_xyz = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_xyz = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    total_faces = 0
    total_verts = 0
    has_paint_color = False

    with zipfile.ZipFile(file_path, 'r') as z:
        for model_name, oid_map in grouped.items():
            # Precompute float32 (rot, trans, flags) for each objectid
            pre = {}
            for oid, mats in oid_map.items():
                items = []
                for mat in mats:
                    rot = (mat[:3, :3] * unit_scale).astype(np.float32)
                    trans = (mat[3, :3] * unit_scale).astype(np.float32)
                    items.append((
                        rot,
                        trans,
                        np.allclose(rot, np.eye(3, dtype=np.float32), atol=1e-6),
                        np.allclose(trans, 0.0, atol=1e-6),
                    ))
                pre[oid] = items
            fallback_mats = pre.get(None)

            for cur_oid, seg in _iter_3mf_object_segments(z, model_name):
                mats_list = pre.get(cur_oid) if cur_oid in pre else fallback_mats
                if not mats_list:
                    continue

                if not has_paint_color and b'paint_color=' in seg:
                    has_paint_color = True

                if b'<vertex' in seg:
                    base_arr = _extract_vertices_from_chunk(seg)
                    if base_arr is not None and len(base_arr) > 0:
                        for rot, trans, is_id, is_zero in mats_list:
                            arr = base_arr if (is_id and is_zero) else base_arr.copy()
                            if not is_id:
                                arr = arr @ rot
                            if not is_zero:
                                arr += trans
                            min_xyz = np.minimum(min_xyz, arr.min(axis=0))
                            max_xyz = np.maximum(max_xyz, arr.max(axis=0))
                            total_verts += len(arr)

                if b'<triangle ' in seg:
                    total_faces += seg.count(b'<triangle ') * len(mats_list)

    if total_verts == 0 or not np.all(np.isfinite(min_xyz)):
        raise ValueError("No valid 3D geometry found in 3MF file.")

    # Pass 2 (1KB Z-histogram): base footprint & upper narrow spire detection
    dims = max_xyz - min_xyz
    min_z = float(min_xyz[2])
    h_total = max(1e-6, float(dims[2]))
    n_bins = 20
    bin_min_x = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_x = np.full(n_bins, -np.inf, dtype=np.float64)
    bin_min_y = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_y = np.full(n_bins, -np.inf, dtype=np.float64)

    with zipfile.ZipFile(file_path, 'r') as z:
        for model_name, oid_map in grouped.items():
            pre = {}
            for oid, mats in oid_map.items():
                items = []
                for mat in mats:
                    rot = (mat[:3, :3] * unit_scale).astype(np.float32)
                    trans = (mat[3, :3] * unit_scale).astype(np.float32)
                    items.append((
                        rot,
                        trans,
                        np.allclose(rot, np.eye(3, dtype=np.float32), atol=1e-6),
                        np.allclose(trans, 0.0, atol=1e-6),
                    ))
                pre[oid] = items
            fallback_mats = pre.get(None)

            for cur_oid, seg in _iter_3mf_object_segments(z, model_name):
                if b'<vertex' not in seg:
                    continue
                mats_list = pre.get(cur_oid) if cur_oid in pre else fallback_mats
                if not mats_list:
                    continue
                base_arr = _extract_vertices_from_chunk(seg)
                if base_arr is None or len(base_arr) == 0:
                    continue
                for rot, trans, is_id, is_zero in mats_list:
                    arr = base_arr if (is_id and is_zero) else base_arr.copy()
                    if not is_id:
                        arr = arr @ rot
                    if not is_zero:
                        arr += trans
                    b_idx = np.clip(((arr[:, 2] - min_z) / h_total * n_bins).astype(np.int32), 0, n_bins - 1)
                    np.minimum.at(bin_min_x, b_idx, arr[:, 0])
                    np.maximum.at(bin_max_x, b_idx, arr[:, 0])
                    np.minimum.at(bin_min_y, b_idx, arr[:, 1])
                    np.maximum.at(bin_max_y, b_idx, arr[:, 1])

    base_w, base_d, upper_narrow_ratio = _compute_z_profile_metrics(
        min_xyz, max_xyz, bin_min_x, bin_max_x, bin_min_y, bin_max_y
    )
    vol_cm3 = float(dims[0] * dims[1] * dims[2]) / 1000.0 * 0.35
    return {
        "min_xyz": [float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])],
        "max_xyz": [float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])],
        "width": float(dims[0]),
        "depth": float(dims[1]),
        "height": float(dims[2]),
        "faces": int(total_faces),
        "vol_cm3": float(vol_cm3),
        "is_volume_estimated": True,
        "has_overhang_data": False,
        "has_paint_color": has_paint_color,
        "unit_scale": float(unit_scale),
        "base_width": float(base_w),
        "base_depth": float(base_d),
        "upper_narrow_ratio": float(upper_narrow_ratio),
    }


def analyze_obj_streaming(file_path: str) -> dict:
    min_xyz = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_xyz = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    faces = 0
    verts = 0

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.split()
                if len(parts) >= 4:
                    x, y, z_v = float(parts[1]), float(parts[2]), float(parts[3])
                    if x < min_xyz[0]: min_xyz[0] = x
                    if x > max_xyz[0]: max_xyz[0] = x
                    if y < min_xyz[1]: min_xyz[1] = y
                    if y > max_xyz[1]: max_xyz[1] = y
                    if z_v < min_xyz[2]: min_xyz[2] = z_v
                    if z_v > max_xyz[2]: max_xyz[2] = z_v
                    verts += 1
            elif line.startswith('f '):
                n_toks = len(line.split()) - 1
                if n_toks >= 3:
                    faces += (n_toks - 2)

    if verts == 0:
        raise ValueError("No valid vertices found in OBJ file.")

    dims = max_xyz - min_xyz
    min_z = float(min_xyz[2])
    h_total = max(1e-6, float(dims[2]))
    n_bins = 20
    bin_min_x = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_x = np.full(n_bins, -np.inf, dtype=np.float64)
    bin_min_y = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_y = np.full(n_bins, -np.inf, dtype=np.float64)

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.split()
                if len(parts) >= 4:
                    x, y, z_v = float(parts[1]), float(parts[2]), float(parts[3])
                    b = min(n_bins - 1, max(0, int((z_v - min_z) / h_total * n_bins)))
                    if x < bin_min_x[b]: bin_min_x[b] = x
                    if x > bin_max_x[b]: bin_max_x[b] = x
                    if y < bin_min_y[b]: bin_min_y[b] = y
                    if y > bin_max_y[b]: bin_max_y[b] = y

    base_w, base_d, upper_narrow_ratio = _compute_z_profile_metrics(
        min_xyz, max_xyz, bin_min_x, bin_max_x, bin_min_y, bin_max_y
    )
    vol_cm3 = float(dims[0] * dims[1] * dims[2]) / 1000.0 * 0.35
    return {
        "min_xyz": [float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])],
        "max_xyz": [float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])],
        "width": float(dims[0]),
        "depth": float(dims[1]),
        "height": float(dims[2]),
        "faces": int(faces),
        "vol_cm3": float(vol_cm3),
        "is_volume_estimated": True,
        "has_overhang_data": False,
        "base_width": float(base_w),
        "base_depth": float(base_d),
        "upper_narrow_ratio": float(upper_narrow_ratio),
    }


def analyze_fallback_trimesh(file_path: str) -> dict:
    """Lazy-import trimesh ONLY for rare ASCII STL files to keep startup RAM ~80MB."""
    import trimesh
    loaded = trimesh.load(file_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("No valid 3D geometry found.")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError("Unsupported 3D geometry format.")

    b = mesh.bounds
    dims = b[1] - b[0]
    min_z = float(b[0][2])
    vol_cm3 = float(dims[0] * dims[1] * dims[2]) / 1000.0 * 0.35
    is_vol_est = True
    if hasattr(mesh, "is_volume") and mesh.is_volume and mesh.volume > 0:
        vol_cm3 = float(mesh.volume) / 1000.0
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

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    h_total = max(1e-6, float(dims[2]))
    n_bins = 20
    bin_min_x = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_x = np.full(n_bins, -np.inf, dtype=np.float64)
    bin_min_y = np.full(n_bins, np.inf, dtype=np.float64)
    bin_max_y = np.full(n_bins, -np.inf, dtype=np.float64)
    if len(verts) > 0:
        b_idx = np.clip(((verts[:, 2] - min_z) / h_total * n_bins).astype(np.int32), 0, n_bins - 1)
        np.minimum.at(bin_min_x, b_idx, verts[:, 0])
        np.maximum.at(bin_max_x, b_idx, verts[:, 0])
        np.minimum.at(bin_min_y, b_idx, verts[:, 1])
        np.maximum.at(bin_max_y, b_idx, verts[:, 1])
    base_w, base_d, upper_narrow_ratio = _compute_z_profile_metrics(
        b[0], b[1], bin_min_x, bin_max_x, bin_min_y, bin_max_y
    )

    res = {
        "min_xyz": [float(b[0][0]), float(b[0][1]), float(b[0][2])],
        "max_xyz": [float(b[1][0]), float(b[1][1]), float(b[1][2])],
        "width": float(dims[0]),
        "depth": float(dims[1]),
        "height": float(dims[2]),
        "faces": int(len(mesh.faces)),
        "vol_cm3": float(vol_cm3),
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
    del loaded, mesh
    gc.collect()
    return res


def analyze_file_smart(file_path: str) -> dict:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.stl':
        if is_binary_stl(file_path):
            return analyze_binary_stl(file_path)
        return analyze_fallback_trimesh(file_path)
    elif ext == '.3mf':
        return analyze_3mf_streaming(file_path)
    elif ext == '.obj':
        return analyze_obj_streaming(file_path)
    else:
        raise ValueError("Only STL, 3MF, and OBJ files are supported.")


def _write_bambu_metadata_to_zip(zout: zipfile.ZipFile, cfg: dict, display_name: str):
    safe_name = html.escape(os.path.basename(display_name), quote=True)
    active_color = "#000000"
    if isinstance(cfg.get("filament_colour"), list) and cfg["filament_colour"]:
        active_color = cfg["filament_colour"][0]
    active_nozzle = 0.4
    if isinstance(cfg.get("nozzle_diameter"), list) and cfg["nozzle_diameter"]:
        try:
            active_nozzle = float(cfg["nozzle_diameter"][0])
        except Exception:
            active_nozzle = 0.4
    slice_info_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        '  <header>\n'
        '    <header_item key="X-BBL-Client-Type" value="slicer"/>\n'
        '    <header_item key="X-BBL-Client-Version" value="02.09.01.70"/>\n'
        '  </header>\n'
        '</config>\n'
    )
    model_settings_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="1">
    <metadata key="name" value="{safe_name}"/>
    <metadata key="extruder" value="1"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="{safe_name}"/>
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

    zout.writestr('[Content_Types].xml', CONTENT_TYPES_XML)
    zout.writestr('_rels/.rels', RELS_XML)
    zout.writestr('Metadata/project_settings.config', json.dumps(cfg, indent=4))
    zout.writestr('Metadata/model_settings.config', model_settings_xml)
    zout.writestr('Metadata/slice_info.config', slice_info_xml)
    zout.writestr('Metadata/plate_1.json', json.dumps(plate_1_data, indent=4))
    zout.writestr('Metadata/filament_sequence.json', '{"plate_1":{"sequence":[]}}')
    zout.writestr(
        'Metadata/cut_information.xml',
        '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n <object id="1">\n'
        '  <cut_id id="0" check_sum="1" connectors_cnt="0"/>\n </object>\n</objects>\n'
    )


def _model_xml_header(display_name: str) -> bytes:
    safe_name = html.escape(os.path.basename(display_name), quote=True)
    obj_uuid = str(uuid.uuid4())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">\n'
        ' <metadata name="Application">BambuStudio-02.04.00.70</metadata>\n'
        ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
        ' <resources>\n'
        f'  <object id="1" name="{safe_name}" type="model" p:UUID="{obj_uuid}">\n'
        '   <mesh>\n'
        '    <vertices>\n'
    ).encode('utf-8')


def _model_xml_footer() -> bytes:
    build_uuid = str(uuid.uuid4())
    item_uuid = str(uuid.uuid4())
    return (
        '    </triangles>\n'
        '   </mesh>\n'
        '  </object>\n'
        ' </resources>\n'
        f' <build p:UUID="{build_uuid}">\n'
        f'  <item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0" p:UUID="{item_uuid}" printable="1"/>\n'
        ' </build>\n'
        '</model>\n'
    ).encode('utf-8')


def _stream_arrays_to_bambu_3mf(
    verts_f32: np.ndarray,
    faces_u32: np.ndarray,
    output_3mf_path: str,
    cfg: dict,
    display_name: str,
):
    """Stream float32 vertices and uint32 faces directly into a native Bambu 3MF zip on disk."""
    batch = 16384
    with zipfile.ZipFile(output_3mf_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zout:
        with zout.open('3D/3dmodel.model', 'w') as mf:
            mf.write(_model_xml_header(display_name))

            n_v = len(verts_f32)
            for i in range(0, n_v, batch):
                chunk = verts_f32[i:i + batch]
                lines = [
                    f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>'
                    for x, y, z in chunk.tolist()
                ]
                mf.write('\n'.join(lines).encode('utf-8'))
                mf.write(b'\n')

            mf.write(b'    </vertices>\n    <triangles>\n')

            n_f = len(faces_u32)
            for i in range(0, n_f, batch):
                chunk = faces_u32[i:i + batch]
                lines = [
                    f'<triangle v1="{a}" v2="{b}" v3="{c}"/>'
                    for a, b, c in chunk.tolist()
                ]
                mf.write('\n'.join(lines).encode('utf-8'))
                mf.write(b'\n')

            mf.write(_model_xml_footer())

        _write_bambu_metadata_to_zip(zout, cfg, display_name)


def _optimize_binary_stl_to_3mf(
    input_file_path: str,
    output_3mf_path: str,
    meta: dict,
    cfg: dict,
    scale_factor: float,
    display_name: str,
):
    """
    16-bucket hash deduplication over memory-mapped STL.
    Handles 72MB / 1.45M-triangle STLs in ~46MB peak RAM with 100% watertight shared vertices!
    """
    with open(input_file_path, 'rb') as f:
        n_tri = struct.unpack('<I', f.read(84)[80:84])[0]

    mm = np.memmap(input_file_path, dtype=STL_DTYPE, mode='r', offset=84, shape=(n_tri,))
    n_verts_raw = n_tri * 3
    faces = np.empty(n_verts_raw, dtype=np.uint32)

    n_buckets = 16 if n_tri > 200000 else 1
    verts_list = []
    offset_id = 0
    chunk_tris = 200000

    for b in range(n_buckets):
        b_v = []
        b_idx = []
        for start in range(0, n_tri, chunk_tris):
            end = min(start + chunk_tris, n_tri)
            v = np.ascontiguousarray(mm['v'][start:end]).reshape(-1, 3)
            if n_buckets == 1:
                b_v.append(v)
                b_idx.append(np.arange(start * 3, end * 3, dtype=np.uint32))
            else:
                u = v.view(np.uint32)
                h = (
                    u[:, 0]
                    ^ (u[:, 1] * np.uint32(2654435761))
                    ^ (u[:, 2] * np.uint32(2246822519))
                ) & np.uint32(n_buckets - 1)
                mask = (h == b)
                if np.any(mask):
                    b_v.append(v[mask])
                    b_idx.append(np.nonzero(mask)[0].astype(np.uint32) + np.uint32(start * 3))
        if not b_v:
            continue
        bv = np.concatenate(b_v, axis=0)
        bi = np.concatenate(b_idx, axis=0)
        del b_v, b_idx
        v_void = bv.view(np.dtype((np.void, 12))).ravel()
        uniq_void, inv = np.unique(v_void, return_inverse=True)
        uniq_v = uniq_void.view('<f4').reshape(-1, 3).copy()
        faces[bi] = inv.astype(np.uint32) + np.uint32(offset_id)
        offset_id += len(uniq_v)
        verts_list.append(uniq_v)
        del bv, bi, v_void, uniq_void, inv

    del mm
    uniq_verts = np.concatenate(verts_list, axis=0)
    del verts_list
    faces = faces.reshape(-1, 3)

    # Transform in-place (zero extra copy!) -> scale + center on 256x256 A1 plate + Z_min = 0
    cx = (meta["min_xyz"][0] + meta["max_xyz"][0]) * 0.5
    cy = (meta["min_xyz"][1] + meta["max_xyz"][1]) * 0.5
    min_z = meta["min_xyz"][2]
    s = np.float32(scale_factor)

    uniq_verts[:, 0] = (uniq_verts[:, 0] - np.float32(cx)) * s + np.float32(128.0)
    uniq_verts[:, 1] = (uniq_verts[:, 1] - np.float32(cy)) * s + np.float32(128.0)
    uniq_verts[:, 2] = (uniq_verts[:, 2] - np.float32(min_z)) * s

    _stream_arrays_to_bambu_3mf(uniq_verts, faces, output_3mf_path, cfg, display_name)
    del uniq_verts, faces
    gc.collect()


def _patch_3mf_model_header_bytes(head: bytes) -> bytes:
    """Ensure BambuStudio namespace & 3mfVersion metadata exist in <model> tag without altering geometry."""
    txt = head.decode('utf-8', errors='ignore')
    m_start = txt.find('<model')
    if m_start == -1:
        return head
    m_end = txt.find('>', m_start)
    if m_end == -1:
        return head
    model_tag = txt[m_start:m_end + 1]
    if 'xmlns:BambuStudio' not in model_tag:
        model_tag = model_tag[:-1] + ' xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">'
    txt = txt[:m_start] + model_tag + txt[m_end + 1:]

    meta_insert = ""
    if 'BambuStudio:3mfVersion' not in txt:
        meta_insert += '\n <metadata name="BambuStudio:3mfVersion">1</metadata>'
    if 'name="Application"' not in txt:
        meta_insert += '\n <metadata name="Application">BambuStudio-02.04.00.70</metadata>'
    if meta_insert:
        m_end2 = txt.find('>', txt.find('<model'))
        txt = txt[:m_end2 + 1] + meta_insert + txt[m_end2 + 1:]
    return txt.encode('utf-8')


def _patch_3mf_build_transforms_bytes(tail: bytes, scale_factor: float, shift_unit: np.ndarray) -> bytes:
    """
    Update every <item ... transform="..."> inside <build> to scale + center on A1 plate (128,128)
    and ground Z_min = 0, without rewriting a single vertex or triangle!
    """
    build_pos = tail.rfind(b'<build')
    if build_pos == -1:
        return tail

    prefix = tail[:build_pos]
    build_part = tail[build_pos:]

    def _replace_item(match):
        attrs = match.group(1)
        slash = match.group(2)
        m_tr = _RE_TRANSFORM_ATTR.search(attrs)
        if m_tr:
            M = _parse_3mf_matrix(m_tr.group(1).decode('utf-8', errors='ignore'))
        else:
            M = np.eye(4, dtype=np.float64)

        M_new = M.copy()
        M_new[:3, :3] = M[:3, :3] * float(scale_factor)
        M_new[3, :3] = M[3, :3] * float(scale_factor) + shift_unit
        new_tr_attr = f'transform="{_format_3mf_matrix(M_new)}"'.encode('utf-8')

        if m_tr:
            attrs = attrs[:m_tr.start()] + new_tr_attr + attrs[m_tr.end():]
        else:
            attrs = attrs.rstrip() + b' ' + new_tr_attr
        return b'<item' + attrs + slash + b'>'

    patched = _RE_ITEM_TAG.sub(_replace_item, build_part)
    return prefix + patched


def _patch_model_settings_xml(raw_bytes: bytes, enable_support: bool) -> bytes:
    """Preserve all part names, UUIDs, assemblies & stats while syncing support flag & safe extruder."""
    txt = raw_bytes.decode('utf-8', errors='ignore')
    sup_val = "1" if enable_support else "0"
    txt = re.sub(
        r'(<metadata\s+key=["\']enable_support["\']\s+value=["\'])[^"\']*(["\'])',
        lambda m: f'{m.group(1)}{sup_val}{m.group(2)}',
        txt,
    )
    txt = re.sub(
        r'(<metadata\s+key=["\']extruder["\']\s+value=["\'])[^"\']*(["\'])',
        lambda m: f'{m.group(1)}1{m.group(2)}',
        txt,
    )
    return txt.encode('utf-8')


def _optimize_3mf_streaming_to_3mf(
    input_file_path: str,
    output_3mf_path: str,
    meta: dict,
    cfg: dict,
    scale_factor: float,
    display_name: str,
):
    """
    Universal NON-DESTRUCTIVE streaming 3MF -> Bambu Lab A1 3MF optimizer.
    - Copies every 3D/Objects/*.model, paint_color, paint_supports, thumbnails &
      auxiliary assets BYTE-FOR-BYTE untouched in 1MB chunks (< 15MB peak RAM!).
    - Zero vertex duplication on multi-component assemblies (fixes trishul+2.3mf!).
    - Applies exact scale + A1 bed center (128,128) + Z_min=0 via <build><item transform>.
    - Injects official calibrated Bambu Lab A1 project_settings.config & plate_1.json.
    """
    unit_scale = float(meta.get("unit_scale", 1.0))
    if unit_scale <= 0:
        unit_scale = 1.0

    cx = (meta["min_xyz"][0] + meta["max_xyz"][0]) * 0.5
    cy = (meta["min_xyz"][1] + meta["max_xyz"][1]) * 0.5
    min_z = meta["min_xyz"][2]
    shift_mm = np.array([
        -cx * scale_factor + 128.0,
        -cy * scale_factor + 128.0,
        -min_z * scale_factor,
    ], dtype=np.float64)
    shift_unit = shift_mm / unit_scale

    active_color = "#000000"
    if isinstance(cfg.get("filament_colour"), list) and cfg["filament_colour"]:
        active_color = cfg["filament_colour"][0]
    active_nozzle = 0.4
    if isinstance(cfg.get("nozzle_diameter"), list) and cfg["nozzle_diameter"]:
        try:
            active_nozzle = float(cfg["nozzle_diameter"][0])
        except Exception:
            active_nozzle = 0.4
    enable_support = (cfg.get("enable_support", "1") == "1")
    safe_name = html.escape(os.path.basename(display_name), quote=True)

    with zipfile.ZipFile(input_file_path, 'r') as zin:
        names = set(zin.namelist())
        root_name = None
        for n in zin.namelist():
            if n.lower() == '3d/3dmodel.model':
                root_name = n
                break

        with zipfile.ZipFile(output_3mf_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zout:
            for info in zin.infolist():
                fname = info.filename
                low = fname.lower()

                if low == 'metadata/project_settings.config':
                    zout.writestr(fname, json.dumps(cfg, indent=4))
                    continue

                if low == 'metadata/plate_1.json':
                    try:
                        p1 = json.loads(zin.read(fname).decode('utf-8', errors='ignore'))
                    except Exception:
                        p1 = {}
                    p1["bed_type"] = "textured_plate"
                    p1["filament_colors"] = [active_color]
                    p1["filament_ids"] = [0]
                    p1["first_extruder"] = 0
                    p1["nozzle_diameter"] = active_nozzle
                    if abs(scale_factor - 1.0) > 1e-4 or abs(cx - 128.0) > 1.0 or abs(cy - 128.0) > 1.0:
                        p1.pop("bbox_all", None)
                        p1.pop("bbox_objects", None)
                    zout.writestr(fname, json.dumps(p1, indent=4))
                    continue

                if low == 'metadata/model_settings.config':
                    patched_ms = _patch_model_settings_xml(zin.read(fname), enable_support)
                    zout.writestr(fname, patched_ms)
                    continue

                if fname == root_name:
                    if info.file_size <= 4 * 1024 * 1024:
                        raw = zin.read(fname)
                        raw = _patch_3mf_model_header_bytes(raw)
                        raw = _patch_3mf_build_transforms_bytes(raw, scale_factor, shift_unit)
                        zout.writestr(fname, raw)
                    else:
                        # Huge inline 3dmodel.model: stream-patch header & <build> tail in low RAM!
                        chunk_sz = 1024 * 1024
                        tail_keep = 65536
                        with zin.open(fname, 'r') as src, zout.open(fname, 'w') as dst:
                            first = True
                            carry = b""
                            while True:
                                chunk = src.read(chunk_sz)
                                if not chunk:
                                    break
                                if first:
                                    chunk = _patch_3mf_model_header_bytes(chunk)
                                    first = False
                                buf = carry + chunk
                                if len(buf) > tail_keep:
                                    dst.write(buf[:-tail_keep])
                                    carry = buf[-tail_keep:]
                                else:
                                    carry = buf
                            if carry:
                                carry = _patch_3mf_build_transforms_bytes(carry, scale_factor, shift_unit)
                                dst.write(carry)
                    continue

                # Untouched assets (3D/Objects/*.model, paint_color, textures, Auxiliaries, thumbnails):
                # Stream-copy BYTE-FOR-BYTE in 1MB chunks!
                new_info = zipfile.ZipInfo(fname, date_time=info.date_time)
                new_info.compress_type = zipfile.ZIP_DEFLATED
                with zin.open(info, 'r') as src, zout.open(new_info, 'w') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)

            # Ensure all required Bambu Studio metadata entries exist for raw/non-Bambu 3MFs
            low_names = {n.lower() for n in names}
            if '[content_types].xml' not in low_names:
                zout.writestr('[Content_Types].xml', CONTENT_TYPES_XML)
            if '_rels/.rels' not in low_names:
                zout.writestr('_rels/.rels', RELS_XML)
            if 'metadata/project_settings.config' not in low_names:
                zout.writestr('Metadata/project_settings.config', json.dumps(cfg, indent=4))
            if 'metadata/plate_1.json' not in low_names:
                zout.writestr('Metadata/plate_1.json', json.dumps({
                    "bed_type": "textured_plate",
                    "filament_colors": [active_color],
                    "filament_ids": [0],
                    "first_extruder": 0,
                    "nozzle_diameter": active_nozzle,
                }, indent=4))
            if 'metadata/slice_info.config' not in low_names:
                zout.writestr('Metadata/slice_info.config', (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<config>\n  <header>\n'
                    '    <header_item key="X-BBL-Client-Type" value="slicer"/>\n'
                    '    <header_item key="X-BBL-Client-Version" value="02.09.01.70"/>\n'
                    '  </header>\n</config>\n'
                ))
            if 'metadata/filament_sequence.json' not in low_names:
                zout.writestr('Metadata/filament_sequence.json', '{"plate_1":{"sequence":[]}}')
            if 'metadata/cut_information.xml' not in low_names:
                zout.writestr(
                    'Metadata/cut_information.xml',
                    '<?xml version="1.0" encoding="utf-8"?>\n<objects>\n <object id="1">\n'
                    '  <cut_id id="0" check_sum="1" connectors_cnt="0"/>\n </object>\n</objects>\n'
                )
            if 'metadata/model_settings.config' not in low_names:
                zout.writestr('Metadata/model_settings.config', f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="1">
    <metadata key="name" value="{safe_name}"/>
    <metadata key="extruder" value="1"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="{safe_name}"/>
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
</config>''')

    gc.collect()


def _optimize_obj_streaming_to_3mf(
    input_file_path: str,
    output_3mf_path: str,
    meta: dict,
    cfg: dict,
    scale_factor: float,
    display_name: str,
):
    cx = (meta["min_xyz"][0] + meta["max_xyz"][0]) * 0.5
    cy = (meta["min_xyz"][1] + meta["max_xyz"][1]) * 0.5
    min_z = meta["min_xyz"][2]

    with zipfile.ZipFile(output_3mf_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zout:
        with zout.open('3D/3dmodel.model', 'w') as mf:
            mf.write(_model_xml_header(display_name))

            v_count = 0
            v_buf = []
            with open(input_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith('v '):
                        p = line.split()
                        if len(p) >= 4:
                            x = (float(p[1]) - cx) * scale_factor + 128.0
                            y = (float(p[2]) - cy) * scale_factor + 128.0
                            z = (float(p[3]) - min_z) * scale_factor
                            v_buf.append(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>')
                            v_count += 1
                            if len(v_buf) >= 16384:
                                mf.write('\n'.join(v_buf).encode('utf-8'))
                                mf.write(b'\n')
                                v_buf.clear()
            if v_buf:
                mf.write('\n'.join(v_buf).encode('utf-8'))
                mf.write(b'\n')
                v_buf.clear()

            mf.write(b'    </vertices>\n    <triangles>\n')

            t_buf = []
            with open(input_file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith('f '):
                        toks = line.split()[1:]
                        if len(toks) >= 3:
                            idx = []
                            for tok in toks:
                                raw_i = int(tok.split('/')[0])
                                idx.append(raw_i - 1 if raw_i > 0 else v_count + raw_i)
                            for k in range(1, len(idx) - 1):
                                t_buf.append(f'<triangle v1="{idx[0]}" v2="{idx[k]}" v3="{idx[k + 1]}"/>')
                            if len(t_buf) >= 16384:
                                mf.write('\n'.join(t_buf).encode('utf-8'))
                                mf.write(b'\n')
                                t_buf.clear()
            if t_buf:
                mf.write('\n'.join(t_buf).encode('utf-8'))
                mf.write(b'\n')
                t_buf.clear()

            mf.write(_model_xml_footer())

        _write_bambu_metadata_to_zip(zout, cfg, display_name)

    gc.collect()


def _optimize_fallback_trimesh_to_3mf(
    input_file_path: str,
    output_3mf_path: str,
    meta: dict,
    cfg: dict,
    scale_factor: float,
    display_name: str,
):
    import trimesh
    loaded = trimesh.load(input_file_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded

    verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    del loaded, mesh

    cx = (meta["min_xyz"][0] + meta["max_xyz"][0]) * 0.5
    cy = (meta["min_xyz"][1] + meta["max_xyz"][1]) * 0.5
    min_z = meta["min_xyz"][2]
    s = np.float32(scale_factor)
    verts[:, 0] = (verts[:, 0] - np.float32(cx)) * s + np.float32(128.0)
    verts[:, 1] = (verts[:, 1] - np.float32(cy)) * s + np.float32(128.0)
    verts[:, 2] = (verts[:, 2] - np.float32(min_z)) * s

    _stream_arrays_to_bambu_3mf(verts, faces, output_3mf_path, cfg, display_name)
    del verts, faces
    gc.collect()


def generate_optimized_3mf(
    input_file_path: str,
    output_3mf_path: str,
    mode: str = "crystal",
    scale_factor: float = 1.0,
    display_name: str = None,
    filament: str = "pla_basic",
    nozzle: str = "0.4",
    support_mode: str = "auto",
    ironing_mode: str = "no ironing",
    nozzle_temp: int = None,
    bed_temp: int = None,
    filament_color: str = None,
):
    meta_path = input_file_path + ".meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
    else:
        meta = analyze_file_smart(input_file_path)

    width = meta["width"] * scale_factor
    depth = meta["depth"] * scale_factor
    height = meta["height"] * scale_factor
    cfg, summary = build_bambu_config(
        height,
        mode=mode,
        filament=filament,
        nozzle=nozzle,
        support_mode=support_mode,
        ironing_mode=ironing_mode,
        meta=meta,
        scale_factor=scale_factor,
        nozzle_temp=nozzle_temp,
        bed_temp=bed_temp,
        filament_color=filament_color,
    )
    name = display_name or os.path.basename(input_file_path)

    ext = os.path.splitext(input_file_path)[1].lower()
    if ext == '.stl' and is_binary_stl(input_file_path):
        _optimize_binary_stl_to_3mf(input_file_path, output_3mf_path, meta, cfg, scale_factor, name)
    elif ext == '.3mf':
        _optimize_3mf_streaming_to_3mf(input_file_path, output_3mf_path, meta, cfg, scale_factor, name)
    elif ext == '.obj':
        _optimize_obj_streaming_to_3mf(input_file_path, output_3mf_path, meta, cfg, scale_factor, name)
    else:
        _optimize_fallback_trimesh_to_3mf(input_file_path, output_3mf_path, meta, cfg, scale_factor, name)

    return {
        "width": round(width, 1),
        "depth": round(depth, 1),
        "height": round(height, 1),
        "layer_height": summary["layer_height"],
        "preset_name": summary["preset_name"],
        "nozzle": summary["nozzle"],
        "summary": summary,
    }


# ================= AUTH ENDPOINTS =================
@app.post("/api/login")
async def login(request: Request, response: Response):
    try:
        body = await request.json()
        u = body.get("username", "").strip()
        p = body.get("password", "").strip()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid request payload.")

    if u == AUTH_USER and p == AUTH_PASS:
        response.set_cookie(
            key="blogo_token",
            value=AUTH_TOKEN,
            max_age=30 * 86400,
            httponly=False,
            samesite="lax",
            secure=False
        )
        return {"success": True, "token": AUTH_TOKEN, "username": AUTH_USER}
    else:
        raise HTTPException(status_code=401, detail="Invalid username or password.")


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(key="blogo_token")
    return {"success": True, "message": "Logged out successfully."}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    if os.path.exists(ICON_PATH):
        return FileResponse(ICON_PATH, media_type="image/x-icon")
    return Response(status_code=204)


@app.get("/api/auth-check")
def auth_check(request: Request):
    token = request.cookies.get("blogo_token") or request.headers.get("X-Blogo-Auth")
    if not token:
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]
    if token == AUTH_TOKEN:
        return {"authenticated": True, "username": AUTH_USER}
    return {"authenticated": False, "username": None}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": "Bambu A1 Cloud Optimizer",
        "engine": "streaming-low-ram-v4-a1-native",
        "printer": "Bambu Lab A1 (256x256x256)",
        "nozzles": ["0.4", "0.2"],
        "auth_enabled": True,
    }


def _is_safe_tmp_path(path: str) -> bool:
    if not path:
        return False
    try:
        real_tmp = os.path.realpath(path)
        real_base = os.path.realpath(UPLOAD_TMP_DIR)
        return os.path.commonpath([real_tmp, real_base]) == real_base
    except Exception:
        return False


def cleanup_stale_uploads(max_age_seconds: int = 1800):
    now = time.time()
    try:
        for name in os.listdir(UPLOAD_TMP_DIR):
            fpath = os.path.join(UPLOAD_TMP_DIR, name)
            if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > max_age_seconds:
                os.remove(fpath)
    except Exception:
        pass


# ================= PROTECTED CORE ENDPOINTS =================
@app.post("/api/analyze")
async def analyze_model(
    file: UploadFile = File(...),
    user: str = Depends(get_current_user)
):
    cleanup_stale_uploads()
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in ['.stl', '.3mf', '.obj']:
        raise HTTPException(status_code=400, detail="Only STL, 3MF, and OBJ files are supported.")

    tmp_path = os.path.join(UPLOAD_TMP_DIR, f"{uuid.uuid4().hex}{suffix}")
    # Stream upload to disk in 1MB chunks (zero huge RAM spike!)
    with open(tmp_path, "wb") as tmp:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)

    try:
        meta = analyze_file_smart(tmp_path)
        with open(tmp_path + ".meta.json", "w", encoding="utf-8") as mf:
            json.dump(meta, mf)

        pinfo = evaluate_printability(meta, mode="crystal", nozzle="0.4", scale_factor=1.0)
        gc.collect()

        return {
            "success": True,
            "filename": file.filename,
            "width": round(meta["width"], 1),
            "depth": round(meta["depth"], 1),
            "height": round(meta["height"], 1),
            "faces": meta["faces"],
            "est_weight_g": pinfo["est_weight_g"],
            "est_cost_rs": pinfo["est_cost_rs"],
            "est_time_str": pinfo["est_time_str"],
            "printability": pinfo,
            "tmp_path": tmp_path
        }
    except Exception as e:
        cleanup_temp_files(tmp_path, tmp_path + ".meta.json")
        gc.collect()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/evaluate")
async def evaluate_model(
    tmp_path: str = Form(...),
    mode: str = Form("crystal"),
    scale: float = Form(1.0),
    nozzle: str = Form("0.4"),
    filament: str = Form("pla_basic"),
    support_mode: str = Form("auto"),
    ironing_mode: str = Form("top"),
    nozzle_temp: int = Form(None),
    bed_temp: int = Form(None),
    user: str = Depends(get_current_user),
):
    if not _is_safe_tmp_path(tmp_path) or not os.path.exists(tmp_path + ".meta.json"):
        raise HTTPException(status_code=400, detail="Temporary file expired. Please upload again.")
    with open(tmp_path + ".meta.json", "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    scale = max(0.05, min(20.0, float(scale)))
    _, summary = build_bambu_config(
        meta["height"] * scale,
        mode=mode,
        filament=filament,
        nozzle=nozzle,
        support_mode=support_mode,
        ironing_mode=ironing_mode,
        meta=meta,
        scale_factor=scale,
        nozzle_temp=nozzle_temp,
        bed_temp=bed_temp,
    )
    return {"success": True, "summary": summary, "printability": summary["printability"]}


def cleanup_temp_files(*paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


@app.post("/api/optimize")
async def optimize_model(
    background_tasks: BackgroundTasks,
    tmp_path: str = Form(...),
    original_name: str = Form(...),
    mode: str = Form("crystal"),
    scale: float = Form(1.0),
    filament: str = Form("pla_basic"),
    nozzle: str = Form("0.4"),
    support_mode: str = Form("auto"),
    ironing_mode: str = Form("no ironing"),
    nozzle_temp: int = Form(None),
    bed_temp: int = Form(None),
    filament_color: str = Form(None),
    user: str = Depends(get_current_user)
):
    if not _is_safe_tmp_path(tmp_path) or not os.path.exists(tmp_path):
        raise HTTPException(status_code=400, detail="Temporary file expired. Please upload again.")

    base_name = os.path.splitext(original_name)[0]
    scale_str = f"_{int(scale * 100)}pct" if abs(scale - 1.0) > 1e-4 else ""
    noz_tag = "_0.2mm" if str(nozzle).strip() == "0.2" else ""
    fil_tag = "_PLASilk" if filament == "pla_silk" else ""
    iron_tag = "_Ironed" if str(ironing_mode).strip().lower() in ("top", "topmost", "solid") else ""
    out_filename = f"{base_name}{scale_str}{noz_tag}{fil_tag}{iron_tag}_BambuA1_Optimized.3mf"
    out_path = os.path.join(UPLOAD_TMP_DIR, f"out_{uuid.uuid4().hex}.3mf")

    try:
        generate_optimized_3mf(
            tmp_path,
            out_path,
            mode=mode,
            scale_factor=scale,
            display_name=original_name,
            filament=filament,
            nozzle=nozzle,
            support_mode=support_mode,
            ironing_mode=ironing_mode,
            nozzle_temp=nozzle_temp,
            bed_temp=bed_temp,
            filament_color=filament_color,
        )
        gc.collect()
        background_tasks.add_task(cleanup_temp_files, out_path)
        return FileResponse(
            out_path,
            filename=out_filename,
            media_type="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
        )
    except Exception as e:
        cleanup_temp_files(out_path)
        gc.collect()
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")


# ================= MODERN SAAS UI WITH LOGIN =================
@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Bambu A1 Smart Cloud Optimizer | Blogo 3D Studio</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    body { font-family: 'Plus Jakarta Sans', sans-serif; }
    .glass-card { background: rgba(255, 255, 255, 0.95); backdrop-filter: blur(12px); }
  </style>
</head>
<body class="bg-gradient-to-br from-slate-900 via-teal-950 to-slate-900 min-h-screen text-slate-800 flex flex-col justify-between">

  <!-- Header -->
  <header class="border-b border-teal-500/20 bg-slate-950/70 backdrop-blur sticky top-0 z-50">
    <div class="max-w-6xl mx-auto px-4 py-3 flex items-center justify-between">
      <div class="flex items-center space-x-3">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-teal-500 to-emerald-400 flex items-center justify-center text-white font-extrabold shadow-lg shadow-teal-500/30 text-xl">
          ⚡
        </div>
        <div>
          <h1 class="text-white font-bold text-lg leading-tight">Bambu A1 Smart Optimizer</h1>
          <p class="text-teal-400 text-xs font-medium">Blogo Studio &bull; Private Production Engine</p>
        </div>
      </div>
      <div class="flex items-center space-x-3">
        <div id="auth-status-bar" class="hidden flex items-center space-x-3">
          <span class="inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
            🟢 Online (A1 Calibrated)
          </span>
          <span class="text-xs text-slate-300 bg-slate-800/80 px-2.5 py-1 rounded-md border border-slate-700">
            👤 <span id="logged-username" class="font-bold text-teal-300">blogo</span>
          </span>
          <button onclick="handleLogout()" class="text-xs text-rose-300 hover:text-white bg-rose-500/20 hover:bg-rose-600 px-2.5 py-1 rounded-md border border-rose-500/30 transition">
            Logout
          </button>
        </div>
        <div id="auth-login-pill" class="flex items-center space-x-2">
          <span class="text-xs text-amber-300 bg-amber-500/10 px-3 py-1 rounded-full border border-amber-500/30">
            🔒 Private Access
          </span>
        </div>
      </div>
    </div>
  </header>

  <!-- LOGIN SECTION (Shown when not authenticated) -->
  <div id="login-section" class="flex-grow flex items-center justify-center px-4 py-12">
    <div class="w-full max-w-md bg-slate-950/80 border border-teal-500/30 backdrop-blur-xl rounded-3xl p-8 shadow-2xl shadow-teal-950/80">
      <div class="text-center mb-6">
        <div class="w-16 h-16 rounded-2xl bg-gradient-to-tr from-teal-500 to-emerald-400 mx-auto flex items-center justify-center text-white text-3xl font-black shadow-lg shadow-teal-500/40 mb-3">
          ⚡
        </div>
        <h2 class="text-2xl font-black text-white">Blogo 3D Studio</h2>
        <p class="text-sm text-slate-400 mt-1">Sign in to access Bambu A1 Cloud Optimizer</p>
      </div>

      <div id="login-error" class="hidden mb-4 p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs font-semibold text-center">
      </div>

      <form onsubmit="handleLogin(event)" class="space-y-4">
        <div>
          <label class="block text-xs font-semibold text-slate-300 mb-1.5 uppercase tracking-wider">Username</label>
          <div class="relative">
            <span class="absolute inset-y-0 left-0 pl-3.5 flex items-center text-slate-400 text-sm">👤</span>
            <input type="text" id="login-username" value="blogo" required
              class="w-full pl-10 pr-4 py-2.5 bg-slate-900 border border-slate-700 rounded-xl text-white text-sm focus:outline-none focus:border-teal-500 focus:ring-1 focus:ring-teal-500 transition"
              placeholder="Enter username" />
          </div>
        </div>

        <div>
          <label class="block text-xs font-semibold text-slate-300 mb-1.5 uppercase tracking-wider">Password</label>
          <div class="relative">
            <span class="absolute inset-y-0 left-0 pl-3.5 flex items-center text-slate-400 text-sm">🔑</span>
            <input type="password" id="login-password" required
              class="w-full pl-10 pr-4 py-2.5 bg-slate-900 border border-slate-700 rounded-xl text-white text-sm focus:outline-none focus:border-teal-500 focus:ring-1 focus:ring-teal-500 transition"
              placeholder="Enter password" />
          </div>
        </div>

        <button type="submit" id="login-btn"
          class="w-full mt-2 py-3 px-4 rounded-xl bg-gradient-to-r from-teal-500 to-emerald-500 hover:from-teal-400 hover:to-emerald-400 text-white font-bold text-sm shadow-lg shadow-teal-500/30 transition transform hover:-translate-y-0.5 active:translate-y-0">
          Sign In
        </button>
      </form>

      <div class="mt-6 text-center text-slate-500 text-xs">
        Bambu Lab A1 Official Compatible 3MF Engine &bull; Streaming v4.0 (0.4 / 0.2 Nozzle &bull; Smart Printability)
      </div>
    </div>
  </div>

  <!-- MAIN APP CONTAINER (Shown when authenticated) -->
  <main id="app-section" class="hidden max-w-5xl mx-auto px-4 py-8 flex-grow w-full">
    
    <!-- Hero Banner -->
    <div class="text-center mb-8">
      <div class="inline-block px-4 py-1.5 rounded-full bg-teal-500/10 border border-teal-500/20 text-teal-300 text-xs font-semibold mb-3">
        ✨ 1-Click Zero Failure 3MF Generation for Bambu Lab A1
      </div>
      <h2 class="text-3xl md:text-4xl font-extrabold text-white tracking-tight">
        Drop Your Model. Download Ready-To-Print 3MF.
      </h2>
      <p class="text-slate-400 text-sm mt-2 max-w-2xl mx-auto">
        Official <b>Bambu Lab A1 (256&times;256&times;256)</b> engine with smart geometry checks, <b>0.4mm / 0.2mm nozzle recommendations</b>, <b>thin-wall &amp; fragile-detail protection</b>, auto <b>Tree Slim / Hybrid supports</b>, and <b>anti-tip brim</b>.
      </p>
    </div>

    <!-- Drag & Drop Upload Zone -->
    <div id="drop-zone" class="border-2 border-dashed border-teal-500/40 hover:border-teal-400 bg-slate-900/40 hover:bg-slate-900/70 rounded-3xl p-10 text-center cursor-pointer transition-all duration-200 shadow-xl backdrop-blur-md mb-8">
      <input type="file" id="file-input" class="hidden" accept=".stl,.3mf,.obj" onchange="handleFileSelect(event)">
      
      <div id="upload-prompt" class="space-y-4">
        <div class="w-20 h-20 bg-teal-500/10 border border-teal-500/20 rounded-2xl flex items-center justify-center mx-auto text-4xl text-teal-400">
          📥
        </div>
        <div>
          <p class="text-lg font-bold text-white">Drag & drop your STL / 3MF / OBJ file here</p>
          <p class="text-xs text-slate-400 mt-1">or click to browse from your computer (Up to 150MB)</p>
        </div>
        <div class="flex items-center justify-center space-x-2 text-xs text-teal-400/80 font-medium pt-2">
          <span>✓ Devotional Idols</span>
          <span>&bull;</span>
          <span>✓ Miniatures</span>
          <span>&bull;</span>
          <span>✓ Mechanical Parts</span>
        </div>
      </div>

      <!-- Loading Spinner -->
      <div id="upload-loading" class="hidden py-8 space-y-4">
        <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-teal-400 mx-auto"></div>
        <p class="text-sm font-semibold text-teal-300" id="loading-status">Analyzing geometry & computing dimensions...</p>
      </div>
    </div>

    <!-- Optimization Panel (Hidden until uploaded) -->
    <div id="optimizer-panel" class="hidden glass-card rounded-3xl p-6 md:p-8 shadow-2xl border border-white/40 space-y-6">
      
      <!-- Model Summary -->
      <div class="flex flex-col md:flex-row md:items-center justify-between pb-6 border-b border-slate-200/80 gap-4">
        <div>
          <div class="flex items-center space-x-2">
            <span class="px-2.5 py-1 bg-teal-100 text-teal-800 text-xs font-bold rounded-md uppercase" id="badge-filetype">STL</span>
            <h3 class="text-xl font-extrabold text-slate-800" id="filename-display">lord_ayyappan.stl</h3>
          </div>
          <p class="text-xs text-slate-500 mt-1" id="dims-display">Active Dimensions: Width: 0mm | Depth: 0mm | Height: 0mm</p>
          <p class="text-xs font-semibold text-emerald-600 mt-0.5" id="cost-display">Est Material: ~0g | Est Cost: ₹0</p>
        </div>

        <button onclick="resetUpload()" class="text-xs font-bold text-slate-500 hover:text-slate-800 underline self-start md:self-center">
          ✕ Change File
        </button>
      </div>

      <!-- Smart Printability & Nozzle Recommendation Banner -->
      <div id="recommendation-banner" class="hidden rounded-2xl p-4 border-2 transition-all">
        <div class="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div class="space-y-1">
            <div class="flex items-center gap-2">
              <span id="rec-icon" class="text-lg">💡</span>
              <span id="rec-title" class="text-sm font-black">Nozzle Recommendation</span>
            </div>
            <p id="rec-message" class="text-xs font-medium leading-relaxed"></p>
          </div>
          <div id="rec-actions" class="flex flex-wrap gap-2 shrink-0"></div>
        </div>
      </div>

      <!-- Geometry Health Chips -->
      <div id="health-chips" class="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
        <div class="bg-slate-50 border border-slate-200 rounded-xl px-3 py-2">
          <div class="text-[10px] font-bold uppercase text-slate-400">Detail Score</div>
          <div class="text-sm font-black text-slate-800" id="chip-detail">-</div>
        </div>
        <div class="bg-slate-50 border border-slate-200 rounded-xl px-3 py-2">
          <div class="text-[10px] font-bold uppercase text-slate-400">Overhang &gt;45&deg;</div>
          <div class="text-sm font-black text-slate-800" id="chip-overhang">-</div>
        </div>
        <div class="bg-slate-50 border border-slate-200 rounded-xl px-3 py-2">
          <div class="text-[10px] font-bold uppercase text-slate-400">Stability (H/Base)</div>
          <div class="text-sm font-black text-slate-800" id="chip-stability">-</div>
        </div>
        <div class="bg-slate-50 border border-slate-200 rounded-xl px-3 py-2">
          <div class="text-[10px] font-bold uppercase text-slate-400">Est Print Time</div>
          <div class="text-sm font-black text-slate-800" id="chip-time">-</div>
        </div>
        <div class="bg-slate-50 border border-slate-200 rounded-xl px-3 py-2 col-span-2 sm:col-span-1">
          <div class="text-[10px] font-bold uppercase text-slate-400">Auto Brim</div>
          <div class="text-sm font-black text-slate-800" id="chip-brim">-</div>
        </div>
      </div>

      <!-- Dynamic Printability Warnings -->
      <div id="warnings-box" class="hidden space-y-1.5"></div>

      <!-- Slicing Mode Selection -->
      <div>
        <label class="block text-sm font-bold text-slate-800 mb-2">1. Select Print Precision Mode</label>
        <div class="grid grid-cols-1 md:grid-cols-3 gap-3">
          
          <label id="mode-card-crystal" onclick="selectModeCard('crystal')" class="relative flex flex-col p-4 border-2 border-teal-500 bg-teal-50/40 rounded-2xl cursor-pointer hover:bg-teal-50/70 transition">
            <input type="radio" name="mode" value="crystal" checked class="absolute top-4 right-4 text-teal-600 focus:ring-teal-500">
            <span class="text-sm font-black text-slate-800">👑 Crystal Devotional</span>
            <span class="text-xs text-teal-700 font-semibold mt-0.5">Ultra Sharp Face & Hand Details</span>
            <span class="text-[11px] text-slate-500 mt-2">Adaptive 0.08mm - 0.12mm layers, 35mm/s outer wall, Arachne engine.</span>
          </label>

          <label id="mode-card-mechanical" onclick="selectModeCard('mechanical')" class="relative flex flex-col p-4 border-2 border-slate-200 bg-white rounded-2xl cursor-pointer hover:bg-slate-50 transition">
            <input type="radio" name="mode" value="mechanical" class="absolute top-4 right-4 text-teal-600 focus:ring-teal-500">
            <span class="text-sm font-black text-slate-800">⚙️ Mechanical / Strong</span>
            <span class="text-xs text-indigo-700 font-semibold mt-0.5">High Strength & Fast</span>
            <span class="text-[11px] text-slate-500 mt-2">0.20mm layers, 4 walls, 25% gyroid infill, 6 top/bottom shells.</span>
          </label>

          <label id="mode-card-standard" onclick="selectModeCard('standard')" class="relative flex flex-col p-4 border-2 border-slate-200 bg-white rounded-2xl cursor-pointer hover:bg-slate-50 transition">
            <input type="radio" name="mode" value="standard" class="absolute top-4 right-4 text-teal-600 focus:ring-teal-500">
            <span class="text-sm font-black text-slate-800">⚡ Standard Speed</span>
            <span class="text-xs text-amber-700 font-semibold mt-0.5">Everyday Prototyping</span>
            <span class="text-[11px] text-slate-500 mt-2">0.20mm layers, standard walls, 15% infill, optimized high-speed.</span>
          </label>

        </div>
      </div>

      <!-- Nozzle Size Selection (0.4mm vs 0.2mm with Live Recommendation) -->
      <div>
        <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
          <label class="text-sm font-bold text-slate-800">2. Select Nozzle Size (Bambu Lab A1)</label>
          <span id="nozzle-live-badge" class="text-[11px] font-bold text-teal-800 bg-teal-100 border border-teal-200 px-2.5 py-0.5 rounded-full">
            0.4mm Nozzle Active
          </span>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <label id="noz-card-0.4" onclick="selectNozzle('0.4')" class="relative flex flex-col p-4 border-2 border-teal-500 bg-teal-50/40 rounded-2xl cursor-pointer hover:bg-teal-50/70 transition">
            <input type="radio" name="nozzle" value="0.4" checked class="absolute top-4 right-4 text-teal-600 focus:ring-teal-500">
            <div class="flex items-center gap-2 pr-6">
              <span class="text-sm font-black text-slate-800">🔧 0.4mm Nozzle (Standard)</span>
              <span id="noz-badge-0.4" class="hidden px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-emerald-500 text-white">RECOMMENDED</span>
            </div>
            <span class="text-xs text-teal-700 font-semibold mt-0.5">0.08–0.20mm layers &bull; Fast &amp; Strong</span>
            <span class="text-[11px] text-slate-500 mt-1.5">Best for statues &gt;60mm, everyday parts, and mechanical strength.</span>
          </label>

          <label id="noz-card-0.2" onclick="selectNozzle('0.2')" class="relative flex flex-col p-4 border-2 border-slate-200 bg-white rounded-2xl cursor-pointer hover:bg-indigo-50/50 transition">
            <input type="radio" name="nozzle" value="0.2" class="absolute top-4 right-4 text-indigo-600 focus:ring-indigo-500">
            <div class="flex items-center gap-2 pr-6">
              <span class="text-sm font-black text-slate-800">🔬 0.2mm Nozzle (Ultra-Fine)</span>
              <span id="noz-badge-0.2" class="hidden px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-amber-500 text-white">RECOMMENDED</span>
            </div>
            <span class="text-xs text-indigo-700 font-semibold mt-0.5">0.06–0.12mm layers &bull; 0.22mm Line Width &bull; 2 mm&sup3;/s Flow</span>
            <span class="text-[11px] text-slate-500 mt-1.5">Best for small idols (&le;60mm), faces, fingers, Vel/spears, and sharp ornaments.</span>
          </label>
        </div>
      </div>

      <!-- Filament Material Selection -->
      <div>
        <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
          <label class="text-sm font-bold text-slate-800">3. Select Filament Material (1.75mm)</label>
          <span id="filament-live-badge" class="text-[11px] font-bold text-slate-700 bg-slate-100 border border-slate-200 px-2.5 py-0.5 rounded-full">
            PLA Basic &bull; 220°C Nozzle &bull; 65°C Bed &bull; 21 mm³/s Flow
          </span>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-3 mb-3">
          <label id="fil-card-pla_basic" onclick="selectFilament('pla_basic')" class="relative flex flex-col p-4 border-2 border-teal-500 bg-teal-50/40 rounded-2xl cursor-pointer hover:bg-teal-50/70 transition">
            <input type="radio" name="filament" value="pla_basic" checked class="absolute top-4 right-4 text-teal-600 focus:ring-teal-500">
            <span class="text-sm font-black text-slate-800">⬛ PLA Basic / Matte</span>
            <span class="text-xs text-teal-700 font-semibold mt-0.5">Bambu PLA Basic @BBL A1 &bull; 1.75mm</span>
            <span class="text-[11px] text-slate-500 mt-1.5">220°C nozzle, 65°C PEI bed, 21 mm³/s flow, standard high-speed cooling.</span>
          </label>

          <label id="fil-card-pla_silk" onclick="selectFilament('pla_silk')" class="relative flex flex-col p-4 border-2 border-slate-200 bg-white rounded-2xl cursor-pointer hover:bg-amber-50/50 transition">
            <input type="radio" name="filament" value="pla_silk" class="absolute top-4 right-4 text-amber-500 focus:ring-amber-500">
            <span class="text-sm font-black text-slate-800">✨ PLA Silk / Silk+ (Gold / Metallic)</span>
            <span class="text-xs text-amber-700 font-semibold mt-0.5">Mirror-Gloss Finish &bull; 1.75mm &bull; 200–220°C</span>
            <span class="text-[11px] text-slate-500 mt-1.5">215°C gloss sweet-spot, 60°C bed, 40mm/s shiny outer wall, 2000 accel, 8 mm³/s flow.</span>
          </label>
        </div>

        <!-- Spool Temp & Color Fine-Tune Bar -->
        <div class="bg-slate-50 border border-slate-200 rounded-2xl p-3.5 flex flex-wrap items-center gap-4">
          <div class="flex items-center space-x-2">
            <label for="nozzle-temp-input" class="text-xs font-bold text-slate-600">🌡️ Nozzle (°C):</label>
            <input type="number" id="nozzle-temp-input" value="220" min="185" max="260" oninput="updateFilamentBadge()"
              class="w-20 px-2.5 py-1.5 bg-white border border-slate-300 rounded-lg text-xs font-extrabold text-slate-800 focus:outline-none focus:border-teal-500">
          </div>

          <div class="flex items-center space-x-2">
            <label for="bed-temp-input" class="text-xs font-bold text-slate-600">🔥 Bed (°C):</label>
            <input type="number" id="bed-temp-input" value="65" min="35" max="90" oninput="updateFilamentBadge()"
              class="w-20 px-2.5 py-1.5 bg-white border border-slate-300 rounded-lg text-xs font-extrabold text-slate-800 focus:outline-none focus:border-teal-500">
          </div>

          <div class="flex items-center space-x-2">
            <span class="text-xs font-bold text-slate-600">🎨 Color:</span>
            <div class="flex items-center space-x-1.5">
              <button type="button" onclick="setFilamentColor('#D4AF37')" title="Silk Gold" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: linear-gradient(135deg, #F6E27A, #D4AF37, #AA7C11);"></button>
              <button type="button" onclick="setFilamentColor('#FFD700')" title="Yellow Silk Gold" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: #FFD700;"></button>
              <button type="button" onclick="setFilamentColor('#000000')" title="Black" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: #111111;"></button>
              <button type="button" onclick="setFilamentColor('#FFFFFF')" title="White" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: #FFFFFF;"></button>
              <button type="button" onclick="setFilamentColor('#B87333')" title="Copper Silk" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: #B87333;"></button>
              <button type="button" onclick="setFilamentColor('#C0C0C0')" title="Silver Silk" class="w-6 h-6 rounded-full border-2 border-slate-300 shadow-sm hover:scale-110 transition" style="background: #C0C0C0;"></button>
              <input type="color" id="filament-color-input" value="#000000" oninput="updateFilamentBadge()" title="Custom Color"
                class="w-7 h-7 rounded-lg border border-slate-300 cursor-pointer bg-white p-0.5">
            </div>
          </div>
        </div>
      </div>

      <!-- Quick Scaling Tools -->
      <div>
        <div class="flex items-center justify-between mb-2">
          <label class="text-sm font-bold text-slate-800">4. Adjust Idol Height &amp; Scale</label>
          <span class="text-xs font-bold text-teal-700 bg-teal-100 px-2.5 py-0.5 rounded-full" id="active-scale-badge">100% Scale</span>
        </div>
        
        <div class="flex flex-wrap items-center gap-2 mb-3">
          <button onclick="setScale(1.0)" class="px-3 py-1.5 text-xs font-bold bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700">Original (100%)</button>
          <button onclick="setScale(0.8)" class="px-3 py-1.5 text-xs font-bold bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700">80%</button>
          <button onclick="setScale(0.6)" class="px-3 py-1.5 text-xs font-bold bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700">60%</button>
          <button onclick="setScale(0.5)" class="px-3 py-1.5 text-xs font-bold bg-slate-100 hover:bg-slate-200 rounded-lg text-slate-700">50% Pocket Idol</button>
          <button onclick="fitBed()" class="px-3 py-1.5 text-xs font-bold bg-amber-100 hover:bg-amber-200 rounded-lg text-amber-800">Fit Max Bed (220mm)</button>
        </div>

        <div class="flex items-center space-x-3 max-w-sm">
          <div class="relative flex-grow">
            <input type="number" id="height-input" step="1.0" class="w-full px-3 py-2 border border-slate-300 rounded-xl text-sm font-bold text-slate-800 focus:outline-none focus:border-teal-500" placeholder="Target Height">
            <span class="absolute right-3 top-2 text-xs font-semibold text-slate-400">mm Height</span>
          </div>
          <button onclick="applyHeight()" class="px-4 py-2 bg-slate-800 hover:bg-slate-900 text-white text-xs font-bold rounded-xl transition">
            Set
          </button>
        </div>
      </div>

      <!-- Support Strategy, Ironing & Active Calibration Preview -->
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
        <div class="space-y-3">
          <div>
            <label for="support-mode-select" class="block text-sm font-bold text-slate-800 mb-1.5">5. Support Strategy</label>
            <select id="support-mode-select" onchange="scheduleEvaluate()" class="w-full px-3 py-2.5 bg-white border border-slate-300 rounded-xl text-xs font-bold text-slate-800 focus:outline-none focus:border-teal-500">
              <option value="auto" selected>🤖 Auto Smart Support (Recommended)</option>
              <option value="tree_slim">🌿 Force Tree Slim (Delicate / Easy Release)</option>
              <option value="tree_hybrid">🌳 Force Tree Hybrid (Heavy Overhangs / Strong)</option>
              <option value="none">🚫 No Supports (Flat / Self-Supporting Models)</option>
            </select>
            <p class="text-[11px] text-slate-500 mt-1" id="support-reason-text">Small overhangs are always protected (never dropped).</p>
          </div>

          <div>
            <label for="ironing-mode-select" class="block text-sm font-bold text-slate-800 mb-1.5">6. Ironing (Glass-Smooth Flat Surfaces)</label>
            <select id="ironing-mode-select" onchange="scheduleEvaluate()" class="w-full px-3 py-2.5 bg-white border border-slate-300 rounded-xl text-xs font-bold text-slate-800 focus:outline-none focus:border-teal-500">
              <option value="top" selected>✨ All Top Surfaces (Best for Idol Pedestals &amp; Flat Steps)</option>
              <option value="topmost">⚡ Topmost Surface Only (Faster)</option>
              <option value="no ironing">🚫 Off (No Ironing)</option>
            </select>
            <p class="text-[11px] text-slate-500 mt-1">Smooths flat horizontal tops (30mm/s, 15–20% flow). Vertical curves stay untouched.</p>
          </div>
        </div>

        <div class="bg-slate-900 text-slate-100 rounded-2xl p-4 text-[11px] space-y-1.5 flex flex-col justify-center">
          <div class="font-extrabold text-teal-300 uppercase tracking-wider text-[10px]">Active A1 Calibration Summary</div>
          <div id="live-summary-line1" class="text-slate-200">Preset: -</div>
          <div id="live-summary-line2" class="text-slate-300">Support: -</div>
          <div id="live-summary-line-iron" class="text-amber-300 font-semibold">Ironing: -</div>
          <div id="live-summary-line3" class="text-emerald-300 font-semibold">Thin Walls ON &bull; Avoid Crossing ON &bull; Slope Z-Hop &bull; Small Overhang Protected</div>
        </div>
      </div>

      <!-- Action Button -->
      <div class="pt-4 border-t border-slate-200">
        <button id="download-btn" onclick="downloadOptimized3MF()" class="w-full py-4 px-6 rounded-2xl bg-gradient-to-r from-teal-500 via-emerald-500 to-teal-600 hover:from-teal-400 hover:to-emerald-400 text-white font-extrabold text-base shadow-xl shadow-teal-500/30 flex items-center justify-center space-x-2 transition transform hover:-translate-y-0.5 active:translate-y-0">
          <span>🚀 Generate & Download 1-Click Bambu 3MF</span>
        </button>
        <p class="text-center text-xs text-slate-500 mt-2 font-medium">
          Directly opens in Bambu Studio / OrcaSlicer without geometry or configuration warnings.
        </p>
      </div>

    </div>

  </main>

  <!-- Footer -->
  <footer class="border-t border-teal-500/20 bg-slate-950/80 py-4 text-center text-xs text-slate-400">
    <div class="max-w-6xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
      <p>&copy; 2026 Blogo 3D Studio &bull; Bambu Lab A1 Precision Slicing Engine</p>
      <div class="flex items-center space-x-4">
        <span>Arachne Wall Gen</span>
        <span>&bull;</span>
        <span>Tree Slim Support</span>
        <span>&bull;</span>
        <span>Scarf Seam Active</span>
      </div>
    </div>
  </footer>

  <script>
    let currentTmpPath = "";
    let originalFilename = "";
    let baseWidth = 0, baseDepth = 0, baseHeight = 0;
    let currentScale = 1.0;
    let currentNozzle = "0.4";
    let evalTimer = null;
    let userEditedTemp = false;

    async function extractErrorMessage(res, fallback) {
      let msg = `${fallback} (HTTP ${res.status})`;
      try {
        const text = await res.text();
        if (text) {
          try {
            const parsed = JSON.parse(text);
            if (parsed.detail) msg = parsed.detail;
          } catch (_) {
            if (res.status === 502 || res.status === 503 || res.status === 504) {
              msg = "Server is waking up or busy (HTTP " + res.status + "). Please wait 15 seconds and retry.";
            } else {
              msg = text.slice(0, 160);
            }
          }
        }
      } catch (_) {}
      return msg;
    }

    async function checkAuth() {
      try {
        const res = await fetch('/api/auth-check');
        if (res.ok) {
          const data = await res.json();
          if (data.authenticated) {
            showApp(data.username || 'blogo');
            return;
          }
        }
        showLogin();
      } catch (e) {
        showLogin();
      }
    }

    function showApp(username) {
      document.getElementById('login-section').classList.add('hidden');
      document.getElementById('app-section').classList.remove('hidden');
      document.getElementById('auth-status-bar').classList.remove('hidden');
      document.getElementById('auth-login-pill').classList.add('hidden');
      document.getElementById('logged-username').innerText = username;
    }

    function showLogin() {
      document.getElementById('login-section').classList.remove('hidden');
      document.getElementById('app-section').classList.add('hidden');
      document.getElementById('auth-status-bar').classList.add('hidden');
      document.getElementById('auth-login-pill').classList.remove('hidden');
    }

    async function handleLogin(e) {
      e.preventDefault();
      const u = document.getElementById('login-username').value.trim();
      const p = document.getElementById('login-password').value.trim();
      const errBox = document.getElementById('login-error');
      const btn = document.getElementById('login-btn');

      errBox.classList.add('hidden');
      btn.disabled = true;
      btn.innerText = "Signing in...";

      try {
        const res = await fetch('/api/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username: u, password: p })
        });

        if (res.ok) {
          const data = await res.json();
          showApp(data.username);
        } else {
          errBox.innerText = await extractErrorMessage(res, 'Invalid username or password');
          errBox.classList.remove('hidden');
        }
      } catch (err) {
        errBox.innerText = 'Connection error. Please try again.';
        errBox.classList.remove('hidden');
      } finally {
        btn.disabled = false;
        btn.innerText = "Sign In";
      }
    }

    async function handleLogout() {
      try {
        await fetch('/api/logout', { method: 'POST' });
      } catch (e) {}
      showLogin();
    }

    checkAuth();

    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('border-teal-400', 'bg-slate-900/80'); });
    dropZone.addEventListener('dragleave', () => { dropZone.classList.remove('border-teal-400', 'bg-slate-900/80'); });
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('border-teal-400', 'bg-slate-900/80');
      if (e.dataTransfer.files.length > 0) {
        uploadFile(e.dataTransfer.files[0]);
      }
    });

    function handleFileSelect(event) {
      if (event.target.files.length > 0) {
        uploadFile(event.target.files[0]);
      }
    }

    function resetUpload() {
      document.getElementById('optimizer-panel').classList.add('hidden');
      document.getElementById('drop-zone').classList.remove('hidden');
      document.getElementById('upload-loading').classList.add('hidden');
      document.getElementById('upload-prompt').classList.remove('hidden');
      fileInput.value = "";
    }

    async function uploadFile(file) {
      document.getElementById('upload-prompt').classList.add('hidden');
      document.getElementById('upload-loading').classList.remove('hidden');
      
      const formData = new FormData();
      formData.append('file', file);

      try {
        const res = await fetch('/api/analyze', {
          method: 'POST',
          body: formData
        });

        if (res.status === 401) {
          showLogin();
          throw new Error("Session expired. Please log in again.");
        }

        if (!res.ok) {
          throw new Error(await extractErrorMessage(res, 'Analysis failed'));
        }

        const data = await res.json();
        currentTmpPath = data.tmp_path;
        originalFilename = data.filename;
        baseWidth = data.width;
        baseDepth = data.depth;
        baseHeight = data.height;
        currentScale = 1.0;
        currentNozzle = "0.4";
        userEditedTemp = false;
        selectNozzle("0.4", true);
        syncSmartTemps();

        document.getElementById('filename-display').innerText = originalFilename;
        document.getElementById('badge-filetype').innerText = originalFilename.split('.').pop().toUpperCase();
        document.getElementById('height-input').value = baseHeight.toFixed(1);

        updateDimsUI();
        if (data.printability) {
          renderPrintability(data.printability, null);
        }
        scheduleEvaluate(true);

        document.getElementById('drop-zone').classList.add('hidden');
        document.getElementById('optimizer-panel').classList.remove('hidden');

      } catch (err) {
        alert('Error: ' + err.message);
        document.getElementById('upload-loading').classList.add('hidden');
        document.getElementById('upload-prompt').classList.remove('hidden');
      }
    }

    function setScale(factor) {
      currentScale = factor;
      document.getElementById('height-input').value = (baseHeight * currentScale).toFixed(1);
      updateDimsUI();
      scheduleEvaluate();
    }

    function applyHeight() {
      const targetH = parseFloat(document.getElementById('height-input').value);
      if (targetH > 0 && baseHeight > 0) {
        currentScale = targetH / baseHeight;
        updateDimsUI();
        scheduleEvaluate();
      }
    }

    function applySuggestedHeight(targetMm) {
      if (targetMm > 0 && baseHeight > 0) {
        currentScale = targetMm / baseHeight;
        document.getElementById('height-input').value = targetMm.toFixed(1);
        updateDimsUI();
        scheduleEvaluate(true);
      }
    }

    function fitBed() {
      const maxBed = 220.0;
      const scaleX = maxBed / baseWidth;
      const scaleY = maxBed / baseDepth;
      const scaleZ = maxBed / baseHeight;
      currentScale = Math.min(scaleX, scaleY, scaleZ);
      document.getElementById('height-input').value = (baseHeight * currentScale).toFixed(1);
      updateDimsUI();
      scheduleEvaluate(true);
    }

    function updateDimsUI() {
      const w = (baseWidth * currentScale).toFixed(1);
      const d = (baseDepth * currentScale).toFixed(1);
      const h = (baseHeight * currentScale).toFixed(1);

      document.getElementById('active-scale-badge').innerText = `${(currentScale * 100).toFixed(0)}% Scale`;
      document.getElementById('dims-display').innerText = `Active Dimensions: Width: ${w} mm | Depth: ${d} mm | Height: ${h} mm`;
    }

    function syncSmartTemps() {
      if (userEditedTemp) return;
      const mode = document.querySelector('input[name="mode"]:checked')?.value || 'crystal';
      const fil = document.querySelector('input[name="filament"]:checked')?.value || 'pla_basic';
      const nozzleInput = document.getElementById('nozzle-temp-input');
      const bedInput = document.getElementById('bed-temp-input');
      if (fil === 'pla_silk') {
        nozzleInput.value = (mode === 'crystal') ? 215 : 220;
        bedInput.value = 60;
      } else {
        nozzleInput.value = (mode === 'crystal') ? (currentNozzle === '0.2' ? 208 : 210) : 220;
        bedInput.value = 65;
      }
      updateFilamentBadge(fil);
    }

    function selectNozzle(noz, skipEval) {
      currentNozzle = (noz === '0.2') ? '0.2' : '0.4';
      const radio = document.querySelector(`input[name="nozzle"][value="${currentNozzle}"]`);
      if (radio) radio.checked = true;

      const c04 = document.getElementById('noz-card-0.4');
      const c02 = document.getElementById('noz-card-0.2');
      const badge = document.getElementById('nozzle-live-badge');

      if (currentNozzle === '0.2') {
        c02.classList.remove('border-slate-200', 'bg-white');
        c02.classList.add('border-indigo-500', 'bg-indigo-50/60');
        c04.classList.remove('border-teal-500', 'bg-teal-50/40');
        c04.classList.add('border-slate-200', 'bg-white');
        badge.className = "text-[11px] font-bold text-indigo-800 bg-indigo-100 border border-indigo-300 px-2.5 py-0.5 rounded-full";
        badge.innerText = "🔬 0.2mm Nozzle Active (Ultra-Fine • 2 mm³/s)";
      } else {
        c04.classList.remove('border-slate-200', 'bg-white');
        c04.classList.add('border-teal-500', 'bg-teal-50/40');
        c02.classList.remove('border-indigo-500', 'bg-indigo-50/60');
        c02.classList.add('border-slate-200', 'bg-white');
        badge.className = "text-[11px] font-bold text-teal-800 bg-teal-100 border border-teal-200 px-2.5 py-0.5 rounded-full";
        badge.innerText = "0.4mm Nozzle Active (Standard A1)";
      }
      syncSmartTemps();
      if (!skipEval) scheduleEvaluate(true);
    }

    function selectModeCard(selected) {
      const radio = document.querySelector(`input[name="mode"][value="${selected}"]`);
      if (radio) radio.checked = true;
      ['crystal', 'mechanical', 'standard'].forEach((m) => {
        const card = document.getElementById('mode-card-' + m);
        if (!card) return;
        if (m === selected) {
          card.classList.remove('border-slate-200', 'bg-white');
          card.classList.add('border-teal-500', 'bg-teal-50/40');
        } else {
          card.classList.remove('border-teal-500', 'bg-teal-50/40');
          card.classList.add('border-slate-200', 'bg-white');
        }
      });
      syncSmartTemps();
      scheduleEvaluate(true);
    }

    function selectFilament(fil) {
      const radio = document.querySelector(`input[name="filament"][value="${fil}"]`);
      if (radio) radio.checked = true;
      const basicCard = document.getElementById('fil-card-pla_basic');
      const silkCard = document.getElementById('fil-card-pla_silk');
      const colorInput = document.getElementById('filament-color-input');
      userEditedTemp = false;

      if (fil === 'pla_silk') {
        silkCard.classList.remove('border-slate-200', 'bg-white');
        silkCard.classList.add('border-amber-500', 'bg-amber-50/60');
        basicCard.classList.remove('border-teal-500', 'bg-teal-50/40');
        basicCard.classList.add('border-slate-200', 'bg-white');
        colorInput.value = '#D4AF37';
      } else {
        basicCard.classList.remove('border-slate-200', 'bg-white');
        basicCard.classList.add('border-teal-500', 'bg-teal-50/40');
        silkCard.classList.remove('border-amber-500', 'bg-amber-50/60');
        silkCard.classList.add('border-slate-200', 'bg-white');
        colorInput.value = '#000000';
      }
      syncSmartTemps();
      scheduleEvaluate(true);
    }

    function setFilamentColor(hex) {
      document.getElementById('filament-color-input').value = hex;
      updateFilamentBadge();
    }

    function updateFilamentBadge(explicitFil) {
      const filEl = document.querySelector('input[name="filament"]:checked');
      const fil = explicitFil || (filEl ? filEl.value : 'pla_basic');
      const nt = document.getElementById('nozzle-temp-input').value || (fil === 'pla_silk' ? 215 : 210);
      const bt = document.getElementById('bed-temp-input').value || (fil === 'pla_silk' ? 60 : 65);
      const flowTxt = (currentNozzle === '0.2') ? '2' : (fil === 'pla_silk' ? '8' : '21');
      const badge = document.getElementById('filament-live-badge');
      if (fil === 'pla_silk') {
        badge.className = "text-[11px] font-bold text-amber-800 bg-amber-100 border border-amber-300 px-2.5 py-0.5 rounded-full";
        badge.innerHTML = `✨ PLA Silk+ (1.75mm) &bull; ${nt}°C Nozzle &bull; ${bt}°C Bed &bull; Gloss &bull; ${flowTxt} mm³/s Flow`;
      } else {
        badge.className = "text-[11px] font-bold text-slate-700 bg-slate-100 border border-slate-200 px-2.5 py-0.5 rounded-full";
        badge.innerHTML = `PLA Basic (1.75mm) &bull; ${nt}°C Nozzle &bull; ${bt}°C Bed &bull; ${flowTxt} mm³/s Flow`;
      }
    }

    document.getElementById('nozzle-temp-input').addEventListener('change', () => { userEditedTemp = true; scheduleEvaluate(); });
    document.getElementById('bed-temp-input').addEventListener('change', () => { userEditedTemp = true; scheduleEvaluate(); });

    function scheduleEvaluate(immediate) {
      if (!currentTmpPath) return;
      if (evalTimer) clearTimeout(evalTimer);
      evalTimer = setTimeout(runEvaluate, immediate ? 10 : 180);
    }

    async function runEvaluate() {
      if (!currentTmpPath) return;
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const filament = document.querySelector('input[name="filament"]:checked').value;
      const supportMode = document.getElementById('support-mode-select').value;
      const ironingMode = document.getElementById('ironing-mode-select').value;
      const nozzleTemp = document.getElementById('nozzle-temp-input').value;
      const bedTemp = document.getElementById('bed-temp-input').value;

      const fd = new FormData();
      fd.append('tmp_path', currentTmpPath);
      fd.append('mode', mode);
      fd.append('scale', currentScale);
      fd.append('nozzle', currentNozzle);
      fd.append('filament', filament);
      fd.append('support_mode', supportMode);
      fd.append('ironing_mode', ironingMode);
      if (nozzleTemp) fd.append('nozzle_temp', nozzleTemp);
      if (bedTemp) fd.append('bed_temp', bedTemp);

      try {
        const res = await fetch('/api/evaluate', { method: 'POST', body: fd });
        if (!res.ok) return;
        const data = await res.json();
        renderPrintability(data.printability, data.summary);
      } catch (_) {}
    }

    function renderPrintability(p, summary) {
      if (!p) return;

      // Update cost & time display
      document.getElementById('cost-display').innerText =
        `📊 Est Material: ~${p.est_weight_g}g | Est PLA Cost: ~₹${Math.round(p.est_cost_rs)} | Est Time: ~${p.est_time_str}`;

      // Update health chips
      document.getElementById('chip-detail').innerText = `${p.detail_score}/100`;
      document.getElementById('chip-overhang').innerText = p.has_overhang_data ? `${p.overhang_pct_45}%` : 'Auto';
      document.getElementById('chip-stability').innerText = `${p.slenderness_ratio}×`;
      document.getElementById('chip-time').innerText = `~${p.est_time_str}`;
      document.getElementById('chip-brim').innerText = p.needs_brim ? `${p.brim_width}mm ON` : 'Auto';

      // Recommended badges on Nozzle cards
      const b04 = document.getElementById('noz-badge-0.4');
      const b02 = document.getElementById('noz-badge-0.2');
      if (p.recommended_nozzle === '0.2') {
        b02.classList.remove('hidden');
        b02.innerText = p.nozzle_recommendation_level === 'strongly_recommended' ? 'RECOMMENDED' : 'OPTIONAL UPGRADE';
        b02.className = p.nozzle_recommendation_level === 'strongly_recommended'
          ? 'px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-amber-500 text-white'
          : 'px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-indigo-500 text-white';
        b04.classList.add('hidden');
      } else {
        b04.classList.remove('hidden');
        b02.classList.add('hidden');
      }

      // Main Recommendation Banner
      const banner = document.getElementById('recommendation-banner');
      const icon = document.getElementById('rec-icon');
      const title = document.getElementById('rec-title');
      const msg = document.getElementById('rec-message');
      const actions = document.getElementById('rec-actions');
      actions.innerHTML = '';
      banner.classList.remove('hidden');

      if (!p.fits_bed) {
        banner.className = 'rounded-2xl p-4 border-2 border-rose-400 bg-rose-50 text-rose-900 transition-all';
        icon.innerText = '🚨';
        title.innerText = 'Model Exceeds Bambu Lab A1 Bed Limit (256×256×256 mm)';
        msg.innerText = p.bed_warning;
        actions.innerHTML = `<button type="button" onclick="fitBed()" class="px-3 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-extrabold shadow">Fit Max Bed (220mm)</button>`;
      } else if (p.recommended_nozzle === '0.2' && currentNozzle === '0.4') {
        const strong = p.nozzle_recommendation_level === 'strongly_recommended';
        banner.className = strong
          ? 'rounded-2xl p-4 border-2 border-amber-400 bg-amber-50 text-amber-950 transition-all'
          : 'rounded-2xl p-4 border-2 border-indigo-300 bg-indigo-50 text-indigo-950 transition-all';
        icon.innerText = strong ? '🔬' : '💡';
        title.innerText = strong
          ? 'Recommended: Switch to 0.2mm Nozzle for Best Detail!'
          : 'Optional Tip: 0.2mm Nozzle Available for Extra Sharpness';
        let extra = '';
        if (p.suggested_height_for_04 && p.suggested_height_for_04 > p.height + 5) {
          extra = ` Keeping 0.4mm nozzle? Scaling height up to ≥${Math.round(p.suggested_height_for_04)} mm makes thin features much stronger.`;
        }
        msg.innerText = p.nozzle_reason + extra;
        let btns = `<button type="button" onclick="selectNozzle('0.2')" class="px-3.5 py-2 rounded-xl ${strong ? 'bg-amber-600 hover:bg-amber-700' : 'bg-indigo-600 hover:bg-indigo-700'} text-white text-xs font-extrabold shadow transition">Use 0.2mm Nozzle</button>`;
        if (strong && p.suggested_height_for_04 && p.suggested_height_for_04 > p.height + 5) {
          btns += `<button type="button" onclick="applySuggestedHeight(${Math.round(p.suggested_height_for_04)})" class="px-3.5 py-2 rounded-xl bg-white hover:bg-slate-100 border border-amber-400 text-amber-900 text-xs font-extrabold transition">Scale to ${Math.round(p.suggested_height_for_04)}mm (0.4mm)</button>`;
        }
        actions.innerHTML = btns;
      } else if (currentNozzle === '0.2') {
        banner.className = 'rounded-2xl p-4 border-2 border-emerald-400 bg-emerald-50 text-emerald-950 transition-all';
        icon.innerText = '✅';
        title.innerText = '0.2mm Ultra-Fine Nozzle Active (Official Bambu Lab A1 Profile)';
        msg.innerText = `Using 0.22mm line width, ${p.est_layer_height}mm layer height, 2 mm³/s flow, thin walls ON, and gentle cooling slowdown. Expect ~${p.est_time_str} print time for razor-sharp facial/hand details.`;
        if (p.recommended_nozzle === '0.4') {
          actions.innerHTML = `<button type="button" onclick="selectNozzle('0.4')" class="px-3.5 py-2 rounded-xl bg-white hover:bg-slate-100 border border-emerald-500 text-emerald-900 text-xs font-extrabold transition">Switch to Faster 0.4mm</button>`;
        }
      } else {
        banner.className = 'rounded-2xl p-4 border-2 border-emerald-300 bg-emerald-50/70 text-emerald-950 transition-all';
        icon.innerText = '✅';
        title.innerText = '0.4mm Nozzle is Great for This Size';
        msg.innerText = p.nozzle_reason;
      }

      // Dynamic Warnings list (exclude duplicate main nozzle banner when already shown)
      const wbox = document.getElementById('warnings-box');
      const filtered = (p.warnings || []).filter(w =>
        !w.title.includes('0.2mm Nozzle Recommended') &&
        !w.title.includes('0.2mm Nozzle Optional') &&
        !w.title.includes('Bed Limit Exceeded') &&
        w.level !== 'ok'
      );
      if (filtered.length > 0) {
        wbox.classList.remove('hidden');
        wbox.innerHTML = filtered.map(w => {
          const cls = w.level === 'warn'
            ? 'bg-amber-50 border-amber-200 text-amber-900'
            : 'bg-sky-50 border-sky-200 text-sky-900';
          const emo = w.level === 'warn' ? '⚠️' : 'ℹ️';
          return `<div class="rounded-xl border px-3 py-2 text-[11px] font-medium ${cls}"><b>${emo} ${w.title}:</b> ${w.message}</div>`;
        }).join('');
      } else {
        wbox.classList.add('hidden');
        wbox.innerHTML = '';
      }

      // Support reason text
      document.getElementById('support-reason-text').innerText = p.support_reason;

      // Active Calibration Summary
      if (summary) {
        document.getElementById('live-summary-line1').innerText =
          `${summary.preset_name} • ${summary.layer_height}mm • ${summary.outer_wall_speed}mm/s outer • ${summary.wall_loops} walls • ${summary.nozzle_temp}°C/${summary.bed_temp}°C`;
        const supTxt = summary.enable_support
          ? `${summary.support_style} (Z=${summary.top_z_distance}mm, XY=${summary.xy_distance}mm)`
          : 'Disabled (self-supporting)';
        document.getElementById('live-summary-line2').innerText =
          `Support: ${supTxt} • Brim: ${summary.brim_type === 'outer_only' ? summary.brim_width + 'mm outer' : 'auto'} • Flow: ${summary.max_volumetric_speed} mm³/s`;
        const ironTxt = summary.ironing_type && summary.ironing_type !== 'no ironing'
          ? `${summary.ironing_type} (${summary.ironing_flow} flow, ${summary.ironing_spacing}mm spacing)`
          : 'Off';
        document.getElementById('live-summary-line-iron').innerText = `Ironing: ${ironTxt}`;
      }
    }

    async function downloadOptimized3MF() {
      const btn = document.getElementById('download-btn');
      btn.disabled = true;
      btn.innerText = "⏳ Packaging Official Bambu A1 3MF...";

      const mode = document.querySelector('input[name="mode"]:checked').value;
      const filament = document.querySelector('input[name="filament"]:checked').value;
      const supportMode = document.getElementById('support-mode-select').value;
      const ironingMode = document.getElementById('ironing-mode-select').value;
      const nozzleTemp = document.getElementById('nozzle-temp-input').value;
      const bedTemp = document.getElementById('bed-temp-input').value;
      const filamentColor = document.getElementById('filament-color-input').value;

      const formData = new FormData();
      formData.append('tmp_path', currentTmpPath);
      formData.append('original_name', originalFilename);
      formData.append('mode', mode);
      formData.append('scale', currentScale);
      formData.append('filament', filament);
      formData.append('nozzle', currentNozzle);
      formData.append('support_mode', supportMode);
      formData.append('ironing_mode', ironingMode);
      formData.append('nozzle_temp', nozzleTemp);
      formData.append('bed_temp', bedTemp);
      formData.append('filament_color', filamentColor);

      try {
        const res = await fetch('/api/optimize', { method: 'POST', body: formData });
        if (res.status === 401) {
          showLogin();
          throw new Error("Session expired. Please log in again.");
        }
        if (!res.ok) {
          throw new Error(await extractErrorMessage(res, 'Download failed'));
        }

        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        const scaleStr = Math.abs(currentScale - 1.0) > 1e-4 ? `_${Math.round(currentScale*100)}pct` : '';
        const nozTag = currentNozzle === '0.2' ? '_0.2mm' : '';
        const filTag = filament === 'pla_silk' ? '_PLASilk' : '';
        const ironTag = ironingMode !== 'no ironing' ? '_Ironed' : '';
        const base = originalFilename.substring(0, originalFilename.lastIndexOf('.')) || originalFilename;
        a.download = `${base}${scaleStr}${nozTag}${filTag}${ironTag}_BambuA1_Optimized.3mf`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.URL.revokeObjectURL(url);
      } catch (err) {
        alert('Error: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.innerText = "🚀 Generate & Download 1-Click Bambu 3MF";
      }
    }
  </script>
</body>
</html>
    """


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("web_app:app", host=host, port=port, reload=True)
