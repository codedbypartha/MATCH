import io
import json
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tifffile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image

app = FastAPI(title="TissueAlign Pro (OME-TIFF Full-Resolution)")

# Temporary workspace for active session files
WORKSPACE = Path(tempfile.gettempdir()) / "tissue_align_pro_sessions"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SESSIONS = {}

MAX_PREVIEW_DIM = 1600


def read_image_any(filepath: Path):
    """Reads .ome.tiff, .tif, .png, or .jpg and returns (array, metadata_dict)."""
    ext = filepath.suffix.lower()
    meta = {
        "filename": filepath.name,
        "width": 0,
        "height": 0,
        "channels": 1,
        "dtype": "uint8",
        "physical_size_x": None,
        "physical_size_y": None,
        "unit": "µm",
        "is_tiff": ext in [".tif", ".tiff"] or filepath.name.lower().endswith(".ome.tiff"),
    }

    if meta["is_tiff"]:
        with tifffile.TiffFile(filepath) as tif:
            # Extract OME-XML physical pixel size if present
            if tif.ome_metadata:
                import xml.etree.ElementTree as ET
                try:
                    root = ET.fromstring(tif.ome_metadata)
                    ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                    pixels = root.find(".//ome:Pixels", ns)
                    if pixels is None:
                        pixels = root.find(".//{*}Pixels")
                    if pixels is not None:
                        psx = pixels.attrib.get("PhysicalSizeX")
                        psy = pixels.attrib.get("PhysicalSizeY")
                        if psx:
                            meta["physical_size_x"] = float(psx)
                        if psy:
                            meta["physical_size_y"] = float(psy)
                        meta["unit"] = pixels.attrib.get("PhysicalSizeXUnit", "µm")
                except Exception:
                    pass

            arr = tif.asarray()
            # Handle multi-dimensional OME arrays (e.g., C, Y, X or Z, C, Y, X)
            if arr.ndim == 2:
                h, w = arr.shape
                meta.update({"height": h, "width": w, "channels": 1, "dtype": str(arr.dtype)})
            elif arr.ndim == 3:
                # Guess whether CYX or YXC
                if arr.shape[0] <= 16 and arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
                    c, h, w = arr.shape
                    meta.update({"height": h, "width": w, "channels": c, "dtype": str(arr.dtype), "axes": "CYX"})
                else:
                    h, w, c = arr.shape
                    meta.update({"height": h, "width": w, "channels": c, "dtype": str(arr.dtype), "axes": "YXC"})
            elif arr.ndim == 4:
                # Take first Z/T slice for 2D registration
                arr = arr[0]
                if arr.shape[0] <= 16 and arr.shape[0] < arr.shape[1]:
                    c, h, w = arr.shape
                    meta.update({"height": h, "width": w, "channels": c, "dtype": str(arr.dtype), "axes": "CYX"})
                else:
                    h, w, c = arr.shape
                    meta.update({"height": h, "width": w, "channels": c, "dtype": str(arr.dtype), "axes": "YXC"})
            return arr, meta
    else:
        img = Image.open(filepath)
        arr = np.array(img)
        h, w = arr.shape[:2]
        c = 1 if arr.ndim == 2 else arr.shape[2]
        meta.update({"height": h, "width": w, "channels": c, "dtype": str(arr.dtype), "axes": "YXC" if arr.ndim == 3 else "YX"})
        return arr, meta


def make_preview_png(arr: np.ndarray, axes: str = "YXC") -> tuple[bytes, float]:
    """Creates a normalized 8-bit RGB/Gray PNG preview and returns (png_bytes, scale_factor)."""
    if arr.ndim == 3 and axes == "CYX":
        # Convert multi-channel fluorescence to a clean max-projection grayscale preview
        # or take first 3 channels as RGB
        if arr.shape[0] >= 3:
            rgb = np.stack([arr[0], arr[1], arr[2]], axis=-1)
        else:
            rgb = np.max(arr, axis=0)
    else:
        rgb = arr

    # Robust 1-99.5% contrast normalization for 16-bit / float images
    if rgb.dtype != np.uint8:
        rgb_f = rgb.astype(np.float32)
        p_low, p_high = np.percentile(rgb_f, (1, 99.5))
        if p_high > p_low:
            rgb_f = np.clip((rgb_f - p_low) / (p_high - p_low) * 255.0, 0, 255)
        else:
            rgb_f = np.zeros_like(rgb_f)
        rgb = rgb_f.astype(np.uint8)

    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_PREVIEW_DIM / max(h, w))
    if scale < 1.0:
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), scale


def compute_fullres_affine(
    base_w: int,
    base_h: int,
    top_w: int,
    top_h: int,
    preview_scale_base: float,
    preview_scale_top: float,
    angle_deg: float,
    scale_x: float,
    scale_y: float,
    tx_preview: float,
    ty_preview: float,
) -> np.ndarray:
    """
    Computes the exact 2x3 affine matrix mapping raw FULL-RES top image pixels
    to FULL-RES base image pixels.
    """
    # Convert preview translation to full-resolution base pixel units
    tx_full = tx_preview / preview_scale_base
    ty_full = ty_preview / preview_scale_base

    # Centers of full-res images
    cx_top, cy_top = top_w / 2.0, top_h / 2.0
    cx_base, cy_base = base_w / 2.0, base_h / 2.0

    # Relative scale ratio between previewed representations -> full-res
    # In the UI, scale_x/scale_y was applied relative to previewed sizes
    sx_full = scale_x * (preview_scale_top / preview_scale_base)
    sy_full = scale_y * (preview_scale_top / preview_scale_base)

    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    # M = T(base_center + t) * R(angle) * S(sx, sy) * T(-top_center)
    a = cos_a * sx_full
    b = -sin_a * sy_full
    c = sin_a * sx_full
    d = cos_a * sy_full

    m02 = (cx_base + tx_full) - (a * cx_top + b * cy_top)
    m12 = (cy_base + ty_full) - (c * cx_top + d * cy_top)

    return np.array([[a, b, m02], [c, d, m12]], dtype=np.float64)


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h3>index.html not found next to app.py</h3>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/upload/{role}")
async def upload_image(role: str, file: UploadFile = File(...), session_id: Optional[str] = Form(None)):
    if role not in ("base", "top"):
        raise HTTPException(400, "Role must be 'base' or 'top'")

    if not session_id or session_id not in SESSIONS:
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = {}

    sess_dir = WORKSPACE / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    save_path = sess_dir / f"{role}_{file.filename}"

    with open(save_path, "wb") as f:
        while chunk := await file.read(1024 * 1024 * 4):
            f.write(chunk)

    arr, meta = read_image_any(save_path)
    preview_bytes, preview_scale = make_preview_png(arr, meta.get("axes", "YXC"))
    preview_path = sess_dir / f"{role}_preview.png"
    preview_path.write_bytes(preview_bytes)

    SESSIONS[session_id][role] = {
        "path": str(save_path),
        "preview_path": str(preview_path),
        "preview_scale": preview_scale,
        "meta": meta,
    }

    return {
        "session_id": session_id,
        "role": role,
        "meta": meta,
        "preview_scale": preview_scale,
        "preview_url": f"/api/preview/{session_id}/{role}",
    }


@app.get("/api/preview/{session_id}/{role}")
def get_preview(session_id: str, role: str):
    if session_id not in SESSIONS or role not in SESSIONS[session_id]:
        raise HTTPException(404, "Preview not found")
    return FileResponse(SESSIONS[session_id][role]["preview_path"], media_type="image/png")


@app.post("/api/export")
async def export_fullres(
    session_id: str = Form(...),
    angle_deg: float = Form(...),
    scale_x: float = Form(...),
    scale_y: float = Form(...),
    tx_preview: float = Form(...),
    ty_preview: float = Form(...),
    opacity: float = Form(0.6),
    export_type: str = Form(...),  # 'matrix' | 'registered_tif' | 'overlay_png'
):
    if session_id not in SESSIONS or "base" not in SESSIONS[session_id] or "top" not in SESSIONS[session_id]:
        raise HTTPException(400, "Both base and top images must be uploaded first.")

    base_info = SESSIONS[session_id]["base"]
    top_info = SESSIONS[session_id]["top"]
    bm, tm = base_info["meta"], top_info["meta"]

    M = compute_fullres_affine(
        bm["width"], bm["height"],
        tm["width"], tm["height"],
        base_info["preview_scale"],
        top_info["preview_scale"],
        angle_deg, scale_x, scale_y, tx_preview, ty_preview,
    )

    matrix_3x3 = [
        [float(M[0, 0]), float(M[0, 1]), float(M[0, 2])],
        [float(M[1, 0]), float(M[1, 1]), float(M[1, 2])],
        [0.0, 0.0, 1.0],
    ]

    if export_type == "matrix":
        payload = {
            "tool": "TissueAlign Pro (Full-Resolution OME-TIFF)",
            "base_image": bm["filename"],
            "base_dimensions": [bm["width"], bm["height"]],
            "base_physical_size": [bm["physical_size_x"], bm["physical_size_y"], bm["unit"]],
            "top_image": tm["filename"],
            "top_dimensions": [tm["width"], tm["height"]],
            "top_physical_size": [tm["physical_size_x"], tm["physical_size_y"], tm["unit"]],
            "parameters": {
                "rotation_deg": angle_deg,
                "scale_x_preview": scale_x,
                "scale_y_preview": scale_y,
                "tx_preview": tx_preview,
                "ty_preview": ty_preview,
            },
            "affine_matrix_3x3": matrix_3x3,
            "qupath_groovy_snippet": f"""// Paste into QuPath Script Editor to apply this exact transform to your raw top image
import qupath.lib.images.servers.TransformedServerBuilder
def server = getCurrentServer()
def transform = new java.awt.geom.AffineTransform({M[0,0]:.8f}, {M[1,0]:.8f}, {M[0,1]:.8f}, {M[1,1]:.8f}, {M[0,2]:.4f}, {M[1,2]:.4f})
def warped = new TransformedServerBuilder(server).affineTransform(transform).build()
print("Affine transform applied: " + transform)""",
        }
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="tissuealign_qupath_matrix.json"'},
        )

    sess_dir = WORKSPACE / session_id
    out_w, out_h = bm["width"], bm["height"]

    if export_type == "registered_tif":
        top_arr, _ = read_image_any(Path(top_info["path"]))
        axes = tm.get("axes", "YXC")

        if top_arr.ndim == 2:
            warped = cv2.warpAffine(top_arr, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)
        elif top_arr.ndim == 3 and axes == "CYX":
            warped_channels = [
                cv2.warpAffine(top_arr[c], M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)
                for c in range(top_arr.shape[0])
            ]
            warped = np.stack(warped_channels, axis=0)
        else:
            warped = cv2.warpAffine(top_arr, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)

        out_path = sess_dir / f"registered_fullres_{Path(tm['filename']).stem}.ome.tiff"
        metadata = {"axes": axes if top_arr.ndim == 3 else "YX"}
        if bm["physical_size_x"] and bm["physical_size_y"]:
            metadata["PhysicalSizeX"] = bm["physical_size_x"]
            metadata["PhysicalSizeXUnit"] = bm["unit"]
            metadata["PhysicalSizeY"] = bm["physical_size_y"]
            metadata["PhysicalSizeYUnit"] = bm["unit"]

        tifffile.imwrite(
            out_path,
            warped,
            ome=True,
            metadata=metadata,
            compression="zlib",
        )
        return FileResponse(
            out_path,
            media_type="image/tiff",
            filename=out_path.name,
        )

    if export_type == "overlay_png":
        base_prev = np.array(Image.open(base_info["preview_path"]).convert("RGB"))
        top_prev = np.array(Image.open(top_info["preview_path"]).convert("RGB"))
        ph, pw = base_prev.shape[:2]

        cx_t, cy_t = top_prev.shape[1] / 2.0, top_prev.shape[0] / 2.0
        cx_b, cy_b = pw / 2.0, ph / 2.0
        rad = math.radians(angle_deg)
        a, b = math.cos(rad) * scale_x, -math.sin(rad) * scale_y
        c, d = math.sin(rad) * scale_x, math.cos(rad) * scale_y
        M_prev = np.array([
            [a, b, (cx_b + tx_preview) - (a * cx_t + b * cy_t)],
            [c, d, (cy_b + ty_preview) - (c * cx_t + d * cy_t)],
        ], dtype=np.float64)

        warped_top = cv2.warpAffine(top_prev, M_prev, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)
        blended = cv2.addWeighted(base_prev, 1.0, warped_top, opacity, 0)
        out_path = sess_dir / "overlapped_preview.png"
        Image.fromarray(blended).save(out_path, format="PNG")
        return FileResponse(out_path, media_type="image/png", filename="overlapped_preview.png")

    raise HTTPException(400, f"Unknown export_type: {export_type}")
