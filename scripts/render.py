#!/usr/bin/env python3
"""Alphabet Tears (v19) offline physics & audio video renderer.

Self-contained in-app renderer using only Python stdlib, Pillow, NumPy,
optional OpenCV (guarded), and ffmpeg (argv pipe, shell=False).
Output: 720x960 @ 30fps, 351 frames (11.70s) H.264 MP4 + AAC synth BGM + 2x3 QA contact sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

CANVAS_W = 720
CANVAS_H = 960
FPS = 30
TOTAL_FRAMES = 351
DURATION_SEC = TOTAL_FRAMES / FPS

CUT2_FRAME = 137  # 4.567s
CUT3_FRAME = 229  # 7.633s

SKILL_ROOT = Path(__file__).resolve().parent.parent
FONT_LATIN = SKILL_ROOT / "assets" / "fonts" / "Inter-SemiBold.ttf"
FONT_CJK = SKILL_ROOT / "assets" / "fonts" / "ZCOOLKuaiLe-Regular.ttf"


class RenderError(Exception):
    def __init__(self, code: str, message: str, remedy: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}


def emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def resolve_input_path(raw: str, field: str) -> Path:
    if not raw or not isinstance(raw, str):
        raise RenderError(
            "MISSING_INPUT",
            f"Missing required path for '{field}'.",
            f"Provide a valid workspace-relative path for '{field}'.",
            {"field": field},
        )
    if "://" in raw:
        raise RenderError(
            "REMOTE_URL_FORBIDDEN",
            f"Remote URL is not allowed for '{field}'.",
            "Place the local file inside the sandbox workspace and pass its relative path.",
            {"field": field},
        )
    p = Path(raw)
    if not p.is_file():
        raise RenderError(
            "FILE_NOT_FOUND",
            f"File not found for '{field}': {raw}",
            "Verify the file was uploaded into the workspace and pass the exact relative path.",
            {"field": field, "path": raw},
        )
    return p


def cover_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int, focus: tuple[float, float]) -> tuple[int, int, int, int]:
    src_ar = src_w / max(1, src_h)
    dst_ar = dst_w / max(1, dst_h)
    fx, fy = float(np.clip(focus[0], 0.0, 1.0)), float(np.clip(focus[1], 0.0, 1.0))
    if src_ar > dst_ar:
        crop_h = src_h
        crop_w = int(round(src_h * dst_ar))
        cx = int(round(fx * src_w))
        x0 = max(0, min(src_w - crop_w, cx - crop_w // 2))
        y0 = 0
    else:
        crop_w = src_w
        crop_h = int(round(src_w / dst_ar))
        cy = int(round(fy * src_h))
        y0 = max(0, min(src_h - crop_h, cy - crop_h // 2))
        x0 = 0
    return (x0, y0, x0 + crop_w, y0 + crop_h)


def estimate_eyes_on_canvas(img_rgb: Image.Image) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Estimate left & right eye coordinates on 720x960 canvas via optional cv2 Haar + NumPy skin symmetry."""
    W, H = img_rgb.size
    arr = np.asarray(img_rgb, dtype=np.uint8)

    # Tier 1: Optional OpenCV Haar face + eye detector
    if cv2 is not None:
        try:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            haar_dir = getattr(cv2.data, "haarcascades", "")
            face_boxes: list[tuple[int, int, int, int]] = []
            for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
                cpath = Path(haar_dir) / cname
                if cpath.is_file():
                    clf = cv2.CascadeClassifier(str(cpath))
                    det = clf.detectMultiScale(gray_eq, scaleFactor=1.08, minNeighbors=5, minSize=(int(W * 0.24), int(W * 0.24)))
                    if len(det) > 0:
                        face_boxes.extend([(int(x), int(y), int(w), int(h)) for (x, y, w, h) in det])
                        break

            if face_boxes:
                # Filter out false-positive boxes in lower chest/collar or non-skin areas
                valid_faces: list[tuple[int, int, int, int]] = []
                for (fx, fy, fw, fh) in face_boxes:
                    fcy = fy + 0.5 * fh
                    if not (0.14 * H <= fcy <= 0.66 * H):
                        continue
                    patch = arr[max(0, fy) : min(H, fy + fh), max(0, fx) : min(W, fx + fw)].astype(np.float32) / 255.0
                    if patch.size == 0:
                        continue
                    pr, pg, pb = patch[..., 0], patch[..., 1], patch[..., 2]
                    pl = 0.299 * pr + 0.587 * pg + 0.114 * pb
                    pcb = 0.5 - 0.168736 * pr - 0.331264 * pg + 0.5 * pb
                    pcr = 0.5 + 0.5 * pr - 0.418688 * pg - 0.081312 * pb
                    skin_r = float(((pcb >= 0.33) & (pcb <= 0.49) & (pcr >= 0.52) & (pcr <= 0.69) & (pl > 0.16)).mean())
                    if skin_r >= 0.22:
                        valid_faces.append((fx, fy, fw, fh))
                face_boxes = valid_faces

            if face_boxes:
                # Pick largest central face
                face_boxes.sort(key=lambda b: b[2] * b[3] * (1.0 - 0.5 * abs((b[0] + b[2] * 0.5) / W - 0.5)), reverse=True)
                fx, fy, fw, fh = face_boxes[0]
                roi = gray_eq[fy : fy + int(fh * 0.62), fx : fx + fw]
                eye_cands: list[tuple[float, float, float]] = []
                for ename in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml"):
                    epath = Path(haar_dir) / ename
                    if epath.is_file():
                        eclf = cv2.CascadeClassifier(str(epath))
                        edet = eclf.detectMultiScale(roi, scaleFactor=1.06, minNeighbors=3, minSize=(int(fw * 0.10), int(fw * 0.08)))
                        for (ex, ey, ew, eh) in edet:
                            ecx = fx + ex + ew * 0.5
                            ecy = fy + ey + eh * 0.5
                            if fy + fh * 0.18 <= ecy <= fy + fh * 0.56:
                                eye_cands.append((ecx, ecy, ew * eh))
                        if len(eye_cands) >= 2:
                            break

                # Find best left/right pair
                best_pair = None
                best_score = -1e9
                for i in range(len(eye_cands)):
                    for j in range(i + 1, len(eye_cands)):
                        e1, e2 = eye_cands[i], eye_cands[j]
                        if e1[0] > e2[0]:
                            e1, e2 = e2, e1
                        dx = e2[0] - e1[0]
                        dy = abs(e2[1] - e1[1])
                        if 0.24 * fw <= dx <= 0.62 * fw and dy <= 0.22 * fh:
                            mid_err = abs(0.5 * (e1[0] + e2[0]) - (fx + 0.5 * fw)) / max(1.0, fw)
                            score = (e1[2] + e2[2]) - 4000.0 * mid_err - 2000.0 * (dy / max(1.0, fh))
                            if score > best_score:
                                best_score = score
                                best_pair = ((e1[0], e1[1] + fh * 0.045), (e2[0], e2[1] + fh * 0.045))
                if best_pair is not None:
                    return best_pair[0], best_pair[1], "cv2_face_eyes"

                # Face detected cleanly; place tear ducts at anatomical lower-eye position
                lx = fx + 0.31 * fw
                rx = fx + 0.69 * fw
                ly = fy + 0.42 * fh
                ry = fy + 0.42 * fh
                return (lx, ly), (rx, ry), "cv2_face_anatomical"
        except Exception:
            pass

    # Tier 2: Pure-NumPy YCbCr upper-face skin region + dark eye-socket bilateral symmetry estimator
    small = img_rgb.resize((180, 240), Image.Resampling.BILINEAR)
    s_arr = np.asarray(small, dtype=np.float32) / 255.0
    R, G, B = s_arr[..., 0], s_arr[..., 1], s_arr[..., 2]
    luma = 0.299 * R + 0.587 * G + 0.114 * B
    cb = 0.5 - 0.168736 * R - 0.331264 * G + 0.5 * B
    cr = 0.5 + 0.5 * R - 0.418688 * G - 0.081312 * B
    skin = ((cb >= 0.34) & (cb <= 0.48) & (cr >= 0.52) & (cr <= 0.68) & (luma > 0.20)).astype(np.float32)
    # Focus on upper-central face area (y in 10%..56%, excluding hands/chest lower down)
    yy, xx = np.mgrid[0:240, 0:180].astype(np.float32)
    roi_prior = np.exp(-(((xx / 180.0 - 0.52) / 0.25) ** 2 + ((yy / 240.0 - 0.30) / 0.16) ** 2)) * (yy < 135)
    w_skin = skin * roi_prior
    if float(w_skin.sum()) > 80.0:
        cx_s = float((w_skin * xx).sum() / w_skin.sum())
        cy_s = float((w_skin * yy).sum() / w_skin.sum())
        sx_s = float(np.sqrt(((w_skin * (xx - cx_s) ** 2).sum()) / w_skin.sum()))
        sy_s = float(np.sqrt(((w_skin * (yy - cy_s) ** 2).sum()) / w_skin.sum()))
        half_sep = float(np.clip(0.62 * sx_s, 15.0, 32.0))
        y_lo, y_hi = max(22, int(cy_s - 1.15 * sy_s)), min(135, int(cy_s + 0.12 * sy_s))
        best_y = float(np.clip(cy_s - 0.35 * sy_s, 28.0, 130.0))
        best_dark = 1e9
        x_l = int(np.clip(cx_s - half_sep, 12, 168))
        x_r = int(np.clip(cx_s + half_sep, 12, 168))
        for yr in range(y_lo, y_hi + 1):
            val = float(
                luma[max(0, yr - 1) : min(240, yr + 2), max(0, x_l - 4) : min(180, x_l + 5)].mean()
                + luma[max(0, yr - 1) : min(240, yr + 2), max(0, x_r - 4) : min(180, x_r + 5)].mean()
            )
            if val < best_dark:
                best_dark = val
                best_y = float(yr)
        scale_x = W / 180.0
        scale_y = H / 240.0
        lx = float(np.clip((cx_s - half_sep) * scale_x, 0.22 * W, 0.49 * W))
        rx = float(np.clip((cx_s + half_sep) * scale_x, 0.51 * W, 0.78 * W))
        ey = float(np.clip((best_y + 2.5) * scale_y, 0.18 * H, 0.56 * H))
        return (lx, ey), (rx, ey), "numpy_skin_symmetry"

    return (W * 0.415, H * 0.435), (W * 0.585, H * 0.435), "portrait_default"


def map_user_eyes_to_canvas(
    eyes_spec: list[float],
    src_size: tuple[int, int],
    crop: tuple[int, int, int, int],
) -> tuple[tuple[float, float], tuple[float, float]]:
    sw, sh = src_size
    lx, ly, rx, ry = [float(v) for v in eyes_spec[:4]]
    if max(abs(lx), abs(ly), abs(rx), abs(ry)) <= 1.5:
        lx, rx = lx * sw, rx * sw
        ly, ry = ly * sh, ry * sh
    x0, y0, x1, y1 = crop
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    clx = (lx - x0) / cw * CANVAS_W
    cly = (ly - y0) / ch * CANVAS_H
    crx = (rx - x0) / cw * CANVAS_W
    cry = (ry - y0) / ch * CANVAS_H
    if clx > crx:
        clx, cly, crx, cry = crx, cry, clx, cly
    return (float(np.clip(clx, 40, CANVAS_W - 40)), float(np.clip(cly, 60, CANVAS_H - 120))), (
        float(np.clip(crx, 40, CANVAS_W - 40)),
        float(np.clip(cry, 60, CANVAS_H - 120)),
    )


def apply_moody_warm_grade(img_rgb: Image.Image) -> Image.Image:
    """Dark moody warm-toned portrait look inspired by v19."""
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    # Slight S-curve contrast + warm shadow-rich grade
    arr = np.power(np.clip(arr, 0.0, 1.0), 1.12)
    arr[..., 0] = np.clip(arr[..., 0] * 0.94 + 0.012, 0.0, 1.0)
    arr[..., 1] = np.clip(arr[..., 1] * 0.89 + 0.006, 0.0, 1.0)
    arr[..., 2] = np.clip(arr[..., 2] * 0.84, 0.0, 1.0)

    # Radial dark moody vignette (keeps face luminous, deepens edges & bottom for crisp white letters)
    H, W, _ = arr.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = (xx / W - 0.5) * 2.0
    yn = (yy / H - 0.44) * 2.0
    rad = np.sqrt(xn * xn * 0.95 + yn * yn * 0.85)
    vig = np.clip(1.0 - np.clip((rad - 0.45) / 0.95, 0.0, 1.0) ** 1.7 * 0.62, 0.28, 1.0)
    # Extra gentle bottom darkening so white letter pile sparkles cleanly
    bot = np.clip(1.0 - np.clip((yy / H - 0.72) / 0.28, 0.0, 1.0) * 0.34, 0.62, 1.0)
    arr *= (vig * bot)[..., None]
    return Image.fromarray(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8), mode="RGB")


def transform_frame_and_eyes(
    base_img: Image.Image,
    eyes: tuple[tuple[float, float], tuple[float, float]],
    scale: float,
    angle_deg: float,
    tx: float,
    ty: float,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Apply exact similarity transform to both photo and eye emitter coordinates."""
    cx, cy = CANVAS_W * 0.5, CANVAS_H * 0.5
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    # PIL affine maps dst (x', y') -> src (x, y)
    # Forward: p' = center + (tx, ty) + scale * R(angle) * (p - center)
    # Inverse: p = center + (1/scale) * R(-angle) * (p' - center - (tx, ty))
    inv_s = 1.0 / max(1e-4, scale)
    a = inv_s * cos_a
    b = inv_s * sin_a
    d = -inv_s * sin_a
    e = inv_s * cos_a
    px = cx + tx
    py = cy + ty
    c = cx - a * px - b * py
    f = cy - d * px - e * py

    warped = base_img.transform(
        (CANVAS_W, CANVAS_H),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(12, 11, 11),
    )

    def fwd(pt: tuple[float, float]) -> tuple[float, float]:
        dx, dy = pt[0] - cx, pt[1] - cy
        nx = cx + tx + scale * (cos_a * dx - sin_a * dy)
        ny = cy + ty + scale * (sin_a * dx + cos_a * dy)
        return (nx, ny)

    return np.asarray(warped, dtype=np.float32) / 255.0, fwd(eyes[0]), fwd(eyes[1])


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3000 <= code <= 0x303F) or (0xFF00 <= code <= 0xFFEF)


class GlyphCache:
    """Pre-rasterizes crisp luminous warm-white (#fffdf9) glowing glyphs at quantized angles."""

    def __init__(self) -> None:
        self._base: dict[tuple[str, int], Image.Image] = {}
        self._rot: dict[tuple[str, int, int], np.ndarray] = {}
        self.all_ok = True

    def _get_base(self, ch: str, size: int) -> Image.Image:
        key = (ch, size)
        if key in self._base:
            return self._base[key]
        ss = 2
        font_path = FONT_CJK if is_cjk(ch) else FONT_LATIN
        font = ImageFont.truetype(str(font_path), size * ss)
        dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        bbox = dummy.textbbox((0, 0), ch, font=font)
        gw = max(1, bbox[2] - bbox[0])
        gh = max(1, bbox[3] - bbox[1])
        if gw <= 2 or gh <= 2:
            font = ImageFont.truetype(str(FONT_CJK), size * ss)
            bbox = dummy.textbbox((0, 0), ch, font=font)
            gw = max(1, bbox[2] - bbox[0])
            gh = max(1, bbox[3] - bbox[1])
            if gw <= 2 or gh <= 2:
                self.all_ok = False
        pad = 12
        side = max(gw, gh) + pad * 2
        glow = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        ox = (side - gw) // 2 - bbox[0]
        oy = (side - gh) // 2 - bbox[1]
        gd.text((ox, oy), ch, font=font, fill=(255, 253, 249, 130))
        glow = glow.filter(ImageFilter.GaussianBlur(3.2))

        crisp = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        cd = ImageDraw.Draw(crisp)
        cd.text((ox, oy), ch, font=font, fill=(255, 253, 249, 255))
        comp = Image.alpha_composite(glow, crisp)
        out_side = max(10, int(round(side / ss)))
        res = comp.resize((out_side, out_side), Image.Resampling.LANCZOS)
        self._base[key] = res
        return res

    def get(self, ch: str, size: int, angle_deg: float) -> np.ndarray:
        q_ang = int(round(angle_deg / 6.0) * 6) % 360
        key = (ch, size, q_ang)
        if key not in self._rot:
            base = self._get_base(ch, size)
            if q_ang == 0:
                rot = base
            else:
                rot = base.rotate(-q_ang, resample=Image.Resampling.BICUBIC, expand=True)
            self._rot[key] = np.asarray(rot, dtype=np.float32) / 255.0
        return self._rot[key]


def make_crystal_teardrop_sprite(size_px: int) -> np.ndarray:
    """Render translucent cyan-blue crystal teardrop (#cafcff / #31d2ff / #0085df) with specular glint."""
    ss = 4
    w = size_px * ss
    h = int(round(size_px * 1.48 * ss))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / (w - 1.0) - 0.5) * 2.0
    yn = yy / (h - 1.0)  # 0 at tip, 1 at rounded bottom

    # Parametric teardrop half-width: sharp tip at y=0.06, full round bulb near y=0.68..0.94
    t = np.clip((yn - 0.06) / 0.88, 0.0, 1.0)
    # Classic pear/teardrop profile
    half_w = np.where(
        (yn >= 0.06) & (yn <= 0.94),
        np.power(t, 0.88) * np.sqrt(np.clip(1.0 - np.power(np.clip((t - 0.32) / 0.68, 0.0, 1.0), 2.1), 0.0, 1.0)) * 1.04,
        0.0,
    )
    # Normalize bulb radius
    dist = np.abs(xn) / np.maximum(half_w, 1e-4)
    inside = (half_w > 0.005) & (dist <= 1.0)
    edge_soft = np.clip((1.0 - dist) * 14.0, 0.0, 1.0) * (half_w > 0.005)

    # Radial shading inside the crystal drop
    cx_h, cy_h = -0.22, 0.64
    r_inner = np.sqrt(((xn - cx_h) / 0.85) ** 2 + ((yn - cy_h) / 0.42) ** 2)
    # 3-stop crystal gradient: #cafcff (inner caustic) -> #31d2ff (body) -> #0085df (outer rim)
    c0 = np.array([202, 252, 255], dtype=np.float32) / 255.0
    c1 = np.array([49, 210, 255], dtype=np.float32) / 255.0
    c2 = np.array([0, 133, 223], dtype=np.float32) / 255.0

    k1 = np.clip(r_inner / 0.65, 0.0, 1.0)[..., None]
    k2 = np.clip((r_inner - 0.55) / 0.55, 0.0, 1.0)[..., None]
    col = c0 * (1.0 - k1) + c1 * k1
    col = col * (1.0 - k2) + c2 * k2

    # Crisp specular highlight upper-left + bottom caustic bounce
    spec1 = np.exp(-(((xn + 0.28) / 0.22) ** 2 + ((yn - 0.54) / 0.14) ** 2))
    caustic = np.exp(-(((xn - 0.12) / 0.34) ** 2 + ((yn - 0.80) / 0.10) ** 2)) * 0.55
    col = np.clip(col + (spec1 * 0.85 + caustic)[..., None], 0.0, 1.0)

    # Translucent center, denser glowing rim
    alpha = edge_soft * np.clip(0.68 + 0.28 * np.clip(dist, 0.0, 1.0) + spec1 * 0.25, 0.0, 0.96)
    rgba = np.concatenate([col, alpha[..., None]], axis=-1)
    img = Image.fromarray(np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8), mode="RGBA")

    # Add soft cyan outer glow
    pad = 10 * ss
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    glow_tint = Image.fromarray(
        np.clip(
            np.rint(
                np.concatenate(
                    [
                        np.broadcast_to(np.array([49, 210, 255], dtype=np.float32) / 255.0, (h, w, 3)),
                        (alpha * 0.55)[..., None],
                    ],
                    axis=-1,
                )
                * 255.0
            ),
            0,
            255,
        ).astype(np.uint8),
        mode="RGBA",
    )
    glow_layer.paste(glow_tint, (pad, pad))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(6.0))
    canvas.paste(img, (pad, pad))
    comp = Image.alpha_composite(glow_layer, canvas)
    final = comp.resize((max(8, comp.width // ss), max(8, comp.height // ss)), Image.Resampling.LANCZOS)
    return np.asarray(final, dtype=np.float32) / 255.0


def make_glint_sprite(size_px: int = 24) -> np.ndarray:
    """Warm golden 4-point sparkle glint (#ffe28f) for eye corners."""
    ss = 3
    s = size_px * ss
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    xn = (xx / (s - 1.0) - 0.5) * 2.0
    yn = (yy / (s - 1.0) - 0.5) * 2.0
    r = np.sqrt(xn * xn + yn * yn)
    core = np.exp(-((r / 0.20) ** 2))
    ray_h = np.exp(-((yn / 0.065) ** 2 + (xn / 0.85) ** 2))
    ray_v = np.exp(-((xn / 0.065) ** 2 + (yn / 0.85) ** 2))
    intensity = np.clip(core * 1.15 + (ray_h + ray_v) * 0.85, 0.0, 1.0)
    c_warm = np.array([255, 226, 143], dtype=np.float32) / 255.0
    c_white = np.array([255, 253, 246], dtype=np.float32) / 255.0
    col = c_warm * (1.0 - core[..., None]) + c_white * core[..., None]
    rgba = np.concatenate([col, intensity[..., None]], axis=-1)
    img = Image.fromarray(np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
    return np.asarray(img.resize((size_px, size_px), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def composite_sprite(canvas_f: np.ndarray, sprite: np.ndarray, cx: float, cy: float, opacity: float = 1.0, additive: bool = False) -> None:
    if opacity <= 0.002:
        return
    sh, sw, _ = sprite.shape
    H, W, _ = canvas_f.shape
    x0 = int(round(cx - sw * 0.5))
    y0 = int(round(cy - sh * 0.5))
    x1, y1 = x0 + sw, y0 + sh
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    sub = sprite[sy0:sy1, sx0:sx1]
    a = sub[..., 3:4] * opacity
    if additive:
        canvas_f[cy0:cy1, cx0:cx1] = np.clip(canvas_f[cy0:cy1, cx0:cx1] + sub[..., :3] * a, 0.0, 1.0)
    else:
        canvas_f[cy0:cy1, cx0:cx1] = sub[..., :3] * a + canvas_f[cy0:cy1, cx0:cx1] * (1.0 - a)


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "r", "angle", "omega", "ch", "font_size", "alpha")

    def __init__(self, x: float, y: float, vx: float, vy: float, r: float, angle: float, omega: float, ch: str, font_size: int):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.r = r
        self.angle = angle
        self.omega = omega
        self.ch = ch
        self.font_size = font_size
        self.alpha = 1.0


class LetterPhysicsWorld:
    """Deterministic 60Hz sub-stepped rigid-circle physics with spatial grid collisions."""

    def __init__(self, gravity: float, floor_enabled: bool, rng: random.Random):
        self.gravity = gravity
        self.floor_enabled = floor_enabled
        self.floor_y = 958.0
        self.restitution = 0.29
        self.rng = rng
        self.particles: list[Particle] = []

    def spawn(self, x: float, y: float, ch: str, font_size: int) -> None:
        r = 7.4 if font_size >= 27 else 6.0
        vx = self.rng.uniform(-12.0, 12.0)
        vy = self.rng.uniform(130.0, 172.0)
        angle = self.rng.uniform(-14.0, 14.0)
        omega = self.rng.uniform(-45.0, 45.0)
        self.particles.append(Particle(x, y, vx, vy, r, angle, omega, ch, font_size))

    def prefill_bottom_pile(self, chars: list[str], columns: int = 32, rows: int = 6) -> None:
        """Pre-fill bottom 32-column delicate organic alphabet carpet for Cut 1 frame 0."""
        if not chars:
            return
        idx = 0
        col_w = (CANVAS_W - 20.0) / max(1, columns)
        for row in range(rows):
            for col in range(columns):
                wave = 1.0 + 0.35 * math.sin(col * 0.42 + 0.7) + 0.25 * math.cos(col * 0.85)
                if row > int(3.0 * wave + self.rng.uniform(-0.5, 1.3)):
                    continue
                x = 10.0 + (col + 0.5) * col_w + self.rng.uniform(-3.5, 3.5)
                y = self.floor_y - 8.0 - row * 12.5 + self.rng.uniform(-2.5, 2.5)
                ch = chars[idx % len(chars)]
                idx += 1
                p = Particle(
                    x=float(np.clip(x, 10.0, CANVAS_W - 10.0)),
                    y=float(np.clip(y, 790.0, self.floor_y - 7.0)),
                    vx=0.0,
                    vy=0.0,
                    r=7.0,
                    angle=self.rng.uniform(-28.0, 28.0),
                    omega=0.0,
                    ch=ch,
                    font_size=23,
                )
                self.particles.append(p)
        for _ in range(18):
            self.step(1.0 / 60.0)

    def step(self, dt: float) -> None:
        g = self.gravity
        floor_y = self.floor_y
        rest = self.restitution
        alive: list[Particle] = []

        for p in self.particles:
            p.vy += g * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.angle += p.omega * dt

            if self.floor_enabled:
                if p.x < p.r + 2.0:
                    p.x = p.r + 2.0
                    p.vx = abs(p.vx) * 0.35
                elif p.x > CANVAS_W - p.r - 2.0:
                    p.x = CANVAS_W - p.r - 2.0
                    p.vx = -abs(p.vx) * 0.35

                if p.y > floor_y - p.r:
                    p.y = floor_y - p.r
                    if abs(p.vy) > 22.0:
                        p.vy = -p.vy * rest
                        p.vx += self.rng.uniform(-18.0, 18.0)
                    else:
                        p.vy = 0.0
                    p.vx *= 0.84
                    p.omega *= 0.72
                alive.append(p)
            else:
                if p.y < CANVAS_H + 36.0:
                    alive.append(p)

        self.particles = alive

        # Spatial-grid collisions only in stacking cuts and for y >= 575 (matching v19 spec)
        if not self.floor_enabled or len(self.particles) < 2:
            return

        cell_size = 24.0
        for _ in range(2):
            grid: dict[tuple[int, int], list[int]] = {}
            active_indices: list[int] = []
            for idx, p in enumerate(self.particles):
                if p.y >= 575.0:
                    active_indices.append(idx)
                    gx = int(p.x // cell_size)
                    gy = int(p.y // cell_size)
                    grid.setdefault((gx, gy), []).append(idx)

            for idx in active_indices:
                p = self.particles[idx]
                gx = int(p.x // cell_size)
                gy = int(p.y // cell_size)
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        bucket = grid.get((gx + ox, gy + oy))
                        if not bucket:
                            continue
                        for j in bucket:
                            if j <= idx:
                                continue
                            q = self.particles[j]
                            dx = q.x - p.x
                            dy = q.y - p.y
                            min_d = p.r + q.r
                            d2 = dx * dx + dy * dy
                            if 1e-6 < d2 < min_d * min_d:
                                dist = math.sqrt(d2)
                                nx, ny = dx / dist, dy / dist
                                overlap = (min_d - dist) * 0.52
                                p.x -= nx * overlap
                                p.y -= ny * overlap
                                q.x += nx * overlap
                                q.y += ny * overlap
                                # Relative velocity along normal
                                rvx, rvy = q.vx - p.vx, q.vy - p.vy
                                vn = rvx * nx + rvy * ny
                                if vn < 0.0:
                                    imp = -(1.0 + rest) * vn * 0.5
                                    p.vx -= imp * nx
                                    p.vy -= imp * ny
                                    q.vx += imp * nx
                                    q.vy += imp * ny
                                    p.vx *= 0.96
                                    q.vx *= 0.96
                                    p.omega *= 0.85
                                    q.omega *= 0.85

            # Re-clamp walls & floor after relaxation
            for idx in active_indices:
                p = self.particles[idx]
                if p.x < p.r + 2.0:
                    p.x = p.r + 2.0
                elif p.x > CANVAS_W - p.r - 2.0:
                    p.x = CANVAS_W - p.r - 2.0
                if p.y > floor_y - p.r:
                    p.y = floor_y - p.r
                    if p.vy > 0:
                        p.vy = 0.0


def synthesize_ambient_bgm(out_wav: Path, duration_sec: float, gain: float = 1.0, seed: int = 1901) -> None:
    """Synthesize a dreamy melancholic music-box + warm ambient pad stereo track (44.1kHz PCM WAV)."""
    sr = 44100
    n_samples = int(round((duration_sec + 0.05) * sr))
    t = np.arange(n_samples, dtype=np.float32) / sr
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # Chord progression in D minor: Dm9 (0..3.0s) -> Bbmaj7 (3.0..5.85s) -> Fmaj7 (5.85..8.75s) -> C6/9 (8.75..11.75s)
    chords = [
        (0.00, 3.05, [146.83, 220.00, 261.63, 329.63, 349.23]),  # Dm9
        (2.90, 5.95, [116.54, 174.61, 220.00, 293.66, 349.23]),  # Bbmaj7
        (5.80, 8.85, [174.61, 220.00, 261.63, 329.63, 392.00]),  # Fmaj7
        (8.70, duration_sec + 0.05, [130.81, 196.00, 220.00, 293.66, 329.63]),  # C6/9
    ]

    # Warm lush ambient pad with stereo detune and gentle breathing LFO
    breath = 0.85 + 0.15 * np.sin(2.0 * math.pi * 0.22 * t)
    for t0, t1, freqs in chords:
        mask = (t >= t0) & (t < t1)
        if not mask.any():
            continue
        tl = t[mask] - t0
        dur = t1 - t0
        env = np.clip(tl / 0.55, 0.0, 1.0) * np.clip((dur - tl) / 0.65, 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)  # smoothstep
        pad_l = np.zeros_like(tl)
        pad_r = np.zeros_like(tl)
        for idx, f in enumerate(freqs):
            amp = 0.14 if idx == 0 else 0.075
            # Slight stereo detune for dreamy width
            fl = f * (1.0 - 0.0018 * (1 if idx % 2 == 0 else -1))
            fr = f * (1.0 + 0.0018 * (1 if idx % 2 == 0 else -1))
            pad_l += amp * (np.sin(2.0 * math.pi * fl * tl) + 0.18 * np.sin(4.0 * math.pi * fl * tl))
            pad_r += amp * (np.sin(2.0 * math.pi * fr * tl) + 0.18 * np.sin(4.0 * math.pi * fr * tl))
        left[mask] += pad_l * env * breath[mask]
        right[mask] += pad_r * env * breath[mask]

    # Crystalline music-box chimes synced softly to teardrop rhythm
    melody = [
        (0.20, 587.33, 0.35), (0.68, 659.25, 0.65), (1.16, 698.46, 0.40), (1.64, 880.00, 0.72),
        (2.18, 659.25, 0.30), (2.66, 523.25, 0.60),
        (3.12, 587.33, 0.35), (3.60, 698.46, 0.68), (4.08, 880.00, 0.42), (4.56, 1046.50, 0.50),  # Cut 2 bell
        (5.06, 880.00, 0.70), (5.54, 698.46, 0.32),
        (6.02, 659.25, 0.62), (6.50, 783.99, 0.38), (6.98, 880.00, 0.68), (7.63, 1174.66, 0.48),  # Cut 3 shimmer
        (8.15, 880.00, 0.34), (8.63, 783.99, 0.66), (9.12, 659.25, 0.40), (9.62, 587.33, 0.62),
        (10.18, 523.25, 0.45), (10.72, 659.25, 0.55),
    ]

    for note_t, freq, pan in melody:
        if note_t >= duration_sec:
            continue
        i0 = int(note_t * sr)
        n_len = min(n_samples - i0, int(2.6 * sr))
        if n_len <= 0:
            continue
        tn = np.arange(n_len, dtype=np.float32) / sr
        attack = np.clip(tn / 0.008, 0.0, 1.0)
        decay1 = np.exp(-tn * 2.1)
        decay2 = np.exp(-tn * 4.8)
        decay3 = np.exp(-tn * 8.5)
        sig = (
            0.22 * np.sin(2.0 * math.pi * freq * tn) * decay1
            + 0.09 * np.sin(2.0 * math.pi * (freq * 2.0) * tn) * decay2
            + 0.04 * np.sin(2.0 * math.pi * (freq * 3.005) * tn) * decay3
        ) * attack
        left[i0 : i0 + n_len] += sig * (1.0 - pan * 0.65)
        right[i0 : i0 + n_len] += sig * (0.35 + pan * 0.65)

    # Gentle stereo ping-pong echo (0.34s delay, 32% feedback feel)
    delay_samp = int(0.34 * sr)
    if delay_samp < n_samples:
        echo_l = np.zeros_like(left)
        echo_r = np.zeros_like(right)
        echo_l[delay_samp:] = right[:-delay_samp] * 0.28
        echo_r[delay_samp:] = left[:-delay_samp] * 0.28
        if delay_samp * 2 < n_samples:
            echo_l[delay_samp * 2 :] += left[: -delay_samp * 2] * 0.11
            echo_r[delay_samp * 2 :] += right[: -delay_samp * 2] * 0.11
        left += echo_l
        right += echo_r

    # Subtle filtered warm room texture
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.0022, size=(n_samples, 2)).astype(np.float32)
    left += noise[:, 0]
    right += noise[:, 1]

    # Smooth fade-in (0.55s) and fade-out (1.15s)
    fade_in = np.clip(t / 0.55, 0.0, 1.0)
    fade_out = np.clip((duration_sec - t) / 1.15, 0.0, 1.0)
    env_master = fade_in * fade_out
    left *= env_master
    right *= env_master

    peak = float(max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6))
    target_peak = float(np.clip(0.72 * gain, 0.05, 0.95))
    scale = target_peak / peak
    stereo = np.stack([left * scale, right * scale], axis=-1)
    pcm = np.clip(np.rint(stereo * 32767.0), -32767, 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def make_qa_contact_sheet(frames: list[tuple[int, float, np.ndarray]], out_path: Path) -> None:
    cols, rows = 3, 2
    tile_w, tile_h = 360, 480
    hdr_h = 32
    gap = 10
    sheet_w = cols * tile_w + (cols + 1) * gap
    sheet_h = rows * (tile_h + hdr_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        label_font = ImageFont.truetype(str(FONT_LATIN), 16)
    except Exception:
        label_font = ImageFont.load_default()

    for idx, (fidx, tsec, arr) in enumerate(frames[:6]):
        r, c = divmod(idx, cols)
        ox = gap + c * (tile_w + gap)
        oy = gap + r * (tile_h + hdr_h + gap)
        draw.rectangle([ox, oy, ox + tile_w, oy + hdr_h], fill=(28, 28, 36))
        draw.text((ox + 10, oy + 7), f"f{fidx:03d}  |  t={tsec:.2f}s", font=label_font, fill=(238, 236, 244))
        thumb = Image.fromarray(arr).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (ox, oy + hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def run_render(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    photos_raw = cfg.get("photos")
    if isinstance(photos_raw, str):
        photos_list = [photos_raw]
    elif isinstance(photos_raw, list) and photos_raw:
        photos_list = [str(p) for p in photos_raw if p]
    else:
        single = cfg.get("photo") or cfg.get("source")
        photos_list = [str(single)] if single else []

    if not photos_list:
        raise RenderError("MISSING_PHOTOS", "No input photo provided.", "Provide 'photos': ['path/to/portrait.jpg'] (1 or 2 portraits).")

    path_a = resolve_input_path(photos_list[0], "photos[0]")
    path_b = resolve_input_path(photos_list[1], "photos[1]") if len(photos_list) >= 2 else None

    # Parse texts (3 slots default: ["forget", "bye", "coffee"])
    text_raw = cfg.get("text", ["forget", "bye", "coffee"])
    if isinstance(text_raw, str):
        text_slots = [text_raw]
    elif isinstance(text_raw, list) and text_raw:
        text_slots = [str(x).strip() for x in text_raw if str(x).strip()]
    else:
        text_slots = ["forget", "bye", "coffee"]
    while len(text_slots) < 3:
        text_slots.append(text_slots[len(text_slots) % max(1, len(text_slots))])

    cut_char_pools = []
    for slot in text_slots[:3]:
        chars = [c for c in slot if not c.isspace()]
        cut_char_pools.append(chars if chars else list("forget"))
    all_chars = [c for pool in cut_char_pools for c in pool]

    focus_cfg = cfg.get("focus", [[0.5, 0.42], [0.5, 0.42]])
    if isinstance(focus_cfg, list) and len(focus_cfg) == 2 and isinstance(focus_cfg[0], (int, float)):
        focus_a = (float(focus_cfg[0]), float(focus_cfg[1]))
        focus_b = focus_a
    elif isinstance(focus_cfg, list) and focus_cfg and isinstance(focus_cfg[0], list):
        focus_a = (float(focus_cfg[0][0]), float(focus_cfg[0][1]))
        focus_b = (float(focus_cfg[1][0]), float(focus_cfg[1][1])) if len(focus_cfg) >= 2 else focus_a
    else:
        focus_a = (0.5, 0.42)
        focus_b = (0.5, 0.42)

    audio_mode = str(cfg.get("audio_mode", "reference")).strip().lower()
    if audio_mode not in ("reference", "mute"):
        audio_mode = "reference"
    bgm_raw = cfg.get("bgm_path") or cfg.get("audio")
    bgm_path = resolve_input_path(bgm_raw, "bgm_path") if bgm_raw else None
    gain = float(np.clip(float(cfg.get("gain", 1.0)), 0.1, 2.0))
    seed = int(cfg.get("seed", 1901))
    emission_mult = float(np.clip(float(cfg.get("emission", 1.0)), 0.4, 1.8))

    # Load Photo A
    try:
        orig_a = ImageOps.exif_transpose(Image.open(path_a)).convert("RGB")
    except Exception as exc:
        raise RenderError("INVALID_PHOTO", f"Cannot open photos[0]: {exc}", "Provide a valid JPG/PNG/WebP portrait.")
    crop_a = cover_crop_box(orig_a.width, orig_a.height, CANVAS_W, CANVAS_H, focus_a)
    img_a_raw = orig_a.crop(crop_a).resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
    img_a = apply_moody_warm_grade(img_a_raw)

    # Eyes for Photo A
    eyes_cfg = cfg.get("eyes")
    user_eyes_a = None
    user_eyes_b = None
    if isinstance(eyes_cfg, list) and eyes_cfg:
        if isinstance(eyes_cfg[0], (int, float)) and len(eyes_cfg) >= 4:
            user_eyes_a = eyes_cfg
        elif isinstance(eyes_cfg[0], list) and len(eyes_cfg[0]) >= 4:
            user_eyes_a = eyes_cfg[0]
            if len(eyes_cfg) >= 2 and isinstance(eyes_cfg[1], list) and len(eyes_cfg[1]) >= 4:
                user_eyes_b = eyes_cfg[1]

    if user_eyes_a is not None:
        eyes_a = map_user_eyes_to_canvas(user_eyes_a, orig_a.size, crop_a)
        eye_method_a = "user_override"
    else:
        el, er, eye_method_a = estimate_eyes_on_canvas(img_a_raw)
        eyes_a = (el, er)

    # Load Photo B (or create alternate close-up tilted framing from Photo A)
    single_photo_alt = path_b is None
    if path_b is not None:
        try:
            orig_b = ImageOps.exif_transpose(Image.open(path_b)).convert("RGB")
        except Exception as exc:
            raise RenderError("INVALID_PHOTO", f"Cannot open photos[1]: {exc}", "Provide a valid JPG/PNG/WebP portrait.")
        crop_b = cover_crop_box(orig_b.width, orig_b.height, CANVAS_W, CANVAS_H, focus_b)
        img_b_raw = orig_b.crop(crop_b).resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        img_b = apply_moody_warm_grade(img_b_raw)
        if user_eyes_b is not None:
            eyes_b = map_user_eyes_to_canvas(user_eyes_b, orig_b.size, crop_b)
            eye_method_b = "user_override"
        else:
            el, er, eye_method_b = estimate_eyes_on_canvas(img_b_raw)
            eyes_b = (el, er)
    else:
        img_b = img_a
        eyes_b = eyes_a
        eye_method_b = f"single_photo_alt({eye_method_a})"

    # Prepare visual sprites
    glyph_cache = GlyphCache()
    # Warm up glyph cache so glyph coverage is checked for all characters
    for ch in set(all_chars):
        glyph_cache.get(ch, 28, 0.0)
        glyph_cache.get(ch, 22, 0.0)

    drop_small = make_crystal_teardrop_sprite(15)
    drop_hero = make_crystal_teardrop_sprite(28)
    glint_sprite = make_glint_sprite(24)

    # Prepare audio track if enabled
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFMPEG_NOT_FOUND", "ffmpeg is not installed in PATH.", "Ensure ffmpeg is available in the sandbox.")

    outputs_dir = out_dir / "outputs"
    work_dir = out_dir / "work"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = outputs_dir / "final.mp4"
    qa_path = work_dir / "qa_keyframes.png"

    audio_input_path: Path | None = None
    audio_source_label = "muted"
    if audio_mode != "mute":
        if bgm_path is not None:
            audio_input_path = bgm_path
            audio_source_label = "custom_bgm"
        else:
            for cand_name in ("reference.m4a", "reference.mp3", "reference.wav"):
                cand = SKILL_ROOT / "assets" / cand_name
                if cand.is_file():
                    audio_input_path = cand
                    audio_source_label = "reference_bgm"
                    break

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    if audio_input_path is not None:
        cmd.extend(["-i", str(audio_input_path)])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ]
    )
    if audio_input_path is not None:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    cmd.append(str(mp4_path))

    # Physics worlds for the 3 cuts
    rng1 = random.Random(seed + 101)
    rng2 = random.Random(seed + 202)
    rng3 = random.Random(seed + 303)

    world1 = LetterPhysicsWorld(gravity=816.0, floor_enabled=True, rng=rng1)
    world1.prefill_bottom_pile(all_chars, columns=32, rows=6)

    world2 = LetterPhysicsWorld(gravity=816.0, floor_enabled=False, rng=rng2)
    world3 = LetterPhysicsWorld(gravity=600.0, floor_enabled=True, rng=rng3)

    # Pre-warm Cut 2 by 0.90s so streams are flowing immediately at f137
    _, warm_el, warm_er = transform_frame_and_eyes(
        img_b, eyes_b, scale=(1.18 if single_photo_alt else 1.04), angle_deg=(13.5 if single_photo_alt else 2.5), tx=0.0, ty=0.0
    )
    acc2_l, acc2_r = 0.0, 0.0
    c2_idx = 0
    dt = 1.0 / 60.0
    rate2 = 10.0 * emission_mult
    for _ in range(54):  # 0.90s at 60Hz
        acc2_l += rate2 * dt
        acc2_r += rate2 * dt
        while acc2_l >= 1.0:
            acc2_l -= 1.0
            world2.spawn(warm_el[0] + rng2.uniform(-3, 3), warm_el[1] + 6, cut_char_pools[1][c2_idx % len(cut_char_pools[1])], 26)
            c2_idx += 1
        while acc2_r >= 1.0:
            acc2_r -= 1.0
            world2.spawn(warm_er[0] + rng2.uniform(-3, 3), warm_er[1] + 6, cut_char_pools[1][c2_idx % len(cut_char_pools[1])], 26)
            c2_idx += 1
        world2.step(dt)

    acc1_l, acc1_r = 0.0, 0.0
    acc3_l, acc3_r = 0.0, 0.0
    c1_idx, c3_idx = 0, 0
    rate1 = 12.0 * emission_mult
    rate3 = 12.0 * emission_mult

    # 6 representative QA frames matching v19 strip timing (Cut1 start/mid/end, Cut2 mid, Cut3 early/end)
    qa_indices = {7, 63, 126, 193, 267, 333}
    qa_frames: list[tuple[int, float, np.ndarray]] = []

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)
    assert proc.stdin is not None
    try:
        for f_idx in range(TOTAL_FRAMES):
            t_sec = f_idx / FPS
            if f_idx < CUT2_FRAME:
                cut_id = 1
                local_t = f_idx / FPS
                prog = local_t / (CUT2_FRAME / FPS)
                scale = 1.00 + 0.04 * prog
                ang = 0.8 * math.sin(local_t * 0.7)
                tx = 4.0 * math.sin(local_t * 0.55)
                ty = -4.0 * prog
                frame_f, el, er = transform_frame_and_eyes(img_a, eyes_a, scale, ang, tx, ty)
                world = world1
                for _ in range(2):
                    if local_t >= 0.79:
                        acc1_l += rate1 * dt
                        acc1_r += rate1 * dt
                        while acc1_l >= 1.0:
                            acc1_l -= 1.0
                            world1.spawn(el[0] + rng1.uniform(-3, 3), el[1] + 5, cut_char_pools[0][c1_idx % len(cut_char_pools[0])], 26)
                            c1_idx += 1
                        while acc1_r >= 1.0:
                            acc1_r -= 1.0
                            world1.spawn(er[0] + rng1.uniform(-3, 3), er[1] + 5, cut_char_pools[0][c1_idx % len(cut_char_pools[0])], 26)
                            c1_idx += 1
                    world1.step(dt)
            elif f_idx < CUT3_FRAME:
                cut_id = 2
                local_t = (f_idx - CUT2_FRAME) / FPS
                prog = local_t / ((CUT3_FRAME - CUT2_FRAME) / FPS)
                if single_photo_alt:
                    scale = 1.18 + 0.05 * prog
                    ang = 13.5 - 2.0 * prog
                    tx = -14.0 + 10.0 * prog
                    ty = 12.0 - 8.0 * prog
                else:
                    scale = 1.04 + 0.05 * prog
                    ang = 2.5 - 1.5 * prog
                    tx = -6.0 * prog
                    ty = 4.0 * math.sin(local_t * 0.8)
                frame_f, el, er = transform_frame_and_eyes(img_b, eyes_b, scale, ang, tx, ty)
                world = world2
                for _ in range(2):
                    if local_t < 2.29:
                        acc2_l += rate2 * dt
                        acc2_r += rate2 * dt
                        while acc2_l >= 1.0:
                            acc2_l -= 1.0
                            world2.spawn(el[0] + rng2.uniform(-3, 3), el[1] + 6, cut_char_pools[1][c2_idx % len(cut_char_pools[1])], 26)
                            c2_idx += 1
                        while acc2_r >= 1.0:
                            acc2_r -= 1.0
                            world2.spawn(er[0] + rng2.uniform(-3, 3), er[1] + 6, cut_char_pools[1][c2_idx % len(cut_char_pools[1])], 26)
                            c2_idx += 1
                    world2.step(dt)
            else:
                cut_id = 3
                local_t = (f_idx - CUT3_FRAME) / FPS
                prog = local_t / ((TOTAL_FRAMES - CUT3_FRAME) / FPS)
                # Intimate close-up gently pulling back (matching v19 Frame 5 -> Frame 6)
                scale = 1.14 - 0.11 * prog
                ang = -1.0 + 1.4 * prog
                tx = 5.0 * (1.0 - prog)
                ty = -10.0 * (1.0 - prog)
                frame_f, el, er = transform_frame_and_eyes(img_a, eyes_a, scale, ang, tx, ty)
                world = world3
                fsize = 29 if local_t < 2.30 else 22
                for _ in range(2):
                    acc3_l += rate3 * dt
                    acc3_r += rate3 * dt
                    while acc3_l >= 1.0:
                        acc3_l -= 1.0
                        world3.spawn(el[0] + rng3.uniform(-3, 3), el[1] + 5, cut_char_pools[2][c3_idx % len(cut_char_pools[2])], fsize)
                        c3_idx += 1
                    while acc3_r >= 1.0:
                        acc3_r -= 1.0
                        world3.spawn(er[0] + rng3.uniform(-3, 3), er[1] + 5, cut_char_pools[2][c3_idx % len(cut_char_pools[2])], fsize)
                        c3_idx += 1
                    world3.step(dt)

            # Draw active luminous white letters
            for p in world.particles:
                spr = glyph_cache.get(p.ch, p.font_size, p.angle)
                composite_sprite(frame_f, spr, p.x, p.y, opacity=0.95)

            # Draw translucent cyan-blue crystal teardrops & warm golden micro-glints near eyes
            if cut_id == 1:
                if local_t >= 0.72:
                    fade_t = min(1.0, (local_t - 0.72) / 0.35)
                    bob_l = 10.0 + 6.0 * (0.5 + 0.5 * math.sin(local_t * 3.1))
                    bob_r = 10.0 + 6.0 * (0.5 + 0.5 * math.sin(local_t * 3.1 + 1.4))
                    composite_sprite(frame_f, drop_small, el[0], el[1] + bob_l, opacity=0.72 * fade_t)
                    composite_sprite(frame_f, drop_small, er[0], er[1] + bob_r, opacity=0.72 * fade_t)
                tw1 = 0.55 + 0.45 * math.sin(local_t * 5.2)
                tw2 = 0.55 + 0.45 * math.sin(local_t * 5.2 + 1.8)
                composite_sprite(frame_f, glint_sprite, el[0] - 4, el[1] + 4, opacity=0.75 * tw1, additive=True)
                composite_sprite(frame_f, glint_sprite, er[0] + 4, er[1] + 4, opacity=0.75 * tw2, additive=True)
            elif cut_id == 2:
                # Signature glistening cyan crystal teardrop sliding gently down cheek from lower eye
                lower_eye = er if er[1] >= el[1] else el
                upper_eye = el if er[1] >= el[1] else er
                slide = 16.0 + 34.0 * min(1.0, local_t / 2.6)
                fade_d = 1.0 if local_t < 2.55 else max(0.0, 1.0 - (local_t - 2.55) / 0.5)
                composite_sprite(frame_f, drop_hero, lower_eye[0] - 2, lower_eye[1] + slide, opacity=0.92 * fade_d)
                composite_sprite(frame_f, drop_small, upper_eye[0], upper_eye[1] + 12.0 + 8.0 * math.sin(local_t * 2.5), opacity=0.68 * fade_d)
                tw = 0.65 + 0.35 * math.sin(local_t * 6.0)
                composite_sprite(frame_f, glint_sprite, lower_eye[0] - 6, lower_eye[1] + slide - 8, opacity=0.82 * tw * fade_d, additive=True)
            else:
                bob_l = 12.0 + 8.0 * (0.5 + 0.5 * math.sin(local_t * 2.9 + 0.4))
                bob_r = 12.0 + 8.0 * (0.5 + 0.5 * math.sin(local_t * 2.9 + 2.1))
                composite_sprite(frame_f, drop_small, el[0], el[1] + bob_l, opacity=0.76)
                composite_sprite(frame_f, drop_small, er[0], er[1] + bob_r, opacity=0.76)
                tw1 = 0.60 + 0.40 * math.sin(local_t * 5.8 + 0.5)
                tw2 = 0.60 + 0.40 * math.sin(local_t * 5.8 + 2.3)
                composite_sprite(frame_f, glint_sprite, el[0] - 5, el[1] + 2, opacity=0.92 * tw1, additive=True)
                composite_sprite(frame_f, glint_sprite, er[0] + 5, er[1] + 2, opacity=0.92 * tw2, additive=True)

            frame_u8 = np.clip(np.rint(frame_f * 255.0), 0, 255).astype(np.uint8)
            proc.stdin.write(frame_u8.tobytes())
            if f_idx in qa_indices:
                qa_frames.append((f_idx, t_sec, frame_u8.copy()))

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RenderError(
                "FFMPEG_ENCODE_FAILED",
                f"ffmpeg exited with status {ret}.",
                "Check ffmpeg encoder availability and audio input format.",
                {"stderr": stderr_bytes.decode("utf-8", errors="replace")[:500]},
            )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise

    qa_frames.sort(key=lambda item: item[0])
    make_qa_contact_sheet(qa_frames, qa_path)

    cwd = Path.cwd().resolve()
    try:
        rel_mp4 = mp4_path.resolve().relative_to(cwd).as_posix()
        rel_qa = qa_path.resolve().relative_to(cwd).as_posix()
    except ValueError:
        rel_mp4 = mp4_path.as_posix()
        rel_qa = qa_path.as_posix()

    return {
        "status": "success",
        "artifact": {
            "type": "video/mp4",
            "relative_path": rel_mp4,
            "width": CANVAS_W,
            "height": CANVAS_H,
            "fps": FPS,
            "frames": TOTAL_FRAMES,
            "duration_sec": round(DURATION_SEC, 3),
            "has_audio": audio_input_path is not None,
        },
        "qa": {
            "keyframes_relative_path": rel_qa,
        },
        "metadata": {
            "audio_source": audio_source_label,
            "photo_count": 1 if single_photo_alt else 2,
            "eye_detection": {"photo_a": eye_method_a, "photo_b": eye_method_b},
            "eyes_canvas": {
                "photo_a": [round(eyes_a[0][0], 1), round(eyes_a[0][1], 1), round(eyes_a[1][0], 1), round(eyes_a[1][1], 1)],
                "photo_b": [round(eyes_b[0][0], 1), round(eyes_b[0][1], 1), round(eyes_b[1][0], 1), round(eyes_b[1][1], 1)],
            },
            "text_slots": text_slots[:3],
        },
        "checks": {
            "glyph_coverage": "ok" if glyph_cache.all_ok else "partial",
            "external_network_urls": 0,
        },
        "visual_review": "not_performed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Alphabet Tears (v19) offline renderer.")
    parser.add_argument("--out", required=True, help="Output directory inside workspace.")
    parser.add_argument("--config-json", dest="config_json", default=None, help="JSON config string.")
    parser.add_argument("--config", dest="config_path", default=None, help="Optional JSON config file or '-' for stdin.")
    args = parser.parse_args()

    try:
        if args.config_json is not None:
            cfg = json.loads(args.config_json)
        elif args.config_path == "-":
            cfg = json.loads(sys.stdin.read())
        elif args.config_path is not None:
            cfg = json.loads(Path(args.config_path).read_text(encoding="utf-8"))
        else:
            raise RenderError("MISSING_CONFIG", "No --config-json provided.", "Pass task parameters via --config-json '<json>'.")
        if not isinstance(cfg, dict):
            raise RenderError("INVALID_CONFIG", "Config root must be a JSON object.", "Pass a JSON object to --config-json.")

        result = run_render(cfg, Path(args.out))
        emit_json(result)
        return 0
    except RenderError as err:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": err.code,
                    "message": err.message,
                    "remedy": err.remedy,
                    "details": err.details,
                },
            }
        )
        return 1
    except json.JSONDecodeError as exc:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "INVALID_JSON",
                    "message": f"Invalid JSON in --config-json: {exc}",
                    "remedy": "Ensure valid double-quoted JSON wrapped in single quotes.",
                    "details": {},
                },
            }
        )
        return 1
    except Exception as exc:
        emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "UNEXPECTED_ERROR",
                    "message": str(exc),
                    "remedy": "Verify input paths and config values and retry once.",
                    "details": {"type": type(exc).__name__},
                },
            }
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
