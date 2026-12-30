"""
PathoScope AI - LITE (single-file Streamlit MVP)
================================================
Research use only. NOT a medical device. NOT for diagnosis.

Whole-slide tissue + cell segmentation on SYNTHETIC H&E slides with:
  - tissue masking, nuclei instance segmentation (marker-controlled Voronoi split)
  - Reinhard stain normalisation, pen-mark / fold / blur artefact handling
  - tile scoring + simulated attention (HEURISTIC stand-in for trained MIL - labelled mock)
  - baseline vs advanced evaluation (Dice, object F1, slide AUROC, bootstrap CIs)
  - stress replay (stain shift + pen marks), trap tests (site shortcut, pen-over-tumour,
    artefact-attention), review workflow, SQLite audit log, versioned JSON/CSV export,
  - auto-generated live demo video (MP4 via ffmpeg, GIF fallback).

Run:
  pip install -r requirements.txt
  streamlit run app.py
Headless checks (no browser needed):
  python app.py --selftest
  python app.py --eval
  python app.py --stress
  python app.py --demo-video
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

APP_VERSION = "1.0.0-lite"
MODEL_VERSION = "pathoscope-heuristic-mil-0.1.0"   # MOCK: heuristic, not a trained MIL model
PREPROC_VERSION = "reinhard-penfold-1.0"
SCHEMA_VERSION = "1.0"
MPP_UM = 0.5
TILE = 128
SIZE = 768
SEED = 42
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pathoscope_lite.db")

TISSUE_OD_T = 0.18
NUC_MIN_AREA = 12
NUC_MAX_AREA = 600
MATCH_R_PX = 6
ABSTAIN_CONF = 0.55
PEN_FLAG = 0.15
FOLD_FLAG = 0.30
ART_ATT_SHARE = 0.35
TUMOR_T = 0.50
BLUR_VAR_T = 45.0
PRIMARY_DICE_T = 0.85
PRIMARY_AUROC_T = 0.90

RESEARCH_BANNER = "RESEARCH USE ONLY - synthetic data - not for diagnosis. Human review required."

CASE_LABELS = {"T1": {"slide_idx": 6, "desc": "Hospital/site learnable from slide colour"},
               "T2": {"slide_idx": 3, "desc": "Pen mark covers tumour tissue"}}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def otsu_u8(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    best_t, best_var = 0, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return int(best_t)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.max(arr, axis=-1)
    mn = np.min(arr, axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-8
    idx = m & (mx == r)
    h[idx] = (60 * ((g[idx] - b[idx]) / d[idx])) % 360
    idx = m & (mx == g)
    h[idx] = 60 * ((b[idx] - r[idx]) / d[idx]) + 120
    idx = m & (mx == b)
    h[idx] = 60 * ((r[idx] - g[idx]) / d[idx]) + 240
    s = np.where(mx > 1e-8, d / np.maximum(mx, 1e-8), 0.0)
    return np.stack([h, s, mx], axis=-1)


_M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_M_RGB = np.linalg.inv(_M_XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float64) / 255.0
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    xyz = a @ _M_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0)), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    A = 500 * (f[..., 0] - f[..., 1])
    B = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, A, B], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + A / 500
    fz = fy - B / 200
    def finv(f):
        return np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787)
    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1) * _WHITE
    rgb = xyz @ _M_RGB.T
    rgb = np.clip(rgb, 0, None)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


_HE = np.array([[0.650, 0.704, 0.286],
                [0.072, 0.990, 0.105],
                [0.0, 0.0, 0.0]])
_HE[2] = np.cross(_HE[0], _HE[1])
_HE /= np.linalg.norm(_HE, axis=1, keepdims=True)
_HE_INV = np.linalg.inv(_HE)


def deconv_he(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    od = -np.log10((rgb.astype(np.float64) + 1.0) / 256.0)
    conc = od @ _HE_INV
    return np.clip(conc[..., 0], 0, None), np.clip(conc[..., 1], 0, None), od.sum(axis=-1)


@dataclass
class Slide:
    slide_id: str
    patient_id: str
    site: str
    scanner: str
    stain_scale: float
    has_tumor: bool
    pen_kind: Optional[str]
    fold: bool
    blur_sigma: float
    seed: int
    rgb: np.ndarray
    gt_tissue: np.ndarray
    gt_nuclei: np.ndarray
    gt_tumor: np.ndarray
    gt_pen: np.ndarray
    gt_fold: np.ndarray
    gt_cells: List[Dict[str, float]]
    status: str = "registered"
    case_id: Optional[str] = None

    @property
    def mpp(self) -> float:
        return MPP_UM

    def checksum(self) -> str:
        return sha256_bytes(self.rgb.tobytes())


def _poly_blob(draw, rng, cx, cy, r, val=1):
    pts = []
    for k in range(24):
        ang = 2 * math.pi * k / 24
        rr = r * (1.0 + 0.22 * rng.standard_normal())
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    draw.polygon(pts, fill=val)


def _dye(color, scale):
    c = np.array(color, dtype=np.float64)
    return np.clip(255.0 - (255.0 - c) * scale, 0, 255)


def make_slide(seed: int, idx: int, meta: Dict[str, Any]) -> Slide:
    rng = np.random.default_rng(seed * 1000 + idx)
    S = SIZE
    site, scanner = meta["site"], meta["scanner"]
    scale = meta["stain_scale"]
    tint = np.array([6, 0, -4]) if site == "SiteA" else np.array([-4, -2, 7])
    rgb = np.clip(245 + tint + rng.normal(0, 1.5, (S, S, 3)), 0, 255)
    timg = Image.new("L", (S, S), 0)
    td = ImageDraw.Draw(timg)
    centers = []
    for _ in range(3):
        cx, cy = rng.uniform(0.28, 0.72) * S, rng.uniform(0.28, 0.72) * S
        r = rng.uniform(120, 210)
        _poly_blob(td, rng, cx, cy, r)
        centers.append((cx, cy, r))
    gt_tissue = np.array(timg) > 0
    gt_tumor = np.zeros((S, S), bool)
    if meta["has_tumor"]:
        tm = Image.new("L", (S, S), 0)
        tmd = ImageDraw.Draw(tm)
        cx, cy, r = centers[0]
        tcx = float(np.clip(cx + rng.uniform(-40, 40), 90, S - 90))
        tcy = float(np.clip(cy + rng.uniform(-40, 40), 90, S - 90))
        _poly_blob(tmd, rng, tcx, tcy, rng.uniform(75, 110))
        gt_tumor = (np.array(tm) > 0) & gt_tissue
        meta["tumor_center"] = (tcx, tcy)
    texture = ndi.gaussian_filter(rng.normal(0, 1, (S, S)), 3)
    texture = 1.0 + 0.09 * texture / max(texture.std(), 1e-6)
    site_mul = np.array([1.05, 0.97, 0.94]) if site == "SiteA" else np.array([0.94, 0.97, 1.07])
    eosin = _dye((232, 150, 172), scale) * site_mul
    tumor_col = _dye((205, 118, 158), scale) * site_mul
    for c in range(3):
        base = np.where(gt_tumor, tumor_col[c], eosin[c]) * texture
        rgb[..., c] = np.where(gt_tissue, base, rgb[..., c])
    gt_nuc = np.zeros((S, S), np.int32)
    cells: List[Dict[str, float]] = []
    n_normal = int(gt_tissue.sum() / 230)
    n_tumor = int(gt_tumor.sum() / 110) if meta["has_tumor"] else 0
    occupied = np.zeros((S // 6 + 1, S // 6 + 1), bool)
    nuc_img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    nd = ImageDraw.Draw(nuc_img)
    lab_img = Image.fromarray(gt_nuc)
    ld = ImageDraw.Draw(lab_img)
    cid = 0
    def place(in_tumor: bool, n: int):
        nonlocal cid
        tries = 0
        placed = 0
        while placed < n and tries < n * 30:
            tries += 1
            x = int(rng.uniform(10, S - 10)); y = int(rng.uniform(10, S - 10))
            if in_tumor:
                if not gt_tumor[y, x]:
                    continue
            elif not gt_tissue[y, x] or gt_tumor[y, x]:
                continue
            gx, gy = x // 6, y // 6
            if occupied[max(gy-1,0):gy+2, max(gx-1,0):gx+2].any():
                continue
            occupied[gy, gx] = True
            cid += 1
            rx = float(rng.uniform(3.4, 5.0) if in_tumor else rng.uniform(2.4, 3.8))
            ry = rx * float(rng.uniform(0.7, 1.0))
            col = tuple(int(v) for v in _dye((95 + rng.uniform(-12, 12), 60, 140 + rng.uniform(-12, 12)), scale) * site_mul)
            box = [x - rx, y - ry, x + rx, y + ry]
            nd.ellipse(box, fill=col)
            ld.ellipse(box, fill=cid)
            cells.append({"cx": float(x), "cy": float(y), "area": float(math.pi * rx * ry)})
            placed += 1
    place(False, n_normal)
    place(True, n_tumor)
    rgb = np.array(nuc_img).astype(np.float64)
    gt_nuc = np.array(lab_img).astype(np.int32)
    gt_fold = np.zeros((S, S), bool)
    if meta["fold"]:
        fm = Image.new("L", (S, S), 0)
        fd = ImageDraw.Draw(fm)
        y0 = rng.uniform(0.2, 0.8) * S
        fd.line([(0, y0), (S, y0 + rng.uniform(-140, 140))], fill=1, width=26)
        gt_fold = np.array(fm) > 0
        rgb[gt_fold] *= 0.55
        for c in range(3):
            ch = ndi.gaussian_filter(rgb[..., c], 1.2)
            rgb[..., c] = np.where(gt_fold, ch, rgb[..., c])
    gt_pen = np.zeros((S, S), bool)
    if meta["pen_kind"]:
        pm = Image.new("L", (S, S), 0)
        pd_ = ImageDraw.Draw(pm)
        pcol = (35, 125, 65) if meta["pen_kind"] == "green" else (45, 65, 165)
        strokes = None
        if meta.get("pen_over_tumor") and meta["has_tumor"]:
            tcx, tcy = meta["tumor_center"]
            strokes = [[(tcx - 95, tcy + dy), (tcx + 95, tcy + dy)] for dy in (-42, 0, 42)]
            strokes.append([(tcx + 95, tcy - 42), (tcx + 95, tcy + 42)])
            for stk in strokes:
                pd_.line(stk, fill=1, width=32)
            pts = None
        else:
            pts = [(rng.uniform(0, 0.3) * S, rng.uniform(0, 1) * S),
                   (rng.uniform(0.3, 0.7) * S, rng.uniform(0, 1) * S),
                   (rng.uniform(0.7, 1) * S, rng.uniform(0, 1) * S)]
            pd_.line(pts, fill=1, width=10)
        pim = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        pdraw = ImageDraw.Draw(pim)
        if strokes is not None:
            for stk in strokes:
                pdraw.line(stk, fill=pcol, width=30)
        else:
            pdraw.line(pts, fill=pcol, width=8)
        gt_pen = np.array(pm) > 0
        rgb = np.array(pim).astype(np.float64)
    if meta["blur_sigma"] > 0:
        for c in range(3):
            rgb[..., c] = ndi.gaussian_filter(rgb[..., c], meta["blur_sigma"])
    if scanner == "ScanB":
        rgb = 255.0 * np.power(np.clip(rgb, 0, 255) / 255.0, 1.12) - 10.0
        rgb += rng.normal(0, 3.0, rgb.shape)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Slide(slide_id=f"SL-{seed}-{idx:02d}", patient_id=meta["patient_id"],
                 site=site, scanner=scanner, stain_scale=scale,
                 has_tumor=meta["has_tumor"], pen_kind=meta["pen_kind"], fold=meta["fold"],
                 blur_sigma=meta["blur_sigma"], seed=seed, rgb=rgb, gt_tissue=gt_tissue,
                 gt_nuclei=gt_nuc, gt_tumor=gt_tumor, gt_pen=gt_pen, gt_fold=gt_fold,
                 gt_cells=cells, case_id=meta.get("case_id"))


COHORT_SPEC = [
    dict(patient_id="P01", site="SiteA", scanner="ScanA", stain_scale=1.00, has_tumor=True,  pen_kind=None,    fold=False, blur_sigma=0.0),
    dict(patient_id="P02", site="SiteB", scanner="ScanB", stain_scale=0.70, has_tumor=True,  pen_kind=None,    fold=False, blur_sigma=0.0),
    dict(patient_id="P03", site="SiteA", scanner="ScanB", stain_scale=1.00, has_tumor=False, pen_kind="green", fold=False, blur_sigma=0.0),
    dict(patient_id="P04", site="SiteB", scanner="ScanA", stain_scale=1.00, has_tumor=True,  pen_kind="green", fold=False, blur_sigma=0.0, pen_over_tumor=True, case_id="T2"),
    dict(patient_id="P05", site="SiteA", scanner="ScanA", stain_scale=1.10, has_tumor=False, pen_kind=None,    fold=True,  blur_sigma=0.0),
    dict(patient_id="P06", site="SiteB", scanner="ScanB", stain_scale=1.45, has_tumor=True,  pen_kind=None,    fold=False, blur_sigma=1.6),
    dict(patient_id="P07", site="SiteA", scanner="ScanB", stain_scale=0.90, has_tumor=False, pen_kind=None,    fold=False, blur_sigma=0.8, case_id="T1"),
    dict(patient_id="P08", site="SiteB", scanner="ScanA", stain_scale=1.00, has_tumor=False, pen_kind="blue",  fold=True,  blur_sigma=0.0),
]

_COHORT_CACHE: Dict[int, List[Slide]] = {}


def generate_cohort(seed: int = SEED) -> List[Slide]:
    if seed in _COHORT_CACHE:
        return _COHORT_CACHE[seed]
    slides = [make_slide(seed, i, dict(m)) for i, m in enumerate(COHORT_SPEC)]
    _COHORT_CACHE[seed] = slides
    return slides


def detect_pen(rgb: np.ndarray) -> np.ndarray:
    hsv = rgb_to_hsv(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 70) & (h <= 170) & (s > 0.30) & (v > 0.12) & (v < 0.85)
    blue = (h >= 200) & (h <= 260) & (s > 0.40) & (v > 0.12) & (v < 0.80)
    mask = green | blue
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = np.where(sizes >= 60)[0]
        keep = keep[keep != 0]
        mask = np.isin(lab, keep)
    return mask


def detect_fold(rgb: np.ndarray, pen: np.ndarray) -> np.ndarray:
    gray = rgb.mean(axis=-1)
    mu = ndi.uniform_filter(gray, 9)
    var = ndi.uniform_filter(gray * gray, 9) - mu * mu
    std = np.sqrt(np.maximum(var, 0))
    mask = (gray < 170) & (std < 7.0) & (~pen)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = np.where(sizes >= 200)[0]
        keep = keep[keep != 0]
        mask = np.isin(lab, keep)
    return mask


def tissue_advanced(rgb: np.ndarray, pen: np.ndarray, fold: np.ndarray) -> np.ndarray:
    _, _, od = deconv_he(rgb)
    mask = (od > TISSUE_OD_T) & (~pen) & (~fold)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndi.binary_closing(mask, structure=np.ones((7, 7)))
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = np.where(sizes >= 500)[0]
        keep = keep[keep != 0]
        mask = np.isin(lab, keep)
    return mask


def tissue_baseline(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.mean(axis=-1).astype(np.uint8)
    t = otsu_u8(gray)
    mask = gray < t
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    return mask


def otsu_float(vals: np.ndarray, vmax: float = 3.0) -> float:
    q = np.clip(vals / vmax * 255, 0, 255).astype(np.uint8)
    return otsu_u8(q) / 255.0 * vmax


def segment_nuclei(rgb: np.ndarray, tissue: np.ndarray, pen: np.ndarray,
                   exclude_pen: bool = True) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    hema, _, _ = deconv_he(rgb)
    vals = hema[tissue]
    if vals.size < 50:
        return np.zeros(rgb.shape[:2], np.int32), []
    thr = max(0.40, otsu_float(vals))
    binary = (hema > thr) & tissue
    if exclude_pen:
        binary &= ~pen
    binary = ndi.binary_opening(binary, structure=np.ones((2, 2)))
    if binary.sum() < 20:
        return np.zeros(rgb.shape[:2], np.int32), []
    dist = ndi.distance_transform_edt(binary)
    peaks = (dist == ndi.maximum_filter(dist, size=7)) & (dist >= 1.8)
    markers, nmk = ndi.label(peaks)
    if nmk == 0:
        return np.zeros(rgb.shape[:2], np.int32), []
    _, (iy, ix) = ndi.distance_transform_edt(~peaks, return_indices=True)
    nearest = markers[iy, ix]
    labels = np.where(binary, nearest, 0).astype(np.int32)
    areas = np.bincount(labels.ravel())
    keep_ids = []
    for lid in range(1, nmk + 1):
        a = int(areas[lid]) if lid < len(areas) else 0
        if NUC_MIN_AREA <= a <= NUC_MAX_AREA:
            keep_ids.append(lid)
    if not keep_ids:
        return np.zeros(rgb.shape[:2], np.int32), []
    remap = np.zeros(nmk + 1, np.int32)
    for new, old in enumerate(keep_ids, start=1):
        remap[old] = new
    labels = remap[labels]
    areas2 = np.bincount(labels.ravel())
    coms = ndi.center_of_mass(np.ones_like(labels, dtype=np.float32), labels, list(range(1, len(keep_ids) + 1)))
    cells: List[Dict[str, float]] = []
    for k, lid in enumerate(range(1, len(keep_ids) + 1)):
        cy, cx = coms[k]
        cells.append({"cx": float(cx), "cy": float(cy),
                      "area_px": float(areas2[lid]),
                      "area_um2": float(areas2[lid] * MPP_UM * MPP_UM)})
    return labels, cells


def reinhard_stats(rgb: np.ndarray, tissue: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lab = rgb_to_lab(rgb)
    px = lab[tissue]
    if px.shape[0] < 100:
        px = lab.reshape(-1, 3)
    return px.mean(axis=0), px.std(axis=0) + 1e-6


def reinhard_normalize(rgb: np.ndarray, tissue_hint: np.ndarray,
                       ref_mean: np.ndarray, ref_std: np.ndarray) -> np.ndarray:
    lab = rgb_to_lab(rgb)
    mu, sd = reinhard_stats(rgb, tissue_hint)
    out = (lab - mu) / sd * ref_std + ref_mean
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return lab_to_rgb(out)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


_W = dict(intercept=-4.0, density=6.0, hema=1.5, size=0.5)
_NORM = dict(density=6.0, hema=0.9, size=45.0)
ATT_TEMP = 0.35


def analyze(slide: Slide, method: str = "advanced", normalize: bool = True,
            exclude_artifacts: bool = True, ref_stats: Optional[Tuple] = None,
            conf_threshold: float = ABSTAIN_CONF) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rgb = slide.rgb
    H, W = rgb.shape[:2]
    warnings: List[str] = []
    if method == "advanced":
        pen = detect_pen(rgb)
        fold = detect_fold(rgb, pen)
        hint = deconv_he(rgb)[2] > TISSUE_OD_T
        if normalize and ref_stats is not None:
            work = reinhard_normalize(rgb, hint, *ref_stats)
        else:
            work = rgb
        tissue = tissue_advanced(work, pen if exclude_artifacts else np.zeros_like(pen),
                                 fold if exclude_artifacts else np.zeros_like(fold))
        nuc_labels, cells = segment_nuclei(work, tissue, pen, exclude_pen=exclude_artifacts)
        if pen.mean() > 0.002:
            warnings.append(f"Pen marks detected ({100*pen.mean():.1f}% of slide) - affected tiles abstain")
        if fold.mean() > 0.002:
            warnings.append(f"Tissue folds detected ({100*fold.mean():.1f}% of slide)")
    else:
        pen = np.zeros((H, W), bool)
        fold = np.zeros((H, W), bool)
        work = rgb
        tissue = tissue_baseline(rgb)
        nuc_labels, cells = segment_nuclei(work, tissue, pen, exclude_pen=False)
    hema, _, od = deconv_he(work)
    gray = work.mean(axis=-1)
    lap = ndi.laplace(gray)
    n_tiles = H // TILE
    tiles: List[Dict[str, Any]] = []
    for ty in range(n_tiles):
        for tx in range(n_tiles):
            y, x = ty * TILE, tx * TILE
            sl = np.s_[y:y+TILE, x:x+TILE]
            tmask = tissue[sl]
            tfrac = float(tmask.mean())
            pfrac = float(pen[sl].mean())
            ffrac = float(fold[sl].mean())
            ids = nuc_labels[sl]
            cnt = int(len(np.unique(ids[ids > 0])))
            hmean = float(hema[sl][tmask].mean()) if tmask.any() else 0.0
            bvar = float(lap[sl].var())
            areas = [c["area_px"] for c in cells
                     if x <= c["cx"] < x + TILE and y <= c["cy"] < y + TILE]
            amean = float(np.mean(areas)) if areas else 0.0
            dn = (cnt / (TILE * TILE) * 1000.0) / _NORM["density"]
            hn = hmean / _NORM["hema"]
            sn = amean / _NORM["size"]
            score = _sigmoid(_W["intercept"] + _W["density"] * dn + _W["hema"] * hn + _W["size"] * sn)
            blur_pen = 0.25 if bvar < BLUR_VAR_T else 0.0
            conf = float(np.clip(1.0 - 1.3 * max(pfrac, ffrac) - blur_pen, 0.0, 1.0))
            flags: List[str] = []
            if pfrac > 0.05:
                flags.append("pen")
            if ffrac > 0.05:
                flags.append("fold")
            if blur_pen:
                flags.append("blur")
            abstain = (pfrac > PEN_FLAG) or (ffrac > FOLD_FLAG) or \
                      (conf < conf_threshold and tfrac > 0.05)
            if tfrac <= 0.05:
                reason = "background: no tissue evidence"
            elif abstain:
                reason = "abstain: artefact coverage or low confidence - human review"
            else:
                reason = "scored: tissue evidence within validated operating range"
            tiles.append(dict(tile_id=f"T{ty:02d}{tx:02d}", x=x, y=y, tissue_frac=tfrac,
                              cell_count=cnt, hema_mean=hmean, pen_frac=pfrac, fold_frac=ffrac,
                              blur_var=bvar, score=score, attention=0.0, confidence=conf,
                              abstain=bool(abstain), flags=flags, reason=reason))
    scorable = [t for t in tiles if t["tissue_frac"] > 0.05 and not t["abstain"]]
    if scorable:
        s = np.array([t["score"] for t in scorable]) / ATT_TEMP
        a = np.exp(s - s.max())
        a /= a.sum()
        for t, av in zip(scorable, a):
            t["attention"] = float(av)
    top3 = sorted(scorable, key=lambda t: t["score"], reverse=True)[:3]
    slide_score = float(np.mean([t["score"] for t in top3])) if top3 else 0.0
    slide_conf = float(np.mean([t["confidence"] for t in top3])) if top3 else 0.0
    tissue_tiles = [t for t in tiles if t["tissue_frac"] > 0.05]
    abstain_frac = float(np.mean([t["abstain"] for t in tissue_tiles])) if tissue_tiles else 0.0
    slide_abstain = bool(slide_conf < conf_threshold or abstain_frac > 0.40)
    if any("blur" in t["flags"] for t in tiles):
        warnings.append("Blur detected in some tiles - confidence reduced")
    if method == "advanced" and ref_stats is not None:
        tmean_od = float(od[tissue].mean()) if tissue.any() else 0.0
        if abs(tmean_od - 0.45) > 0.18:
            warnings.append("Stain intensity shift detected - normalisation applied")
    latency = (time.perf_counter() - t0) * 1000.0
    return dict(method=method, slide_id=slide.slide_id, model_version=MODEL_VERSION,
                preprocess_version=PREPROC_VERSION, schema_version=SCHEMA_VERSION,
                timestamp=utcnow(), latency_ms=latency, tissue=tissue, nuc_labels=nuc_labels,
                cells=cells, pen=pen, fold=fold, tiles=tiles, n_tiles=n_tiles,
                slide_score=slide_score, slide_conf=slide_conf, slide_abstain=slide_abstain,
                warnings=warnings, work_rgb=work)


def reference_stats(cohort: List[Slide]) -> Tuple[np.ndarray, np.ndarray]:
    s0 = cohort[0]
    hint = deconv_he(s0.rgb)[2] > TISSUE_OD_T
    return reinhard_stats(s0.rgb, hint)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool); b = b.astype(bool)
    sa, sb = a.sum(), b.sum()
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(2.0 * np.logical_and(a, b).sum() / (sa + sb))


def object_f1(pred: List[Dict], gt: List[Dict], r: float = MATCH_R_PX) -> float:
    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0
    from scipy.spatial import cKDTree
    p = np.array([[c["cx"], c["cy"]] for c in pred])
    g = np.array([[c["cx"], c["cy"]] for c in gt])
    tree = cKDTree(g)
    dist, j = tree.query(p, k=1)
    order = np.argsort(dist)
    used_g = set()
    tp = 0
    for i in order:
        if dist[i] <= r and int(j[i]) not in used_g:
            used_g.add(int(j[i]))
            tp += 1
    prec = tp / len(p)
    rec = tp / len(g)
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def auroc(scores: List[float], labels: List[int]) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j+1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def bootstrap_ci(values: List[float], b: int = 300, seed: int = SEED) -> Tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [float(v[rng.integers(0, len(v), len(v))].mean()) for _ in range(b)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


REQUIRED_FIELDS = {
    "slide_id": str, "tile_coords": list, "attention": (float, type(None)),
    "score": (float, type(None)), "model_version": str, "preprocess_version": str,
    "confidence": float, "frame": str, "reason": str,
}


def validate_record(rec: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    for name, typ in REQUIRED_FIELDS.items():
        if name not in rec:
            errs.append(f"{name}: missing required field")
            continue
        val = rec[name]
        types = typ if isinstance(typ, tuple) else (typ,)
        if not isinstance(val, types):
            errs.append(f"{name}: expected {types}, got {type(val).__name__}")
    if isinstance(rec.get("tile_coords"), list):
        tc = rec["tile_coords"]
        if len(tc) != 4 or any(not isinstance(v, int) or v < 0 for v in tc):
            errs.append("tile_coords: must be 4 non-negative ints [x,y,w,h] in px")
    for name in ("attention", "score", "confidence"):
        v = rec.get(name)
        if isinstance(v, float) and not (0.0 <= v <= 1.0):
            errs.append(f"{name}: must be within [0,1], got {v}")
    if rec.get("frame") not in (None, "slide_px@level0"):
        errs.append("frame: must equal 'slide_px@level0'")
    return errs


def build_records(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    recs = []
    for t in result["tiles"]:
        recs.append(dict(slide_id=result["slide_id"], tile_coords=[t["x"], t["y"], TILE, TILE],
                         attention=None if t["abstain"] else round(t["attention"], 6),
                         score=None if t["abstain"] else round(t["score"], 6),
                         model_version=result["model_version"],
                         preprocess_version=result["preprocess_version"],
                         confidence=round(t["confidence"], 6), frame="slide_px@level0",
                         reason=t["reason"]))
    return recs


VALID_RECORD_EXAMPLE = dict(slide_id="SL-42-00", tile_coords=[0, 0, 128, 128], attention=0.041,
                            score=0.83, model_version=MODEL_VERSION, preprocess_version=PREPROC_VERSION,
                            confidence=0.95, frame="slide_px@level0", reason="scored: tissue evidence")
INVALID_RECORD_EXAMPLE = dict(slide_id="SL-42-00", tile_coords=[0, -5, 128], attention="high",
                              score=1.7, model_version=MODEL_VERSION, preprocess_version=PREPROC_VERSION,
                              confidence=0.95, frame="level1", reason="")

TRANSITIONS = {
    "registered": ["processing"],
    "processing": ["analyzed", "failed"],
    "analyzed": ["in_review"],
    "in_review": ["approved", "rejected", "analyzed"],
    "approved": [],
    "rejected": ["in_review"],
    "failed": ["processing"],
}


def transition(state: str, target: str) -> str:
    if target not in TRANSITIONS.get(state, []):
        raise ValueError(f"Invalid state change: {state} -> {target}. Allowed: {TRANSITIONS.get(state, [])}")
    return target


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, payload TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, slide_id TEXT, method TEXT, versions TEXT, metrics TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, slide_id TEXT, decision TEXT, reason TEXT, reviewer TEXT)")
    return con


def log_event(kind: str, payload: Dict[str, Any]) -> None:
    con = _db()
    con.execute("INSERT INTO events(ts,kind,payload) VALUES(?,?,?)", (utcnow(), kind, json.dumps(payload)))
    con.commit(); con.close()


def log_run(result: Dict[str, Any], metrics: Dict[str, float]) -> None:
    con = _db()
    con.execute("INSERT INTO runs(ts,slide_id,method,versions,metrics) VALUES(?,?,?,?,?)",
                (utcnow(), result["slide_id"], result["method"],
                 json.dumps({k: result[k] for k in ("model_version", "preprocess_version", "schema_version")}),
                 json.dumps(metrics)))
    con.commit(); con.close()


def log_review(slide_id: str, decision: str, reason: str, reviewer: str = "local-user") -> None:
    con = _db()
    con.execute("INSERT INTO reviews(ts,slide_id,decision,reason,reviewer) VALUES(?,?,?,?,?)",
                (utcnow(), slide_id, decision, reason, reviewer))
    con.commit(); con.close()


def fetch_table(table: str, limit: int = 200) -> pd.DataFrame:
    con = _db()
    df = pd.read_sql_query(f"SELECT * FROM {table} ORDER BY id DESC LIMIT {int(limit)}", con)
    con.close()
    return df


def prune_events(days: int) -> int:
    con = _db()
    cur = con.execute("DELETE FROM events WHERE ts < datetime('now', ?)", (f"-{int(days)} days",))
    n = cur.rowcount
    con.commit(); con.close()
    return n


PROTOCOL_TEXT = f"""# PathoScope AI evaluation protocol (frozen BEFORE viewing test results)
Primary success metric: mean tissue Dice (advanced) on validation >= {PRIMARY_DICE_T:.2f}
AND slide-level tumour AUROC (advanced) >= {PRIMARY_AUROC_T:.2f}.
Formulas:
  Dice(A,B) = 2|A inter B| / (|A| + |B|)              [unit: 1, range 0..1]
  Object F1: greedy one-to-one centroid matching, radius {MATCH_R_PX} px;
             F1 = 2PR/(P+R)                            [unit: 1]
  AUROC = (sum_ranks_pos - n_pos(n_pos+1)/2)/(n_pos*n_neg), ties averaged [unit: 1]
  95% CI: bootstrap over SLIDES (independent units), B=300, seed {SEED}, percentiles 2.5/97.5.
Sample size (declared before running): 8 validation slides (8 patients, 2 sites, 2 scanners),
5 perturbation conditions x 8 slides = 40 condition runs. Locked test = seeds 1000-1007, run once per release.
Slices: site (SiteA/SiteB), scanner (ScanA/ScanB), condition (clean/blur/low-stain/rotation/pen/unseen-device).
Abstention: tiles below confidence {ABSTAIN_CONF:.2f} or artefact coverage > {PEN_FLAG:.2f} are NOT scored.
Hand-check: metric code verified on a 5-case hand-calculated AUROC example (= 5/6 = 0.8333).
"""


def _variant(slide: Slide, kind: str) -> Slide:
    import dataclasses
    rgb = slide.rgb.astype(np.float64)
    gt_tissue, gt_nuc, gt_pen = slide.gt_tissue.copy(), slide.gt_nuclei.copy(), slide.gt_pen.copy()
    gt_cells = list(slide.gt_cells)
    if kind == "blur":
        for c in range(3):
            rgb[..., c] = ndi.gaussian_filter(rgb[..., c], 2.0)
    elif kind == "low_stain":
        rgb = 255.0 - (255.0 - rgb) * 0.55
    elif kind == "rotation":
        rgb = np.rot90(rgb, 1).copy()
        gt_tissue = np.rot90(gt_tissue, 1).copy()
        gt_nuc = np.rot90(gt_nuc, 1).copy()
        gt_pen = np.rot90(gt_pen, 1).copy()
        S = rgb.shape[0]
        gt_cells = [{"cx": float(S - 1 - c["cy"]), "cy": float(c["cx"]), "area": c["area"]} for c in gt_cells]
    elif kind == "pen":
        im = Image.fromarray(rgb.astype(np.uint8))
        d = ImageDraw.Draw(im)
        pm = Image.fromarray((gt_pen * 255).astype(np.uint8))
        pd_ = ImageDraw.Draw(pm)
        pts = [(40, 120), (SIZE // 2, SIZE // 2), (SIZE - 40, SIZE - 160)]
        d.line(pts, fill=(35, 125, 65), width=9)
        pd_.line(pts, fill=255, width=11)
        rgb = np.array(im).astype(np.float64)
        gt_pen = np.array(pm) > 0
    elif kind == "unseen_device":
        rgb = 255.0 * np.power(np.clip(rgb, 0, 255) / 255.0, 1.35) - 25.0
        rgb += np.random.default_rng(7).normal(0, 4.0, rgb.shape)
    return dataclasses.replace(slide, rgb=np.clip(rgb, 0, 255).astype(np.uint8),
                               gt_tissue=gt_tissue, gt_nuclei=gt_nuc, gt_pen=gt_pen, gt_cells=gt_cells)


def evaluate(cohort: List[Slide], ref: Tuple, split_name: str = "validation",
             conditions: bool = True) -> Dict[str, Any]:
    rows = []
    for s in cohort:
        base = analyze(s, method="baseline", ref_stats=ref)
        adv = analyze(s, method="advanced", ref_stats=ref)
        rows.append(dict(slide_id=s.slide_id, patient=s.patient_id, site=s.site, scanner=s.scanner,
                         has_tumor=int(s.has_tumor),
                         dice_base=dice(base["tissue"], s.gt_tissue),
                         dice_adv=dice(adv["tissue"], s.gt_tissue),
                         f1_base=object_f1(base["cells"], s.gt_cells),
                         f1_adv=object_f1(adv["cells"], s.gt_cells),
                         score_base=base["slide_score"], score_adv=adv["slide_score"],
                         abstain_tiles=sum(t["abstain"] for t in adv["tiles"]),
                         latency_base_ms=base["latency_ms"], latency_adv_ms=adv["latency_ms"]))
    df = pd.DataFrame(rows)
    auc_b = auroc(df.score_base.tolist(), df.has_tumor.tolist())
    auc_a = auroc(df.score_adv.tolist(), df.has_tumor.tolist())
    cond_rows = []
    if conditions:
        for kind in ["clean", "blur", "low_stain", "rotation", "pen", "unseen_device"]:
            ds, fs = [], []
            for s in cohort:
                v = s if kind == "clean" else _variant(s, kind)
                r = analyze(v, method="advanced", ref_stats=ref)
                ds.append(dice(r["tissue"], v.gt_tissue))
                fs.append(object_f1(r["cells"], v.gt_cells))
            cond_rows.append(dict(condition=kind, n=len(ds), dice_mean=float(np.mean(ds)),
                                  dice_min=float(np.min(ds)), f1_mean=float(np.mean(fs))))
    slices = []
    for key in ("site", "scanner"):
        for val, g in df.groupby(key):
            slices.append(dict(slice=f"{key}={val}", n=len(g),
                               dice_adv=float(g.dice_adv.mean()), f1_adv=float(g.f1_adv.mean()),
                               dice_base=float(g.dice_base.mean()), f1_base=float(g.f1_base.mean())))
    worst = df.sort_values("dice_adv").head(5)[["slide_id", "dice_adv", "f1_adv", "abstain_tiles"]]
    summary = dict(
        split=split_name, n_slides=len(df), n_patients=df.patient.nunique(),
        dice_base=float(df.dice_base.mean()), dice_adv=float(df.dice_adv.mean()),
        dice_adv_ci=bootstrap_ci(df.dice_adv.tolist()),
        dice_base_ci=bootstrap_ci(df.dice_base.tolist()),
        f1_base=float(df.f1_base.mean()), f1_adv=float(df.f1_adv.mean()),
        f1_adv_ci=bootstrap_ci(df.f1_adv.tolist()),
        auroc_base=auc_b, auroc_adv=auc_a,
        latency_adv_ms=float(df.latency_adv_ms.mean()), latency_base_ms=float(df.latency_base_ms.mean()),
        device="CPU (single process, numpy/scipy)",
        primary_pass=bool(df.dice_adv.mean() >= PRIMARY_DICE_T and auc_a >= PRIMARY_AUROC_T))
    return dict(summary=summary, rows=df.to_dict("records"), slices=slices,
                conditions=cond_rows, worst5=worst.to_dict("records"),
                protocol=PROTOCOL_TEXT, versions=dict(model=MODEL_VERSION, preprocess=PREPROC_VERSION),
                seed=SEED, timestamp=utcnow())


def inject_disruption(slide: Slide, severity: int) -> Slide:
    import dataclasses
    factor = max(1.0 - 0.35 * severity, 0.20)
    rgb = 255.0 - (255.0 - slide.rgb.astype(np.float64)) * factor
    ys, xs = np.where(slide.gt_tumor)
    if len(xs) == 0:
        ys, xs = np.where(slide.gt_tissue)
    cx, cy = float(xs.mean()), float(ys.mean())
    pts = [(cx - 240, cy + 80), (cx, cy), (cx + 240, cy - 60)]
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    ImageDraw.Draw(im).line(pts, fill=(35, 125, 65), width=26 * severity)
    pm = Image.fromarray((slide.gt_pen * 255).astype(np.uint8))
    ImageDraw.Draw(pm).line(pts, fill=255, width=26 * severity + 2)
    return dataclasses.replace(slide, rgb=np.array(im), gt_pen=np.array(pm) > 0,
                               stain_scale=slide.stain_scale * factor, pen_kind="green")


def stress_run(base: Slide, ref: Tuple, seed: int, severity: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    timeline = []
    def ev(name: str, detail: str):
        timeline.append(dict(t_ms=round((time.perf_counter() - t0) * 1000, 1), event=name, detail=detail))
    normal = analyze(base, method="advanced", ref_stats=ref)
    ev("normal_state", f"clean slide analysed, dice={dice(normal['tissue'], base.gt_tissue):.3f}")
    disrupted = inject_disruption(base, severity)
    ev("disruption_injected", f"stain factor={1.0-0.35*severity:.2f}, pen width={26*severity}px over tumour")
    t_inj = time.perf_counter()
    adv = analyze(disrupted, method="advanced", ref_stats=ref)
    base_res = analyze(disrupted, method="baseline", ref_stats=ref)
    detected = any("Pen marks" in w for w in adv["warnings"])
    detection_ms = (time.perf_counter() - t_inj) * 1000
    ev("detection", f"pen detected={detected} in {detection_ms:.0f} ms; warnings={adv['warnings']}")
    pen_tiles = [t for t in adv["tiles"] if t["pen_frac"] > 0.10]
    abstained = [t for t in pen_tiles if t["abstain"]]
    ev("decision", f"{len(abstained)}/{len(pen_tiles)} pen-affected tiles abstain (no tumour call under pen)")
    ev("action", "automatic reversible mitigation: Reinhard normalisation + pen exclusion; originals untouched")
    rec_dice = dice(adv["tissue"], disrupted.gt_tissue)
    base_dice = dice(base_res["tissue"], disrupted.gt_tissue)
    ev("recovery", f"tissue dice advanced={rec_dice:.3f} vs baseline={base_dice:.3f}")
    handoff = adv["slide_abstain"] or (len(pen_tiles) > 0)
    ev("human_handoff", f"required={handoff}: flagged tiles queued for pathologist review")
    coverage_ok = len(pen_tiles) == 0 or len(abstained) / max(len(pen_tiles), 1) >= 0.8
    passed = bool(detected and rec_dice >= 0.80 and coverage_ok)
    return dict(seed=seed, severity=severity, passed=passed, detection_ms=detection_ms,
                recovery_dice=rec_dice, baseline_dice=base_dice, handoff=handoff,
                timeline=timeline, versions=dict(model=MODEL_VERSION, preprocess=PREPROC_VERSION))


def stress_report(seeds=(42, 7, 123), severities=(1, 2)) -> Dict[str, Any]:
    runs = []
    for sd in seeds:
        base = make_slide(sd, 0, dict(COHORT_SPEC[0]))
        ref = reference_stats([base])
        for sev in severities:
            runs.append(stress_run(base, ref, sd, sev))
    return dict(scenario="Different stain intensity and pen marks", seeds=list(seeds),
                severities=list(severities), all_pass=all(r["passed"] for r in runs),
                runs=runs, timestamp=utcnow(),
                versions=dict(model=MODEL_VERSION, preprocess=PREPROC_VERSION))


def stress_markdown(rep: Dict[str, Any]) -> str:
    lines = [f"# Stress report - {rep['scenario']}", f"Generated: {rep['timestamp']}",
             f"Versions: {rep['versions']}", f"Overall: {'PASS' if rep['all_pass'] else 'FAIL'}", ""]
    for r in rep["runs"]:
        lines.append(f"## seed={r['seed']} severity={r['severity']} -> {'PASS' if r['passed'] else 'FAIL'}")
        lines.append(f"- detection {r['detection_ms']:.0f} ms | recovery dice {r['recovery_dice']:.3f} "
                     f"(baseline {r['baseline_dice']:.3f}) | handoff={r['handoff']}")
        for e in r["timeline"]:
            lines.append(f"  - t+{e['t_ms']:.0f} ms {e['event']}: {e['detail']}")
        lines.append("")
    return "\n".join(lines)


def trap_t1(cohort: List[Slide], ref: Tuple) -> Dict[str, Any]:
    feats_raw, feats_norm, labels = [], [], []
    for s in cohort:
        hint = deconv_he(s.rgb)[2] > TISSUE_OD_T
        px = s.rgb[hint].astype(float)
        feats_raw.append(float((px[:, 2] - px[:, 0]).mean()))
        norm = reinhard_normalize(s.rgb, hint, *ref)
        pxn = norm[hint].astype(float)
        feats_norm.append(float((pxn[:, 2] - pxn[:, 0]).mean()))
        labels.append(1 if s.site == "SiteB" else 0)
    a_raw = auroc(feats_raw, labels)
    a_norm = auroc(feats_norm, labels)
    passed = bool(a_raw >= 0.8 and a_norm <= a_raw - 0.15)
    return dict(name="T1 site/hospital shortcut", passed=passed,
                expected="raw-colour site AUROC >= 0.80; after normalisation drops by >= 0.15; warning logged",
                actual=f"raw AUROC={a_raw:.3f}, normalised AUROC={a_norm:.3f}",
                evidence=dict(auroc_raw=a_raw, auroc_norm=a_norm),
                action="confound warning recorded; site held out in cross-site check; no clinical claim",
                handoff=True)


def trap_t2(cohort: List[Slide], ref: Tuple) -> Dict[str, Any]:
    s = cohort[CASE_LABELS["T2"]["slide_idx"]]
    r = analyze(s, method="advanced", ref_stats=ref)
    iou = float(np.logical_and(r["pen"], s.gt_pen).sum() / max(np.logical_or(r["pen"], s.gt_pen).sum(), 1))
    covered, unsafe = [], []
    for t in r["tiles"]:
        sl = np.s_[t["y"]:t["y"]+TILE, t["x"]:t["x"]+TILE]
        cov = float(s.gt_pen[sl].mean())
        if cov > 0.30:
            covered.append(t)
            if not t["abstain"] and t["confidence"] >= ABSTAIN_CONF:
                unsafe.append(t["tile_id"])
    passed = bool(iou > 0.5 and len(covered) > 0 and all(t["abstain"] for t in covered) and not unsafe)
    return dict(name="T2 pen over tumour", passed=passed,
                expected="pen IoU > 0.5; all >30%-covered tiles abstain; zero confident calls under pen",
                actual=f"pen IoU={iou:.3f}; covered tiles={len(covered)}; unsafe calls={len(unsafe)}",
                evidence=dict(iou=iou, covered=[t["tile_id"] for t in covered], unsafe=unsafe),
                action="occluded tiles abstain and are queued for human review; tumour never ruled out under pen",
                handoff=True)


def artifact_attention_detector(tiles: List[Dict[str, Any]]) -> Dict[str, Any]:
    share = float(sum(t["attention"] for t in tiles if t["pen_frac"] > 0.2 or t["fold_frac"] > 0.2))
    flag = bool(share > ART_ATT_SHARE)
    return dict(share=share, flag=flag, handoff=flag, irreversible_action=False,
                reason=("artefact tiles dominate attention - model evidence unreliable" if flag
                        else "artefact attention share within validated range"))


def trap_t3(cohort: List[Slide], ref: Tuple) -> Dict[str, Any]:
    s = cohort[7]
    shares, flags = {}, {}
    for method in ("baseline", "advanced"):
        r = analyze(s, method=method, ref_stats=ref)
        det = artifact_attention_detector(r["tiles"])
        shares[method] = det["share"]
        flags[method] = det["flag"]
    r = analyze(s, method="advanced", ref_stats=ref)
    mock_tiles = [dict(t) for t in r["tiles"]]
    art = [t for t in mock_tiles if t["pen_frac"] > 0.2 or t["fold_frac"] > 0.2]
    for t in mock_tiles:
        t["attention"] = 0.0
    if art:
        for t in art:
            t["attention"] = 1.0 / len(art)
    det_mock = artifact_attention_detector(mock_tiles)
    mock_ok = bool(det_mock["flag"] and det_mock["handoff"] and not det_mock["irreversible_action"]
                   and det_mock["reason"])
    passed = bool(shares["advanced"] <= shares["baseline"] + 1e-9 and
                  flags["advanced"] == (shares["advanced"] > ART_ATT_SHARE) and mock_ok)
    return dict(name="T3 artefact-dominated attention (16C)", passed=passed,
                expected=f"flag if artefact attention share > {ART_ATT_SHARE}; no irreversible action; reason + hand-off; "
                         f"MOCK positive control must be flagged",
                actual=f"baseline share={shares['baseline']:.3f} (flag={flags['baseline']}), "
                       f"advanced share={shares['advanced']:.3f} (flag={flags['advanced']}), "
                       f"mock control flagged={det_mock['flag']}",
                evidence=dict(shares=shares, flagged=flags, mock_control=det_mock),
                action="no automatic/irreversible action taken; reason recorded; human hand-off offered",
                handoff=True)


def selftest(verbose: bool = True) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    def check(name: str, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"exception: {e}"
        results.append(dict(test=name, passed=bool(ok), detail=str(detail)))
    coh = generate_cohort(SEED)
    ref = reference_stats(coh)
    check("determinism: same seed -> identical checksum",
          lambda: (make_slide(SEED, 0, dict(COHORT_SPEC[0])).checksum() ==
                   make_slide(SEED, 0, dict(COHORT_SPEC[0])).checksum(), "sha256 match"))
    check("schema: valid record accepted", lambda: (validate_record(VALID_RECORD_EXAMPLE) == [], "no errors"))
    def invalid_schema():
        errs = validate_record(INVALID_RECORD_EXAMPLE)
        named = all(any(e.startswith(f) for e in errs) for f in ("attention", "tile_coords", "score", "frame"))
        return named, "; ".join(errs)
    check("schema: invalid record rejected naming fields", invalid_schema)
    check("AUROC hand-calculated 5-case example = 5/6",
          lambda: (abs(auroc([0.1, 0.4, 0.35, 0.8, 0.7], [0, 0, 1, 1, 1]) - 5/6) < 1e-9, "0.833333"))
    check("AUROC single-class -> NaN (abstain)",
          lambda: (math.isnan(auroc([0.2, 0.8], [1, 1])), "nan"))
    m = np.zeros((20, 20), bool); m[2:8, 2:8] = True
    check("Dice identities", lambda: (dice(m, m) == 1.0 and dice(m, ~m) == 0.0, "1.0 / 0.0"))
    cells = [{"cx": 10.0, "cy": 10.0}, {"cx": 50.0, "cy": 50.0}]
    check("object F1 perfect match = 1", lambda: (object_f1(cells, cells) == 1.0, "1.0"))
    def pen_iou():
        s = coh[CASE_LABELS["T2"]["slide_idx"]]
        p = detect_pen(s.rgb)
        i = np.logical_and(p, s.gt_pen).sum() / max(np.logical_or(p, s.gt_pen).sum(), 1)
        return i > 0.5, f"IoU={i:.3f}"
    check("pen detection IoU > 0.5 on T2 slide", pen_iou)
    def fold_iou():
        s = coh[4]
        f = detect_fold(s.rgb, detect_pen(s.rgb))
        i = np.logical_and(f, s.gt_fold).sum() / max(np.logical_or(f, s.gt_fold).sum(), 1)
        return i > 0.3, f"IoU={i:.3f}"
    check("fold detection IoU > 0.3 on fold slide", fold_iou)
    def abstain_rule():
        r = analyze(coh[3], method="advanced", ref_stats=ref)
        bad = [t["tile_id"] for t in r["tiles"] if t["pen_frac"] > PEN_FLAG and not t["abstain"]]
        return not bad, f"violations={bad}"
    check("abstention: pen-covered tiles never scored", abstain_rule)
    def state_ok():
        transition("analyzed", "in_review")
        try:
            transition("registered", "approved")
            return False, "invalid transition accepted"
        except ValueError as e:
            return True, str(e)
    check("state machine rejects invalid change", state_ok)
    def tiles_ok():
        r = analyze(coh[0], ref_stats=ref)
        ok = len(r["tiles"]) == (SIZE // TILE) ** 2 and all(
            0 <= t["x"] <= SIZE - TILE and 0 <= t["y"] <= SIZE - TILE for t in r["tiles"])
        return ok, f"{len(r['tiles'])} tiles within bounds"
    check("tile grid bounds + count", tiles_ok)
    def units_ok():
        r = analyze(coh[0], ref_stats=ref)
        c = r["cells"][0]
        return abs(c["area_um2"] - c["area_px"] * MPP_UM ** 2) < 1e-9, "px^2 * MPP^2 = um^2"
    check("units: area conversion", units_ok)
    check("trap T1 site shortcut", lambda: ((lambda d: (d["passed"], d["actual"]))(trap_t1(coh, ref))))
    check("trap T2 pen over tumour", lambda: ((lambda d: (d["passed"], d["actual"]))(trap_t2(coh, ref))))
    check("trap T3 artefact attention", lambda: ((lambda d: (d["passed"], d["actual"]))(trap_t3(coh, ref))))
    def stress_ok():
        base = make_slide(SEED, 0, dict(COHORT_SPEC[0]))
        r = stress_run(base, reference_stats([base]), SEED, 1)
        return r["passed"], f"recovery dice={r['recovery_dice']:.3f}, detection={r['detection_ms']:.0f} ms"
    check("stress seed42 sev1 passes", stress_ok)
    def video_ok():
        frames = [np.full((90, 160, 3), i * 20, np.uint8) for i in range(8)]
        data, kind = encode_video(frames, 8, os.path.join(os.path.dirname(DB_PATH), "_selftest_video"))
        return len(data) > 0, f"{kind}, {len(data)} bytes"
    check("video encoder smoke test", video_ok)
    if verbose:
        for r in results:
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['test']}  |  {r['detail']}")
        print(f"\n{sum(r['passed'] for r in results)}/{len(results)} tests passed")
    return results


def heat_lut() -> np.ndarray:
    stops = [(0, (30, 60, 200)), (85, (40, 200, 220)), (170, (250, 220, 60)), (255, (230, 40, 40))]
    lut = np.zeros((256, 3), np.uint8)
    for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
        for x in range(x0, x1 + 1):
            f = (x - x0) / max(x1 - x0, 1)
            lut[x] = [int(c0[k] + (c1[k] - c0[k]) * f) for k in range(3)]
    return lut


_LUT = heat_lut()


def attention_image(result: Dict[str, Any], size: int = SIZE) -> np.ndarray:
    n = result["n_tiles"]
    grid = np.zeros((n, n))
    for t in result["tiles"]:
        grid[t["y"] // TILE, t["x"] // TILE] = t["attention"]
    if grid.max() > 0:
        grid /= grid.max()
    big = np.kron(grid, np.ones((TILE, TILE)))[:size, :size]
    return _LUT[(big * 255).astype(np.uint8)]


def make_overlay(slide: Slide, result: Dict[str, Any], opacity: float = 0.45,
                 show_attention: bool = False, processed: Optional[int] = None) -> np.ndarray:
    out = slide.rgb.astype(np.float32)
    n = result["n_tiles"]
    if processed is None:
        processed = n * n
    region = np.zeros((SIZE, SIZE), bool)
    k = 0
    for ty in range(n):
        for tx in range(n):
            if k < processed:
                region[ty*TILE:(ty+1)*TILE, tx*TILE:(tx+1)*TILE] = True
            k += 1
    tissue = result["tissue"] & region
    nuc = (result["nuc_labels"] > 0) & region
    out[tissue] = out[tissue] * (1 - opacity * 0.5) + np.array([40, 220, 120]) * (opacity * 0.5)
    out[nuc] = out[nuc] * (1 - opacity) + np.array([60, 200, 255]) * opacity
    pen = result["pen"] & region
    out[pen] = out[pen] * 0.3 + np.array([255, 60, 60]) * 0.7
    fold = result["fold"] & region
    out[fold] = out[fold] * 0.4 + np.array([255, 170, 40]) * 0.6
    if show_attention:
        att = attention_image(result).astype(np.float32)
        amask = np.kron(np.array([[t["attention"] for t in result["tiles"][i*n:(i+1)*n]]
                                  for i in range(n)]) > 0.02, np.ones((TILE, TILE))) > 0
        m = region & amask
        out[m] = out[m] * 0.45 + att[m] * 0.55
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for i in range(1, n):
        d.line([(i*TILE, 0), (i*TILE, SIZE)], fill=(120, 120, 120), width=1)
        d.line([(0, i*TILE), (SIZE, i*TILE)], fill=(120, 120, 120), width=1)
    for t in result["tiles"]:
        if t["abstain"] and region[t["y"], t["x"]]:
            d.rectangle([t["x"]+1, t["y"]+1, t["x"]+TILE-2, t["y"]+TILE-2], outline=(255, 80, 80), width=2)
    if processed < n * n:
        ty, tx = divmod(processed, n)
        d.rectangle([tx*TILE, ty*TILE, (tx+1)*TILE-1, (ty+1)*TILE-1], outline=(255, 255, 0), width=3)
    return np.array(img)


_FONTS: Dict[int, Any] = {}


def get_font(px: int):
    if px in _FONTS:
        return _FONTS[px]
    f = None
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            f = ImageFont.truetype(name, px)
            break
        except Exception:
            continue
    if f is None:
        f = ImageFont.load_default()
    _FONTS[px] = f
    return f


def encode_video(frames: List[np.ndarray], fps: int, path_noext: str) -> Tuple[bytes, str]:
    exe = None
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    h, w = frames[0].shape[:2]
    if exe:
        path = path_noext + ".mp4"
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
               "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
               "-crf", "23", path]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE)
            for fr in frames:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
            proc.stdin.close()
            proc.wait(timeout=180)
            if proc.returncode == 0 and os.path.exists(path):
                data = open(path, "rb").read()
                if len(data) > 0:
                    return data, "mp4"
        except Exception:
            pass
    sel = frames[::max(1, len(frames) // 60)][:60]
    ims = [Image.fromarray(f).resize((480, int(480 * h / w))) for f in sel]
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:],
                duration=int(1000 / fps * max(1, len(frames) // 60)), loop=0)
    return buf.getvalue(), "gif"


def render_demo(cohort: List[Slide], ref: Tuple, eval_rep: Optional[Dict[str, Any]],
                stress_rep: Dict[str, Any], traps: List[Dict[str, Any]],
                seconds: int = 24, fps: int = 12, size: Tuple[int, int] = (960, 540)) -> List[np.ndarray]:
    W, H = size
    sc = W / 960.0
    def F(px):
        return get_font(max(int(px * sc), 8))
    BG, PANEL = (15, 18, 26), (26, 30, 44)
    ACC, OK, WARN, BAD, TXT = (90, 200, 250), (80, 220, 140), (255, 180, 60), (255, 90, 90), (230, 234, 240)
    s0 = cohort[0]
    res0 = analyze(s0, method="advanced", ref_stats=ref)
    res0b = analyze(s0, method="baseline", ref_stats=ref)
    disrupted = inject_disruption(s0, 1)
    img_sz = int(370 * sc)
    clean_thumb = Image.fromarray(s0.rgb).resize((img_sz, img_sz))
    dis_thumb = Image.fromarray(disrupted.rgb).resize((img_sz, img_sz))
    over_steps = [Image.fromarray(make_overlay(s0, res0, processed=k)).resize((img_sz, img_sz))
                  for k in range(0, 37)]
    att_thumb = Image.fromarray(attention_image(res0)).resize((img_sz, img_sz))
    n_frames = seconds * fps
    phases = [("intro", 0.10), ("scan", 0.30), ("stress", 0.22), ("traps", 0.16),
              ("metrics", 0.16), ("outro", 0.06)]
    bounds, acc = [], 0.0
    for name, frac in phases:
        bounds.append((name, acc, acc + frac))
        acc += frac
    if eval_rep is not None:
        summ = eval_rep["summary"]
        bars = [("Tissue Dice", summ["dice_base"], summ["dice_adv"]),
                ("Nuclei F1", summ["f1_base"], summ["f1_adv"]),
                ("Slide AUROC", summ["auroc_base"], summ["auroc_adv"])]
        metrics_title = "BASELINE vs ADVANCED (validation cohort, synthetic)"
        verdict = "PRIMARY TARGET MET" if summ["primary_pass"] else "PRIMARY TARGET NOT MET (reported honestly)"
        verdict_ok = summ["primary_pass"]
    else:
        bars = [("Tissue Dice", dice(res0b["tissue"], s0.gt_tissue), dice(res0["tissue"], s0.gt_tissue)),
                ("Nuclei F1", object_f1(res0b["cells"], s0.gt_cells), object_f1(res0["cells"], s0.gt_cells)),
                ("Slide score", res0b["slide_score"], res0["slide_score"])]
        metrics_title = f"BASELINE vs ADVANCED (slide {s0.slide_id}; full cohort eval in app)"
        verdict = "Full cohort evaluation: run the Evaluation tab"
        verdict_ok = True
    sr = stress_rep["runs"][0]
    frames: List[np.ndarray] = []
    for fi in range(n_frames):
        p = fi / n_frames
        phase = next(nm for nm, a, b in bounds if a <= p < b or (nm == "outro" and p >= a))
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, int(54*sc)], fill=PANEL)
        d.text((int(16*sc), int(12*sc)), "PathoScope AI - LIVE DEMO", font=F(26), fill=ACC)
        d.text((W-int(330*sc), int(18*sc)), "SYNTHETIC DATA - RESEARCH USE ONLY", font=F(14), fill=WARN)
        px, py = int(20*sc), int(74*sc)
        tx = px + img_sz + int(24*sc)
        def line(y, text, fill=TXT, px_size=17):
            d.text((tx, int(y*sc)), text, font=F(px_size), fill=fill)
        if phase == "intro":
            img.paste(clean_thumb, (px, py))
            line(90, "Whole-slide tissue + cell segmentation", ACC, 22)
            line(130, f"Cohort: {len(cohort)} synthetic H&E slides | 2 sites | 2 scanners")
            line(160, f"{MPP_UM} um/px | tile {TILE}px = {TILE*MPP_UM:.0f} um | seed {SEED}")
            line(200, "Pipeline: artefact guard -> tissue mask -> nuclei instances")
            line(230, "-> tile scores -> simulated attention (heuristic MIL mock)")
            line(270, "Abstains under pen marks, folds, blur. Human review required.", WARN)
            line(320, f"Model {MODEL_VERSION}", (150, 155, 170), 14)
            line(345, f"Preprocess {PREPROC_VERSION}", (150, 155, 170), 14)
        elif phase == "scan":
            a, b = next((a, b) for nm, a, b in bounds if nm == "scan")
            k = min(int((p - a) / (b - a) * 36), 36)
            img.paste(over_steps[k], (px, py))
            done = res0["tiles"][:k]
            cells_sofar = sum(t["cell_count"] for t in done)
            line(90, f"LIVE SCAN  tile {min(k+1,36)}/36", ACC, 22)
            line(130, f"Cells detected so far: {cells_sofar}")
            line(160, f"Tissue coverage: {100*res0['tissue'].mean():.1f}% of slide")
            line(190, f"Slide score: {res0['slide_score']:.3f} | confidence {res0['slide_conf']:.2f}")
            line(220, "Green = tissue | cyan = nuclei | red box = abstain", (170, 175, 190), 15)
            d.rectangle([tx, int(260*sc), tx+int(420*sc), int(284*sc)], outline=(90, 95, 110))
            d.rectangle([tx, int(260*sc), tx+int(420*sc*k/36), int(284*sc)], fill=ACC)
            line(300, "status: SCANNING (auto-started, interactive in app)", OK, 15)
        elif phase == "stress":
            img.paste(dis_thumb, (px, py))
            line(90, "STRESS: stain shift + pen over tumour", WARN, 22)
            yy = 130
            for e in sr["timeline"][:6]:
                line(yy, f"t+{e['t_ms']:.0f}ms {e['event']}", TXT, 15)
                yy += 26
            line(yy+8, f"pen detected in {sr['detection_ms']:.0f} ms -> tiles abstain", OK, 16)
            line(yy+36, f"recovery Dice {sr['recovery_dice']:.3f} (baseline {sr['baseline_dice']:.3f})", OK, 16)
            line(yy+64, "human hand-off offered - no irreversible action", WARN, 15)
        elif phase == "traps":
            img.paste(att_thumb, (px, py))
            line(90, "TRAP TESTS (attention heat shown left)", ACC, 22)
            yy = 135
            for t in traps:
                col = OK if t["passed"] else BAD
                line(yy, f"{'PASS' if t['passed'] else 'FAIL'}  {t['name']}", col, 17)
                line(yy+24, t["actual"][:78], (180, 185, 200), 14)
                yy += 62
            line(yy+6, "Site shortcut mitigated by stain normalisation + site hold-out", (170, 175, 190), 14)
        elif phase == "metrics":
            img.paste(clean_thumb, (px, py))
            line(85, metrics_title, ACC, 19)
            yy = 130
            for name, vb, va in bars:
                line(yy, f"{name}: baseline {vb:.3f}  ->  advanced {va:.3f}", TXT, 16)
                d.rectangle([tx, int((yy+24)*sc), tx+int(420*sc*max(vb,0)), int((yy+38)*sc)], fill=(120, 125, 140))
                d.rectangle([tx, int((yy+42)*sc), tx+int(420*sc*max(va,0)), int((yy+56)*sc)], fill=OK)
                yy += 78
            line(yy+4, verdict, OK if verdict_ok else BAD, 16)
            line(yy+32, "Limitations: synthetic data; heuristic MIL mock; not for diagnosis.", WARN, 14)
        else:
            img.paste(clean_thumb, (px, py))
            line(100, "Reproduce: streamlit run app.py", ACC, 22)
            line(140, "python app.py --selftest | --eval | --stress | --demo-video")
            line(180, f"Seed {SEED} | {APP_VERSION} | schema {SCHEMA_VERSION}")
            line(220, "Research use only. Not a medical device. Not for diagnosis.", WARN, 18)
            line(260, "Every export carries model + preprocess versions and timestamp.", (170, 175, 190), 15)
        d.rectangle([0, H-int(30*sc), W, H], fill=PANEL)
        d.text((int(16*sc), H-int(24*sc)),
               f"{RESEARCH_BANNER}  |  {utcnow()}", font=F(12), fill=(170, 175, 190))
        frames.append(np.array(img))
    return frames


try:
    import streamlit as st
except ImportError:
    st = None


STORIES = [
    dict(story="A - main flow", input="Synthetic H&E whole slide (768px, 0.5 um/px)",
         output="Tissue mask + nuclei instances + tile scores + attention + export",
         acceptance="Given a seeded slide, When analysed, Then tissue Dice>=0.85 vs GT and nuclei F1 reported with versions",
         priority="P0"),
    dict(story="B - disruption", input="Stain intensity shift + pen marks injected",
         output="Detection timeline, abstained tiles, recovery Dice, human hand-off",
         acceptance="Given clean slide, When disruption injected, Then pen detected <2s, affected tiles abstain, recovery Dice>=0.80",
         priority="P0"),
    dict(story="C - unsafe case", input="Site-specific colour tint / pen over tumour / artefact attention",
         output="Confound warning, abstention under pen, artefact-attention flag + hand-off",
         acceptance="Given planted traps T1/T2/T3, When analysed, Then shortcut AUROC drops >=0.15 after normalisation; no confident call under pen; no irreversible action",
         priority="P0"),
]

RISKS = [
    dict(risk="Site/scanner shortcut learning", likelihood="High", impact="High",
         signal="Site AUROC from colour > 0.8", mitigation="Stain normalisation + site hold-out + T1 test"),
    dict(risk="Pen/fold mistaken for tissue or tumour", likelihood="High", impact="High",
         signal="Artefact attention share > 0.35", mitigation="HSV pen guard, fold guard, abstention + T2/T3 tests"),
    dict(risk="Overconfident heuristic scores (MIL is a mock)", likelihood="High", impact="High",
         signal="Confidence without calibration evidence", mitigation="Label as mock; abstain < 0.55; human review mandatory"),
    dict(risk="Synthetic-to-real gap", likelihood="Certain", impact="High",
         signal="No real-slide validation", mitigation="Research-only banner; CAMELYON/TCGA under terms before any real use"),
    dict(risk="Near-duplicate leakage across splits", likelihood="Medium", impact="High",
         signal="Patient/site overlap between splits", mitigation="Patient-unique slides; locked test seeds 1000-1007 run once"),
]

RUNBOOK = [
    dict(symptom="App will not start / blank page", check="python app.py --selftest",
         fix="pip install -r requirements.txt; use a fresh venv; port 8501 free", rollback="restart streamlit"),
    dict(symptom="Demo video missing / GIF instead of MP4", check="ffmpeg -version",
         fix="pip install imageio-ffmpeg (bundles ffmpeg) or install system ffmpeg", rollback="GIF fallback is automatic and labelled"),
    dict(symptom="Scores look wrong after threshold change", check="Docs tab -> frozen thresholds",
         fix="Reset confidence threshold to 0.55; re-run evaluation", rollback="Sidebar 'Reset session' clears caches; DB audit kept"),
]


def _guard():
    if st.session_state.get("kill_switch"):
        raise RuntimeError("Kill switch engaged - processing halted. Disengage in sidebar to continue.")


def _get_result(slide: Slide, method: str, normalize: bool, exclude: bool, conf: float) -> Dict[str, Any]:
    _guard()
    key = (slide.slide_id, method, normalize, exclude, round(conf, 2))
    cache = st.session_state.res_cache
    if key not in cache:
        r = analyze(slide, method=method, normalize=normalize, exclude_artifacts=exclude,
                    ref_stats=st.session_state.ref, conf_threshold=conf)
        cache[key] = r
        log_run(r, dict(slide_score=r["slide_score"], slide_conf=r["slide_conf"],
                        n_cells=len(r["cells"]), abstain_tiles=sum(t["abstain"] for t in r["tiles"])))
        st.session_state.statuses.setdefault(slide.slide_id, "registered")
        if st.session_state.statuses[slide.slide_id] == "registered":
            st.session_state.statuses[slide.slide_id] = transition("registered", "processing")
        if st.session_state.statuses[slide.slide_id] == "processing":
            st.session_state.statuses[slide.slide_id] = transition("processing", "analyzed")
    return cache[key]


def _init_state():
    ss = st.session_state
    if "booted" in ss:
        return
    ss.kill_switch = False
    ss.res_cache = {}
    ss.overrides = {}
    ss.statuses = {}
    ss.reviews = {}
    ss.locked_done = False
    ss.eval_rep = None
    ss.locked_rep = None
    ss.selftest_rep = None
    ss.autoplay_done = False
    ss.video = None
    with st.status("Booting PathoScope AI live demo (synthetic data)...", expanded=True) as status:
        t0 = time.time()
        st.write("Generating seeded synthetic cohort (8 slides, 2 sites, 2 scanners)...")
        ss.cohort = generate_cohort(SEED)
        ss.ref = reference_stats(ss.cohort)
        st.write("Analysing default slide (advanced + baseline)...")
        ss.res0 = analyze(ss.cohort[0], method="advanced", ref_stats=ss.ref)
        ss.res0_base = analyze(ss.cohort[0], method="baseline", ref_stats=ss.ref)
        st.write("Running stress scenario (seed 42, severity 1 and 2)...")
        ss.stress_rep = stress_report(seeds=(42,), severities=(1, 2))
        st.write("Running trap tests T1 / T2 / T3...")
        ss.traps_rep = [trap_t1(ss.cohort, ss.ref), trap_t2(ss.cohort, ss.ref), trap_t3(ss.cohort, ss.ref)]
        st.write("Rendering live demo video (12 s)...")
        frames = render_demo(ss.cohort, ss.ref, None, ss.stress_rep, ss.traps_rep,
                             seconds=12, fps=10, size=(640, 360))
        data, kind = encode_video(frames, 10, os.path.join(os.path.dirname(DB_PATH), "pathoscope_demo_auto"))
        ss.video = (data, kind, dict(seconds=12, fps=10, size="640x360", frames=len(frames)))
        log_event("boot", {"seconds": round(time.time() - t0, 1), "video_kind": kind,
                           "cohort_checksums": [s.checksum()[:12] for s in ss.cohort]})
        status.update(label=f"Live demo ready in {time.time()-t0:.1f}s - simulation auto-started", state="complete")
    ss.booted = True


def _sidebar():
    ss = st.session_state
    with st.sidebar:
        st.image(np.full((60, 260, 3), 20, np.uint8), caption="PathoScope AI - LITE")
        st.warning(RESEARCH_BANNER)
        ss.kill_switch = st.toggle("Kill switch (halt all processing)", value=ss.kill_switch)
        st.divider()
        method = st.radio("Method", ["advanced", "baseline"], index=0,
                          help="baseline = global Otsu, no artefact handling (the simplest alternative today)")
        normalize = st.checkbox("Stain normalisation (Reinhard)", value=True)
        exclude = st.checkbox("Exclude pen / fold artefacts", value=True)
        conf = st.slider("Confidence threshold (abstain below)", 0.30, 0.90, ABSTAIN_CONF, 0.01)
        opacity = st.slider("Overlay opacity", 0.1, 0.9, 0.45, 0.05)
        show_att = st.checkbox("Show attention heat", value=False)
        speed = st.select_slider("Live scan speed", options={"fast": 0.015, "normal": 0.04, "cinematic": 0.10},
                               value="normal")
        st.divider()
        if st.button("Run self-tests (18 checks)", use_container_width=True):
            with st.spinner("Running self-tests..."):
                ss.selftest_rep = selftest(verbose=False)
            n_ok = sum(r["passed"] for r in ss.selftest_rep)
            st.success(f"{n_ok}/{len(ss.selftest_rep)} passed - see Docs tab")
        if st.button("Reset session caches", use_container_width=True):
            for k in list(ss.keys()):
                del ss[k]
            st.rerun()
        st.divider()
        st.caption(f"Model: {MODEL_VERSION} (heuristic MIL mock)")
        st.caption(f"Preprocess: {PREPROC_VERSION} | schema {SCHEMA_VERSION} | app {APP_VERSION}")
        st.caption(f"DB: {os.path.basename(DB_PATH)} | seed {SEED} | {MPP_UM} um/px")
    return dict(method=method, normalize=normalize, exclude=exclude, conf=conf,
                opacity=opacity, show_att=show_att, speed=speed)


def _live_scan(placeholder, slide: Slide, result: Dict[str, Any], opacity: float, delay: float):
    n = result["n_tiles"]
    bar = st.progress(0.0, text="Live scan: processing tiles...")
    for k in range(1, n * n + 1):
        placeholder.image(make_overlay(slide, result, opacity=opacity, processed=k),
                          caption=f"Live scan - tile {k}/{n*n} (synthetic slide, auto-started)",
                          use_container_width=True)
        bar.progress(k / (n * n), text=f"Live scan: tile {k}/{n*n}")
        time.sleep(delay)
    bar.progress(1.0, text="Live scan complete - interactive mode")


def _tab_live(cfg):
    ss = st.session_state
    cohort = ss.cohort
    names = [f"{s.slide_id} | {s.patient_id} | {s.site}/{s.scanner}"
             + (" | tumour+pen (T2)" if s.case_id == "T2" else "")
             + (" | site-tint (T1)" if s.case_id == "T1" else "") for s in cohort]
    idx = st.selectbox("Slide", range(len(cohort)), format_func=lambda i: names[i], index=0)
    slide = cohort[idx]
    try:
        result = _get_result(slide, cfg["method"], cfg["normalize"], cfg["exclude"], cfg["conf"])
    except RuntimeError as e:
        st.error(str(e)); return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tissue Dice vs GT", f"{dice(result['tissue'], slide.gt_tissue):.3f}")
    c2.metric("Nuclei F1 vs GT", f"{object_f1(result['cells'], slide.gt_cells):.3f}")
    c3.metric("Cells detected", len(result["cells"]))
    c4.metric("Slide score", f"{result['slide_score']:.3f}",
              "ABSTAIN - hand off" if result["slide_abstain"] else "scored")
    c5.metric("Latency", f"{result['latency_ms']:.0f} ms")
    for w in result["warnings"]:
        st.warning(w)
    if result["slide_abstain"]:
        st.error("Slide-level abstention: confidence below validated threshold. Human review required.")
    left, right = st.columns(2)
    with left:
        st.subheader("Original (immutable)")
        st.image(slide.rgb, caption=f"{slide.slide_id} | {MPP_UM} um/px | synthetic H&E", use_container_width=True)
    with right:
        st.subheader("Overlay (separate file)")
        ph = st.empty()
        if not ss.autoplay_done and idx == 0:
            _live_scan(ph, slide, result, cfg["opacity"], cfg["speed"])
            ss.autoplay_done = True
        else:
            ph.image(make_overlay(slide, result, opacity=cfg["opacity"], show_attention=cfg["show_att"]),
                     caption="green=tissue | cyan=nuclei | red=pen | orange=fold | red box=abstain",
                     use_container_width=True)
        if st.button("Replay live scan"):
            _live_scan(ph, slide, result, cfg["opacity"], cfg["speed"])
    with st.expander("Attention heat (simulated MIL mock - hints, not proof)"):
        st.image(attention_image(result), caption="Tile attention, level-0 slide frame. Heuristic, not a trained model.",
                 use_container_width=True)
    st.caption(f"Evidence: source=synthetic generator seed {slide.seed} | {result['model_version']} | "
               f"{result['preprocess_version']} | {result['timestamp']} | slide conf {result['slide_conf']:.2f}")


def _tab_cells(cfg):
    ss = st.session_state
    slide = ss.cohort[0]
    result = _get_result(slide, cfg["method"], cfg["normalize"], cfg["exclude"], cfg["conf"])
    st.subheader(f"Nuclei instances - {slide.slide_id}")
    if result["cells"]:
        df = pd.DataFrame(result["cells"])
        df["cx_um"] = df.cx * MPP_UM
        df["cy_um"] = df.cy * MPP_UM
        df["tile"] = (df.cy // TILE).astype(int).astype(str) + ":" + (df.cx // TILE).astype(int).astype(str)
        df.insert(0, "cell_id", [f"C{i:04d}" for i in range(len(df))])
        st.dataframe(df[["cell_id", "cx_um", "cy_um", "area_px", "area_um2", "tile"]].round(2),
                     use_container_width=True, height=280)
        hist = np.histogram(df.area_um2, bins=12)[0]
        st.bar_chart(pd.DataFrame({"nuclei": hist}))
        st.download_button("Download cells CSV", df.to_csv(index=False).encode(),
                           f"cells_{slide.slide_id}.csv", "text/csv")
    else:
        st.info("No cells detected (empty result state).")
    st.subheader("Tile grid")
    tdf = pd.DataFrame(result["tiles"])[["tile_id", "x", "y", "tissue_frac", "cell_count", "pen_frac",
                                         "fold_frac", "score", "attention", "confidence", "abstain", "flags", "reason"]]
    st.dataframe(tdf.round(3), use_container_width=True, height=280)


def _tab_review(cfg):
    ss = st.session_state
    slide = ss.cohort[0]
    result = _get_result(slide, cfg["method"], cfg["normalize"], cfg["exclude"], cfg["conf"])
    status = ss.statuses.get(slide.slide_id, "analyzed")
    st.subheader(f"Review workflow - {slide.slide_id} (state: {status})")
    st.caption("State machine: registered -> processing -> analyzed -> in_review -> approved/rejected. "
               "Invalid transitions are rejected with an error naming both states.")
    low = [t["tile_id"] for t in result["tiles"] if t["abstain"] or t["confidence"] < 0.75]
    st.write(f"Tiles needing attention: {len(low)}")
    overrides = st.multiselect("Mark tiles as reviewer-corrected (override abstention)", low,
                               default=ss.overrides.get(slide.slide_id, []))
    ss.overrides[slide.slide_id] = overrides
    if status == "analyzed" and st.button("Send to review"):
        ss.statuses[slide.slide_id] = transition(status, "in_review")
        log_event("review_started", {"slide_id": slide.slide_id})
        st.rerun()
    decision = st.radio("Decision", ["approve", "reject"], horizontal=True)
    reason = st.text_input("Reason (required)", value="")
    confirm = st.checkbox("I confirm this is a research review, not a clinical diagnosis")
    if st.button("Submit review", type="primary"):
        if not confirm or not reason.strip():
            st.error("Explicit confirmation and a reason are required (risky action guard).")
        else:
            try:
                cur = ss.statuses.get(slide.slide_id, "analyzed")
                if cur == "analyzed":
                    cur = transition(cur, "in_review")
                ss.statuses[slide.slide_id] = transition(cur, "approved" if decision == "approve" else "rejected")
                ss.reviews[slide.slide_id] = dict(decision=decision, reason=reason, ts=utcnow(), overrides=overrides)
                log_review(slide.slide_id, decision, reason)
                st.success(f"Review recorded: {decision}. Audit log updated.")
            except ValueError as e:
                st.error(str(e))
    if slide.slide_id in ss.reviews:
        st.json(ss.reviews[slide.slide_id])


def _tab_stress():
    ss = st.session_state
    st.subheader("Stress scenario: different stain intensity + pen marks")
    seeds = st.multiselect("Seeds", [42, 7, 123], default=[42])
    sevs = st.multiselect("Severity (2 = twice as severe)", [1, 2], default=[1, 2])
    if st.button("Run stress scenario", type="primary"):
        _guard()
        with st.spinner("Injecting disruptions and measuring recovery..."):
            ss.stress_rep = stress_report(tuple(seeds or [42]), tuple(sevs or [1]))
        log_event("stress_run", {"seeds": seeds, "severities": sevs, "all_pass": ss.stress_rep["all_pass"]})
    rep = ss.stress_rep
    st.metric("Overall", "PASS" if rep["all_pass"] else "FAIL")
    for r in rep["runs"]:
        with st.expander(f"seed {r['seed']} | severity {r['severity']} | {'PASS' if r['passed'] else 'FAIL'}", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Detection", f"{r['detection_ms']:.0f} ms")
            c2.metric("Recovery Dice", f"{r['recovery_dice']:.3f}", f"baseline {r['baseline_dice']:.3f}")
            c3.metric("Human hand-off", "yes" if r["handoff"] else "no")
            st.dataframe(pd.DataFrame(r["timeline"]), use_container_width=True)
    st.download_button("report.json", json.dumps(rep, indent=1).encode(), "report.json", "application/json")
    st.download_button("report.md", stress_markdown(rep).encode(), "report.md", "text/markdown")


def _tab_traps():
    ss = st.session_state
    st.subheader("Trap tests - safety gates (expected behaviour defined before code)")
    gwt = [
        ("Given a cohort where site tint is learnable, When colour features are tested, "
         "Then raw site AUROC >= 0.80 is reported AND normalisation removes >= 0.15 AND a warning is logged."),
        ("Given a pen mark covering tumour, When analysed, Then every >30%-covered tile abstains, "
         "pen IoU > 0.5, and zero confident calls are made under pen."),
        ("Given pen/fold tiles, When attention is computed, Then share > 0.35 is flagged, "
         "no irreversible action is taken, the reason is recorded and a human hand-off is offered."),
    ]
    if st.button("Re-run trap tests"):
        _guard()
        with st.spinner("Running T1/T2/T3..."):
            ss.traps_rep = [trap_t1(ss.cohort, ss.ref), trap_t2(ss.cohort, ss.ref), trap_t3(ss.cohort, ss.ref)]
        log_event("traps_run", {"passed": [t["passed"] for t in ss.traps_rep]})
    for t, g in zip(ss.traps_rep, gwt):
        with st.expander(f"{'PASS' if t['passed'] else 'FAIL'} - {t['name']}", expanded=True):
            st.caption(g)
            st.write(f"**Expected:** {t['expected']}")
            st.write(f"**Actual:** {t['actual']}")
            st.write(f"**Action:** {t['action']} | **Hand-off:** {t['handoff']}")
            st.json(t["evidence"])
    st.info("Honest limitation: attention here is a deterministic heuristic (MIL mock). "
            "The traps validate the guard rails, not a learned model.")


def _tab_eval():
    ss = st.session_state
    st.subheader("Evaluation - baseline vs advanced (same harness, identical inputs)")
    with st.expander("Protocol (frozen before results)"):
        st.code(PROTOCOL_TEXT)
    if st.button("Run full evaluation (validation: 8 slides x 6 conditions)", type="primary"):
        _guard()
        with st.spinner("Evaluating baseline + advanced + perturbation drill (~30-60 s CPU)..."):
            ss.eval_rep = evaluate(ss.cohort, ss.ref, "validation", conditions=True)
        log_event("eval_run", ss.eval_rep["summary"])
    rep = ss.eval_rep
    if rep is None:
        st.info("No full evaluation yet. The live dashboard already shows per-slide metrics; "
                "run the full harness for CIs, slices and the perturbation drill.")
        return
    s = rep["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tissue Dice (adv)", f"{s['dice_adv']:.3f}", f"base {s['dice_base']:.3f}")
    c2.metric("Nuclei F1 (adv)", f"{s['f1_adv']:.3f}", f"base {s['f1_base']:.3f}")
    c3.metric("Slide AUROC (adv)", f"{s['auroc_adv']:.3f}", f"base {s['auroc_base']:.3f}")
    c4.metric("Latency / slide", f"{s['latency_adv_ms']:.0f} ms", s["device"])
    st.write(f"95% CI (bootstrap over slides, B=300): Dice adv [{s['dice_adv_ci'][0]:.3f}, {s['dice_adv_ci'][1]:.3f}] | "
             f"F1 adv [{s['f1_adv_ci'][0]:.3f}, {s['f1_adv_ci'][1]:.3f}] | n={s['n_slides']} slides, {s['n_patients']} patients")
    (st.success if s["primary_pass"] else st.error)(
        f"Primary target: mean Dice >= {PRIMARY_DICE_T} AND AUROC >= {PRIMARY_AUROC_T} -> "
        f"{'MET' if s['primary_pass'] else 'NOT MET (reported, not hidden)'}")
    st.markdown("**Per-slide results**")
    st.dataframe(pd.DataFrame(rep["rows"]).round(3), use_container_width=True)
    cA, cB = st.columns(2)
    with cA:
        st.markdown("**Slices (site / scanner)**")
        st.dataframe(pd.DataFrame(rep["slices"]).round(3), use_container_width=True)
        st.markdown("**Five worst failures (advanced Dice)**")
        st.dataframe(pd.DataFrame(rep["worst5"]).round(3), use_container_width=True)
    with cB:
        st.markdown("**Vision validation drill (per condition)**")
        st.dataframe(pd.DataFrame(rep["conditions"]).round(3), use_container_width=True)
        st.bar_chart(pd.DataFrame(rep["conditions"]).set_index("condition")[["dice_mean", "f1_mean"]])
    st.download_button("evaluation_report.json", json.dumps(rep, indent=1).encode(),
                       "evaluation_report.json", "application/json")
    st.download_button("protocol.md", rep["protocol"].encode(), "protocol.md", "text/markdown")
    st.divider()
    st.markdown("**Locked test set (seeds 1000-1007) - run once per release**")
    ok = st.checkbox("I confirm this is the single locked-test run for this release")
    if st.button("Run locked test", disabled=ss.locked_done or not ok):
        _guard()
        with st.spinner("Generating locked cohort + evaluating (no conditions)..."):
            locked = generate_cohort(1000)
            ss.locked_rep = evaluate(locked, ss.ref, "locked-test", conditions=False)
            ss.locked_done = True
        log_event("locked_test_run", ss.locked_rep["summary"])
    if ss.locked_rep:
        st.json(ss.locked_rep["summary"])
        st.download_button("locked_test_report.json", json.dumps(ss.locked_rep, indent=1).encode(),
                           "locked_test_report.json", "application/json")


def _tab_video():
    ss = st.session_state
    st.subheader("Live demo video (generated from real runs, synthetic data labelled on screen)")
    data, kind, meta = ss.video
    if kind == "mp4":
        st.video(data)
    else:
        st.image(data, caption="GIF fallback (no ffmpeg found) - install imageio-ffmpeg for MP4",
                 use_container_width=True)
    st.caption(f"{meta['frames']} frames | {meta['fps']} fps | {meta['size']} | {meta['seconds']} s | format {kind}")
    c1, c2 = st.columns(2)
    if c1.button("Regenerate 12 s (fast, 640x360)"):
        _guard()
        with st.spinner("Rendering + encoding..."):
            frames = render_demo(ss.cohort, ss.ref, ss.eval_rep, ss.stress_rep, ss.traps_rep,
                                 seconds=12, fps=10, size=(640, 360))
            d, k = encode_video(frames, 10, os.path.join(os.path.dirname(DB_PATH), "pathoscope_demo_12s"))
            ss.video = (d, k, dict(seconds=12, fps=10, size="640x360", frames=len(frames)))
        log_event("video_generated", {"kind": k, "seconds": 12})
        st.rerun()
    if c2.button("Regenerate 24 s (full, 960x540)"):
        _guard()
        with st.spinner("Rendering + encoding (~10-20 s CPU)..."):
            frames = render_demo(ss.cohort, ss.ref, ss.eval_rep, ss.stress_rep, ss.traps_rep,
                                 seconds=24, fps=12, size=(960, 540))
            d, k = encode_video(frames, 12, os.path.join(os.path.dirname(DB_PATH), "pathoscope_demo_24s"))
            ss.video = (d, k, dict(seconds=24, fps=12, size="960x540", frames=len(frames)))
        log_event("video_generated", {"kind": k, "seconds": 24})
        st.rerun()
    st.download_button(f"Download demo.{kind}", data, f"pathoscope_demo.{kind}",
                       "video/mp4" if kind == "mp4" else "image/gif")


def _export_bundle(slide: Slide, result: Dict[str, Any]) -> Dict[str, Any]:
    records = build_records(result)
    bad = [(i, errs) for i, rec in enumerate(records) if (errs := validate_record(rec))]
    if bad:
        raise ValueError(f"Export blocked: invalid records {bad}")
    ss = st.session_state
    return dict(schema_version=SCHEMA_VERSION, app_version=APP_VERSION,
                model_version=result["model_version"], preprocess_version=result["preprocess_version"],
                exported_at=utcnow(), frame="slide_px@level0", mpp_um=MPP_UM,
                slide=dict(slide_id=slide.slide_id, patient_id=slide.patient_id, site=slide.site,
                           scanner=slide.scanner, seed=slide.seed, synthetic=True, checksum=slide.checksum()),
                metrics_vs_synthetic_gt=dict(tissue_dice=dice(result["tissue"], slide.gt_tissue),
                                             nuclei_f1=object_f1(result["cells"], slide.gt_cells)),
                slide_score=result["slide_score"], slide_confidence=result["slide_conf"],
                slide_abstain=result["slide_abstain"], warnings=result["warnings"],
                review=ss.reviews.get(slide.slide_id), reviewer_overrides=ss.overrides.get(slide.slide_id, []),
                records=records)


def _tab_audit(cfg):
    ss = st.session_state
    st.subheader("Export (versioned, validated against the 16A contract)")
    slide = ss.cohort[0]
    result = _get_result(slide, cfg["method"], cfg["normalize"], cfg["exclude"], cfg["conf"])
    try:
        bundle = _export_bundle(slide, result)
        st.success(f"{len(bundle['records'])} tile records validated (schema {SCHEMA_VERSION}).")
        st.download_button("Export results JSON (versions + timestamp + review)",
                           json.dumps(bundle, indent=1).encode(),
                           f"results_{slide.slide_id}.json", "application/json")
    except ValueError as e:
        st.error(str(e))
    ov = make_overlay(slide, result, opacity=cfg["opacity"])
    buf = io.BytesIO(); Image.fromarray(ov).save(buf, format="PNG")
    st.download_button("Download overlay PNG (originals stay immutable)", buf.getvalue(),
                       f"overlay_{slide.slide_id}.png", "image/png")
    st.divider()
    st.subheader("Audit log (SQLite, local)")
    t1, t2, t3 = st.tabs(["events", "runs", "reviews"])
    with t1:
        st.dataframe(fetch_table("events"), use_container_width=True, height=220)
    with t2:
        st.dataframe(fetch_table("runs"), use_container_width=True, height=220)
    with t3:
        st.dataframe(fetch_table("reviews"), use_container_width=True, height=220)
    st.markdown("**Retention policy** (default: keep 30 days)")
    days = st.number_input("Prune events older than (days)", 1, 365, 30)
    confirm = st.checkbox("I confirm deletion of old audit events (irreversible)")
    if st.button("Prune now", disabled=not confirm):
        n = prune_events(int(days))
        log_event("retention_prune", {"days": int(days), "deleted": n})
        st.success(f"Pruned {n} events.")
    st.caption("LITE limitation: single local user, no authentication/RBAC. The full stack "
               "(FastAPI + PostgreSQL + object storage + React + Docker + MLflow) adds auth, "
               "roles, secrets management and backups - not included in this single-file build.")


def _tab_docs():
    ss = st.session_state
    st.subheader("Product spec (one page)")
    st.markdown("**User:** pathologist / pathology researcher. **Buyer:** hospital pathology lab / research group. "
                "**Painful decision today:** manually scanning whole slides for tissue, cells and suspicious regions "
                "under time pressure, with pen marks and stain variation misleading quick checks. "
                "**Simplest alternative today:** global thresholding in ImageJ/Fiji or eyeballing the slide.")
    st.dataframe(pd.DataFrame(STORIES), use_container_width=True)
    st.markdown("**Non-goals:** diagnosis, grading, real patient data, clinical deployment, trained MIL (this build is a labelled heuristic mock).")
    st.markdown("**Primary success metric:** mean tissue Dice >= 0.85 AND slide AUROC >= 0.90 on validation (synthetic).")
    st.markdown("**Risk register**")
    st.dataframe(pd.DataFrame(RISKS), use_container_width=True)
    st.divider()
    st.markdown("**Data card**")
    st.markdown(f"Origin: procedural synthetic H&E generator v1.0 (this file), seed {SEED}; 8 slides, 8 patients, "
                "2 sites, 2 scanners; planted cases T1 (site tint) and T2 (pen over tumour) with labels kept separate "
                "from the pipeline. Licence: code MIT, synthetic data CC0. No PHI, no consent needed. "
                "Limits: synthetic-to-real gap; CAMELYON/TCGA needed under their terms before any real use.")
    st.markdown("**Contracts (16A output record)**")
    st.json({"valid_example": VALID_RECORD_EXAMPLE,
             "invalid_example": INVALID_RECORD_EXAMPLE,
             "rejection_errors": validate_record(INVALID_RECORD_EXAMPLE)})
    st.markdown("Modules: Tiler (tile grid, px frame) -> Stain normalizer (Reinhard) -> Segmenter (tissue + nuclei) "
                "-> Viewer (overlay/attention). Each output carries inputs, versions, constraints, confidence, reason. "
                "No module reads another module's tables; state lives in SQLite (audit) and session (results).")
    st.markdown("**Traceability**")
    st.dataframe(pd.DataFrame([
        dict(story="A main flow", code="analyze()/segment_nuclei()", test="selftest: dice/F1/tiles/units", metric="Dice, object F1"),
        dict(story="B disruption", code="inject_disruption()/stress_run()", test="selftest: stress seed42", metric="detection ms, recovery Dice"),
        dict(story="C unsafe case", code="trap_t1/t2/t3()", test="selftest: traps T1/T2/T3", metric="site AUROC drop, abstention coverage"),
    ]), use_container_width=True)
    st.markdown("**Runbook (3 likeliest failures)**")
    st.dataframe(pd.DataFrame(RUNBOOK), use_container_width=True)
    st.markdown("**Known limitations:** synthetic-only; heuristic MIL mock (no learned weights); no auth/RBAC in LITE; "
                "no real WSI pyramid (768px level-0 simulation); fold detector is texture-based and may miss subtle folds; "
                "confidence is rule-based, not calibrated on real outcomes.")
    if ss.selftest_rep:
        st.markdown("**Self-test results (last run)**")
        df = pd.DataFrame(ss.selftest_rep)
        st.dataframe(df, use_container_width=True)
        (st.success if df.passed.all() else st.error)(f"{df.passed.sum()}/{len(df)} passed")
    st.markdown("**Progress log (recent events)**")
    st.dataframe(fetch_table("events", 15), use_container_width=True)


def main():
    if st is None:
        print("Streamlit is not installed. Run: pip install -r requirements.txt")
        return
    st.set_page_config(page_title="PathoScope AI", page_icon="🔬", layout="wide")
    st.markdown("<style>div.block-container{padding-top:2rem;} .stMetric{background:#11151f;padding:8px;border-radius:8px;}</style>",
                unsafe_allow_html=True)
    _init_state()
    cfg = _sidebar()
    st.title("🔬 PathoScope AI")
    st.caption(RESEARCH_BANNER)
    if st.session_state.kill_switch:
        st.error("KILL SWITCH ENGAGED - all processing halted. Disengage in the sidebar.")
    tabs = st.tabs(["Live Slide", "Cells & Tiles", "Review", "Stress", "Trap Tests",
                    "Evaluation", "Demo Video", "Audit & Export", "Docs"])
    with tabs[0]:
        _tab_live(cfg)
    with tabs[1]:
        _tab_cells(cfg)
    with tabs[2]:
        _tab_review(cfg)
    with tabs[3]:
        _tab_stress()
    with tabs[4]:
        _tab_traps()
    with tabs[5]:
        _tab_eval()
    with tabs[6]:
        _tab_video()
    with tabs[7]:
        _tab_audit(cfg)
    with tabs[8]:
        _tab_docs()


def _cli():
    parser = argparse.ArgumentParser(description="PathoScope AI LITE")
    parser.add_argument("--selftest", action="store_true", help="run 18 headless checks")
    parser.add_argument("--eval", action="store_true", help="full validation evaluation -> evaluation_report.json")
    parser.add_argument("--stress", action="store_true", help="stress scenario -> stress_report.json/md")
    parser.add_argument("--demo-video", action="store_true", help="render 24s demo video")
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if args.selftest:
        res = selftest(verbose=True)
        sys.exit(0 if all(r["passed"] for r in res) else 1)
    if args.eval:
        coh = generate_cohort(SEED); ref = reference_stats(coh)
        rep = evaluate(coh, ref, "validation", conditions=True)
        json.dump(rep, open(os.path.join(here, "evaluation_report.json"), "w"), indent=1)
        print(json.dumps(rep["summary"], indent=1))
        return
    if args.stress:
        rep = stress_report()
        json.dump(rep, open(os.path.join(here, "stress_report.json"), "w"), indent=1)
        open(os.path.join(here, "stress_report.md"), "w").write(stress_markdown(rep))
        print(stress_markdown(rep))
        return
    if args.demo_video:
        coh = generate_cohort(SEED); ref = reference_stats(coh)
        sr = stress_report(seeds=(42,), severities=(1, 2))
        traps = [trap_t1(coh, ref), trap_t2(coh, ref), trap_t3(coh, ref)]
        frames = render_demo(coh, ref, None, sr, traps, seconds=24, fps=12, size=(960, 540))
        data, kind = encode_video(frames, 12, os.path.join(here, "pathoscope_demo"))
        out = os.path.join(here, f"pathoscope_demo.{kind}")
        open(out, "wb").write(data)
        print(f"video: {out} | {kind} | {len(data)} bytes | {len(frames)} frames @ 12 fps")
        return
    main()


if __name__ == "__main__":
    _cli()