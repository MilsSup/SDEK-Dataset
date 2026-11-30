"""Deterministic multi-scale OpenCV proposal extractor + LocalizerNet CNN for full-frame parcel reading."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / 'work' / 'evaluation' / 'deps'
if str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
import cv2  # noqa: E402

from common_v13 import aabb_iou  # noqa: E402


def order_quad_long_horizontal(box_pts: np.ndarray) -> np.ndarray:
    """Order 4 box vertices so edge 0->1 is the longer edge (left->right in upright frame)."""
    pts = np.asarray(box_pts, dtype=np.float64)
    # Order clockwise around center first
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    e0 = np.linalg.norm(pts[1] - pts[0])
    e1 = np.linalg.norm(pts[2] - pts[1])
    if e1 > e0:
        pts = np.roll(pts, -1, axis=0)
    # Orient so edge 0->1 runs roughly left-to-right (or top-to-bottom if vertical)
    dx, dy = pts[1] - pts[0]
    if dx < -abs(dy) * 0.25 or (abs(dx) <= abs(dy) * 0.25 and dy < 0):
        pts = np.roll(pts, 2, axis=0)
    return pts


def crop_quad_pil(im: Image.Image, quad: np.ndarray, rot_deg: int = 0, expand: float = 1.08) -> Image.Image:
    """Rectify an oriented quad from a full image, optionally rotated by 0/90/180/270 deg."""
    q = np.asarray(quad, dtype=np.float64)
    c = q.mean(axis=0)
    q = c + (q - c) * expand
    w = max(10.0, float(np.linalg.norm(q[1] - q[0])))
    h = max(8.0, float(np.linalg.norm(q[3] - q[0])))
    out_im = im.transform(
        (round(w), round(h)),
        Image.Transform.QUAD,
        tuple(q[[0, 3, 2, 1]].ravel()),
        Image.Resampling.BICUBIC,
    )
    if rot_deg == 90:
        out_im = out_im.transpose(Image.Transpose.ROTATE_90)
    elif rot_deg == 180:
        out_im = out_im.transpose(Image.Transpose.ROTATE_180)
    elif rot_deg == 270:
        out_im = out_im.transpose(Image.Transpose.ROTATE_270)
    return out_im


def extract_candidate_quads(im: Image.Image, max_candidates: int = 44) -> list:
    """Extract deterministic oriented candidate regions from a full parcel photograph.

    Combines:
    1. Multi-scale black-hat dark-ink clusters (handles bright & dark packaging).
    2. Bright adaptive-threshold sticker contours with internal text sub-proposals.
    Returns list of dicts with 'quad' (4x2 in original coords) and 'prior_score'.
    """
    orig_w, orig_h = im.size
    work_long = 1024.0
    scale = work_long / max(orig_w, orig_h)
    ww, wh = max(64, round(orig_w * scale)), max(64, round(orig_h * scale))
    gray = np.asarray(im.convert('L').resize((ww, wh), Image.Resampling.BILINEAR), dtype=np.uint8)
    raw_cands = []

    def add_rect(rect, score, inv_scale=1.0 / scale, offset_xy=(0.0, 0.0)):
        (cx, cy), (rw, rh), angle = rect
        if rw < 6 or rh < 6:
            return
        long_s, short_s = max(rw, rh), min(rw, rh)
        aspect = long_s / max(1e-3, short_s)
        if not (1.15 <= aspect <= 6.2):
            return
        pts = cv2.boxPoints(((cx, cy), (rw, rh), angle))
        pts = order_quad_long_horizontal(pts)
        pts = pts * inv_scale + np.asarray(offset_xy, dtype=np.float64)
        # Clamp strictly within image bounds
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(orig_w - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(orig_h - 1))
        orig_long = max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[1]))
        orig_short = min(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[1]))
        if orig_long < 24.0 or orig_short < 10.0 or orig_long > max(orig_w, orig_h) * 0.45:
            return
        raw_cands.append((pts, float(score)))

    # Stream 1: Multi-scale black-hat dark strokes -> directional closing for 4-digit clusters
    for k_bh in (17, 29):
        ker_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (k_bh, k_bh))
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker_bh)
        for thr in (26, 42):
            bw = (bh > thr).astype(np.uint8) * 255
            for kw, kh in ((22, 6), (6, 22), (34, 9), (9, 34)):
                closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
                contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 120 or area > (ww * wh) * 0.08:
                        continue
                    rect = cv2.minAreaRect(cnt)
                    rw, rh = rect[1]
                    if min(rw, rh) < 8 or max(rw, rh) > 260:
                        continue
                    # Score higher when aspect looks like 4 digits (~1.5..3.6) and strong ink contrast
                    asp = max(rw, rh) / max(1.0, min(rw, rh))
                    asp_bonus = 1.0 if 1.4 <= asp <= 3.6 else 0.6
                    mask = np.zeros((wh, ww), dtype=np.uint8)
                    cv2.drawContours(mask, [cnt], -1, 255, -1)
                    ink_mean = float(bh[mask > 0].mean()) / 255.0
                    add_rect(rect, ink_mean * asp_bonus + 0.15)

    # Stream 2: Bright thermal sticker contours -> inspect internal text lines at higher local resolution
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    adap = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 61, -6)
    sticker_closed = cv2.morphologyEx(adap, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(sticker_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sticker_rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (ww * wh) * 0.0025 or area > (ww * wh) * 0.35:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if min(rw, rh) < 28:
            continue
        asp = max(rw, rh) / max(1.0, min(rw, rh))
        if asp > 3.6:
            continue
        hull_area = max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / hull_area
        if solidity < 0.62:
            continue
        sticker_rects.append((area * solidity, rect))

    sticker_rects.sort(key=lambda x: x[0], reverse=True)
    for _, s_rect in sticker_rects[:8]:
        s_pts = order_quad_long_horizontal(cv2.boxPoints(s_rect)) / scale
        # Rectify this sticker in original resolution!
        sw = max(32, round(np.linalg.norm(s_pts[1] - s_pts[0])))
        sh = max(24, round(np.linalg.norm(s_pts[3] - s_pts[0])))
        dst_pts = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(s_pts.astype(np.float32), dst_pts)
        Minv = np.linalg.inv(M)
        patch = cv2.warpPerspective(np.asarray(im.convert('L')), M, (sw, sh))
        # Resize patch to a crisp fixed scale for text-group extraction
        p_scale = min(2.0, 560.0 / max(sw, sh))
        pw, ph = max(32, round(sw * p_scale)), max(24, round(sh * p_scale))
        p_res = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_CUBIC)
        bh_p = cv2.morphologyEx(p_res, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23)))
        bw_p = (bh_p > 30).astype(np.uint8) * 255
        for kw, kh in ((24, 6), (6, 24)):
            cl_p = cv2.morphologyEx(bw_p, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
            sub_cnts, _ = cv2.findContours(cl_p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for sc in sub_cnts:
                s_area = cv2.contourArea(sc)
                if s_area < (pw * ph) * 0.008 or s_area > (pw * ph) * 0.35:
                    continue
                r2 = cv2.minAreaRect(sc)
                pts2 = order_quad_long_horizontal(cv2.boxPoints(r2)) / p_scale
                # Map back to original image coordinates
                pts_orig = cv2.perspectiveTransform(pts2.reshape(1, -1, 2).astype(np.float32), Minv)[0]
                asp = max(r2[1]) / max(1.0, min(r2[1]))
                if 1.15 <= asp <= 5.5:
                    raw_cands.append((pts_orig.astype(np.float64), 0.75 if 1.4 <= asp <= 3.6 else 0.45))

    # Deduplicate heavily overlapping quads (greedy NMS by AABB IoU)
    raw_cands.sort(key=lambda x: x[1], reverse=True)
    kept = []
    for quad, sc in raw_cands:
        if any(aabb_iou(quad, k['quad']) > 0.55 for k in kept):
            continue
        kept.append({'quad': quad, 'prior_score': sc})
        if len(kept) >= max_candidates:
            break
    return kept


class LocalizerNet(nn.Module):
    """Compact ~85K-param CNN scoring whether a 96x48 grayscale patch is an upright 4-digit target."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(64 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def prep_patch_tensor(im: Image.Image, rng=None) -> torch.Tensor:
    """Resize candidate patch to 96x48 grayscale normalized [-1, 1] for LocalizerNet."""
    g = im.convert('L')
    if rng is not None:
        from PIL import ImageEnhance
        g = ImageEnhance.Brightness(g).enhance(float(rng.uniform(0.75, 1.25)))
        g = ImageEnhance.Contrast(g).enhance(float(rng.uniform(0.75, 1.25)))
    g = g.resize((96, 48), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr[None])
