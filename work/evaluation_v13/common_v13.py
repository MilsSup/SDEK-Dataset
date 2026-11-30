"""Shared utilities for v13 experiments (EasyOCR subset, CTC decoding, metrics, geometry)."""
from pathlib import Path
import ast
import hashlib
import json
import math
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_DIR = ROOT / 'work' / 'evaluation_v12' / 'pretrained'


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path: Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def levenshtein(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = nxt
    return row[-1]


def load_easyocr_model():
    """Load the archived EasyOCR VGG+BiLSTM+CTC model without external downloads."""
    src_mod = ast.parse((PRETRAINED_DIR / 'modules.py').read_text(encoding='utf-8'))
    classes = [n for n in src_mod.body if isinstance(n, ast.ClassDef) and n.name in {'VGG_FeatureExtractor', 'BidirectionalLSTM'}]
    ns = {'torch': torch, 'nn': nn}
    exec(compile(ast.Module(body=classes, type_ignores=[]), 'official_architecture_subset', 'exec'), ns)
    src_vgg = ast.parse((PRETRAINED_DIR / 'vgg_model.py').read_text(encoding='utf-8'))
    classes = [n for n in src_vgg.body if isinstance(n, ast.ClassDef) and n.name == 'Model']
    exec(compile(ast.Module(body=classes, type_ignores=[]), 'official_vgg_model', 'exec'), ns)
    cfg = read_json(PRETRAINED_DIR / 'manifest.json')['model']
    model = ns['Model'](1, 256, 256, len(cfg['characters']) + 1)
    state = torch.load(PRETRAINED_DIR / 'english_g2.pth', map_location='cpu', weights_only=True)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model, cfg['characters']


def prep_ocr_tensor(im: Image.Image, rng=None) -> torch.Tensor:
    """AlignCollate grayscale preprocessing matching EasyOCR english_g2."""
    im = im.convert('L')
    if rng is not None:
        im = ImageOps.expand(im, border=max(1, round(min(im.size) * 0.10)), fill=245)
        im = im.rotate(float(rng.uniform(-7.0, 7.0)), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=245)
        im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.65, 1.35)))
        im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.70, 1.40)))
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.15, 0.65))))
    w, h = im.size
    resized_w = max(1, min(192, math.ceil(64 * w / max(1, h))))
    im = im.resize((resized_w, 64), Image.Resampling.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    arr = np.empty((64, 192), dtype=np.float32)
    arr[:, :resized_w] = a
    if resized_w < 192:
        arr[:, resized_w:] = a[:, -1, None]
    return torch.from_numpy(arr[None] / 127.5 - 1.0)


def decode_digits_with_conf(logits: torch.Tensor, alphabet: str):
    """Greedy CTC decode restricted to [blank, 0..9], returning (strings, confidences)."""
    allow = [0] + [alphabet.index(str(i)) + 1 for i in range(10)]
    sub = logits[:, :, allow]
    probs = torch.softmax(sub, dim=2)
    max_p, masked = probs.max(dim=2)
    out = []
    for ids, ps in zip(masked.tolist(), max_p.tolist()):
        prev = None
        chars = []
        char_ps = []
        for idx, p in zip(ids, ps):
            k = allow[idx]
            if k != prev and k != 0:
                chars.append(alphabet[k - 1])
                char_ps.append(p)
            prev = k
        text = ''.join(chars)
        conf = float(np.prod(char_ps)) if char_ps else 0.0
        out.append((text, conf))
    return out


def point_in_quad(pt, quad, expand=1.25) -> bool:
    """Check if 2D point lies inside a convex quad expanded about its centroid."""
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    qe = c + (q - c) * expand
    p = np.asarray(pt, float)
    signs = []
    for i in range(4):
        a = qe[i]
        b = qe[(i + 1) % 4]
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        signs.append(cross)
    return all(s >= -1e-6 for s in signs) or all(s <= 1e-6 for s in signs)


def aabb_iou(q1, q2) -> float:
    """Axis-aligned bounding box IoU between two polygons."""
    p1 = np.asarray(q1, float)
    p2 = np.asarray(q2, float)
    x0 = max(p1[:, 0].min(), p2[:, 0].min())
    y0 = max(p1[:, 1].min(), p2[:, 1].min())
    x1 = min(p1[:, 0].max(), p2[:, 0].max())
    y1 = min(p1[:, 1].max(), p2[:, 1].max())
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-6, (p1[:, 0].max() - p1[:, 0].min()) * (p1[:, 1].max() - p1[:, 1].min()))
    a2 = max(1e-6, (p2[:, 0].max() - p2[:, 0].min()) * (p2[:, 1].max() - p2[:, 1].min()))
    return float(inter / (a1 + a2 - inter))


def quads_match(pred_quad, gt_quad) -> bool:
    """Spatial hit check: centroid in expanded target quad OR AABB IoU >= 0.15."""
    pc = np.asarray(pred_quad, float).mean(axis=0)
    gc = np.asarray(gt_quad, float).mean(axis=0)
    return point_in_quad(pc, gt_quad, expand=1.35) or point_in_quad(gc, pred_quad, expand=1.25) or aabb_iou(pred_quad, gt_quad) >= 0.15


def paired_group_bootstrap(vec_a: np.ndarray, vec_b: np.ndarray, n_boot: int = 10000, seed: int = 20261130):
    """Paired bootstrap CI for mean(vec_a - vec_b) across physical split units."""
    diff = np.asarray(vec_a, float) - np.asarray(vec_b, float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return float(diff.mean()), ci
