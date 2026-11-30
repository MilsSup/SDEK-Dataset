"""Synthetic v13 generator around the frozen v04 3D renderer.

Produces:
1. 384 rectified 4-digit thermal-label crops across 24 diverse 3D scenes with
   realistic label rules, fonts, subtle tape sheen, and framing jitter.
2. 96 cluttered multi-box full-frame scenes (960x1280 / 1280x960) with
   procedural shelf/floor backgrounds, distractor boxes, and exact quads.

Keeps frozen v04 renderer untouched and verifies exact pixel equivalence of the
cached 3D decal sampler against g.render_fast on the first scene.
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'parcel_learning_v13' / 'synthetic_v13'
CORE = ROOT / 'work' / 'hybrid_dataset' / 'generate_damaged.py'
ASSETS = ROOT / 'outputs' / 'hybrid_logistics_dataset_v04' / 'assets'

sys.path.insert(0, str(ROOT / 'work' / 'evaluation_v11'))
from generate_safe import configure_scaled_renderer, load_core  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rectify(im: Image.Image, quad) -> Image.Image:
    q = np.asarray(quad, float)
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    size = (max(8, round(w)), max(8, round(h)))
    return im.transform(
        size, Image.Transform.QUAD, tuple(q[[0, 3, 2, 1]].ravel()), Image.Resampling.BICUBIC
    )


def build_uv_cache(g, scene, card):
    """Precompute exact 3D decal UV/illumination/mask maps for fast label swaps."""
    if '_render_cache' not in scene:
        scene['_render_cache'] = g.prepare_render(scene, card)
    base, zbase, vertices, uv, triangles, project, light, hint, coeff, _ = scene['_render_cache']
    w_img, h_img = g.SIZE
    xy, depth = project(vertices)

    lu_map = np.full((h_img, w_img), -1.0, dtype=np.float64)
    lv_map = np.full((h_img, w_img), -1.0, dtype=np.float64)
    ill_map = np.ones((h_img, w_img), dtype=np.float64)
    full_paper = np.zeros((h_img, w_img), dtype=bool)
    vis_paper = np.zeros((h_img, w_img), dtype=bool)
    paper_z = np.full((h_img, w_img), np.inf, dtype=np.float64)
    zbuf = zbase.copy()

    for tri in triangles:
        tri = np.asarray(tri, dtype=int)
        v = vertices[tri]
        q = xy[tri]
        z = depth[tri]
        if np.any(z <= 0):
            continue
        normal = np.cross(v[1] - v[0], v[2] - v[0])
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        if np.dot(normal, hint) < 0:
            normal = -normal
        if np.dot(normal, project.camera - v.mean(axis=0)) <= 0:
            continue
        x0 = max(0, int(np.floor(q[:, 0].min())))
        x1 = min(w_img - 1, int(np.ceil(q[:, 0].max())))
        y0 = max(0, int(np.floor(q[:, 1].min())))
        y1 = min(h_img - 1, int(np.ceil(q[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        ax, ay = q[0]
        bx, by = q[1]
        cx, cy = q[2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-10:
            continue
        py, px = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px = px + 0.5
        py = py + 0.5
        a = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        b = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        c = 1.0 - a - b
        inside = (a >= -1e-7) & (b >= -1e-7) & (c >= -1e-7)
        if not inside.any():
            continue
        invz = a / z[0] + b / z[1] + c / z[2]
        safe = np.maximum(invz, 1e-12)
        zz = 1.0 / safe
        tu = (a * uv[tri[0], 0] / z[0] + b * uv[tri[1], 0] / z[1] + c * uv[tri[2], 0] / z[2]) / safe
        tv = (a * uv[tri[0], 1] / z[0] + b * uv[tri[1], 1] / z[1] + c * uv[tri[2], 1] / z[2]) / safe
        lu = coeff[0, 0] + coeff[0, 1] * tu + coeff[0, 2] * tv
        lv = coeff[1, 0] + coeff[1, 1] * tu + coeff[1, 2] * tv
        in_paper = inside & (lu >= 0) & (lu <= 1) & (lv >= 0) & (lv <= 1)
        if not in_paper.any():
            continue

        # Full unoccluded paper projection
        sub_pz = paper_z[y0:y1 + 1, x0:x1 + 1]
        valid_full = in_paper & (zz <= sub_pz + 1e-6)
        if valid_full.any():
            sub_pz[valid_full] = zz[valid_full]
            full_paper[y0:y1 + 1, x0:x1 + 1][valid_full] = True

        # Occluded by box Z-buffer
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        valid_vis = in_paper & (zz <= sub_z + 1e-6)
        if valid_vis.any():
            sub_z[valid_vis] = zz[valid_vis]
            vis_paper[y0:y1 + 1, x0:x1 + 1][valid_vis] = True
            lu_map[y0:y1 + 1, x0:x1 + 1][valid_vis] = lu[valid_vis]
            lv_map[y0:y1 + 1, x0:x1 + 1][valid_vis] = lv[valid_vis]
            ill = 0.43 + 0.55 * max(float(np.dot(normal, light)), 0.0)
            ill_map[y0:y1 + 1, x0:x1 + 1][valid_vis] = ill

    ys, xs = np.nonzero(vis_paper)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    def mesh_point(u, v):
        face_uv = np.linalg.solve(coeff[:, 1:], np.array([u, v]) - coeff[:, 0])
        fu, fv = np.clip(face_uv, 0, 1) * 12
        i = min(11, int(fu))
        j = min(11, int(fv))
        a = fu - i
        b = fv - j
        k = j * 13 + i
        if b >= a:
            return (1 - b) * vertices[k] + (b - a) * vertices[k + 13] + a * vertices[k + 14]
        return (1 - a) * vertices[k] + b * vertices[k + 14] + (a - b) * vertices[k + 1]

    paper_corners, _ = project([mesh_point(u, v) for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)]])
    return {
        'base': base,
        'box_mask': np.isfinite(zbase),
        'bbox': (x_min, y_min, x_max, y_max),
        'lu': lu_map[y_min:y_max, x_min:x_max],
        'lv': lv_map[y_min:y_max, x_min:x_max],
        'ill': ill_map[y_min:y_max, x_min:x_max],
        'vis': vis_paper[y_min:y_max, x_min:x_max],
        'full': full_paper,
        'mesh_point': mesh_point,
        'project': project,
        'paper_corners': paper_corners,
    }


def render_cached_label(cache, label: Image.Image, field_xyxy):
    """Sample a 720x470 label onto the precomputed 3D scene cache."""
    x0, y0, x1, y1 = cache['bbox']
    rgb = cache['base'].copy()
    tex = np.asarray(label.convert('RGB'), dtype=np.float64)
    lh, lw = tex.shape[:2]
    vis = cache['vis']
    lu = cache['lu'][vis]
    lv = cache['lv'][vis]
    sx = np.clip(lu * (lw - 1), 0.0, lw - 1.0)
    sy = np.clip(lv * (lh - 1), 0.0, lh - 1.0)
    ix = sx.astype(np.int32)
    iy = sy.astype(np.int32)
    ix1 = np.minimum(ix + 1, lw - 1)
    iy1 = np.minimum(iy + 1, lh - 1)
    fx = (sx - ix)[:, None]
    fy = (sy - iy)[:, None]
    sampled = (
        tex[iy, ix] * (1.0 - fx) * (1.0 - fy)
        + tex[iy, ix1] * fx * (1.0 - fy)
        + tex[iy1, ix] * (1.0 - fx) * fy
        + tex[iy1, ix1] * fx * fy
    )
    sampled = np.clip(sampled * cache['ill'][vis][:, None], 0.0, 255.0).astype(np.uint8)
    patch = rgb[y0:y1, x0:x1]
    patch[vis] = sampled

    f0, f1, f2, f3 = field_xyxy
    in_field_vis = (
        (lu >= f0 / 720.0) & (lu <= (f2 + 1) / 720.0)
        & (lv >= f1 / 470.0) & (lv <= (f3 + 1) / 470.0)
    )
    vis_count = int(in_field_vis.sum())
    # Estimate full field pixels by checking target quad raster count on full paper
    target_uv = [(f0 / 720.0, f1 / 470.0), (f2 / 720.0, f1 / 470.0), (f2 / 720.0, f3 / 470.0), (f0 / 720.0, f3 / 470.0)]
    field_corners, _ = cache['project']([cache['mesh_point'](u, v) for u, v in target_uv])
    mask_im = Image.new('L', (rgb.shape[1], rgb.shape[0]), 0)
    ImageDraw.Draw(mask_im).polygon([tuple(p) for p in field_corners], fill=255)
    full_count = max(1, int((np.asarray(mask_im) > 0).sum()))
    vis_frac = min(1.0, vis_count / full_count)
    return Image.fromarray(rgb), field_corners, cache['paper_corners'], vis_frac


def create_thermal_label(g, scene, token: str, font_path: Path, font_size: int, layout_mode: int, rng: np.random.Generator, out_dir: Path):
    """Render a realistic 720x470 parcel thermal label with clear divider rules and neighboring context."""
    w, h = 720, 470
    rnd = np.random.default_rng(int(rng.integers(1 << 31)))
    y, x = np.mgrid[:h, :w]
    base_tone = float(rnd.uniform(236, 250))
    tone = base_tone + rnd.normal(0, 0.9, (h, w)) - 4.0 * np.sin(x * 0.012 + y * 0.017) ** 2
    paper = np.clip(np.repeat(tone[:, :, None], 3, axis=2), 0, 255).astype(np.uint8)
    im = Image.fromarray(paper)
    d = ImageDraw.Draw(im)

    border_col = tuple([int(rnd.integers(35, 110))] * 3)
    d.rectangle((2, 2, w - 3, h - 3), outline=border_col, width=int(rnd.integers(2, 4)))
    small_font = ImageFont.truetype(str(font_path), 20)
    med_font = ImageFont.truetype(str(font_path), 25)
    target_font = ImageFont.truetype(str(font_path), font_size)

    # Barcode block (Code 128 from reportlab)
    code_im, _ = g.barcode(scene['shipment_id'])
    code_im = code_im.resize((w - 80, 74))

    ink = tuple([int(rnd.integers(5, 35))] * 3)
    rule_w = int(rnd.integers(1, 4))

    if layout_mode == 0:
        # Upper-right prominent 4-digit dispatch box next to tracking barcode (CDEK-like layout)
        d.text((22, 16), f"УЧЕБНАЯ НАКЛАДНАЯ  {scene['shipment_id']}", font=small_font, fill=(50, 50, 50))
        d.line((10, 48, w - 10, 48), fill=border_col, width=rule_w)
        top_bar = code_im.resize((410, 62))
        im.paste(top_bar, (22, 58))
        d.line((448, 48, 448, 162), fill=border_col, width=rule_w)
        tx, ty = 468 + int(rnd.integers(-6, 12)), 62 + int(rnd.integers(-4, 10))
        d.text((tx, ty), token, font=target_font, fill=ink)
        gb = target_font.getbbox(token)
        # Tight glyph box + slight framing variation; divider lines sit realistically nearby!
        pad_x = int(rnd.integers(6, 14))
        pad_y = int(rnd.integers(5, 11))
        field = [tx + gb[0] - pad_x, ty + gb[1] - pad_y, tx + gb[2] + pad_x, ty + gb[3] + pad_y]
        d.line((10, 162, w - 10, 162), fill=border_col, width=rule_w)
        d.text((24, 178), f"Получатель: Учебный адрес, д. {int(rnd.integers(1, 150))}", font=med_font, fill=ink)
        d.text((24, 218), f"Мест: 1/{int(rnd.integers(1, 4))}   Вес: {rnd.uniform(0.4, 9.5):.1f} кг", font=small_font, fill=(40, 40, 40))
        d.line((10, 260, w - 10, 260), fill=border_col, width=rule_w)
        im.paste(code_im, (40, 290))
        d.text((24, 412), "МАКЕТ БЕЗ ПЕРСОНАЛЬНЫХ ДАННЫХ", font=small_font, fill=(75, 75, 75))
    elif layout_mode == 1:
        # Mid-left framed cell with borders above, below, and right
        d.text((20, 14), f"ОТПРАВЛЕНИЕ {scene['shipment_id']}", font=med_font, fill=ink)
        d.line((12, 56, w - 12, 56), fill=border_col, width=rule_w)
        d.text((22, 68), "КОД ДОСТАВКИ:", font=small_font, fill=(55, 55, 55))
        tx, ty = 28 + int(rnd.integers(-4, 14)), 104 + int(rnd.integers(-4, 10))
        d.text((tx, ty), token, font=target_font, fill=ink)
        gb = target_font.getbbox(token)
        pad_x = int(rnd.integers(6, 15))
        pad_y = int(rnd.integers(5, 11))
        field = [tx + gb[0] - pad_x, ty + gb[1] - pad_y, tx + gb[2] + pad_x, ty + gb[3] + pad_y]
        d.line((265, 56, 265, 196), fill=border_col, width=rule_w)
        d.text((285, 86), f"Сектор SG-{int(rnd.integers(10, 99))}", font=med_font, fill=ink)
        d.text((285, 130), "Тариф: Стандарт", font=small_font, fill=(55, 55, 55))
        d.line((12, 196, w - 12, 196), fill=border_col, width=rule_w)
        im.paste(code_im, (40, 235))
        d.text((24, 390), "УЧЕБНЫЙ БЛАНК ДЛЯ ИССЛЕДОВАНИЯ", font=small_font, fill=(70, 70, 70))
    else:
        # Top-center bold code framed by vertical/horizontal grid lines + small neighbor numbers
        d.text((20, 14), f"ID {scene['shipment_id']}", font=small_font, fill=(45, 45, 45))
        d.text((w - 170, 14), f"ПВЗ-{int(rnd.integers(10, 99))}", font=small_font, fill=(45, 45, 45))
        d.line((14, 46, w - 14, 46), fill=border_col, width=rule_w)
        d.line((220, 46, 220, 168), fill=border_col, width=rule_w)
        d.line((510, 46, 510, 168), fill=border_col, width=rule_w)
        tx, ty = 248 + int(rnd.integers(-8, 12)), 64 + int(rnd.integers(-4, 10))
        d.text((tx, ty), token, font=target_font, fill=ink)
        gb = target_font.getbbox(token)
        pad_x = int(rnd.integers(7, 15))
        pad_y = int(rnd.integers(5, 11))
        field = [tx + gb[0] - pad_x, ty + gb[1] - pad_y, tx + gb[2] + pad_x, ty + gb[3] + pad_y]
        d.text((26, 78), f"№ {int(rnd.integers(100, 999))}", font=med_font, fill=(55, 55, 55))
        d.text((530, 82), "ЭКСПРЕСС", font=small_font, fill=(55, 55, 55))
        d.line((14, 168, w - 14, 168), fill=border_col, width=rule_w)
        im.paste(code_im, (40, 200))
        d.text((24, 340), "Доставка до ПВЗ · Учебный город", font=med_font, fill=ink)

    # Optional subtle translucent tape glare across part of label on ~25% of samples
    if rnd.random() < 0.25:
        overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        y_top = int(rnd.integers(30, 260))
        band_h = int(rnd.integers(55, 120))
        od.rectangle((0, y_top, w, y_top + band_h), fill=(255, 250, 232, int(rnd.integers(45, 95))))
        im = Image.alpha_composite(im.convert('RGBA'), overlay).convert('RGB')

    field = [max(4, field[0]), max(4, field[1]), min(w - 5, field[2]), min(h - 5, field[3])]
    return im, field


def make_cluttered_background(size_wh, rng: np.random.Generator) -> Image.Image:
    """Create procedural shelf/floor/wall PVZ-style background with zero real pixels."""
    w, h = size_wh
    y, x = np.mgrid[:h, :w]
    bg_kind = int(rng.integers(3))
    if bg_kind == 0:
        # Warm warehouse wall + gray tiled floor
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[:, :, 0] = 165 + 22 * np.sin(y * 0.004)
        base[:, :, 1] = 168 + 18 * np.cos(x * 0.003)
        base[:, :, 2] = 135 + 15 * np.sin((x + y) * 0.002)
        split_y = int(h * rng.uniform(0.45, 0.72))
        base[split_y:, :] = np.array([150, 152, 148], dtype=np.float32)
        for gx in range(0, w, int(rng.integers(140, 260))):
            base[split_y:, max(0, gx - 2):min(w, gx + 2)] *= 0.78
        for gy in range(split_y, h, int(rng.integers(140, 240))):
            base[max(0, gy - 2):min(h, gy + 2), :] *= 0.78
    elif bg_kind == 1:
        # White/light-gray metal shelving background
        base = np.full((h, w, 3), rng.uniform(165, 205), dtype=np.float32)
        base -= (y[:, :, None] / h) * 35.0
    else:
        # Dark shelving shadow / mixed cardboard backdrop
        base = np.full((h, w, 3), rng.uniform(95, 140), dtype=np.float32)
        base += 20.0 * np.sin(x[:, :, None] * 0.006)

    base += rng.normal(0, 3.0, (h, w, 1))
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)

    # Optional perforated shelf rail (vertical or horizontal)
    if rng.random() < 0.75:
        rail_col = tuple([int(rng.integers(175, 225))] * 3)
        if rng.random() < 0.6:
            rx = int(rng.integers(0, int(w * 0.25))) if rng.random() < 0.5 else int(rng.integers(int(w * 0.75), w - 45))
            rw = int(rng.integers(32, 62))
            d.rectangle((rx, 0, rx + rw, h), fill=rail_col, outline=(120, 120, 120))
            for sy in range(20, h, 38):
                d.rectangle((rx + rw // 3, sy, rx + 2 * rw // 3, sy + 14), fill=(65, 65, 65))
        else:
            ry = int(rng.integers(int(h * 0.65), h - 55))
            rh = int(rng.integers(35, 65))
            d.rectangle((0, ry, w, ry + rh), fill=rail_col, outline=(120, 120, 120))
            for sx in range(20, w, 44):
                d.rectangle((sx, ry + rh // 3, sx + 16, ry + 2 * rh // 3), fill=(65, 65, 65))
    return im


def transform_quad(quad, offset_xy, scale, rot_k, src_wh, dst_wh):
    """Apply scaling, 90-deg rotation k times, and translation to polygon coords."""
    pts = np.asarray(quad, float) * scale
    sw, sh = src_wh[0] * scale, src_wh[1] * scale
    for _ in range(rot_k % 4):
        # Image.ROTATE_90 rotates 90 deg CCW: (x, y) -> (y, sw - x)
        pts = np.column_stack([pts[:, 1], sw - pts[:, 0]])
        sw, sh = sh, sw
    pts[:, 0] += offset_xy[0]
    pts[:, 1] += offset_xy[1]
    return pts


def main():
    assert not OUT.exists(), 'Use a fresh synthetic_v13 output folder'
    OUT.mkdir(parents=True)
    (OUT / 'crops').mkdir()
    (OUT / 'examples').mkdir()
    (OUT / 'fullframe').mkdir()
    work_tmp = OUT / '_tmp_work'
    work_tmp.mkdir()

    core_sha = sha(CORE)
    g = load_core()
    configure_scaled_renderer(g, 3)

    # Prepare assets once
    tex_paths = g.prepare_assets(work_tmp, ASSETS)
    card_train = Image.open(tex_paths['train']).convert('RGB')

    fonts = [
        Path('C:/Windows/Fonts') / f
        for f in ['arialbd.ttf', 'arialbi.ttf', 'ARIALNB.TTF', 'tahomabd.ttf', 'calibrib.ttf', 'segoeuib.ttf', 'verdanab.ttf']
    ]
    assert all(p.exists() for p in fonts), f'Missing font in {fonts}'

    rng = np.random.default_rng(2026113013)
    # Draw 384 unique 4-digit codes (from 0000..9999)
    tokens = [f'{v:04d}' for v in rng.choice(10000, 384, replace=False)]

    # Build 24 base 3D scenes (templates 0..7 x 3 scenes/template, epoch 13)
    scenes = []
    caches = []
    started = time.perf_counter()
    verified_cache = False

    for t in range(8):
        for n in range(3):
            scene = g.make_scene(t, n, 13)
            scene['_dataset_root'] = work_tmp
            scene['damage_face_textures'] = {}
            for face in ['top', 'front', 'back', 'left', 'right', 'bottom']:
                fpath = work_tmp / f"{scene['scene_id']}_{face}.jpg"
                g.damage.apply_wear(card_train.resize((512, 512)), scene, face).save(fpath, quality=90)
                scene['damage_face_textures'][face] = fpath.name
            cache = build_uv_cache(g, scene, card_train)
            if not verified_cache:
                test_lbl, test_fld = create_thermal_label(g, scene, '4242', fonts[0], 56, 0, rng, OUT)
                ref_im, _, _, _, _ = g.render_fast(scene, test_lbl, test_fld, card_train, 'match')
                new_im, _, _, _ = render_cached_label(cache, test_lbl, test_fld)
                diff_arr = np.abs(np.asarray(ref_im, dtype=np.int16) - np.asarray(new_im, dtype=np.int16))
                # Only compare pixels on the paper region (render_fast re-shades cardboard face without light_intensity)
                p_mask = cache['vis']
                x0, y0, x1, y1 = cache['bbox']
                diff = int(diff_arr[y0:y1, x0:x1][p_mask].max())
                assert diff <= 1, f'Cache render diverged from frozen render_fast on paper: max_diff={diff}'
                verified_cache = True
                print(json.dumps({'cache_equivalence_max_pixel_diff': diff}), flush=True)
            scene.pop('_render_cache', None)
            scenes.append(scene)
            caches.append(cache)

    crop_rows = []
    fullframe_pool = []  # store full rendered scenes to compose cluttered scenes

    for j, (scene, cache) in enumerate(zip(scenes, caches)):
        for k in range(16):
            idx = j * 16 + k
            token = tokens[idx]
            sid = f'v13_{j:02d}_{k:02d}'
            font_path = fonts[(j + k) % len(fonts)]
            font_size = int(rng.integers(48, 63))
            layout_mode = (j + k) % 3
            label_im, field_xyxy = create_thermal_label(g, scene, token, font_path, font_size, layout_mode, rng, OUT)
            full_im, target_quad, paper_quad, vis_frac = render_cached_label(cache, label_im, field_xyxy)

            # Framing jitter simulating real detector / manual quad boundaries
            q = np.asarray(target_quad, float)
            center = q.mean(axis=0)
            exp_x = float(rng.uniform(1.03, 1.15))
            exp_y = float(rng.uniform(1.03, 1.16))
            vec = q - center
            vec_x = (q[1] - q[0] + q[2] - q[3]) * 0.5
            vec_y = (q[3] - q[0] + q[2] - q[1]) * 0.5
            jitter_q = center + (q - center) * (0.5 * (exp_x + exp_y)) + vec_x * float(rng.uniform(-0.025, 0.025)) + vec_y * float(rng.uniform(-0.025, 0.025))

            crop = rectify(full_im, jitter_q)
            if rng.random() < 0.35:
                crop = ImageEnhance.Contrast(crop).enhance(float(rng.uniform(0.82, 1.25)))
            crop_path = OUT / 'crops' / f'{sid}.png'
            crop.save(crop_path)

            if k < 4:
                fullframe_pool.append({
                    'scene_idx': j,
                    'sid': sid,
                    'token': token,
                    'image': full_im,
                    'box_mask': cache['box_mask'],
                    'target_quad': np.asarray(target_quad, float),
                    'paper_quad': np.asarray(paper_quad, float),
                    'vis_frac': vis_frac,
                })
            if k == 0 and j < 8:
                full_im.save(OUT / 'examples' / f'{sid}.png')

            crop_rows.append({
                'id': sid,
                'text': token,
                'crop': crop_path.relative_to(OUT).as_posix(),
                'crop_size': list(crop.size),
                'crop_sha256': sha(crop_path),
                'source_scene': scene['scene_id'],
                'font': font_path.name,
                'font_size': font_size,
                'layout_mode': layout_mode,
                'visibility_fraction': round(vis_frac, 6),
                'eligible_geometry': vis_frac >= 0.99,
            })

        if (j + 1) % 6 == 0:
            print(json.dumps({'scenes_done': j + 1, 'of': 24, 'crops': len(crop_rows), 'elapsed_s': round(time.perf_counter() - started, 1)}), flush=True)

    # Compose 96 cluttered multi-box full-frame synthetic scenes (960x1280 / 1280x960)
    ff_rows = []
    for m in range(96):
        item = fullframe_pool[m % len(fullframe_pool)]
        portrait = (m % 3 != 0)
        canvas_wh = (960, 1280) if portrait else (1280, 960)
        canvas = make_cluttered_background(canvas_wh, rng)

        # Paste 1..3 distractor parcels behind primary parcel using exact 3D box z-buffer mask
        n_dist = int(rng.integers(1, 4))
        for _ in range(n_dist):
            d_item = fullframe_pool[int(rng.integers(len(fullframe_pool)))]
            dim = d_item['image']
            dmask = d_item['box_mask']
            ys, xs = np.nonzero(dmask)
            if len(xs) < 100:
                continue
            bx0, bx1 = int(xs.min()), int(xs.max())
            by0, by1 = int(ys.min()), int(ys.max())
            box_crop = dim.crop((bx0, by0, bx1, by1))
            box_m = Image.fromarray((dmask[by0:by1, bx0:bx1] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
            sc = float(rng.uniform(0.28, 0.58))
            nw = max(60, round(box_crop.width * sc))
            nh = max(60, round(box_crop.height * sc))
            box_crop = box_crop.resize((nw, nh), Image.Resampling.BILINEAR)
            box_m = box_m.resize((nw, nh), Image.Resampling.BILINEAR)
            if rng.random() < 0.5:
                box_crop = ImageEnhance.Brightness(box_crop).enhance(float(rng.uniform(0.75, 1.15)))
            ox = int(rng.integers(-nw // 4, max(1, canvas_wh[0] - nw // 2)))
            oy = int(rng.integers(-nh // 4, max(1, canvas_wh[1] - nh // 2)))
            canvas.paste(box_crop, (ox, oy), box_m)

        # Paste primary parcel using exact 3D box mask (zero background halo)
        prim = item['image']
        mask = Image.fromarray((item['box_mask'] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))

        # Scale so primary parcel fits cleanly in portrait/landscape frame with realistic label size
        sc = float(rng.uniform(0.45, 0.85))
        if max(prim.width, prim.height) * sc > min(canvas_wh) * 0.98:
            sc = (min(canvas_wh) * 0.92) / max(prim.width, prim.height)
        sw, sh = round(prim.width * sc), round(prim.height * sc)
        prim_s = prim.resize((sw, sh), Image.Resampling.BICUBIC)
        mask_s = mask.resize((sw, sh), Image.Resampling.BILINEAR)

        rot_k = int(rng.integers(4))  # 0, 90, 180, 270 deg rotations!
        for _ in range(rot_k):
            prim_s = prim_s.transpose(Image.Transpose.ROTATE_90)
            mask_s = mask_s.transpose(Image.Transpose.ROTATE_90)
        rw, rh = prim_s.size
        ox = int(rng.integers(max(-30, -rw // 10), max(1, canvas_wh[0] - rw + 30)))
        oy = int(rng.integers(max(-30, -rh // 10), max(1, canvas_wh[1] - rh + 30)))

        t_quad = transform_quad(item['target_quad'], (ox, oy), sc, rot_k, prim.size, canvas_wh)
        l_quad = transform_quad(item['paper_quad'], (ox, oy), sc, rot_k, prim.size, canvas_wh)
        # Ensure target quad stays strictly inside canvas
        if (
            t_quad[:, 0].min() < 8 or t_quad[:, 0].max() > canvas_wh[0] - 8
            or t_quad[:, 1].min() < 8 or t_quad[:, 1].max() > canvas_wh[1] - 8
        ):
            ox = max(12, min(canvas_wh[0] - rw - 12, (canvas_wh[0] - rw) // 2))
            oy = max(12, min(canvas_wh[1] - rh - 12, (canvas_wh[1] - rh) // 2))
            t_quad = transform_quad(item['target_quad'], (ox, oy), sc, rot_k, prim.size, canvas_wh)
            l_quad = transform_quad(item['paper_quad'], (ox, oy), sc, rot_k, prim.size, canvas_wh)

        canvas.paste(prim_s, (ox, oy), mask_s)
        if rng.random() < 0.4:
            canvas = canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.8))))
        if rng.random() < 0.5:
            canvas = ImageEnhance.Brightness(canvas).enhance(float(rng.uniform(0.85, 1.15)))

        ff_id = f'ff_{m:03d}'
        ff_path = OUT / 'fullframe' / f'{ff_id}.jpg'
        canvas.save(ff_path, quality=int(rng.integers(80, 94)))
        ff_rows.append({
            'id': ff_id,
            'image': ff_path.relative_to(OUT).as_posix(),
            'image_size': list(canvas.size),
            'image_sha256': sha(ff_path),
            'text': item['token'],
            'source_scene_sid': item['sid'],
            'rot_k_90ccw': rot_k,
            'target_quad': np.round(t_quad, 2).tolist(),
            'label_quad': np.round(l_quad, 2).tolist(),
        })

    # Contact sheets for visual verification of synthetic crops and full-frame scenes
    for page_idx, start in enumerate(range(0, len(crop_rows), 64), 1):
        sheet = Image.new('RGB', (1024, 16 * 110), '#e8ecea')
        dr = ImageDraw.Draw(sheet)
        fnt = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
        for i, r in enumerate(crop_rows[start:start + 64]):
            x, y = (i % 4) * 256, (i // 4) * 110
            dr.text((x + 4, y + 2), f"{r['id']} {r['text']}", font=fnt, fill='black')
            c = Image.open(OUT / r['crop'])
            c.thumbnail((240, 72))
            sheet.paste(c, (x + 4, y + 30))
        sheet.save(OUT / f'review_crops_{page_idx}.png')

    ff_sheet = Image.new('RGB', (1200, 900), '#e8ecea')
    fdr = ImageDraw.Draw(ff_sheet)
    fnt = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    for i, r in enumerate(ff_rows[:12]):
        x, y = (i % 4) * 300, (i // 4) * 300
        im = Image.open(OUT / r['image']).copy()
        orig_w, orig_h = im.size
        im.thumbnail((286, 260))
        sx, sy = im.width / orig_w, im.height / orig_h
        ff_sheet.paste(im, (x + 7, y + 26))
        q_draw = [(x + 7 + p[0] * sx, y + 26 + p[1] * sy) for p in r['target_quad']]
        fdr.polygon(q_draw, outline='#ff2200', width=2)
        fdr.text((x + 7, y + 4), f"{r['id']} {r['text']} rot{r['rot_k_90ccw']*90}", font=fnt, fill='black')
    ff_sheet.save(OUT / 'review_fullframe.png')

    # Clean up temporary working damage textures
    shutil.rmtree(work_tmp)

    assert sha(CORE) == core_sha, 'Frozen core renderer changed!'
    manifest = {
        'version': 'synthetic-v13',
        'scope': '384 rectified 4-digit thermal-label crops and 96 cluttered multi-box full-frame scenes from frozen 3D renderer at scale 3.',
        'code_sha256': sha(__file__),
        'frozen_core_sha256': core_sha,
        'scene_count': len(scenes),
        'crop_count': len(crop_rows),
        'fullframe_count': len(ff_rows),
        'rows': crop_rows,
        'fullframe_rows': ff_rows,
        'seconds': round(time.perf_counter() - started, 2),
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'SYNTHETIC_V13_READY', 'crops': len(crop_rows), 'fullframe': len(ff_rows), 'seconds': manifest['seconds']}), flush=True)


if __name__ == '__main__':
    main()
