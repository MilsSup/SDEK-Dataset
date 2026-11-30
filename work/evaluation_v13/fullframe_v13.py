"""Pre-registered end-to-end full-frame parcel localization + 4-digit OCR (v13).

No manual bounding boxes or orientations are provided at test time.
Compares:
1. proposals_pretrained_ocr: OpenCV proposals + pretrained EasyOCR (no learned localizer)
2. synthetic_only_e2e: LocalizerNet + EasyOCR trained purely on synthetic 3D cluttered scenes (0 real photos)
3. real_aug_e2e: LocalizerNet (real train fold) + EasyOCR real_aug(K=16)
4. real_plus_synthetic_e2e: LocalizerNet (real train + synthetic) + EasyOCR real_plus_synthetic(K=16)
Plus an optional naive_fullframe_tesseract baseline evaluated separately via Node Tesseract.js.
"""
from pathlib import Path
import json
import math
import time
import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn.functional as F

from common_v13 import (
    ROOT,
    decode_digits_with_conf,
    load_easyocr_model,
    prep_ocr_tensor,
    quads_match,
    read_json,
    save_json,
    sha,
)
from fullframe_proposals_v13 import (
    LocalizerNet,
    crop_quad_pil,
    extract_candidate_quads,
    prep_patch_tensor,
)

OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE = ROOT / 'private' / 'sdek_experiment_v13'


def orientation_aligned(cand_quad: np.ndarray, gt_quad: np.ndarray) -> bool:
    """Check whether candidate 0->1 axis points in roughly the same direction as gt 0->1."""
    vc = cand_quad[1] - cand_quad[0]
    vg = gt_quad[1] - gt_quad[0]
    nc = np.linalg.norm(vc)
    ng = np.linalg.norm(vg)
    if nc < 1e-6 or ng < 1e-6:
        return False
    cos_sim = float(np.dot(vc, vg) / (nc * ng))
    return cos_sim > 0.5  # within +/-60 deg


def build_oriented_candidates(im: Image.Image, quads: list):
    """For each proposal quad, emit upright (0, 180) and (90, 270 if near-square) candidate tuples."""
    cands = []
    for item in quads:
        q = np.asarray(item['quad'], dtype=np.float64)
        w = np.linalg.norm(q[1] - q[0])
        h = np.linalg.norm(q[3] - q[0])
        asp = max(w, h) / max(1e-3, min(w, h))
        rots = [0, 180] if asp >= 1.35 else [0, 90, 180, 270]
        for rot in rots:
            # Effective quad with 0->1 pointing in the rotated horizontal direction
            if rot == 0:
                rq = q
            elif rot == 180:
                rq = np.roll(q, 2, axis=0)
            elif rot == 90:
                rq = np.roll(q, -1, axis=0)
            else:
                rq = np.roll(q, 1, axis=0)
            patch = crop_quad_pil(im, q, rot_deg=rot, expand=1.08)
            cands.append({
                'quad': rq,
                'prior_score': item['prior_score'],
                'rot_deg': rot,
                'patch': patch,
            })
    return cands


def extract_ff_cache(ocr_model, ann: dict, syn: dict, protocol: dict):
    """Extract & cache proposals, LocalizerNet tensors, and frozen EasyOCR features for real & synthetic full frames."""
    cache_path = PRIVATE / 'ff_cache.pt'
    if cache_path.exists():
        data = torch.load(cache_path, map_location='cpu', weights_only=False)
        assert data['protocol_sha256'] == sha(OUT / 'protocol.json')
        return data

    def encode_ocr_batch(patches):
        if not patches:
            return torch.empty((0, 23, 256))
        feats = []
        ocr_model.eval()
        with torch.no_grad():
            for k in range(0, len(patches), 16):
                xx = torch.stack([prep_ocr_tensor(p) for p in patches[k:k + 16]])
                v = ocr_model.FeatureExtraction(xx)
                v = ocr_model.AdaptiveAvgPool(v.permute(0, 3, 1, 2)).squeeze(3)
                feats.append(ocr_model.SequenceModeling[0](v).detach().cpu())
        return torch.cat(feats, dim=0)

    started = time.perf_counter()
    real_entries = []
    for idx, r in enumerate(ann['rows']):
        im = Image.open(ROOT / r['image']).convert('RGB')
        gt_q = np.asarray(r['quad_original_xy'], dtype=np.float64)
        prop_quads = extract_candidate_quads(im, max_candidates=protocol['ff_max_proposals'])
        cands = build_oriented_candidates(im, prop_quads)
        loc_x = torch.stack([prep_patch_tensor(c['patch']) for c in cands]) if cands else torch.empty((0, 1, 48, 96))
        ocr_f = encode_ocr_batch([c['patch'] for c in cands])
        # Also prepare augmented positive/upside-down variants from GT quad (used ONLY if this image is in train fold!)
        gt_pos_tensors = []
        gt_neg_tensors = []
        rng = np.random.default_rng(7700 + idx)
        for v in range(8):
            jq = gt_q.copy()
            ctr = jq.mean(axis=0)
            jq = ctr + (jq - ctr) * float(rng.uniform(0.95, 1.15))
            pos_im = crop_quad_pil(im, jq, rot_deg=0, expand=1.0)
            gt_pos_tensors.append(prep_patch_tensor(pos_im, rng))
            neg_im = crop_quad_pil(im, jq, rot_deg=180, expand=1.0)
            gt_neg_tensors.append(prep_patch_tensor(neg_im, rng))

        labels = []
        spatial_hits = []
        for c in cands:
            hit = quads_match(c['quad'], gt_q)
            spatial_hits.append(bool(hit))
            labels.append(bool(hit and orientation_aligned(c['quad'], gt_q)))

        real_entries.append({
            'id': r['id'],
            'group': r['split_group'],
            'fold': protocol['folds'][r['split_group']],
            'text': r['text'],
            'gt_quad': gt_q.tolist(),
            'cand_quads': [c['quad'].tolist() for c in cands],
            'prior_scores': [c['prior_score'] for c in cands],
            'loc_x': loc_x,
            'ocr_f': ocr_f,
            'is_pos': labels,
            'spatial_hit': spatial_hits,
            'gt_pos_x': torch.stack(gt_pos_tensors),
            'gt_neg_x': torch.stack(gt_neg_tensors),
        })

    # Synthetic full-frame cache (positive + negative patches)
    syn_pos_list = []
    syn_neg_list = []
    syn_ff_hits = 0
    syn_ff_total = len(syn['fullframe_rows'])
    for m, fr in enumerate(syn['fullframe_rows']):
        im = Image.open(OUT / 'synthetic_v13' / fr['image']).convert('RGB')
        gt_q = np.asarray(fr['target_quad'], dtype=np.float64)
        prop_quads = extract_candidate_quads(im, max_candidates=protocol['ff_max_proposals'])
        cands = build_oriented_candidates(im, prop_quads)
        any_hit = False
        for c in cands:
            hit = quads_match(c['quad'], gt_q)
            if hit:
                any_hit = True
            if hit and orientation_aligned(c['quad'], gt_q):
                syn_pos_list.append(prep_patch_tensor(c['patch']))
            else:
                syn_neg_list.append(prep_patch_tensor(c['patch']))
        if any_hit:
            syn_ff_hits += 1
        # Also include clean GT synthetic positives & flipped negatives from fullframe
        rng = np.random.default_rng(99000 + m)
        for v in range(2):
            pos_im = crop_quad_pil(im, gt_q, rot_deg=0, expand=float(rng.uniform(1.02, 1.15)))
            syn_pos_list.append(prep_patch_tensor(pos_im, rng))
            neg_im = crop_quad_pil(im, gt_q, rot_deg=180, expand=1.08)
            syn_neg_list.append(prep_patch_tensor(neg_im, rng))

    # Also add rectified synthetic crops from synthetic_v13/crops as positive patches (with 180-deg as negatives!)
    eligible_set = set(protocol['synthetic_eligible_ids'])
    for r in syn['rows']:
        if r['id'] not in eligible_set:
            continue
        cim = Image.open(OUT / 'synthetic_v13' / r['crop']).convert('RGB')
        syn_pos_list.append(prep_patch_tensor(cim))
        syn_neg_list.append(prep_patch_tensor(cim.transpose(Image.Transpose.ROTATE_180)))

    data = {
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'real_entries': real_entries,
        'syn_pos_x': torch.stack(syn_pos_list),
        'syn_neg_x': torch.stack(syn_neg_list),
        'syn_proposal_recall': syn_ff_hits / max(1, syn_ff_total),
        'seconds': round(time.perf_counter() - started, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    print(json.dumps({
        'phase': 'ff_cache_ready',
        'syn_proposal_recall': round(data['syn_proposal_recall'], 3),
        'syn_pos': len(syn_pos_list),
        'syn_neg': len(syn_neg_list),
        'real_proposal_recall': round(sum(any(e['spatial_hit']) for e in real_entries) / len(real_entries), 3),
        'seconds': data['seconds'],
    }), flush=True)
    return data


def train_localizer(pos_x: torch.Tensor, neg_x: torch.Tensor, seed: int, steps: int = 180, batch_size: int = 32, extra_pos_x: torch.Tensor = None, extra_neg_x: torch.Tensor = None) -> LocalizerNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LocalizerNet()
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    half = batch_size // 2
    for _ in range(steps):
        if extra_pos_x is not None and extra_neg_x is not None:
            q_p = half // 2
            q_n = (batch_size - half) // 2
            pi1 = rng.integers(0, len(pos_x), size=q_p)
            pi2 = rng.integers(0, len(extra_pos_x), size=half - q_p)
            ni1 = rng.integers(0, len(neg_x), size=q_n)
            ni2 = rng.integers(0, len(extra_neg_x), size=(batch_size - half) - q_n)
            xb = torch.cat([pos_x[pi1], extra_pos_x[pi2], neg_x[ni1], extra_neg_x[ni2]], dim=0)
        else:
            pi = rng.integers(0, len(pos_x), size=half)
            ni = rng.integers(0, len(neg_x), size=batch_size - half)
            xb = torch.cat([pos_x[pi], neg_x[ni]], dim=0)
        yb = torch.cat([torch.ones(half), torch.zeros(batch_size - half)], dim=0)
        # Random small contrast/brightness jitter in tensor space
        scale = torch.from_numpy(rng.uniform(0.8, 1.2, size=(batch_size, 1, 1, 1)).astype(np.float32))
        shift = torch.from_numpy(rng.uniform(-0.12, 0.12, size=(batch_size, 1, 1, 1)).astype(np.float32))
        xb = torch.clamp(xb * scale + shift, -1.0, 1.0)
        logits = net(xb)
        loss = F.binary_cross_entropy_with_logits(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net


def score_fullframe_entry(entry: dict, ocr_model, alphabet: str, loc_net: LocalizerNet = None, top_k: int = 8):
    """Predict top-1 (quad, text) from full-frame candidate proposals without ground-truth coordinates."""
    if len(entry['cand_quads']) == 0:
        return {'pred_quad': [[0, 0], [1, 0], [1, 1], [0, 1]], 'predicted': '', 'spatial_hit': False, 'recall_at_1': False, 'recall_at_k': False}

    with torch.no_grad():
        if loc_net is not None:
            loc_scores = torch.sigmoid(loc_net(entry['loc_x'])).numpy()
        else:
            loc_scores = np.asarray(entry['prior_scores'], dtype=np.float32)

        order = np.argsort(-loc_scores)[:top_k]
        top_feats = entry['ocr_f'][order]
        logits = ocr_model.Prediction(ocr_model.SequenceModeling[1](top_feats))
        decoded = decode_digits_with_conf(logits, alphabet)

    gt_q = np.asarray(entry['gt_quad'], dtype=np.float64)
    cand_quads = entry['cand_quads']
    r_at_1 = quads_match(cand_quads[int(order[0])], gt_q)
    r_at_k = any(quads_match(cand_quads[int(idx)], gt_q) for idx in order)

    best = None
    best_rank_score = -1.0
    for rank, (idx, (text, ocr_conf)) in enumerate(zip(order, decoded)):
        lp = float(loc_scores[int(idx)])
        is_4d = 1.0 if (len(text) == 4 and text.isdigit()) else 0.2
        combined = lp * (0.35 + 0.65 * ocr_conf) * is_4d
        if loc_net is None:
            # Untrained heuristic baseline ranks primarily by OCR 4-digit confidence + proposal prior
            combined = ocr_conf * is_4d * (0.5 + 0.5 * lp)
        if combined > best_rank_score:
            best_rank_score = combined
            best = (cand_quads[int(idx)], text, lp, ocr_conf)

    pred_quad, pred_text, _, _ = best
    return {
        'pred_quad': pred_quad,
        'predicted': pred_text,
        'spatial_hit': bool(quads_match(pred_quad, gt_q)),
        'recall_at_1': bool(r_at_1),
        'recall_at_k': bool(r_at_k),
    }


def load_ocr_checkpoint(ocr_model, initial_state: dict, ckpt_path: Path):
    ocr_model.load_state_dict(initial_state, strict=True)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        cur = ocr_model.state_dict()
        cur.update(ckpt)
        ocr_model.load_state_dict(cur, strict=True)
    ocr_model.eval()


def main():
    protocol = read_json(OUT / 'protocol.json')
    ann = read_json(PRIVATE / 'annotations_frozen.json')
    syn = read_json(OUT / 'synthetic_v13' / 'manifest.json')
    assert not (PRIVATE / 'ff_predictions.json').exists(), 'Completed full-frame predictions already frozen'
    assert sha(OUT / 'protocol.json') == read_json(OUT / 'protocol_freeze_receipt.json')['protocol_sha256']

    torch.set_num_threads(protocol['threads'])
    torch.use_deterministic_algorithms(True)
    ocr_model, alphabet = load_easyocr_model()
    initial_state = {k: v.detach().clone() for k, v in ocr_model.state_dict().items()}

    cache = extract_ff_cache(ocr_model, ann, syn, protocol)
    real_entries = cache['real_entries']
    syn_pos_x = cache['syn_pos_x']
    syn_neg_x = cache['syn_neg_x']

    preds = []
    loc_records = []
    ckpt_dir = OUT / 'models_ff'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Untrained proposals + pretrained EasyOCR (no learned localizer)
    load_ocr_checkpoint(ocr_model, initial_state, None)
    for e in real_entries:
        res = score_fullframe_entry(e, ocr_model, alphabet, loc_net=None, top_k=protocol['ff_top_k'])
        preds.append({
            'condition': 'proposals_pretrained_ocr',
            'seed': None,
            'fold': e['fold'],
            'id': e['id'],
            'group': e['group'],
            'expected': e['text'],
            **res,
        })

    # 2. Pure synthetic zero-shot E2E (K=0 real images!) across 3 seeds
    for seed in protocol['seeds']:
        started = time.perf_counter()
        loc_net = train_localizer(syn_pos_x, syn_neg_x, seed=seed, steps=protocol['ff_steps'], batch_size=32)
        loc_path = ckpt_dir / f'loc_synthetic_only_seed{seed}.pt'
        torch.save(loc_net.state_dict(), loc_path)
        ocr_ckpt = OUT / 'models_curve' / f'synthetic_only_k0_fold-1_seed{seed}.pt'
        load_ocr_checkpoint(ocr_model, initial_state, ocr_ckpt)
        for e in real_entries:
            res = score_fullframe_entry(e, ocr_model, alphabet, loc_net=loc_net, top_k=protocol['ff_top_k'])
            preds.append({
                'condition': 'synthetic_only_e2e',
                'seed': seed,
                'fold': e['fold'],
                'id': e['id'],
                'group': e['group'],
                'expected': e['text'],
                **res,
            })
        loc_records.append({
            'condition': 'synthetic_only_e2e',
            'seed': seed,
            'fold': -1,
            'model_sha256': sha(loc_path),
            'seconds': round(time.perf_counter() - started, 2),
        })

    # 3. 3-fold grouped CV: real_aug_e2e vs real_plus_synthetic_e2e
    for fold in range(3):
        tr_entries = [e for e in real_entries if e['fold'] != fold]
        te_entries = [e for e in real_entries if e['fold'] == fold]
        real_pos_list = []
        real_neg_list = []
        for e in tr_entries:
            real_pos_list.append(e['gt_pos_x'])
            real_neg_list.append(e['gt_neg_x'])
            for j, is_p in enumerate(e['is_pos']):
                if is_p:
                    real_pos_list.append(e['loc_x'][j:j + 1])
                else:
                    real_neg_list.append(e['loc_x'][j:j + 1])
        r_pos_x = torch.cat(real_pos_list, dim=0)
        r_neg_x = torch.cat(real_neg_list, dim=0)
        for seed in protocol['seeds']:
            for cond, px, nx, epx, enx, ocr_prefix in [
                ('real_aug_e2e', r_pos_x, r_neg_x, None, None, 'real_aug'),
                ('real_plus_synthetic_e2e', r_pos_x, r_neg_x, syn_pos_x, syn_neg_x, 'real_plus_synthetic'),
            ]:
                started = time.perf_counter()
                loc_net = train_localizer(px, nx, seed=seed + fold * 100, steps=protocol['ff_steps'], batch_size=32, extra_pos_x=epx, extra_neg_x=enx)
                loc_path = ckpt_dir / f'loc_{cond}_fold{fold}_seed{seed}.pt'
                torch.save(loc_net.state_dict(), loc_path)
                ocr_ckpt = OUT / 'models_curve' / f'{ocr_prefix}_k16_fold{fold}_seed{seed}.pt'
                load_ocr_checkpoint(ocr_model, initial_state, ocr_ckpt)
                for e in te_entries:
                    res = score_fullframe_entry(e, ocr_model, alphabet, loc_net=loc_net, top_k=protocol['ff_top_k'])
                    preds.append({
                        'condition': cond,
                        'seed': seed,
                        'fold': fold,
                        'id': e['id'],
                        'group': e['group'],
                        'expected': e['text'],
                        **res,
                    })
                loc_records.append({
                    'condition': cond,
                    'seed': seed,
                    'fold': fold,
                    'train_ids': [e['id'] for e in tr_entries],
                    'test_ids': [e['id'] for e in te_entries],
                    'model_sha256': sha(loc_path),
                    'seconds': round(time.perf_counter() - started, 2),
                })

    save_json(PRIVATE / 'ff_predictions.json', {
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'localizer_records': loc_records,
        'predictions': preds,
    })
    print(json.dumps({'status': 'FULLFRAME_COMPLETE', 'localizer_fits': len(loc_records), 'prediction_rows': len(preds)}), flush=True)


if __name__ == '__main__':
    main()
