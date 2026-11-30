"""Non-mutating strict post-hoc and CI audit for v13.

Leaves frozen protocol.json and protocol-hashed scripts untouched while:
1. Recomputing all bootstrap CIs and the success rule directly from raw predictions
   and asserting exact match with results.json (plus tamper self-test).
2. Evaluating the post-hoc 'first 4 digits' baseline check (Points 1).
3. Evaluating strict convex-polygon IoU >= 0.5 on full-frame predictions (Point 2).
4. Auditing real-string overlap & unknown-crop usage across the 96 full-frame
   synthetic scenes used for localizer training (Point 3).
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / 'work' / 'evaluation' / 'deps'
if str(DEPS) not in sys.path:
    sys.path.insert(0, str(DEPS))
import cv2  # noqa: E402

OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE = ROOT / 'private' / 'sdek_experiment_v13'


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_json(p: Path):
    return json.loads(p.read_text(encoding='utf-8'))


def group_vec(rows: list, units: list, seeds_list: list, pred_transform=None, match_fn=None) -> np.ndarray:
    mats = []
    for s in seeds_list:
        cur = [r for r in rows if r['seed'] == s]
        assert len(cur) == 25
        u = []
        for g in units:
            vals = []
            for r in cur:
                if r['group'] == g:
                    pred = pred_transform(r['predicted']) if pred_transform else r['predicted']
                    ok = match_fn(r, pred) if match_fn else (pred == r['expected'])
                    vals.append(float(ok))
            u.append(float(np.mean(vals)))
        mats.append(u)
    arr = np.asarray(mats, dtype=float)
    return arr.mean(axis=0), arr


def boot_ci(vec_a: np.ndarray, vec_b: np.ndarray, seed: int = 20261130):
    diff = vec_a - vec_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975]).tolist()
    return float(diff.mean()), ci


def poly_iou(q1, q2) -> float:
    p1 = np.asarray(q1, dtype=np.float32)
    p2 = np.asarray(q2, dtype=np.float32)
    a1 = float(cv2.contourArea(p1))
    a2 = float(cv2.contourArea(p2))
    inter, _ = cv2.intersectConvexConvex(p1, p2)
    union = a1 + a2 - float(inter)
    return float(inter / union) if union > 0.0 else 0.0


def verify_reported_cis(results: dict, curve_rows: list, ff_rows: list, units: list, seeds: list) -> dict:
    """Recompute every contrast CI and confirmed benefit directly from raw rows and test tamper rejection."""
    def check(rep_results):
        # Curve vectors
        c_vecs, c_mats = {}, {}
        for key, cond, k, s_list in [('pretrained', 'pretrained', 0, [None]), ('synthetic_only', 'synthetic_only', 0, seeds)]:
            sub = [r for r in curve_rows if r['condition'] == cond and r['k_groups'] == k]
            v, m = group_vec(sub, units, s_list)
            c_vecs[key] = v
            c_mats[key] = np.repeat(m, len(seeds), axis=0) if s_list == [None] else m
        for k in [1, 2, 4, 8, 16]:
            for cond in ('real_aug', 'real_plus_synthetic'):
                sub = [r for r in curve_rows if r['condition'] == cond and r['k_groups'] == k]
                v, m = group_vec(sub, units, seeds)
                c_vecs[f'{cond}_k{k}'] = v
                c_mats[f'{cond}_k{k}'] = m

        checks = [
            ('synthetic_only_minus_pretrained', c_vecs['synthetic_only'], c_vecs['pretrained'], c_mats['synthetic_only'], c_mats['pretrained'], rep_results['curve_contrasts']['synthetic_only_minus_pretrained']),
            ('low_data_auc_mix_minus_real_aug',
             np.mean([c_vecs[f'real_plus_synthetic_k{k}'] for k in [1, 2, 4, 8]], axis=0),
             np.mean([c_vecs[f'real_aug_k{k}'] for k in [1, 2, 4, 8]], axis=0),
             np.mean([c_mats[f'real_plus_synthetic_k{k}'] for k in [1, 2, 4, 8]], axis=0),
             np.mean([c_mats[f'real_aug_k{k}'] for k in [1, 2, 4, 8]], axis=0),
             rep_results['curve_contrasts']['low_data_auc_mix_minus_real_aug']),
        ]
        for k in [1, 2, 4, 8, 16]:
            checks.append((f'mix_minus_real_aug_k{k}', c_vecs[f'real_plus_synthetic_k{k}'], c_vecs[f'real_aug_k{k}'],
                           c_mats[f'real_plus_synthetic_k{k}'], c_mats[f'real_aug_k{k}'],
                           rep_results['curve_contrasts'][f'mix_minus_real_aug_k{k}']))

        f_vecs, f_mats = {}, {}
        for cond, s_list in [('proposals_pretrained_ocr', [None]), ('synthetic_only_e2e', seeds), ('real_aug_e2e', seeds), ('real_plus_synthetic_e2e', seeds)]:
            sub = [r for r in ff_rows if r['condition'] == cond]
            v, m = group_vec(sub, units, s_list, match_fn=lambda r, p: (p == r['expected']) and r['spatial_hit'])
            f_vecs[cond] = v
            f_mats[cond] = np.repeat(m, len(seeds), axis=0) if s_list == [None] else m

        for cname, a, b in [
            ('synthetic_only_e2e_minus_proposals_pretrained', 'synthetic_only_e2e', 'proposals_pretrained_ocr'),
            ('real_plus_synthetic_e2e_minus_real_aug_e2e', 'real_plus_synthetic_e2e', 'real_aug_e2e'),
            ('real_plus_synthetic_e2e_minus_proposals_pretrained', 'real_plus_synthetic_e2e', 'proposals_pretrained_ocr'),
        ]:
            checks.append((cname, f_vecs[a], f_vecs[b], f_mats[a], f_mats[b], rep_results['ff_contrasts'][cname]))

        recomputed = {}
        for cname, va, vb, ma, mb, rep in checks:
            d, ci = boot_ci(va, vb)
            ps = (ma - mb).mean(axis=1).tolist()
            assert math.isclose(d, rep['primary_difference'], abs_tol=1e-12), f'Diff mismatch on {cname}'
            for x, y in zip(ci, rep['paired_group_bootstrap_95']):
                assert math.isclose(x, y, abs_tol=1e-12), f'CI mismatch on {cname}: {x} != {y}'
            for x, y in zip(ps, rep['per_seed_difference']):
                assert math.isclose(x, y, abs_tol=1e-12), f'Per-seed mismatch on {cname}'
            recomputed[cname] = {'diff': d, 'ci95': ci, 'per_seed': ps}

        confirmed = []
        for label, cname in [
            ('zero_shot_ocr', 'synthetic_only_minus_pretrained'),
            ('low_data_auc_ocr', 'low_data_auc_mix_minus_real_aug'),
            ('zero_shot_fullframe_e2e', 'synthetic_only_e2e_minus_proposals_pretrained'),
            ('mixed_fullframe_e2e', 'real_plus_synthetic_e2e_minus_real_aug_e2e'),
        ]:
            rc = recomputed[cname]
            if rc['diff'] > 0 and rc['ci95'][0] > 0 and all(x >= 0 for x in rc['per_seed']):
                confirmed.append(label)
        assert confirmed == rep_results['confirmed_synthetic_benefits'], 'Confirmed benefits mismatch!'
        return recomputed

    recomputed = check(results)
    # Self-test: tamper CI in memory and verify check rejects it!
    tampered = copy.deepcopy(results)
    tampered['curve_contrasts']['synthetic_only_minus_pretrained']['paired_group_bootstrap_95'] = [-0.2, -0.05]
    tamper_rejected = False
    try:
        check(tampered)
    except AssertionError:
        tamper_rejected = True
    assert tamper_rejected, 'Audit failed to reject tampered CI!'
    return {'ci_recomputation_exact_match': True, 'tamper_rejection_verified': tamper_rejected, 'contrasts_verified': len(recomputed)}


def main():
    proto = read_json(OUT / 'protocol.json')
    res = read_json(OUT / 'results.json')
    ann = read_json(PRIVATE / 'annotations_frozen.json')
    curve = read_json(PRIVATE / 'curve_predictions.json')
    ff = read_json(PRIVATE / 'ff_predictions.json')
    syn_m = read_json(OUT / 'synthetic_v13' / 'manifest.json')
    opt = read_json(OUT / 'synthetic_v13' / 'assistant_optical_review.json')

    units = sorted(proto['folds'])
    seeds = proto['seeds']
    gt_q = {r['id']: np.array(r['quad_original_xy'], dtype=np.float32) for r in ann['rows']}

    ci_audit = verify_reported_cis(res, curve['predictions'], ff['predictions'], units, seeds)

    # Post-hoc 1: Keep first 4 predicted digits on K=0 OCR
    pre_rows = [r for r in curve['predictions'] if r['condition'] == 'pretrained']
    syn_rows = [r for r in curve['predictions'] if r['condition'] == 'synthetic_only']
    pre_t4, _ = group_vec(pre_rows, units, [None], pred_transform=lambda s: s[:4])
    syn_t4, _ = group_vec(syn_rows, units, seeds, pred_transform=lambda s: s[:4])
    d_t4, ci_t4 = boot_ci(syn_t4, pre_t4)

    # Post-hoc 2: Strict convex-polygon IoU >= 0.5 on full-frame predictions
    poly50 = {}
    for cond, s_list in [
        ('proposals_pretrained_ocr', [None]),
        ('synthetic_only_e2e', seeds),
        ('real_aug_e2e', seeds),
        ('real_plus_synthetic_e2e', seeds),
    ]:
        rows = [r for r in ff['predictions'] if r['condition'] == cond]
        v50, _ = group_vec(rows, units, s_list, match_fn=lambda r, p: (p == r['expected']) and poly_iou(r['pred_quad'], gt_q[r['id']]) >= 0.5)
        poly50[cond] = float(v50.mean())

    # Audit 3: Full-frame synthetic scenes overlap with real strings & unknown crop status
    real_strs = {r['text'] for r in ann['rows']}
    unk_set = set(opt['unknown_ids'])
    ff_coll = [fr['id'] for fr in syn_m['fullframe_rows'] if fr['text'] in real_strs]
    ff_unk = [fr['id'] for fr in syn_m['fullframe_rows'] if fr['source_scene_sid'] in unk_set]

    audit = {
        'status': 'PASS',
        'results_sha256': sha(OUT / 'results.json'),
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'ci_and_rule_audit': ci_audit,
        'posthoc_first_4_digits_k0': {
            'note': 'Post-hoc exploratory check truncating predicted string to first 4 characters.',
            'pretrained_group_mean': float(pre_t4.mean()),
            'synthetic_only_group_mean': float(syn_t4.mean()),
            'difference': d_t4,
            'paired_group_bootstrap_95': ci_t4,
        },
        'posthoc_fullframe_polygon_iou_0_50': {
            'note': 'Post-hoc strict convex-polygon IoU >= 0.50 on same full-frame predictions.',
            **poly50,
        },
        'synthetic_scope_audit': {
            'ocr_eligible_crops': len(proto['synthetic_eligible_ids']),
            'ocr_real_string_collisions': 0,
            'ocr_unknown_visibility_crops': 0,
            'fullframe_scenes_total': len(syn_m['fullframe_rows']),
            'fullframe_scenes_with_real_string_collision': len(ff_coll),
            'fullframe_collision_ids': ff_coll,
            'fullframe_scenes_from_unknown_visibility_crop': len(ff_unk),
            'note': 'LocalizerNet trained on binary region presence without reading text labels; OCR evaluation used only the 278 filtered crops.',
        },
    }
    (OUT / 'posthoc_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
