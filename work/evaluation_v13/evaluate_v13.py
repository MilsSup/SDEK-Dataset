"""Evaluate frozen v13 curve and full-frame predictions against protocol.json."""
from pathlib import Path
import json
import numpy as np
from common_v13 import ROOT, levenshtein, paired_group_bootstrap, read_json, save_json, sha

OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE = ROOT / 'private' / 'sdek_experiment_v13'


def summarize_curve_condition(rows: list, units: list, seeds_list: list):
    fits = []
    mat = []
    for seed in seeds_list:
        cur = [r for r in rows if r['seed'] == seed]
        assert len(cur) == 25
        g_scores = [float(np.mean([r['expected'] == r['predicted'] for r in cur if r['group'] == g])) for g in units]
        exact = sum(r['expected'] == r['predicted'] for r in cur)
        errs = sum(levenshtein(r['expected'], r['predicted']) for r in cur)
        fits.append({
            'seed': seed,
            'images': 25,
            'exact_correct': exact,
            'image_exact_match': exact / 25.0,
            'character_errors': errs,
            'cer': errs / 100.0,
            'group_macro_exact_match': float(np.mean(g_scores)),
        })
        mat.append(g_scores)
    arr = np.asarray(mat, dtype=float)
    return {
        'primary_mean': float(arr.mean()),
        'image_exact_match_mean': float(np.mean([f['image_exact_match'] for f in fits])),
        'cer_mean': float(np.mean([f['cer'] for f in fits])),
        'seed_min': float(min(f['group_macro_exact_match'] for f in fits)),
        'seed_max': float(max(f['group_macro_exact_match'] for f in fits)),
        'fits': fits,
        'group_vector': arr.mean(axis=0),
        'seed_matrix': arr,
    }


def summarize_ff_condition(rows: list, units: list, seeds_list: list):
    fits = []
    mat_e2e = []
    mat_r1 = []
    mat_rk = []
    for seed in seeds_list:
        cur = [r for r in rows if r['seed'] == seed]
        assert len(cur) == 25
        g_e2e = [float(np.mean([(r['expected'] == r['predicted']) and r['spatial_hit'] for r in cur if r['group'] == g])) for g in units]
        g_txt = [float(np.mean([r['expected'] == r['predicted'] for r in cur if r['group'] == g])) for g in units]
        g_r1 = [float(np.mean([r['recall_at_1'] for r in cur if r['group'] == g])) for g in units]
        g_rk = [float(np.mean([r['recall_at_k'] for r in cur if r['group'] == g])) for g in units]
        exact_spatial = sum((r['expected'] == r['predicted']) and r['spatial_hit'] for r in cur)
        exact_text = sum(r['expected'] == r['predicted'] for r in cur)
        errs = sum(levenshtein(r['expected'], r['predicted']) for r in cur)
        fits.append({
            'seed': seed,
            'images': 25,
            'spatial_e2e_correct': exact_spatial,
            'text_only_correct': exact_text,
            'spatial_e2e_group_mean': float(np.mean(g_e2e)),
            'text_only_group_mean': float(np.mean(g_txt)),
            'recall_at_1_group_mean': float(np.mean(g_r1)),
            'recall_at_k_group_mean': float(np.mean(g_rk)),
            'cer': errs / 100.0,
        })
        mat_e2e.append(g_e2e)
        mat_r1.append(g_r1)
        mat_rk.append(g_rk)
    arr_e2e = np.asarray(mat_e2e, dtype=float)
    return {
        'spatial_e2e_mean': float(arr_e2e.mean()),
        'text_only_mean': float(np.mean([f['text_only_group_mean'] for f in fits])),
        'recall_at_1_mean': float(np.mean([f['recall_at_1_group_mean'] for f in fits])),
        'recall_at_k_mean': float(np.mean([f['recall_at_k_group_mean'] for f in fits])),
        'cer_mean': float(np.mean([f['cer'] for f in fits])),
        'seed_min': float(min(f['spatial_e2e_group_mean'] for f in fits)),
        'seed_max': float(max(f['spatial_e2e_group_mean'] for f in fits)),
        'fits': fits,
        'group_vector': arr_e2e.mean(axis=0),
        'seed_matrix': arr_e2e,
    }


def main():
    assert not (OUT / 'results.json').exists(), 'Completed v13 results are frozen'
    p = read_json(OUT / 'protocol.json')
    ann = read_json(PRIVATE / 'annotations_frozen.json')
    curve_raw = read_json(PRIVATE / 'curve_predictions.json')
    ff_raw = read_json(PRIVATE / 'ff_predictions.json')
    assert curve_raw['protocol_sha256'] == sha(OUT / 'protocol.json')
    assert ff_raw['protocol_sha256'] == sha(OUT / 'protocol.json')

    units = sorted(p['folds'])
    seeds = p['seeds']
    gt = {r['id']: r for r in ann['rows']}

    # Check fold isolation in all curve & ff records
    for rec in curve_raw['training_records']:
        if rec['condition'] != 'synthetic_only':
            assert not ({gt[x]['split_group'] for x in rec['train_ids']} & {gt[x]['split_group'] for x in rec['test_ids']})
    for rec in ff_raw['localizer_records']:
        if rec['condition'] != 'synthetic_only_e2e':
            assert not ({gt[x]['split_group'] for x in rec['train_ids']} & {gt[x]['split_group'] for x in rec['test_ids']})

    # --- Part 1: Learning Curve ---
    curve_summaries = {}
    curve_vecs = {}
    curve_mats = {}

    for cond, k, s_list in [('pretrained', 0, [None]), ('synthetic_only', 0, seeds)]:
        rows = [r for r in curve_raw['predictions'] if r['condition'] == cond and r['k_groups'] == k]
        s = summarize_curve_condition(rows, units, s_list)
        key = cond
        curve_vecs[key] = s.pop('group_vector')
        mat = s.pop('seed_matrix')
        curve_mats[key] = np.repeat(mat, len(seeds), axis=0) if cond == 'pretrained' else mat
        curve_summaries[key] = s

    for k in p['k_values']:
        for cond in ('real_aug', 'real_plus_synthetic'):
            rows = [r for r in curve_raw['predictions'] if r['condition'] == cond and r['k_groups'] == k]
            s = summarize_curve_condition(rows, units, seeds)
            key = f'{cond}_k{k}'
            curve_vecs[key] = s.pop('group_vector')
            curve_mats[key] = s.pop('seed_matrix')
            curve_summaries[key] = s

    curve_contrasts = {}
    # Zero-shot contrast
    diff0, ci0 = paired_group_bootstrap(curve_vecs['synthetic_only'], curve_vecs['pretrained'])
    per_seed0 = (curve_mats['synthetic_only'] - curve_mats['pretrained']).mean(axis=1).tolist()
    curve_contrasts['synthetic_only_minus_pretrained'] = {
        'primary_difference': diff0,
        'paired_group_bootstrap_95': ci0,
        'per_seed_difference': per_seed0,
    }
    # Per-K contrasts
    low_k = [1, 2, 4, 8]
    for k in p['k_values']:
        a, b = f'real_plus_synthetic_k{k}', f'real_aug_k{k}'
        d, ci = paired_group_bootstrap(curve_vecs[a], curve_vecs[b])
        ps = (curve_mats[a] - curve_mats[b]).mean(axis=1).tolist()
        curve_contrasts[f'mix_minus_real_aug_k{k}'] = {
            'primary_difference': d,
            'paired_group_bootstrap_95': ci,
            'per_seed_difference': ps,
        }
    # Low-data AUC over K in {1, 2, 4, 8}
    auc_mix_vec = np.mean([curve_vecs[f'real_plus_synthetic_k{k}'] for k in low_k], axis=0)
    auc_real_vec = np.mean([curve_vecs[f'real_aug_k{k}'] for k in low_k], axis=0)
    auc_mix_mat = np.mean([curve_mats[f'real_plus_synthetic_k{k}'] for k in low_k], axis=0)
    auc_real_mat = np.mean([curve_mats[f'real_aug_k{k}'] for k in low_k], axis=0)
    d_auc, ci_auc = paired_group_bootstrap(auc_mix_vec, auc_real_vec)
    curve_contrasts['low_data_auc_mix_minus_real_aug'] = {
        'k_values': low_k,
        'real_plus_synthetic_auc': float(auc_mix_vec.mean()),
        'real_aug_auc': float(auc_real_vec.mean()),
        'primary_difference': d_auc,
        'paired_group_bootstrap_95': ci_auc,
        'per_seed_difference': (auc_mix_mat - auc_real_mat).mean(axis=1).tolist(),
    }

    # --- Part 2: Full-Frame E2E ---
    ff_summaries = {}
    ff_vecs = {}
    ff_mats = {}
    for cond, s_list in [
        ('proposals_pretrained_ocr', [None]),
        ('synthetic_only_e2e', seeds),
        ('real_aug_e2e', seeds),
        ('real_plus_synthetic_e2e', seeds),
    ]:
        rows = [r for r in ff_raw['predictions'] if r['condition'] == cond]
        s = summarize_ff_condition(rows, units, s_list)
        ff_vecs[cond] = s.pop('group_vector')
        mat = s.pop('seed_matrix')
        ff_mats[cond] = np.repeat(mat, len(seeds), axis=0) if s_list == [None] else mat
        ff_summaries[cond] = s

    ff_contrasts = {}
    for name, a, b in [
        ('synthetic_only_e2e_minus_proposals_pretrained', 'synthetic_only_e2e', 'proposals_pretrained_ocr'),
        ('real_plus_synthetic_e2e_minus_real_aug_e2e', 'real_plus_synthetic_e2e', 'real_aug_e2e'),
        ('real_plus_synthetic_e2e_minus_proposals_pretrained', 'real_plus_synthetic_e2e', 'proposals_pretrained_ocr'),
    ]:
        d, ci = paired_group_bootstrap(ff_vecs[a], ff_vecs[b])
        ps = (ff_mats[a] - ff_mats[b]).mean(axis=1).tolist()
        ff_contrasts[name] = {
            'primary_difference': d,
            'paired_group_bootstrap_95': ci,
            'per_seed_difference': ps,
        }

    # Check pre-declared rule
    primary_candidates = [
        curve_contrasts['synthetic_only_minus_pretrained'],
        curve_contrasts['low_data_auc_mix_minus_real_aug'],
        ff_contrasts['synthetic_only_e2e_minus_proposals_pretrained'],
        ff_contrasts['real_plus_synthetic_e2e_minus_real_aug_e2e'],
    ]
    confirmed = [
        k_name for k_name, c in [
            ('zero_shot_ocr', curve_contrasts['synthetic_only_minus_pretrained']),
            ('low_data_auc_ocr', curve_contrasts['low_data_auc_mix_minus_real_aug']),
            ('zero_shot_fullframe_e2e', ff_contrasts['synthetic_only_e2e_minus_proposals_pretrained']),
            ('mixed_fullframe_e2e', ff_contrasts['real_plus_synthetic_e2e_minus_real_aug_e2e']),
        ]
        if c['primary_difference'] > 0 and c['paired_group_bootstrap_95'][0] > 0 and all(x >= 0 for x in c['per_seed_difference'])
    ]

    results = {
        'scope': p['scope'],
        'real_images': 25,
        'split_units': 24,
        'seeds': seeds,
        'curve_fits': len(curve_raw['training_records']),
        'ff_localizer_fits': len(ff_raw['localizer_records']),
        'curve_summaries': curve_summaries,
        'curve_contrasts': curve_contrasts,
        'ff_summaries': ff_summaries,
        'ff_contrasts': ff_contrasts,
        'confirmed_synthetic_benefits': confirmed,
        'predeclared_success_rule_met': bool(confirmed),
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'curve_predictions_sha256': sha(PRIVATE / 'curve_predictions.json'),
        'ff_predictions_sha256': sha(PRIVATE / 'ff_predictions.json'),
        'annotations_sha256': sha(PRIVATE / 'annotations_frozen.json'),
        'evaluation_code_sha256': sha(__file__),
        'limits': p['limits'],
    }
    save_json(OUT / 'results.json', results)
    print(json.dumps({
        'status': 'EVALUATED_V13',
        'confirmed_benefits': confirmed,
        'zero_shot_ocr': round(curve_summaries['synthetic_only']['primary_mean'], 4),
        'pretrained_ocr': round(curve_summaries['pretrained']['primary_mean'], 4),
        'low_data_auc_diff': round(curve_contrasts['low_data_auc_mix_minus_real_aug']['primary_difference'], 4),
        'ff_proposals_pretrained': round(ff_summaries['proposals_pretrained_ocr']['spatial_e2e_mean'], 4),
        'ff_synthetic_only': round(ff_summaries['synthetic_only_e2e']['spatial_e2e_mean'], 4),
        'ff_real_aug': round(ff_summaries['real_aug_e2e']['spatial_e2e_mean'], 4),
        'ff_real_plus_synthetic': round(ff_summaries['real_plus_synthetic_e2e']['spatial_e2e_mean'], 4),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
