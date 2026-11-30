"""Independent recomputation and integrity validator for v13 (no imports from evaluate_v13 or common_v13)."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'parcel_learning_v13'
PRIVATE = ROOT / 'private' / 'sdek_experiment_v13'


def digest(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p: Path):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def levenshtein(s: str, t: str) -> int:
    d = np.zeros((len(s) + 1, len(t) + 1), dtype=int)
    d[:, 0] = np.arange(len(s) + 1)
    d[0, :] = np.arange(len(t) + 1)
    for i in range(1, len(s) + 1):
        for j in range(1, len(t) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + int(s[i - 1] != t[j - 1]))
    return int(d[-1, -1])


def main():
    r = load(OUT / 'results.json')
    p = load(OUT / 'protocol.json')
    ann = load(PRIVATE / 'annotations_frozen.json')
    curve_raw = load(PRIVATE / 'curve_predictions.json')
    ff_raw = load(PRIVATE / 'ff_predictions.json')
    syn = load(OUT / 'synthetic_v13' / 'manifest.json')

    assert digest(OUT / 'protocol.json') == r['protocol_sha256'] == curve_raw['protocol_sha256'] == ff_raw['protocol_sha256']
    assert digest(PRIVATE / 'curve_predictions.json') == r['curve_predictions_sha256']
    assert digest(PRIVATE / 'ff_predictions.json') == r['ff_predictions_sha256']
    assert digest(PRIVATE / 'annotations_frozen.json') == r['annotations_sha256'] == p['annotations_sha256']
    assert digest(OUT / 'synthetic_v13' / 'manifest.json') == p['synthetic_manifest_sha256']

    real_strings = {x['text'] for x in ann['rows']}
    syn_by_id = {x['id']: x for x in syn['rows']}
    for sid in p['synthetic_eligible_ids']:
        assert syn_by_id[sid]['text'] not in real_strings, f'Real-string collision in eligible synthetic: {sid}'
    assert len(ann['rows']) == 25 and len({x['split_group'] for x in ann['rows']}) == 24
    for x in ann['rows']:
        assert digest(ROOT / x['image']) == x['source_sha256']
        assert digest(ROOT / x['crop']) == x['crop_sha256']

    expected = {x['id']: x for x in ann['rows']}
    units = sorted(p['folds'])

    # Recompute curve summaries independently
    for key, summary in r['curve_summaries'].items():
        if key == 'pretrained':
            cond, k = 'pretrained', 0
        elif key == 'synthetic_only':
            cond, k = 'synthetic_only', 0
        else:
            cond, k_str = key.rsplit('_k', 1)
            k = int(k_str)
        vecs = []
        for fit in summary['fits']:
            sel = {x['id']: x for x in curve_raw['predictions'] if x['condition'] == cond and x['k_groups'] == k and x['seed'] == fit['seed']}
            assert set(sel) == set(expected)
            exact = sum(sel[i]['predicted'] == expected[i]['text'] for i in expected)
            errs = sum(levenshtein(expected[i]['text'], sel[i]['predicted']) for i in expected)
            assert exact == fit['exact_correct'] and errs == fit['character_errors']
            unit = [float(np.mean([sel[i]['predicted'] == expected[i]['text'] for i in expected if expected[i]['split_group'] == g])) for g in units]
            assert math.isclose(float(np.mean(unit)), fit['group_macro_exact_match'], abs_tol=1e-12)
            vecs.append(unit)
        assert math.isclose(float(np.mean(vecs)), summary['primary_mean'], abs_tol=1e-12)

    # Recompute full-frame summaries & verify checkpoint hashes & disjoint splits
    for cond, summary in r['ff_summaries'].items():
        vecs = []
        for fit in summary['fits']:
            sel = {x['id']: x for x in ff_raw['predictions'] if x['condition'] == cond and x['seed'] == fit['seed']}
            assert set(sel) == set(expected)
            sp_exact = sum((sel[i]['predicted'] == expected[i]['text']) and sel[i]['spatial_hit'] for i in expected)
            assert sp_exact == fit['spatial_e2e_correct']
            unit = [float(np.mean([(sel[i]['predicted'] == expected[i]['text']) and sel[i]['spatial_hit'] for i in expected if expected[i]['split_group'] == g])) for g in units]
            assert math.isclose(float(np.mean(unit)), fit['spatial_e2e_group_mean'], abs_tol=1e-12)
            vecs.append(unit)
        assert math.isclose(float(np.mean(vecs)), summary['spatial_e2e_mean'], abs_tol=1e-12)

    for rec in curve_raw['training_records']:
        tag = f"{rec['condition']}_k{rec['k_groups']}_fold{rec['fold']}_seed{rec['seed']}"
        assert digest(OUT / 'models_curve' / f'{tag}.pt') == rec['model_sha256']
        assert set(rec['train_ids']).isdisjoint(rec['test_ids'])
        assert {expected[i]['split_group'] for i in rec['train_ids']}.isdisjoint({expected[i]['split_group'] for i in rec['test_ids']})

    for rec in ff_raw['localizer_records']:
        if rec['condition'] == 'synthetic_only_e2e':
            fname = f"loc_synthetic_only_seed{rec['seed']}.pt"
        else:
            fname = f"loc_{rec['condition']}_fold{rec['fold']}_seed{rec['seed']}.pt"
            assert set(rec['train_ids']).isdisjoint(rec['test_ids'])
            assert {expected[i]['split_group'] for i in rec['train_ids']}.isdisjoint({expected[i]['split_group'] for i in rec['test_ids']})
        assert digest(OUT / 'models_ff' / fname) == rec['model_sha256']

    out = {
        'status': 'PASS',
        'result_sha256': digest(OUT / 'results.json'),
        'independent_code_sha256': digest(__file__),
        'curve_prediction_rows_checked': len(curve_raw['predictions']),
        'ff_prediction_rows_checked': len(ff_raw['predictions']),
        'curve_checkpoints_checked': len(curve_raw['training_records']),
        'ff_checkpoints_checked': len(ff_raw['localizer_records']),
        'split_units': 24,
        'confirmed_synthetic_benefits': r['confirmed_synthetic_benefits'],
    }
    (OUT / 'independent_validation.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
