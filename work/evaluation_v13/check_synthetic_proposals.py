"""Sanity check of fullframe_proposals_v13 ONLY on synthetic_v13 cluttered scenes (0 real images read)."""
import json
import time
import numpy as np
from PIL import Image

from common_v13 import ROOT, quads_match, read_json
from fullframe_proposals_v13 import extract_candidate_quads

OUT = ROOT / 'outputs' / 'parcel_learning_v13' / 'synthetic_v13'


def main():
    syn = read_json(OUT / 'manifest.json')
    rows = syn['fullframe_rows'][:24]
    hits = 0
    total_props = 0
    started = time.perf_counter()
    for r in rows:
        im = Image.open(OUT / r['image']).convert('RGB')
        gt_q = np.asarray(r['target_quad'], float)
        props = extract_candidate_quads(im, max_candidates=44)
        total_props += len(props)
        if any(quads_match(p['quad'], gt_q) for p in props):
            hits += 1
    elapsed = time.perf_counter() - started
    print(json.dumps({
        'synthetic_fullframe_checked': len(rows),
        'proposal_hits': hits,
        'proposal_recall': round(hits / max(1, len(rows)), 4),
        'avg_proposals_per_image': round(total_props / max(1, len(rows)), 1),
        'seconds_per_image': round(elapsed / max(1, len(rows)), 3),
    }, ensure_ascii=False))


if __name__ == '__main__':
    main()
