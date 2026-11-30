"""Independently verify the explicitly post-hoc mesh OCR control.

Uses the independent primary-audit math, never the experiment scorer helpers.
No OCR, fitting, new rendering, or modification of existing outputs.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from datetime import datetime
import json,hashlib
import numpy as np
from PIL import Image,ImageOps
from independent_ocr_validation import normalize,edit,same

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];OUT=PROJECT/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=read(OUT/'mesh_ocr_protocol.json');m=read(OUT/'mesh_control_manifest.json');jobs=read(OUT/'mesh_ocr_jobs.json')
    trace=read(OUT/'mesh_ocr_trace.json');result=read(OUT/'mesh_ocr_metrics.json');basep=read(OUT/'ocr_protocol.json')
    base=read(OUT/'render_manifest.json');order=[r['family'] for r in base['records']]
    assert [r['family'] for r in m['records']]==order and len(order)==30
    assert p['initial_config']==basep['initial_config'] and p['parameters']==basep['parameters']
    assert trace['phase']=='FIXED_LOCAL_OCR_COMPLETED' and trace['rows']==90 and not trace['fixture']
    assert datetime.fromisoformat(p['frozen_utc'])<=datetime.fromisoformat(trace['started_utc'].replace('Z','+00:00'))
    assert 'Post-hoc' in p['scope'] and result['post_hoc'] is True
    for expected,path in [(p['parent_protocol_sha256'],OUT/'ocr_protocol.json'),(p['parent_metrics_sha256'],OUT/'ocr_metrics.json'),
                          (p['mesh_manifest_sha256'],OUT/'mesh_control_manifest.json'),(p['model_manifest_sha256'],HERE/'ocr_model/manifest.json'),
                          (jobs['protocol_sha256'],OUT/'mesh_ocr_protocol.json'),(jobs['mesh_manifest_sha256'],OUT/'mesh_control_manifest.json'),
                          (trace['jobs_sha256'],OUT/'mesh_ocr_jobs.json'),(trace['protocol_sha256'],OUT/'mesh_ocr_protocol.json'),
                          (trace['output_sha256'],OUT/'mesh_ocr_raw_results.jsonl'),(trace['ocr_code_sha256'],HERE/'run_mesh_ocr.cjs'),
                          (result['raw_ocr_sha256'],OUT/'mesh_ocr_raw_results.jsonl'),(result['protocol_sha256'],OUT/'mesh_ocr_protocol.json'),
                          (result['parent_metrics_sha256'],OUT/'ocr_metrics.json'),(result['mesh_manifest_sha256'],OUT/'mesh_control_manifest.json'),
                          (result['code_sha256'],HERE/'measure_mesh_ocr.py')]:assert expected==sha(path),str(path)
    assert (HERE/'run_mesh_ocr.cjs').read_text(encoding='utf-8').replace('mesh_ocr','ocr')==(HERE/'run_ocr.cjs').read_text(encoding='utf-8')
    assert m['new_renders']==0 and m['ocr_or_model_calls']==0 and m['source_label_rgb_copied'] is False
    assert m['source_render_manifest_sha256']==sha(OUT/'render_manifest.json')
    baseby={r['family']:r for r in base['records']}
    for record in m['records']:
        family=record['family'];original=baseby[family]
        assert record['expected']==original['expected']
        assert record['source_native_sha256']==sha(OUT/original['originalfull_path'])
        assert record['source_high_sha256']==sha(OUT/original['highfull_path'])
        assert record['sampling_grid_sha256']==sha(OUT/record['sampling_grid_path'])
        grid=np.load(OUT/record['sampling_grid_path'])
        assert grid['map_native'].shape==grid['map_high'].shape==(76,685,2)
        assert np.max(np.abs(grid['high_screen_projection']-3*grid['native_screen_projection']))<.001
        assert np.max(np.abs(grid['map_native']-(grid['native_screen_projection']-.5)))<.001
        assert np.max(np.abs(grid['map_high']-(grid['high_screen_projection']-.5)))<.001
        for key,h in record['sha256'].items():assert sha(OUT/record[key])==h
    raw=[json.loads(s) for s in (OUT/'mesh_ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    assert len(raw)==len({r['id'] for r in raw})==len(jobs['jobs'])==90
    lookup={r['id']:r for r in jobs['jobs']};by={}
    for r in raw:
        job=lookup[r['id']];assert 'expected' not in job and 'latent_value' not in job
        assert all(r[k]==job[k] for k in ['family','condition','image','sha256','psm','width','height'])
        assert job['psm']==7 and sha(job['image'])==job['sha256']
        record=next(x for x in m['records'] if x['family']==r['family'])
        im=Image.open(OUT/record[r['condition']+'_path']).convert('L')
        expected_input=ImageOps.expand(im.crop((2,2,683,74)),border=12,fill=255)
        assert np.array_equal(np.asarray(expected_input),np.asarray(Image.open(job['image'])))
        by[r['family'],r['condition']]=r
    assert len(by)==90
    truth={r['family']:normalize(r['expected']) for r in m['records']};pred={};summaries=[]
    for condition in p['field_conditions']:
        errors=[];correct=0;refcount=0;edits=0
        for f in order:
            ref=truth[f];out=normalize(by[f,condition]['text']);ed=edit(ref,out)
            pred[f,condition]={'exact':ref==out,'edits':ed,'prediction':out,'n':len(ref)}
            errors.append(Fraction(ed,len(ref)));correct+=ref==out;refcount+=len(ref);edits+=ed
        row={'condition':condition,'n':30,'correct':correct,'edits':edits,'reference_characters':refcount,
             'exact_match':float(Fraction(correct,30)),'micro_cer':float(Fraction(edits,refcount)),'macro_cer':float(sum(errors)/30)}
        claimed=next(r for r in result['field_summary'] if r['condition']==condition)
        for k,v in row.items():
            if k=='condition':assert v==claimed[k]
            else:same(v,claimed[k])
        summaries.append(row)
    for r in result['field_predictions']:
        rec=pred[r['family'],r['condition']]
        assert rec['exact']==r['exact'] and rec['edits']==r['edits'] and rec['prediction']==r['prediction_normalized']
        same(Fraction(rec['edits'],rec['n']),r['cer'])
    # Derive primary-condition exact matches from its raw OCR, not its scored JSON.
    oldraw=[json.loads(s) for s in (OUT/'ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    for r in oldraw:
        if r['condition'] in basep['field_conditions']:
            pred[r['family'],r['condition']]={'exact':normalize(r['text'])==truth[r['family']]}
    rng=np.random.default_rng(2026111112);draws=rng.integers(0,30,(10000,30));weights=np.empty((10000,30),np.int32)
    for j in range(30):weights[:,j]=(draws==j).sum(1)
    contrasts=[('originalfield_mesh','originalfield'),('highfield_mesh','highfield'),('highfield_mesh','originalfield_mesh'),
               ('highfield_mesh','upsampled_controlfield_mesh'),('highfield_mesh','originalfield')]
    comparisons=[]
    for a,b in contrasts:
        pairs=Counter((pred[f,a]['exact'],pred[f,b]['exact']) for f in order)
        delta=np.array([int(pred[f,a]['exact'])-int(pred[f,b]['exact']) for f in order],np.int32)
        interval=np.quantile((weights@delta)/30,[.025,.975]).tolist()
        row={'comparison':a+' - '+b,'both_correct':pairs[True,True],'corrected':pairs[True,False],
             'regressed':pairs[False,True],'both_wrong':pairs[False,False],'exact_match_difference':float(Fraction(int(delta.sum()),30)),
             'paired_bootstrap_percentile95':interval}
        claimed=next(r for r in result['paired_comparisons'] if r['comparison']==row['comparison'])
        for k,v in row.items():
            if k=='comparison':assert v==claimed[k]
            elif isinstance(v,list):
                for x,y in zip(v,claimed[k]):same(x,y)
            else:same(v,claimed[k])
        comparisons.append(row)
    output={'status':'PASS','scope':'Independent arithmetic/provenance validation of explicitly post-hoc90-job mesh-crop diagnostic. No inference or training.',
      'jobs_checked':90,'families':30,'raw_and_input_hashes_verified':True,'same_fixed_model_and_preprocessing_verified':True,
      'sampling_grids_and_native_high_pixel_center_alignment_verified':True,'no_source_label_rgb_copy_code_reviewed':True,
      'field_summary':summaries,'paired_comparisons':comparisons,'metrics_sha256':sha(OUT/'mesh_ocr_metrics.json'),
      'raw_results_sha256':sha(OUT/'mesh_ocr_raw_results.jsonl'),
      'limits':['Post-hoc branch on the same known synthetic training scenes, not an independent confirmation.',
                'Mesh control jointly corrects curved sampling, texture coordinate convention and pixel-center alignment; its effects are not separately identified.',
                'Oracle synthetic geometry is used, not an automatic real-photo rectifier or a training benefit result.',
                'OCR recognition is machine recoverability evidence, not a human legibility annotation.']}
    (OUT/'independent_mesh_ocr_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k in ['status','jobs_checked','field_summary','paired_comparisons']},ensure_ascii=False))
if __name__=='__main__':main()
