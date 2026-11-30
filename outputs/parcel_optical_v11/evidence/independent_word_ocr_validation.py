"""Audit final post-hoc oracle-word OCR control without inference or scoring imports."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from datetime import datetime
import json,hashlib
import numpy as np
from PIL import Image,ImageOps,ImageFont
from independent_ocr_validation import normalize,edit,same

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1];OUT=PROJECT/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=read(OUT/'word_ocr_protocol.json');m=read(OUT/'word_roi_manifest.json');jobs=read(OUT/'word_ocr_jobs.json')
    trace=read(OUT/'word_ocr_trace.json');result=read(OUT/'word_ocr_metrics.json');basep=read(OUT/'ocr_protocol.json')
    base=read(OUT/'render_manifest.json');mesh=read(OUT/'mesh_control_manifest.json')
    order=[r['family'] for r in base['records']]
    assert [r['family'] for r in m['records']]==order and len(order)==30
    assert p['initial_config']==basep['initial_config'] and p['parameters']==basep['parameters']
    assert trace['phase']=='FIXED_LOCAL_OCR_COMPLETED' and trace['rows']==120 and not trace['fixture']
    assert datetime.fromisoformat(p['frozen_utc'])<=datetime.fromisoformat(trace['started_utc'].replace('Z','+00:00'))
    assert result['post_hoc'] is True and 'post-hoc' in p['scope']
    for expected,path in [(p['model_manifest_sha256'],HERE/'ocr_model/manifest.json'),(p['parent_metrics_sha256'],OUT/'mesh_ocr_metrics.json'),
                          (p['word_roi_manifest_sha256'],OUT/'word_roi_manifest.json'),(jobs['protocol_sha256'],OUT/'word_ocr_protocol.json'),
                          (jobs['word_roi_manifest_sha256'],OUT/'word_roi_manifest.json'),(trace['jobs_sha256'],OUT/'word_ocr_jobs.json'),
                          (trace['protocol_sha256'],OUT/'word_ocr_protocol.json'),(trace['output_sha256'],OUT/'word_ocr_raw_results.jsonl'),
                          (trace['ocr_code_sha256'],HERE/'run_word_ocr.cjs'),(result['raw_ocr_sha256'],OUT/'word_ocr_raw_results.jsonl'),
                          (result['protocol_sha256'],OUT/'word_ocr_protocol.json'),(result['roi_manifest_sha256'],OUT/'word_roi_manifest.json'),
                          (result['code_sha256'],HERE/'measure_word_ocr.py'),(m['source_render_manifest_sha256'],OUT/'render_manifest.json'),
                          (m['source_mesh_manifest_sha256'],OUT/'mesh_control_manifest.json'),(m['font_file_sha256'],Path('C:/Windows/Fonts/arial.ttf'))]:assert expected==sha(path),str(path)
    assert (HERE/'run_word_ocr.cjs').read_text(encoding='utf-8').replace('word_ocr','ocr')==(HERE/'run_ocr.cjs').read_text(encoding='utf-8')
    assert m['ocr_or_models_called']==m['new_renders']==m['resizes']==0
    native={r['family']:r for r in base['records']};mb={r['family']:r for r in mesh['records']}
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',48)
    lookup_records={r['family']:r for r in m['records']}
    for record in m['records']:
        family=record['family'];assert record['expected']==native[family]['expected']==mb[family]['expected']
        glyph=font.getbbox(record['expected']);ink=[30+glyph[0],153+glyph[1],30+glyph[2],153+glyph[3]]
        expanded=[ink[0]-8,ink[1]-8,ink[2]+8,ink[3]+8];relative=[expanded[0]-18,expanded[1]-145,expanded[2]-18,expanded[3]-145]
        box=[max(0,relative[0]),max(0,relative[1]),min(685,relative[2]),min(76,relative[3])]
        assert record['fixed_margin_source_pixels']==8 and record['source_font_size']==48
        assert record['ink_bbox_source_label_xyxy']==ink and record['word_bbox_in_685x76_field_xyxy']==box
        source_keys={'word_source_path':native[family]['sourcefield_path'],
                     'word_native_mesh_path':mb[family]['originalfield_mesh_path'],
                     'word_upsampled_mesh_path':mb[family]['upsampled_controlfield_mesh_path'],
                     'word_high_mesh_path':mb[family]['highfield_mesh_path']}
        assert record['source_field_paths']==source_keys
        for key,path in source_keys.items():
            assert sha(OUT/path)==record['source_field_sha256'][key] and sha(OUT/record[key])==record['sha256'][key]
            expected_crop=Image.open(OUT/path).convert('RGB').crop(box)
            actual=Image.open(OUT/record[key]).convert('RGB')
            assert np.array_equal(np.asarray(expected_crop),np.asarray(actual))
    raw=[json.loads(s) for s in (OUT/'word_ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    assert len(raw)==len({r['id'] for r in raw})==len(jobs['jobs'])==120
    queue={r['id']:r for r in jobs['jobs']};by={}
    for r in raw:
        job=queue[r['id']];assert 'expected' not in job and 'latent_value' not in job
        assert all(r[k]==job[k] for k in ['family','condition','image','sha256','psm','width','height'])
        assert job['psm']==7 and sha(job['image'])==job['sha256']
        record=lookup_records[r['family']];im=Image.open(OUT/record[r['condition']+'_path']).convert('L')
        expected_input=ImageOps.expand(im.crop((2,2,im.width-2,im.height-2)),border=12,fill=255)
        assert np.array_equal(np.asarray(expected_input),np.asarray(Image.open(job['image'])))
        by[r['family'],r['condition']]=r
    assert len(by)==120
    truth={r['family']:normalize(r['expected']) for r in m['records']};pred={};summaries=[]
    for condition in p['conditions']:
        correct=0;refcount=0;edits=0;per_cer=[]
        for f in order:
            ref=truth[f];out=normalize(by[f,condition]['text']);ed=edit(ref,out)
            pred[f,condition]={'exact':ref==out,'edits':ed,'prediction':out,'n':len(ref)}
            correct+=ref==out;refcount+=len(ref);edits+=ed;per_cer.append(Fraction(ed,len(ref)))
        row={'condition':condition,'n':30,'correct':correct,'edits':edits,'reference_characters':refcount,
             'exact_match':float(Fraction(correct,30)),'micro_cer':float(Fraction(edits,refcount))}
        claimed=next(r for r in result['field_summary'] if r['condition']==condition)
        for k,v in row.items():
            if k=='condition':assert v==claimed[k]
            else:same(v,claimed[k])
        summaries.append({**row,'additional_independent_macro_cer':float(sum(per_cer)/30)})
    for r in result['field_predictions']:
        rec=pred[r['family'],r['condition']]
        assert rec['exact']==r['exact'] and rec['edits']==r['edits'] and rec['prediction']==r['prediction_normalized']
        same(Fraction(rec['edits'],rec['n']),r['cer'])
    meshraw=[json.loads(s) for s in (OUT/'mesh_ocr_raw_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    for r in meshraw:pred[r['family'],r['condition']]={'exact':normalize(r['text'])==truth[r['family']]}
    rng=np.random.default_rng(2026111113);draws=rng.integers(0,30,(10000,30));weights=np.empty((10000,30),np.int32)
    for j in range(30):weights[:,j]=(draws==j).sum(1)
    contrasts=[('word_high_mesh','word_native_mesh'),('word_high_mesh','word_upsampled_mesh'),('word_high_mesh','highfield_mesh')];comparisons=[]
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
    output={'status':'PASS','scope':'Independent validation of final post-hoc oracle-word optical diagnostic; not real localization or training benefit.',
      'jobs_checked':120,'families':30,'raw_and_input_hashes_verified':True,'same_fixed_model_and_preprocessing_verified':True,
      'exact_source_font_bbox_margin8_reconstructed':True,'all_four_condition_crops_identical_in_coordinates':True,
      'all_crop_pixels_and_preprocessing_readback_equal':True,'plaintext_expected_not_in_ocr_jobs':True,
      'field_summary':summaries,'paired_comparisons':comparisons,'metrics_sha256':sha(OUT/'word_ocr_metrics.json'),
      'raw_results_sha256':sha(OUT/'word_ocr_raw_results.jsonl'),
      'limits':['Post-hoc control on the same30 synthetic training cases; no independent heldout or real-photo inference/training test.',
                'Word box depends on expected synthetic text/font, and its extent/width carries oracle geometry information. No plaintext answer was sent to OCR; the full pipeline is not GT-free.',
                'High/native comparison shares the same oracle ROI coordinates and fixed OCR model; this isolates machine recoverability within the specified branch, not human-readable certification.',
                'Only six city values and one fixed OCR engine. These rates do not establish recognition of arbitrary shipping names/IDs.']}
    (OUT/'independent_word_ocr_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k in ['status','jobs_checked','field_summary','paired_comparisons']},ensure_ascii=False))
if __name__=='__main__':main()
