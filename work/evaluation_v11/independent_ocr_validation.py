"""Independent arithmetic/provenance audit of the frozen v11 OCR run.

No OCR calls, rendering, model fitting, preprocessing changes, or helper imports.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from datetime import datetime
import json,hashlib,unicodedata,re,math,csv
import numpy as np

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
OUT=PROJECT/'outputs/parcel_optical_v11'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12),(a,b)
def normalize(value):return re.sub(r'\s+','',unicodedata.normalize('NFKC',value).upper())
def edit(a,b):
    # Full DP matrix, independently implemented rather than importing the scorer.
    d=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1):d[i][0]=i
    for j in range(len(b)+1):d[0][j]=j
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            d[i][j]=min(d[i-1][j]+1,d[i][j-1]+1,d[i-1][j-1]+int(a[i-1]!=b[j-1]))
    return d[-1][-1]
def inside(point,polygon):
    # Inclusive independent ray-casting; no OpenCV pointPolygonTest import.
    x,y=point;answer=False
    for i in range(len(polygon)):
        ax,ay=polygon[i];bx,by=polygon[(i+1)%len(polygon)]
        cross=(bx-ax)*(y-ay)-(by-ay)*(x-ax)
        if abs(cross)<1e-7 and min(ax,bx)-1e-8<=x<=max(ax,bx)+1e-8 and min(ay,by)-1e-8<=y<=max(ay,by)+1e-8:return True
        if (ay>y)!=(by>y) and x<(bx-ax)*(y-ay)/(by-ay)+ax:answer=not answer
    return answer
def tokens(tsv):
    assert isinstance(tsv,str),'TSV output missing: auxiliary full-page metric would be invalid'
    rows=[]
    for line in tsv.splitlines():
        if not line or line.startswith('level\t'):continue
        fields=line.split('\t',11)
        assert len(fields)==12,repr(line)
        if fields[0]=='5' and fields[11].strip():
            rows.append({'text':fields[11],'x':int(fields[6])+int(fields[8])/2,'y':int(fields[7])+int(fields[9])/2})
    return rows

def main():
    p=read(OUT/'ocr_protocol.json');selection=read(OUT/'selection.json');manifest=read(OUT/'render_manifest.json')
    jobsfile=OUT/'ocr_jobs.json';jobs=read(jobsfile);trace=read(OUT/'ocr_trace.json');result=read(OUT/'ocr_metrics.json')
    rawpath=OUT/'ocr_raw_results.jsonl';raw=[json.loads(s) for s in rawpath.read_text(encoding='utf-8').splitlines() if s]
    assert trace['phase']=='FIXED_LOCAL_OCR_COMPLETED' and not trace['fixture']
    assert datetime.fromisoformat(p['frozen_utc'])<=datetime.fromisoformat(trace['started_utc'].replace('Z','+00:00'))
    for value,path in [(p['selection_sha256'],OUT/'selection.json'),(p['model_manifest_sha256'],HERE/'ocr_model/manifest.json'),
                       (jobs['protocol_sha256'],OUT/'ocr_protocol.json'),(jobs['render_manifest_sha256'],OUT/'render_manifest.json'),
                       (trace['jobs_sha256'],jobsfile),(trace['protocol_sha256'],OUT/'ocr_protocol.json'),
                       (trace['output_sha256'],rawpath),(trace['ocr_code_sha256'],HERE/'run_ocr.cjs'),
                       (result['protocol_sha256'],OUT/'ocr_protocol.json'),(result['raw_ocr_sha256'],rawpath),
                       (result['render_manifest_sha256'],OUT/'render_manifest.json'),
                       (result['code_sha256'],HERE/'measure_ocr.py')]:assert value==sha(path),str(path)
    model=read(HERE/'ocr_model/manifest.json')
    for f in model['files']:assert sha(HERE/'ocr_model'/f['name'])==f['sha256']
    source=PROJECT/'outputs/hybrid_logistics_dataset_v04/train.jsonl'
    eligible={}
    for s in source.read_text(encoding='utf-8').splitlines():
        r=json.loads(s)
        if r['meta']['task']=='read_destination' and r['meta']['state']=='match' and r['meta']['split']=='train':eligible[r['meta']['scene_id']]=r
    expected_families=sorted(eligible,key=lambda x:hashlib.sha256(x.encode()).hexdigest())[:30]
    assert [r['family'] for r in selection['selected']]==expected_families
    assert [r['family'] for r in manifest['records']]==expected_families
    assert len(raw)==len({r['id'] for r in raw})==len(jobs['jobs'])==180
    lookup={r['id']:r for r in jobs['jobs']};by={}
    for r in raw:
        job=lookup[r['id']]
        assert 'expected' not in job and 'latent_value' not in job
        assert all(r[k]==job[k] for k in ['family','condition','image','sha256','psm','width','height'])
        assert sha(job['image'])==job['sha256']
        by[r['family'],r['condition']]=r
    conditions=p['field_conditions']+p['full_conditions']
    assert len(by)==180
    for family in expected_families:assert {c for f,c in by if f==family}==set(conditions)
    expected={r['family']:normalize(r['expected']) for r in manifest['records']}
    for r in manifest['records']:
        assert r['source_split']=='train' and r['expected']==eligible[r['family']]['meta']['world_destination']
        assert all(abs(a-b)<1e-10 for a,b in zip(r['native_camera_world'],r['high_camera_world']))
        assert r['high_focal_px']==3*r['native_focal_px']
        assert np.max(np.abs(np.asarray(r['high_field_quad'])-3*np.asarray(r['native_field_quad'])))<1e-7
        for key,value in r['sha256'].items():assert sha(OUT/r[key])==value
        assert sha(OUT/r['originalfull_path'])==r['originalfull_sha256']
    per={};summaries=[]
    for condition in p['field_conditions']:
        errors=[];correct=0;refcount=0
        for family in expected_families:
            truth=expected[family];prediction=normalize(by[family,condition]['text']);ed=edit(truth,prediction)
            per[family,condition]={'exact':truth==prediction,'edits':ed,'n':len(truth),'prediction':prediction}
            errors.append(Fraction(ed,len(truth)));correct+=truth==prediction;refcount+=len(truth)
        total_edits=sum(per[f,condition]['edits'] for f in expected_families)
        summary={'condition':condition,'n':30,'correct':correct,'edits':total_edits,'reference_characters':refcount,
                 'exact_match':float(Fraction(correct,30)),'micro_cer':float(Fraction(total_edits,refcount)),'macro_cer':float(sum(errors)/30)}
        claimed=next(r for r in result['field_summary'] if r['condition']==condition)
        for k,v in summary.items():
            if k!='condition':same(v,claimed[k])
        summaries.append(summary)
    for r in result['field_predictions']:
        rr=per[r['family'],r['condition']]
        assert rr['exact']==r['exact'] and rr['edits']==r['edit_distance'] and rr['prediction']==r['prediction_normalized']
        same(Fraction(rr['edits'],rr['n']),r['cer'])
    full=[]
    for condition in p['full_conditions']:
        anywhere=0;in_target=0;wordcounts=[]
        for record in manifest['records']:
            family=record['family'];words=tokens(by[family,condition]['tsv']);wordcounts.append(len(words))
            match=[w for w in words if normalize(w['text'])==expected[family]]
            quad=record['native_field_quad'] if condition=='originalfull' else record['high_field_quad']
            hit=any(inside((w['x'],w['y']),quad) for w in match)
            anywhere+=bool(match);in_target+=hit
            claimed=next(r for r in result['full_predictions'] if r['family']==family and r['condition']==condition)
            assert claimed['expected_city_anywhere_exact_token']==bool(match) and claimed['expected_city_in_target_region_exact_token']==hit
            assert claimed['words_count']==len(words)
        summary={'condition':condition,'n':30,'city_found_anywhere':anywhere,'city_found_in_target':in_target,'total_ocr_words':sum(wordcounts),'frames_with_words':sum(n>0 for n in wordcounts)}
        claimed=next(r for r in result['full_frame_auxiliary'] if r['condition']==condition)
        assert all(summary[k]==v for k,v in claimed.items());full.append(summary)
    rng=np.random.default_rng(2026111111);draws=rng.integers(0,30,(10000,30))
    # Independent weights per family, rather than scorer diff[draws] indexing.
    weights=np.zeros((10000,30),np.int32)
    for j in range(30):weights[:,j]=(draws==j).sum(1)
    paired=[]
    for control in ['originalfield','upsampled_controlfield']:
        pairs=Counter((per[f,'highfield']['exact'],per[f,control]['exact']) for f in expected_families)
        delta=np.array([int(per[f,'highfield']['exact'])-int(per[f,control]['exact']) for f in expected_families],np.int32)
        interval=np.quantile((weights@delta)/30,[.025,.975]).tolist()
        row={'comparison':'highfield - '+control,'n':30,'both_correct':pairs[True,True],'corrected':pairs[True,False],
             'regressed':pairs[False,True],'both_wrong':pairs[False,False],'exact_match_difference':float(Fraction(int(delta.sum()),30)),
             'paired_bootstrap_percentile95':interval}
        claim=next(r for r in result['paired_comparisons'] if r['comparison']==row['comparison'])
        for k,v in row.items():
            if k=='comparison':assert v==claim[k]
            elif isinstance(v,list):
                for a,b in zip(v,claim[k]):same(a,b)
            else:same(v,claim[k])
        paired.append(row)
    categories=Counter()
    for f in expected_families:
        s,n,h=[per[f,c]['exact'] for c in ['sourcefield','originalfield','highfield']]
        if not s:key='source_not_read_by_this_model'
        elif not n and h:key='source_ok_native_fail_high_recovers'
        elif not n and not h:key='source_ok_both_renders_fail'
        elif n and not h:key='source_native_ok_high_regresses'
        else:key='all_three_exact'
        categories[key]+=1
    assert dict(categories)==result['diagnostic_categories']
    output={'status':'PASS','method':'Independent full-matrix Levenshtein, exact Fraction micro/macro CER, Counter paired transitions, independent ray casting and weight-matrix family bootstrap. No OCR/fit/scorer imports.',
     'checked_jobs':180,'checked_family_cases':30,'source_selection_reconstructed':True,'all_input_render_and_model_hashes_verified':True,
     'protocol_precedes_target_ocr':True,'expected_text_not_in_ocr_jobs':True,'field_summary':summaries,'full_frame_auxiliary':full,
     'paired_comparisons':paired,'diagnostic_categories':dict(categories),'metrics_sha256':sha(OUT/'ocr_metrics.json'),'raw_results_sha256':sha(rawpath),
     'limits':['Known synthetic training cases, not unseen real data or a model-training benefit experiment.',
       'OCR mismatch is not proof of human unreadability; 3x exact-match interval includes zero.',
       'Full-frame zero recall applies to fixed PSM11 at orientation0 and is not isolated localization failure.',
       'Original/native byte identity is asserted by the renderer run and inspected code; this audit independently checks stored source hashes and projection/camera metadata rather than re-rendering again.']}
    (OUT/'independent_ocr_validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k in ['status','checked_jobs','field_summary','full_frame_auxiliary','paired_comparisons','diagnostic_categories']},ensure_ascii=False))
if __name__=='__main__':main()
