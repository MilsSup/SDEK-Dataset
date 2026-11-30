from pathlib import Path
import json,hashlib,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12';PRIVATE=ROOT/'private/sdek_experiment_v12';HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not (OUT/'protocol.json').exists(),'An existing protocol is immutable'
assert not (PRIVATE/'predictions.json').exists()
ann=read(PRIVATE/'annotations_draft.json');syn=read(OUT/'synthetic_v3/manifest.json')
optical=read(OUT/'synthetic_v3/assistant_optical_review.json')
assert set(optical['accepted_ids'])|set(optical['unknown_ids'])=={r['id'] for r in syn['rows']}
assert set(optical['accepted_ids']).isdisjoint(optical['unknown_ids'])
assert len(ann['rows'])==25 and len({r['physical_group_provisional'] for r in ann['rows']})==25
for r in ann['rows']:
 assert r['text'].isdigit() and len(r['text'])==4
 r['optical_review']='assistant_visually_verified_readable_in_current_expanded_crop_before_target_OCR'
ann['target_OCR_predictions_seen']=0;ann.pop('model_predictions_seen',None)
ann['prior_diagnostics']='A prior full-frame barcode diagnostic exists; it is not the OCR baseline, annotation oracle or scored target in this experiment.'
save(PRIVATE/'annotations_frozen.json',ann)
real_strings={r['text'] for r in ann['rows']}
eligible=[r['id'] for r in syn['rows'] if r['eligible_geometry'] and r['text'] not in real_strings and r['id'] in optical['accepted_ids']]
units=sorted({r['split_group'] for r in ann['rows']},key=lambda g:hashlib.sha256(('sdek_digits_cv_20261130:'+g).encode()).hexdigest())
assert len(units)==24
folds={g:i%3 for i,g in enumerate(units)}
protocol={
 'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 'scope':'Exploratory grouped 3-fold OCR transfer on manually located and oriented four-digit label suffixes. Not end-to-end image reading, a blind final test, a VLM study or office efficiency measurement.',
 'real_images':25,'physical_parcels_provisional':25,'independent_split_units_conservative':24,
 'grouping_status':'Assistant visual assessment, not photographer-confirmed. Two physical parcels with suffix 5775 share one split unit.',
 'selection':'One frame per parcel with a comparable visible large four-digit suffix; selected and assistant-annotated before target OCR. All 54 photos were previously viewed during task selection.',
 'annotations_sha256':sha(PRIVATE/'annotations_frozen.json'),'synthetic_manifest_sha256':sha(OUT/'synthetic_v3/manifest.json'),
 'synthetic_optical_review_sha256':sha(OUT/'synthetic_v3/assistant_optical_review.json'),
 'synthetic_eligible_ids':eligible,'synthetic_excluded_for_geometric_visibility':[r['id'] for r in syn['rows'] if not r['eligible_geometry']],
 'synthetic_exact_real_string_collisions_excluded':[r['id'] for r in syn['rows'] if r['text'] in real_strings],
 'synthetic_review':'All four contact sheets reviewed by assistant for visible correspondence. Unknown optical cases excluded. No independent human annotation claimed.',
 'folds':folds,'fold_assignment':'SHA256(sdek_digits_cv_20261130:+group), ascending, modulo3',
 'conditions':{
  'pretrained':'Official EasyOCR english_g2 weights, no local fine-tuning',
  'real_aug':'Pretrained initialization; 150 updates of eight augmented real crops',
  'real_plus_synthetic':'Same initialization; 150 updates of four augmented real and four synthetic crops'},
 'pretrained_source':'https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip',
 'pretrained_weights_sha256':sha(HERE/'pretrained/english_g2.pth'),
 'pretrained_source_manifest_sha256':sha(HERE/'pretrained/manifest.json'),
 'architecture':'EasyOCR VGG recognition model, 3,781,345 parameters; original 97-class output',
 'fine_tuned_modules':['SequenceModeling.1','Prediction'],
 'frozen_modules':['FeatureExtraction','SequenceModeling.0'],
 'input':'Manual quad rectification, 8% ROI expansion, grayscale, EasyOCR-style AlignCollate: resize height64, width=min(192,ceil(64*ratio)), replicate final column for right padding; divide127.5-minus1. No confidence-driven contrast retry.',
 'decoding':'Greedy CTC over blank and digits 0–9, no real-code dictionary and no forced length',
 'augmentations':'10% border, rotation uniform[-7,7]deg, brightness[.65,1.35], contrast[.70,1.40], Gaussian blur with probability.5 radius[.15,.65]; fixed seeds',
 'real_augmentation_variants':32,'synthetic_augmentation_variants':2,
 'learning_rate':0.0001,'optimizer':'Adam default betas/eps, no weight decay','loss':'CTC mean, blank0, zero_infinity=False',
 'steps':150,'batch_size':8,'threads':read(HERE/'thread_timing.json')['chosen_threads'],'seeds':[1301,1302,1303],
 'thread_choice':'Fastest of1/2/4 threads on random-feature timing smoke; no real-image scores used',
 'thread_timing_sha256':sha(HERE/'thread_timing.json'),
 'gradient_clip_norm':5.0,'checkpoint_selection':'Fixed final step only; no model selection or early stopping on held-out scores',
 'budget':'Same updates, batch size and trainable parameters. Real-only sees1200 real exposures per fit; mixture sees600 real+600 synthetic. The four real anchor samples per step are identical within a paired seed/fold.',
 'primary_metric':'Mean exact-match accuracy across24 split groups, averaging the two5775 parcels within their group, and then across3 fit seeds. Baseline scored once.',
 'secondary_metrics':['Image exact-match out of25 (each seed separately)','CER over100 target digits (each seed separately)','Training-seed range'],
 'uncertainty':'Paired group bootstrap, 10000 resamples of24 groups, seed20261130, mean over the three fixed training seeds. Descriptive conditional interval; convenience sample and overlapping CV training limit population inference.',
 'success_rule':'Mixture primary mean exceeds both comparators, both paired95% bootstrap intervals have lower bound>0, and mixture-minus-real_aug is nonnegative for every training seed. Otherwise do not claim established benefit.',
 'policy':'No parameter or data selection based on this run held-out predictions. Negative results preserved. Model predictions remain unscored until all18 fixed fits finish.',
 'code_sha256':{p.name:sha(p) for p in [HERE/'train_compare.py',HERE/'model_support.py',HERE/'generate_codes.py',HERE/'annotate_codes.py',HERE/'evaluate_results.py',HERE/'independent_validate.py',HERE/'freeze_protocol.py']},
 'limits':['Small convenience sample from one office and photographer, mixed resolutions and selected visible suffix fields.',
 'Manual field location and orientation are supplied to every model; localization was not learned or evaluated.',
 'All source photographs had been viewed before protocol freeze; this is not an independently collected blind test.',
 'Annotations and physical grouping were made by the assistant, without independent expert verification.',
 'No conclusion about all label fields, full photographs, staff scanners, throughput or company-wide deployment.']}
save(OUT/'protocol.json',protocol)
save(OUT/'protocol_freeze_receipt.json',{'protocol_sha256':sha(OUT/'protocol.json'),'created_utc':protocol['created_utc'],'target_OCR_predictions_before_freeze':0,'experimental_real_data_fits_before_freeze':0,'timing_smokes_on_random_tensors_before_freeze':True})
print(json.dumps({'frozen':True,'protocol_sha256':sha(OUT/'protocol.json'),'images':25,'split_units':24,'synthetic_crops_eligible':len(eligible),'fits':18},ensure_ascii=False))
