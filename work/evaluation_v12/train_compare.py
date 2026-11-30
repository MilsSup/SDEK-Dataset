"""Frozen-budget, grouped exploratory OCR transfer comparison. No test-driven selection."""
from pathlib import Path
import json,hashlib,time,sys,math,random,copy,platform,PIL
import numpy as np
from PIL import Image,ImageOps,ImageEnhance,ImageFilter
import torch
import torch.nn.functional as F
from model_support import load_model

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/parcel_learning_v12'
PRIVATE=ROOT/'private/sdek_experiment_v12';HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prep(im,rng=None):
 im=im.convert('L')
 if rng is not None:
  # Fixed ordinary augmentations, shared between conditions and chosen before inference.
  im=ImageOps.expand(im,border=max(1,round(min(im.size)*.10)),fill=245)
  im=im.rotate(float(rng.uniform(-7,7)),resample=Image.Resampling.BICUBIC,expand=True,fillcolor=245)
  im=ImageEnhance.Brightness(im).enhance(float(rng.uniform(.65,1.35)))
  im=ImageEnhance.Contrast(im).enhance(float(rng.uniform(.70,1.40)))
  if rng.random()<.5:im=im.filter(ImageFilter.GaussianBlur(float(rng.uniform(.15,.65))))
 # Same resize and right-column padding as EasyOCR AlignCollate / NormalizePAD.
 w,h=im.size;resized_width=max(1,min(192,math.ceil(64*w/h)))
 im=im.resize((resized_width,64),Image.Resampling.BICUBIC)
 a=np.asarray(im,dtype=np.float32);arr=np.empty((64,192),dtype=np.float32)
 arr[:,:resized_width]=a
 if resized_width<192:arr[:,resized_width:]=a[:,-1,None]
 return torch.from_numpy(arr[None]/127.5-1)

def feature(model,x):
 v=model.FeatureExtraction(x)
 v=model.AdaptiveAvgPool(v.permute(0,3,1,2)).squeeze(3)
 return model.SequenceModeling[0](v)
def head(model,x):return model.Prediction(model.SequenceModeling[1](x))

def make_cache(model,ann,syn,protocol):
 cache=PRIVATE/'features.pt'
 assert not cache.exists(),'Cache already exists; do not silently regenerate'
 tasks=[]
 for i,r in enumerate(ann['rows']):
  tasks.append(('eval',i,-1,ROOT/r['crop']))
  for v in range(protocol['real_augmentation_variants']):tasks.append(('real',i,v,ROOT/r['crop']))
 for i,r in enumerate(syn['rows']):
  if r['id'] not in protocol['synthetic_eligible_ids']:continue
  for v in range(protocol['synthetic_augmentation_variants']):tasks.append(('synthetic',i,v,OUT/'synthetic_v3'/r['crop']))
 model.eval();features=[];metadata=[]
 start=time.perf_counter()
 with torch.no_grad():
  for k in range(0,len(tasks),8):
   batch=tasks[k:k+8];xx=[]
   for kind,i,v,path in batch:
    rng=None if v==-1 else np.random.default_rng(271828+(i*1009)+(v*31)+(0 if kind=='real' else 1000000))
    xx.append(prep(Image.open(path),rng))
   features.append(feature(model,torch.stack(xx)).detach().cpu())
   metadata.extend([{'kind':a,'index':b,'variant':c} for a,b,c,_ in batch])
   if k%160==0:print(json.dumps({'phase':'features','completed':min(k+8,len(tasks)),'total':len(tasks),'seconds':round(time.perf_counter()-start,1)}),flush=True)
 values=torch.cat(features)
 torch.save({'values':values,'metadata':metadata,'protocol_sha256':sha(OUT/'protocol.json'),'annotations_sha256':sha(PRIVATE/'annotations_frozen.json')},cache)
 return values,metadata

def decode(logits,alphabet):
 # Numeric task alphabet known in advance, no dictionary of real suffixes, no forced length.
 allow=[0]+[alphabet.index(str(i))+1 for i in range(10)]
 masked=logits[:,:,allow].argmax(dim=2)
 rows=[]
 for ids in masked.tolist():
  prev=None;chars=[]
  for i in ids:
   k=allow[i]
   if k!=prev and k!=0:chars.append(alphabet[k-1])
   prev=k
  rows.append(''.join(chars))
 return rows

def main():
 protocol=read(OUT/'protocol.json');ann=read(PRIVATE/'annotations_frozen.json');syn=read(OUT/'synthetic_v3/manifest.json')
 assert not (PRIVATE/'predictions.json').exists(),'Frozen completed run must not be overwritten'
 assert protocol['code_sha256']['train_compare.py']==sha(__file__)
 assert sha(PRIVATE/'annotations_frozen.json')==protocol['annotations_sha256']
 assert sha(OUT/'synthetic_v3/manifest.json')==protocol['synthetic_manifest_sha256']
 assert sha(OUT/'synthetic_v3/assistant_optical_review.json')==protocol['synthetic_optical_review_sha256']
 assert all(sha(ROOT/r['crop'])==r['crop_sha256'] and sha(ROOT/r['image'])==r['source_sha256'] for r in ann['rows'])
 torch.set_num_threads(protocol['threads']);torch.use_deterministic_algorithms(True)
 torch.manual_seed(20261130);model,alphabet=load_model()
 # Freeze image backbone and first recurrent block. Fine-tune only the last block and classifier.
 for param in model.parameters():param.requires_grad_(False)
 for param in list(model.SequenceModeling[1].parameters())+list(model.Prediction.parameters()):param.requires_grad_(True)
 initial={k:v.detach().clone() for k,v in model.state_dict().items()}
 trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
 features,meta=make_cache(model,ann,syn,protocol)
 eval_indices={r['index']:j for j,r in enumerate(meta) if r['kind']=='eval'}
 real_indices={i:[j for j,r in enumerate(meta) if r['kind']=='real' and r['index']==i] for i in range(len(ann['rows']))}
 synth_indices=[j for j,r in enumerate(meta) if r['kind']=='synthetic']
 synth_by_id={r['id']:r for r in syn['rows']}
 (OUT/'models').mkdir(exist_ok=True)
 result={'scope':protocol['scope'],'protocol_sha256':sha(OUT/'protocol.json'),'initial_weights_sha256':protocol['pretrained_weights_sha256'],
  'software':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pillow':PIL.__version__,'threads':torch.get_num_threads(),'cuda':False},
  'training_records':[],'predictions':[],'trainable_parameters':trainable,'total_parameters':sum(p.numel() for p in model.parameters())}
 model.eval()
 with torch.no_grad():
  for i,r in enumerate(ann['rows']):
   pred=decode(head(model,features[eval_indices[i]:eval_indices[i]+1]),alphabet)[0]
   result['predictions'].append({'condition':'pretrained','seed':None,'fold':protocol['folds'][r['split_group']],
    'id':r['id'],'group':r['split_group'],'expected':r['text'],'predicted':pred})
 # No test prediction summaries are displayed or used until all predeclared fits finish.
 for fold in range(3):
  tr=[i for i,r in enumerate(ann['rows']) if protocol['folds'][r['split_group']]!=fold]
  te=[i for i,r in enumerate(ann['rows']) if protocol['folds'][r['split_group']]==fold]
  groups=sorted({ann['rows'][i]['split_group'] for i in tr})
  by_group={g:[i for i in tr if ann['rows'][i]['split_group']==g] for g in groups}
  assert not set(groups)&{ann['rows'][i]['split_group'] for i in te}
  for seed in protocol['seeds']:
   for condition in ['real_aug','real_plus_synthetic']:
    model.load_state_dict(initial,strict=True);model.eval();model.SequenceModeling[1].train();model.Prediction.train()
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=protocol['learning_rate'])
    rng_anchor=np.random.default_rng(seed+fold*1000);rng_extra=np.random.default_rng(seed+fold*1000+123456)
    trace=[];losses=[];start=time.perf_counter()
    def draw_real(rng):
     g=groups[int(rng.integers(len(groups)))];i=by_group[g][int(rng.integers(len(by_group[g])))];j=real_indices[i][int(rng.integers(len(real_indices[i])))];return j,ann['rows'][i]['text'],ann['rows'][i]['id']
    for step in range(protocol['steps']):
     anchor=[draw_real(rng_anchor) for _ in range(4)]
     if condition=='real_aug':extra=[draw_real(rng_extra) for _ in range(4)]
     else:
      extra=[]
      for _ in range(4):
       j=synth_indices[int(rng_extra.integers(len(synth_indices)))];r=syn['rows'][meta[j]['index']];extra.append((j,r['text'],r['id']))
     batch=anchor+extra;x=features[[b[0] for b in batch]]
     target=torch.tensor([alphabet.index(ch)+1 for _,text,_ in batch for ch in text],dtype=torch.long)
     logits=head(model,x);log_prob=F.log_softmax(logits,dim=2).permute(1,0,2)
     lengths=torch.full((8,),logits.shape[1],dtype=torch.long);target_lengths=torch.full((8,),4,dtype=torch.long)
     loss=F.ctc_loss(log_prob,target,lengths,target_lengths,blank=0,reduction='mean',zero_infinity=False)
     assert torch.isfinite(loss) and float(loss.detach())>=0
     optimizer.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.0)
     assert torch.isfinite(grad);optimizer.step();losses.append(float(loss.detach()))
     trace.append({'step':step,'anchor_ids':[z[2] for z in anchor],'extra_ids':[z[2] for z in extra]})
     if (step+1)%50==0:print(json.dumps({'phase':'fit','fold':fold,'seed':seed,'condition':condition,'step':step+1,'steps':protocol['steps'],'training_loss':round(losses[-1],4),'seconds':round(time.perf_counter()-start,1)}),flush=True)
    model.eval();preds=[]
    with torch.no_grad():
     for i in te:
      r=ann['rows'][i];pred=decode(head(model,features[eval_indices[i]:eval_indices[i]+1]),alphabet)[0]
      row={'condition':condition,'seed':seed,'fold':fold,'id':r['id'],'group':r['split_group'],'expected':r['text'],'predicted':pred}
      result['predictions'].append(row);preds.append(row)
    name=f'{condition}_fold{fold}_seed{seed}'
    checkpoint={k:v.detach().cpu() for k,v in model.state_dict().items() if k.startswith('SequenceModeling.1.') or k.startswith('Prediction.')}
    torch.save(checkpoint,OUT/'models'/f'{name}.pt')
    record={'condition':condition,'seed':seed,'fold':fold,'train_ids':[ann['rows'][i]['id'] for i in tr],
     'test_ids':[ann['rows'][i]['id'] for i in te],'steps':protocol['steps'],'batch':8,
     'real_exposures':protocol['steps']*(8 if condition=='real_aug' else 4),
     'synthetic_exposures':protocol['steps']*(0 if condition=='real_aug' else 4),
     'loss_first':losses[0],'loss_last':losses[-1],'seconds':time.perf_counter()-start,
     'model_sha256':sha(OUT/'models'/f'{name}.pt'),'anchor_trace_sha256':hashlib.sha256(json.dumps([z['anchor_ids'] for z in trace]).encode()).hexdigest()}
    save(PRIVATE/f'{name}_trace.json',{'batches':trace,'losses':losses,'record':record})
    result['training_records'].append(record)
    save(PRIVATE/'progress_predictions_unscored.json',result)
 save(PRIVATE/'predictions.json',result)
 print(json.dumps({'status':'TRAINING_COMPLETE','fits':len(result['training_records']),'prediction_rows':len(result['predictions']),'real_test_images':len(ann['rows'])}),flush=True)
if __name__=='__main__':main()
