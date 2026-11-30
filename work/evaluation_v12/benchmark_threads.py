from pathlib import Path
import time,json,torch
from model_support import load_model
from train_compare import head
m,a=load_model();f=torch.randn(8,47,256);target=torch.tensor([a.index(c)+1 for c in '1234'*8])
optimizer=torch.optim.Adam(list(m.SequenceModeling[1].parameters())+list(m.Prediction.parameters()),lr=.0001)
out=[]
for threads in [1,2,4]:
 torch.set_num_threads(threads);times=[]
 for i in range(6):
  start=time.perf_counter();optimizer.zero_grad();logits=head(m,f)
  loss=torch.nn.functional.ctc_loss(torch.log_softmax(logits,2).permute(1,0,2),target,torch.full((8,),47),torch.full((8,),4))
  loss.backward();optimizer.step()
  if i>1:times.append(time.perf_counter()-start)
 out.append({'threads':threads,'median_seconds':sorted(times)[len(times)//2]})
result={'timing_only_random_features':out,'real_images_used':0,'chosen_threads':min(out,key=lambda x:x['median_seconds'])['threads']}
(Path(__file__).resolve().parent/'thread_timing.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
