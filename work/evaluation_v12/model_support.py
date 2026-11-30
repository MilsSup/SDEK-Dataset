"""Use unchanged architecture classes extracted from the archived official EasyOCR source."""
from pathlib import Path
import ast,torch
import torch.nn as nn
HERE=Path(__file__).resolve().parent
def load_model():
    source=ast.parse((HERE/'pretrained/modules.py').read_text(encoding='utf-8'))
    classes=[n for n in source.body if isinstance(n,ast.ClassDef) and n.name in {'VGG_FeatureExtractor','BidirectionalLSTM'}]
    ns={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=classes,type_ignores=[]),'official_architecture_subset','exec'),ns)
    source=ast.parse((HERE/'pretrained/vgg_model.py').read_text(encoding='utf-8'))
    classes=[n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='Model']
    exec(compile(ast.Module(body=classes,type_ignores=[]),'official_vgg_model','exec'),ns)
    import json
    cfg=json.loads((HERE/'pretrained/manifest.json').read_text(encoding='utf-8'))['model']
    alphabet='[blank]'+cfg['characters']
    model=ns['Model'](1,256,256,len(cfg['characters'])+1)
    state=torch.load(HERE/'pretrained/english_g2.pth',map_location='cpu',weights_only=True)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return model,cfg['characters']

if __name__=='__main__':
    import time,json
    torch.set_num_threads(4)
    m,a=load_model();x=torch.randn(8,1,64,192)
    start=time.perf_counter();optim=torch.optim.Adam(m.parameters(),lr=1e-4)
    for i in range(8):
        z=m(x,None);loss=z.square().mean();optim.zero_grad();loss.backward();optim.step()
    print(json.dumps({'parameters':sum(p.numel() for p in m.parameters()),'batch_shape':list(x.shape),'output_shape':list(z.shape),'seconds_per_step':(time.perf_counter()-start)/8,'alphabet_size':len(a),'real_images_used':0}),flush=True)
