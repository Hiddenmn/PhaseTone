"""Frozen target_fit/fit.py functions. Paths and input loading belong to fit_external.py."""
import copy
import hashlib
import os
import time
import numpy as np
import psutil
import torch
from angular_kernel import AngularGaussian
from poreaug.diffusion import EMA
from poreaug.fixed_native_ct_diffusion import FixedNativeCTProcess, fixed_cell_weights
from poreaug.native_detail_pair_diffusion import pack_labels, unpack_labels

def rd(path):
    import json
    return json.loads(path.read_text('utf-8'))

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def px(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def cpu_tree(value):
    if isinstance(value,torch.Tensor): return value.detach().to('cpu',copy=True)
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)

def digest(state):
    h=hashlib.sha256()
    for key,v in state.items():h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def room(cold):
    ram=psutil.virtual_memory().available/2**30;gpu=torch.cuda.mem_get_info()[0]/2**30
    if ram<(5.5 if cold else 2) or gpu<(4 if cold else .6):
        raise RuntimeError(f'Insufficient free memory (RAM {ram:.2f}, GPU {gpu:.2f} GiB); last committed cursor preserved.')

def trx(v,k):
    v=torch.rot90(v,k%4,(-2,-1))
    return (v.flip([-1]) if k//4 else v).contiguous()

def save(p,row):
    tmp=p.with_suffix('.pt.partial')
    with tmp.open('wb') as f:torch.save(row,f);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def loadstate(p):return torch.load(p,map_location='cpu',weights_only=True,mmap=True)

def process(arm):return (FixedNativeCTProcess('label_ct_bridge',128) if arm=='V588' else AngularGaussian(128)).cuda()

def run(core,arm,start,end,bankpack,lock,plan,sig):
    out=HERE/core/arm/start;out.mkdir(parents=True,exist_ok=True)
    stamp=out/'TRAIN.json';f2=out/'FIRST2.json';state=out/'last.pt';final=out/'ema.pt'
    cfg=dict(code=sig,core=core,arm=arm,start=start)
    if stamp.exists():
        z=rd(stamp);assert z['config']==cfg and sha(final)==z['weight_sha'] and rd(f2)['config']==cfg
        return
    if end==2 and f2.exists():assert rd(f2)['config']==cfg and state.is_file();return
    room(True);bank,valid,co,cw=bankpack
    n,initial=netinit(lock,arm,start);n.train().cuda();proc=process(arm);ema=EMA(n,.995)
    assert not any(isinstance(v,torch.nn.Dropout) and v.p for v in n.modules())
    opt=torch.optim.AdamW(n.parameters(),lr=1e-4,weight_decay=1e-4);events=plan['events'][core]
    j=0;early=[];losses=[];t0=time.monotonic()
    if state.exists():
        z=loadstate(state);assert z['config']==cfg and z['initial']==initial
        j=z['step'];early=z['early'];losses=z['losses'];assert j==len(losses)
        n.load_state_dict(z['model']);ema.load_state_dict({k:v.cuda() for k,v in z['ema'].items()})
        opt.load_state_dict(z['optimizer']);del z
    def checkpoint():
        save(state,dict(config=cfg,initial=initial,step=j,early=early,losses=losses,
                        model=cpu_tree(n.state_dict()),ema=cpu_tree(ema.state_dict()),optimizer=cpu_tree(opt.state_dict())))
    torch.cuda.reset_peak_memory_stats()
    while j<end:
        if j%16==0:room(False)
        i,k,s,t,seed=events[j];x,y=bank[i];x=trx(x.to('cuda',dtype=torch.float32)[None,None]/65535.,k)
        y=trx(y.to('cuda',dtype=torch.long)[None],k);ph=pack_labels(y)
        stage=torch.tensor([s],device='cuda');tt=torch.tensor([t],device='cuda')
        clean=co.encode(x,y,stage);eps=torch.randn(clean.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
        noisy,goal=proc.corrupt(clean,tt,eps);cell=fixed_cell_weights(ph,cw)*valid[k]
        if j<2:
            assert torch.equal(unpack_labels(ph),y)
            recon=float((co.decode(clean,ph,stage)-x).abs().max());assert recon<2e-6
            # At near-singular times angular clean inversion has greater fp32 error; recon above checks the chart itself.
            inv=float((proc.predict_clean(noisy,goal,tt)-clean).abs().max());assert inv<3e-4
            early.append(dict(step=j+1,event=events[j],source=rd(manifest(core))[i]['source_key'],
                native_CT_sha=px(x.cpu().numpy()),label_sha=px(y.cpu().numpy()),noise_sha=px(eps.cpu().numpy()),chart_error=recon,
                exact_target_decode_error=inv,valid_cells=int(valid[k].sum())))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=n(noisy,ph,tt,stage)
        loss=(cell*(pred.float()-goal.float()).square().mean(1,keepdim=True)).sum()/cell.sum()
        if not bool(torch.isfinite(loss)):raise ValueError('Non-finite target training loss')
        loss.backward();gn=torch.nn.utils.clip_grad_norm_(n.parameters(),1.)
        if not bool(torch.isfinite(gn)):raise ValueError('Non-finite gradient')
        opt.step();ema.update(n);j+=1;losses.append([float(loss.detach()),float(gn.detach())])
        if j==2 or j%104==0 or j==end:checkpoint()
        if j==2:
            assert digest(ema.state_dict())!=initial
            keep(f2,dict(config=cfg,initial=initial,early=early,first_two_loss=losses[:2],peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        if j%208==0 or j==end:print(core,arm,start,j,'/',end,'loss',round(losses[-1][0],5),'seconds',round(time.monotonic()-t0),flush=True)
    if end==832:
        weights=cpu_tree(ema.state_dict());endhash=digest(weights);assert initial!=endhash
        if final.is_file():assert digest(loadstate(final)['weights'])==endhash
        else:save(final,dict(config=cfg,step=j,weights=weights,digest=endhash))
        keep(stamp,dict(config=cfg,initial=initial,steps=j,weight_sha=sha(final),final_ema_digest=endhash,
                first_two=sha(f2),target_train_sources=104,source_passes=8,DEV_CT=0,DEV_label=0,TEST=0,
                loss_first=losses[0][0],loss_last=losses[-1][0],loss_grad=losses,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        assert stamp.is_file() and state.name=='last.pt' and state.resolve().parent==out.resolve()
        state.unlink()
