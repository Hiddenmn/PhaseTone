"""Replay V588's two-stage Pak training on the exact 104 processed pairs."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re

HOME=Path(__file__).resolve().parent
CONTRACT=HOME/'FIT_5120.json'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
START=4096
END=5120
SEED=58442
N=104
HASH=re.compile(r'[0-9a-f]{64}')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text('utf-8'))


def open_contract():
    ref=read(CONTRACT);cat=ref['sources']
    assert ref['label_schema']==['background','rock','water','film','corner','droplet','column','cluster']
    assert len(cat)==N and len({tuple(a['key']) for a in cat})==N
    assert Counter(s['key'][0] for s in cat)==dict.fromkeys(ref['stage_order'],26)
    assert all(HASH.fullmatch(s[k]) for s in cat for k in ('image','mask'))
    assert len(ref['events_1'])==START and len(ref['events_2'])==END-START
    assert all(0<=i<N and 0<=d<8 and 1<=t<=128 for i,d,t in ref['events_1'])
    assert all(0<=i<N and 0<=d<8 and 1<=t<=128 and 0<=s<2**63 for i,d,t,s in ref['events_2'])
    assert len({e[0] for e in ref['events_1']})==N and len({e[0] for e in ref['events_2']})==96
    trace=''
    for j,(i,d,t) in enumerate(ref['events_1']):
        trace=hashlib.sha256((trace+f'{j}:{i}:{d%4}:{d//4}:{t}').encode()).hexdigest()
    assert trace==ref['stage1_event_sha256']
    assert set(map(int,ref['stage2_anchors']))=={1,2,*range(64,1025,64)}
    for p,h in ref['source_members'].items():
        q=(HOME/p).resolve()
        assert HOME in q.parents and sha(q)==h
    return ref


def pair_paths(ref,mapping):
    a=read(mapping);rows=a['pairs']
    assert set(a)=={'pairs'} and len(rows)==104
    root=mapping.resolve().parent
    verified=[]
    for f,r in zip(rows,ref['sources'],strict=True):
        assert f['key']==r['key']
        q=[]
        for s in ('image','mask'):
            entry=Path(f[s])
            assert not entry.is_absolute()
            p=(root/entry).resolve()
            if not p.is_file() or sha(p)!=r[s]:
                raise ValueError(f'{s} bytes do not match approved processed source {r["key"]}')
            q.append(p)
        verified.append(tuple(q))
    assert len({p for q in verified for p in q})==208
    return verified


def stack():
    import numpy as np
    import torch
    from PIL import Image
    from poreaug.diffusion import EMA
    from poreaug.native_detail_pair_diffusion import NativePairCoordinate,pack_labels
    from poreaug.fixed_native_ct_diffusion import FixedNativeCTProcess,weighted_noise_loss
    from poreaug.material_tied_ct_bridge import MaterialTiedCTUNet
    return torch,np,Image,EMA,MaterialTiedCTUNet,NativePairCoordinate,pack_labels,FixedNativeCTProcess,weighted_noise_loss


def tensor_hash(v,typed=False):
    t=v.detach().cpu().contiguous()
    a=hashlib.sha256()
    if typed:a.update(str((str(t.dtype),list(t.shape))).encode())
    a.update(t.numpy().tobytes())
    return a.hexdigest()


def state_hash(state):
    h=hashlib.sha256()
    for k,v in state.items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def new_optim(torch,network,lr):
    return torch.optim.AdamW(network.parameters(),lr=lr,weight_decay=1e-4)


def transform(x,rot):
    r=x.rot90(rot%4,(-2,-1))
    return r.flip(-1) if rot//4 else r


def advance(torch,nn,opt,ema,criterion,w,ph,stage,clock,z,goal,second):
    opt.zero_grad(set_to_none=True)
    device=z.device.type
    with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
        v=nn(z,ph,clock,stage)
        if not second:loss=criterion(v,goal,ph,w)
    if second:loss=criterion(v,goal,ph,w)
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite bridge loss')
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(nn.parameters(),1.)
    if not torch.isfinite(g):raise FloatingPointError('nonfinite gradient norm')
    opt.step();ema.update(nn)
    return float(loss.detach()),float(g)


def fixture(ref):
    torch,_,_,EMA,Net,Chart,pack,Process,loss=stack()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    m=Net(32)
    assert state_hash(m.state_dict())==ref['initial_tensor_sha256']
    assert sum(p.numel() for p in m.parameters())==ref['parameter_count']
    # Small fabricated tensors: exercises both precision/loss branches, optimizer
    # handoff and class-fixed coordinate, but is not a study image or G58442 fit.
    gt=torch.arange(64**2).reshape(1,64,64)%8
    img=gt[:,None].float()/10+.1;st=torch.tensor([1]);t=torch.tensor([64])
    y=transform(gt,5);co=Chart(ref['means'],ref['bands'],True)
    ph=pack(y);r=co.encode(transform(img,5),y,st)
    assert (co.decode(r,ph,st)-transform(img,5)).abs().max().item()<2e-6
    proc=Process('label_ct_bridge',128);eps=torch.randn(r.shape,generator=torch.Generator().manual_seed(11))
    z,target=proc.corrupt(r,t,eps);w=torch.tensor(ref['class_weights'])
    assert (proc.predict_clean(z,target,t)-r).abs().max().item()<3e-6
    ema=EMA(m,.995);opt=new_optim(torch,m,3e-4)
    first=advance(torch,m,opt,ema,loss,w,ph,st,t,z,target,False)
    assert state_hash(ema.state_dict())!=ref['initial_tensor_sha256']
    m.load_state_dict(ema.state_dict());e=EMA(m,.995);p=new_optim(torch,m,1e-4)
    assert not p.state and state_hash(e.state_dict())==state_hash(m.state_dict())
    second=advance(torch,m,p,e,loss,w,ph,st,t,z,target,True)
    assert all(int(x['step'])==1 for x in p.state.values())
    print(json.dumps(dict(initial_tensor_match=True,fixture_shape=[64,64],fabricated_tensor_updates=2,
                          empirical_updates=0,optimizer_restarted=True,finite_losses=[first[0],second[0]])))


def run(ref,inputs,out,limit,strict):
    # User-invoked only. Do not call archival one-shot scripts or use their final weights as init.
    torch,np,Image,EMA,Net,Chart,pack,Process,loss=stack()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('V588 replay requires BF16 CUDA, the CPU fixture does not.')
    torch.set_num_threads(4);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);dev=torch.device('cuda')
    m=Net(32).train()
    assert state_hash(m.state_dict())==ref['initial_tensor_sha256']
    m=m.to(dev)
    cpu_data=[]
    for (x,y),r in zip(inputs,ref['sources'],strict=True):
        with Image.open(x) as f:x0=np.asarray(f.convert('L'),dtype='u1').copy()
        with Image.open(y) as f:lab=np.asarray(f).copy()
        assert x0.shape==lab.shape==(1024,1024) and lab.dtype==np.uint8 and lab.max()<=7
        cpu_data.append((x0,lab,ref['stage_order'].index(r['key'][0])))
    proc=Process('label_ct_bridge',128).to(dev)
    co=Chart(ref['means'],ref['bands'],True).to(dev)
    w=torch.tensor(ref['class_weights'],device=dev)
    clockflags=ref['backend_flags']
    def backend(k):
        a,b,c,d,e=clockflags[k]
        torch.use_deterministic_algorithms(a)
        torch.backends.cuda.matmul.allow_tf32=b;torch.backends.cudnn.allow_tf32=c
        torch.backends.cudnn.deterministic=d;torch.backends.cudnn.benchmark=e
    co_hash=sha(CONTRACT)
    out=out.resolve()
    if HOME not in out.parents:raise ValueError('Output directory must lie inside this extracted recipe')
    out.mkdir(parents=True,exist_ok=True)
    cursor=out/'cursor.pt';receipt=out/'complete.json'
    if receipt.exists():raise RuntimeError('Run already complete; do not repeat updates.')
    opt=new_optim(torch,m,3e-4);ema=EMA(m,.995);g=torch.Generator(device=dev).manual_seed(SEED+3)
    current=0;calls=0;mismatches=[]
    if cursor.exists():
        a=torch.load(cursor,map_location='cpu',weights_only=True)
        assert a['contract_sha256']==co_hash and a['strict']==strict
        current=a['completed'];assert 0<=current<=limit and a['training_calls']==current
        m.load_state_dict(a['model'],strict=True);ema.load_state_dict({k:v.to(dev) for k,v in a['ema'].items()})
        opt.load_state_dict(a['optimizer']);g.set_state(a['noise']);calls=current
        mismatches=a['reference_mismatches'];del a
    backend('second' if current>START else 'first')
    if current>START:torch.set_num_threads(2)
    def compare(tag,actual,expected):
        if actual!=expected:
            if strict:raise RuntimeError(f'Original anchor mismatch {tag}: {actual!r} != {expected!r}')
            mismatches.append(tag)
    def save(p,z):
        q=p.with_suffix('.pt.partial')
        with q.open('xb') as f:
            torch.save(z,f);f.flush();os.fsync(f.fileno())
        os.replace(q,p)
    def commit(j):
        save(cursor,dict(contract_sha256=co_hash,completed=j,noise=g.get_state(),
                         model=m.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                         reference_mismatches=mismatches,strict=strict,training_calls=calls))
    for j in range(current,limit):
        second=j>=START
        if j==START:
            backend('second');torch.set_num_threads(2)
            m.load_state_dict(ema.state_dict());opt=new_optim(torch,m,1e-4);ema=EMA(m,.995)
            torch.manual_seed(ref['continuation_seed']);torch.cuda.manual_seed_all(ref['continuation_seed'])
        if second:i,d,t,s=ref['events_2'][j-START];rng=torch.Generator(device=dev).manual_seed(s)
        else:i,d,t=ref['events_1'][j];rng=g
        x,y,st=cpu_data[i];s=torch.tensor([st],device=dev);tt=torch.tensor([t],device=dev)
        if second:xv=torch.from_numpy(x.astype(np.float32)/255).to(dev)[None,None]
        else:xv=torch.from_numpy(x).to(dev,dtype=torch.float32)[None,None]/255.
        xx=transform(xv,d);yy=transform(torch.from_numpy(y).to(dev,dtype=torch.long)[None],d)
        if second:xx,yy=xx.contiguous(),yy.contiguous()
        ph=pack(yy);clean=co.encode(xx,yy,s);eps=torch.randn(clean.shape,device=dev,generator=rng)
        z,target=proc.corrupt(clean,tt,eps)
        if not second and j in (0,1):
            a=ref['stage1_first_two'][str(j+1)]
            compare(f'noise-{j+1}',tensor_hash(eps),a['white_sha'])
            compare(f'label-{j+1}',tensor_hash(yy),a['label_sha'])
        if second and (k:=str(j-START+1)) in ref['stage2_anchors']:
            a=ref['stage2_anchors'][k]
            for v0,b in ((z,'input_state_sha256'),(target,'input_target_sha256'),(yy,'native_GT_sha256')):
                compare(f'continuation-{k}-{b}',tensor_hash(v0,True),a[b])
        stats=advance(torch,m,opt,ema,loss,w,ph,s,tt,z,target,second);calls+=1
        if not second:opt.param_groups[0]['lr']=3e-5+.5*(3e-4-3e-5)*(1+math.cos(math.pi*(j+1)/START))
        step=j+1
        if step==START:
            compare('ema-stage-1',state_hash(ema.state_dict()),ref['ema_4096_tensor_sha256'])
            compare('noise-stream-4096',tensor_hash(g.get_state()),ref['noise_4096_sha256'])
        if step in (2,START,limit) or step%128==0:commit(step)
        if step in (2,START,limit) or step%512==0:print('step',step,'/',limit,'loss',round(stats[0],6),flush=True)
    if limit==END:
        h=state_hash(ema.state_dict())
        compare('ema-stage-2',h,ref['ema_5120_tensor_sha256'])
        f=out/'trained_ema.pt';save(f,dict(ema=ema.state_dict(),completed=END,contract_sha256=co_hash,tensor_sha256=h))
        with receipt.open('x',encoding='utf-8') as a:
            json.dump(dict(updates=END,model_calls=calls,sha256=sha(f),tensor_sha256=h,
                           reference_mismatches=mismatches,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                           TEST=0,external=0,TRAIN_only=True),a,indent=2)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('check','fixture','train'))
    a.add_argument('--data-map',type=Path);a.add_argument('--output',type=Path)
    a.add_argument('--updates',type=int,choices=(2,4096,5120),default=5120)
    a.add_argument('--strict-original',action='store_true')
    z=a.parse_args();ref=open_contract()
    inputs=None if z.data_map is None else pair_paths(ref,z.data_map)
    if z.mode=='check':
        print('Archived train-only recipe: 104 unique pairs; 4,096 + 1,024 source events (96 continued).')
        if inputs:print('Matched 208 exact input SHA-256 values. No model updates.')
    elif z.mode=='fixture':fixture(ref)
    elif inputs is None or z.output is None:a.error('train requires --data-map and --output')
    else:run(ref,inputs,z.output,z.updates,z.strict_original)


if __name__=='__main__':main()
