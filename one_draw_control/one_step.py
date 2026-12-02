"""Train or use the two fixed-label, one-step CT regression controls (Pak only)."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import train_fixed_y as base
from identity import tree_digest

HOME=Path(__file__).resolve().parent
MAN=HOME/'ONE_STEP_5120.json'
FITS=(58442,158442)


def contract():
    r=base.read(MAN)
    assert len(r['sources'])==104 and set(map(int,r['fits']))==set(FITS)
    assert len({tuple(x['key']) for x in r['sources']})==104
    assert r['stage_order']==['Oil','WI','NPI-006','NPI-012']
    assert all(k['key'][1]<623 for k in r['sources'])
    for s in FITS:
        f=r['fits'][str(s)];a=f['events']
        assert len(a)==5120 and all(0<=i<104 and 0<=d<8 and 1<=t<=128 for i,d,t in a)
        assert len({p[0] for p in a[:4096]})==104 and len({p[0] for p in a[4096:]})==96
        assert all(r['sources'][i]['key']==k['key'] and d==k['D4'] for (i,d,_),k in zip(a[:2],f['first'],strict=True))
    for n,h in r['members'].items():
        p=(HOME/n).resolve();assert HOME in p.parents and base.sha(p)==h,n
    return r


def model_digest(model,fit):
    return (base.state_hash if fit==58442 else tree_digest)(model.state_dict())


def update(torch,model,opt,ema,loss,chart,pack,w,x,y,stage,d,clock,zeros,loss_inside):
    y=base.transform(y,d).contiguous();ph=pack(y)
    target=-chart.encode(base.transform(x,d).contiguous(),y,stage)
    # R_128 is zero in the bridge coordinates. The target has no random term.
    opt.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        pred=model(zeros,ph,clock,stage)
        if loss_inside:l=loss(pred,target,ph,w)
    if not loss_inside:l=loss(pred,target,ph,w)
    if not torch.isfinite(l):raise FloatingPointError('Nonfinite one-step regression loss')
    l.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not torch.isfinite(gn):raise FloatingPointError('Nonfinite generator gradient')
    opt.step();ema.update(model)
    return float(l.detach()),float(gn)


def predict(torch,model,chart,pack,y,stage,clock):
    with torch.inference_mode():
        ph=pack(y);z=torch.zeros((len(y),4,y.shape[-2]//2,y.shape[-1]//2),device=y.device)
        with torch.autocast(y.device.type,dtype=torch.bfloat16,enabled=y.is_cuda):pred=model(z,ph,clock,stage)
        x=chart.decode(chart.clip_clean(-pred.float(),ph,stage),ph,stage)
        assert torch.isfinite(x).all() and x.min()>=-2e-6 and x.max()<=1+2e-6
        return x.clamp(0,1)


def fixture(r):
    torch,_,_,EMA,Net,Chart,pack,_,loss=base.stack()
    torch.set_num_threads(1);calls=[]
    for s in FITS:
        torch.manual_seed(s);model=Net(32)
        assert model_digest(model,s)==r['fits'][str(s)]['initial_tensor']
        assert sum(v.numel() for v in model.parameters())==r['params']
        st=torch.tensor([2]);t=torch.tensor([128]);w=torch.tensor(r['class_weights'])
        y=(torch.arange(64**2).reshape(1,64,64)//9)%8;x=.15+.09*y[:,None].float()
        chart=Chart(r['means'],r['bands'],True);z=torch.zeros(1,4,32,32)
        opt=base.new_optim(torch,model,3e-4);ema=EMA(model,.995)
        q=update(torch,model,opt,ema,loss,chart,pack,w,x,y,st,6,t,z,s==58442)
        assert model_digest(model,s)!=r['fits'][str(s)]['initial_tensor']
        model.load_state_dict(ema.state_dict());opt=base.new_optim(torch,model,1e-4);ema=EMA(model,.995)
        assert not opt.state
        p=update(torch,model,opt,ema,loss,chart,pack,w,x,y,st,1,t,z,False)
        assert all(int(v['step'])==1 for v in opt.state.values())
        model.eval();model.load_state_dict(ema.state_dict());state=torch.get_rng_state();before=y.clone()
        counts=[];hook=model.register_forward_hook(lambda *a:counts.append(1))
        xhat=predict(torch,model,chart,pack,y,st,t);hook.remove()
        assert xhat.shape==x.shape and counts==[1] and torch.equal(state,torch.get_rng_state()) and torch.equal(y,before)
        calls.append(dict(fit=s,initial_exact=True,optimizer_restarted=True,synthetic_updates=2,
                          render_calls=1,losses=[q[0],p[0]],mask_unchanged=True,render_rng_unchanged=True))
    print(json.dumps(dict(fixture_64=calls,empirical_updates=0,GPU_calls=0)))


def saved(torch,path,state):
    pending=path.with_suffix('.partial')
    with pending.open('xb') as o:
        torch.save(state,o);o.flush();os.fsync(o.fileno())
    os.replace(pending,path)


def cuda():
    torch=base.stack()[0]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Historical training and rendering use BF16 CUDA; use fixture for a CPU code check.')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=False;torch.backends.cudnn.benchmark=False
    return torch.device('cuda')


def train(r,seed,paths,out,limit,strict):
    torch,np,Image,EMA,Net,Chart,pack,_,loss=base.stack();dev=cuda()
    f=r['fits'][str(seed)];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    m=Net(32).train();assert model_digest(m,seed)==f['initial_tensor'];m=m.to(dev)
    co=Chart(r['means'],r['bands'],True).to(dev);w=torch.tensor(r['class_weights'],device=dev)
    zero=torch.zeros(1,4,512,512,device=dev);t=torch.tensor([128],device=dev)
    lut=torch.from_numpy(np.arange(256,dtype=np.float32)/255).to(dev)
    cache=[]
    for (x,mask),q in zip(paths,r['sources'],strict=True):
        with Image.open(x) as im:a=np.array(im.convert('L'))
        with Image.open(mask) as im:y=np.array(im)
        assert a.dtype==y.dtype==np.uint8 and a.shape==y.shape==(1024,1024) and y.max()<8
        cache.append((torch.from_numpy(a).to(dev)[None,None],torch.from_numpy(y).to(dev)[None],
                      torch.tensor([r['stage_order'].index(q['key'][0])],device=dev)))
    ident=dict(fit=seed,contract_sha256=base.sha(MAN),strict_original=strict)
    opt=base.new_optim(torch,m,3e-4);ema=EMA(m,.995);current=0;diff=[]
    cp=out/'cursor.pt';end=out/'trained_ema.pt'
    if end.exists():raise ValueError('Fit already complete; do not repeat it.')
    out.mkdir(parents=True,exist_ok=True)
    if cp.exists():
        d=torch.load(cp,map_location='cpu',weights_only=True);assert d['identity']==ident
        current=d['step'];assert 0<=current<limit
        m.load_state_dict(d['model']);ema.load_state_dict({k:v.to(dev) for k,v in d['ema'].items()})
        opt.load_state_dict(d['optim']);diff=d['mismatches'];del d
    def backend(which):
        a,b,c,d,e=f['backend_flags'][which]
        torch.use_deterministic_algorithms(a);torch.backends.cuda.matmul.allow_tf32=b
        torch.backends.cudnn.allow_tf32=c;torch.backends.cudnn.deterministic=d;torch.backends.cudnn.benchmark=e
    def check(tag,actual,want):
        if actual==want:return
        if strict:raise RuntimeError('Historical anchor differs on this stack: '+tag)
        diff.append(tag)
    backend(int(current>4096))
    for n in range(current,limit):
        j=n+1
        if n==4096:
            backend(1);m.load_state_dict(ema.state_dict());opt=base.new_optim(torch,m,1e-4);ema=EMA(m,.995)
            if f['continuation_seed'] is not None:
                torch.manual_seed(f['continuation_seed']);torch.cuda.manual_seed_all(f['continuation_seed'])
        i,d,_=f['events'][n];x,y,st=cache[i]
        xx=lut[x.long()] if seed==58442 and n>=4096 else x.float()/255.
        q,_=update(torch,m,opt,ema,loss,co,pack,w,xx,y.long(),st,d,t,zero,seed==58442 and n<4096)
        if j<=4096:opt.param_groups[0]['lr']=3e-5+.5*(3e-4-3e-5)*(1+math.cos(math.pi*j/4096))
        if j<=2:
            got=model_digest(m,seed)
            check(f'update-{j}',got,f['first'][n]['weights'])
        if j in (2,limit) or j%128==0:
            saved(torch,cp,dict(identity=ident,step=j,model=m.state_dict(),ema=ema.state_dict(),
                               optim=opt.state_dict(),mismatches=diff))
        if j in (2,limit) or j%512==0:print(j,'/',limit,'loss',q,flush=True)
    if limit==5120:
        weight=ema.state_dict();d=tree_digest(weight);check('final-EMA',d,f['ema_tensor'])
        saved(torch,end,dict(step=5120,digest=d,weights=weight,identity=ident,mismatches=diff))
        print('Completed with',len(diff),'historical anchor mismatches; no validation or test used.')


def render(r,seed,mapping,weight_file,out,strict):
    # A mask-only route: verify the registered mask without inspecting image fields.
    torch,np,Image,_,Net,Chart,pack,_,_=base.stack();q=r['fits'][str(seed)]
    rows=base.read(mapping)['pairs'];assert len(rows)==104
    yy=[]
    for a,b in zip(rows,r['sources'],strict=True):
        assert a['key']==b['key'];p=Path(a['mask']);assert not p.is_absolute()
        p=(mapping.resolve().parent/p).resolve()
        if base.sha(p)!=b['mask']:raise ValueError('Not an approved mask for '+str(b['key']))
        yy.append(p)
    dev=cuda();z=torch.load(weight_file,map_location='cpu',weights_only=True)
    assert z['step']==5120 and tree_digest(z['weights'])==z['digest']
    if base.sha(weight_file)==q['ema_file']:assert z['digest']==q['ema_tensor']
    else:
        assert z['identity']['fit']==seed and z['identity']['contract_sha256']==base.sha(MAN)
        if strict:assert z['digest']==q['ema_tensor']
    m=Net(32);m.load_state_dict(z['weights']);m=m.to(dev).eval().requires_grad_(False)
    c=Chart(r['means'],r['bands'],True).to(dev);t=torch.tensor([128],device=dev)
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for i,(source,p) in enumerate(zip(r['sources'],yy,strict=True)):
        with Image.open(p) as y:a=np.asarray(y).copy()
        assert a.dtype==np.uint8 and a.shape==(1024,1024) and a.max()<8
        y=torch.from_numpy(a).to(dev)[None].long();st=torch.tensor([r['stage_order'].index(source['key'][0])],device=dev)
        before=torch.cuda.get_rng_state();x=predict(torch,m,c,pack,y,st,t)[0,0]
        assert torch.equal(before,torch.cuda.get_rng_state())
        img=(x.cpu().numpy()*255).round().astype(np.uint8);k=sha256(img.tobytes()).hexdigest();ok=k==q['render_pixels'][i]
        if strict and not ok:raise RuntimeError(f'Pixel anchor differs at {source["key"]}')
        name=f'M{i:03d}.png'
        with (out/name).open('xb') as h:Image.fromarray(img).save(h,format='PNG',compress_level=3)
        rows.append(dict(key=source['key'],file=name,pixels=k,original_match=ok))
    with (out/'renders.json').open('x',encoding='utf-8') as h:
        json.dump(dict(fit=seed,output=rows,render_calls=104,paired_CT_reads=0),h,indent=2)
    print(sum(a['original_match'] for a in rows),'of 104 pixel anchors matched.')


def main():
    p=ArgumentParser(description=__doc__);p.add_argument('action',choices=('check','fixture','train','render'))
    p.add_argument('--fit',type=int,choices=FITS,default=58442);p.add_argument('--data-map',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--updates',type=int,choices=(2,4096,5120),default=5120);p.add_argument('--strict-original',action='store_true')
    q=p.parse_args();r=contract()
    if q.action=='fixture':fixture(r);return
    if q.action=='check':
        if q.data_map:assert len(base.pair_paths(r,q.data_map))==104
        print('2 x 5120 verified source/view records; '+('208 exact files. ' if q.data_map else '')+'No updates.');return
    if q.data_map is None or q.output is None:p.error('Use --data-map and --output.')
    out=q.output.resolve()
    if HOME not in out.parents:p.error('Output must be inside this extracted recipe.')
    if q.action=='train':train(r,q.fit,base.pair_paths(r,q.data_map),out,q.updates,q.strict_original)
    else:
        if q.checkpoint is None:p.error('Render requires --checkpoint.')
        render(r,q.fit,q.data_map,q.checkpoint,out,q.strict_original)


if __name__=='__main__':main()
